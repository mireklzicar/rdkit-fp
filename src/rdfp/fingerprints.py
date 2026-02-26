"""Stage 2: RDKit Mol objects → fingerprint arrays.

Functions
---------
mols_to_fps             Parallel FP computation from a list of Mol objects.
smiles_to_fps           Convenience: both stages in one call (in memory).
smiles_to_fps_chunked   Full pipeline with chunked computation and disk saving.
"""

from __future__ import annotations

import json
import pickle
import warnings
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
from joblib import Parallel, delayed
from joblib_progress import joblib_progress

from rdfp._workers import compute_fp_from_mol, compute_fp_from_smiles, parse_smiles
from rdfp.io import save_fps
from rdfp.mols import load_mols, save_mols, smiles_to_mols


def _ext_for_format(fmt: str) -> str:
    if fmt in ("numpy", "packed"):
        return ".npy"
    if fmt == "pickle":
        return ".pkl"
    raise ValueError(f"Unknown format {fmt!r}. Choose from: numpy, packed, pickle")


def _normalize_count_for_fp(fp_type: str, count: bool) -> bool:
    """Normalize unsupported fp/count combinations.

    Pattern fingerprints are bit-only in RDKit, so count requests are coerced
    to bit mode with a warning.
    """
    if fp_type == "pattern" and count:
        warnings.warn(
            "Pattern fingerprints do not support count mode; "
            "falling back to bit fingerprints.",
            stacklevel=3,
        )
        return False
    return count


def _normalize_smiles_record(
    item: str | tuple[str, str | None] | tuple[int, str, str | None],
    fallback_row_idx: int,
) -> tuple[int, str, str | None]:
    if isinstance(item, str):
        return fallback_row_idx, item, None
    if isinstance(item, (tuple, list)):
        if len(item) == 2:
            smi, item_id = item
            return fallback_row_idx, str(smi), None if item_id is None else str(item_id)
        if len(item) == 3:
            row_idx, smi, item_id = item
            return int(row_idx), str(smi), None if item_id is None else str(item_id)
    raise TypeError(
        "smiles_iter items must be str, (smiles, id), or (row_idx, smiles, id)."
    )


def _index_sidecar_path(output_dir: Path, name_prefix: str, chunk_idx: int) -> Path:
    return output_dir / f"{name_prefix}_{chunk_idx:04d}.index.json"


def _load_existing_chunk_meta(path: Path, fmt: str) -> dict | None:
    if not path.exists():
        return None
    if fmt == "pickle":
        with open(path, "rb") as f:
            payload = pickle.load(f)
        payload.pop("fps", None)
        return payload
    meta_path = path.with_suffix(".json")
    if not meta_path.exists():
        return None
    with open(meta_path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Stage 2: Mol objects → fingerprints
# ---------------------------------------------------------------------------


def mols_to_fps(
    mols: list,
    fp_type: str = "morgan",
    fp_size: int = 2048,
    count: bool = False,
    n_jobs: int = -1,
    progress: bool = True,
    progress_label: str = "Computing fingerprints",
    **kwargs,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute fingerprints for a list of RDKit Mol objects in parallel.

    Parameters
    ----------
    mols:
        List of RDKit Mol objects (``None`` entries are skipped; their indices
        are recorded in the returned ``invalid_mask``).
    fp_type:
        Fingerprint type: ``"morgan"`` (default), ``"rdkit"``,
        ``"atom_pair"``, ``"topological_torsion"``.
    fp_size:
        Number of bits in the output fingerprint.
    count:
        Return count fingerprints instead of bit fingerprints.
    n_jobs:
        Parallel workers (-1 = all CPUs).
    progress:
        Show a joblib_progress bar.
    progress_label:
        Label for the progress bar.
    **kwargs:
        Type-specific generator options (e.g. ``radius=2`` for Morgan).

    Returns
    -------
    fps:
        Array of shape ``(n_valid, fp_size)``, dtype ``uint8`` (bits) or
        ``int32`` (counts).
    invalid_mask:
        Boolean array of shape ``(len(mols),)``; True where mol was None.
    """
    count = _normalize_count_for_fp(fp_type, count)
    kwargs_frozen = tuple(sorted(kwargs.items()))
    ctx = joblib_progress(progress_label, total=len(mols)) if progress else nullcontext()

    with ctx:
        results = Parallel(n_jobs=n_jobs)(
            delayed(compute_fp_from_mol)(mol, fp_type, fp_size, count, kwargs_frozen)
            for mol in mols
        )

    invalid_mask = np.array([r is None for r in results], dtype=bool)
    valid = [r for r in results if r is not None]

    if valid:
        fps = np.stack(valid)
    else:
        dtype = np.int32 if count else np.uint8
        fps = np.empty((0, fp_size), dtype=dtype)

    return fps, invalid_mask


# ---------------------------------------------------------------------------
# Convenience: both stages in memory
# ---------------------------------------------------------------------------


def smiles_to_fps(
    smiles: list[str],
    fp_type: str = "morgan",
    fp_size: int = 2048,
    count: bool = False,
    n_jobs: int = -1,
    sanitize: bool = True,
    progress: bool = True,
    save_mols_path: Path | str | None = None,
    **kwargs,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute fingerprints from a list of SMILES strings (both stages).

    Runs Stage 1 (SMILES → Mol) then Stage 2 (Mol → FP) in sequence.
    Both stages are parallelised with joblib.

    Parameters
    ----------
    smiles:
        List of SMILES strings.
    save_mols_path:
        If given, pickle the Mol objects to this path after Stage 1.

    Returns
    -------
    fps:
        Array of shape ``(n_valid, fp_size)``.
    invalid_mask:
        Boolean array of shape ``(len(smiles),)``; True where SMILES was invalid
        *at either stage*.
    """
    count = _normalize_count_for_fp(fp_type, count)
    kwargs_frozen = tuple(sorted(kwargs.items()))

    # Fast path when no intermediate mol persistence is needed.
    if save_mols_path is None:
        ctx = (
            joblib_progress("SMILES → fingerprints", total=len(smiles))
            if progress
            else nullcontext()
        )
        with ctx:
            results = Parallel(n_jobs=n_jobs)(
                delayed(compute_fp_from_smiles)(
                    smi, fp_type, fp_size, count, sanitize, kwargs_frozen
                )
                for smi in smiles
            )

        invalid_mask = np.array([r is None for r in results], dtype=bool)
        valid = [r for r in results if r is not None]
        if valid:
            fps = np.stack(valid)
        else:
            dtype = np.int32 if count else np.uint8
            fps = np.empty((0, fp_size), dtype=dtype)
        return fps, invalid_mask

    # Two-stage path when mols must be persisted.
    mols, stage1_mask = smiles_to_mols(
        smiles,
        n_jobs=n_jobs,
        sanitize=sanitize,
        progress=progress,
        progress_label="Stage 1 – parsing SMILES",
    )
    save_mols(mols, save_mols_path)

    fps, stage2_mask = mols_to_fps(
        mols,
        fp_type=fp_type,
        fp_size=fp_size,
        count=count,
        n_jobs=n_jobs,
        progress=progress,
        progress_label="Stage 2 – computing fingerprints",
        **kwargs,
    )
    return fps, stage1_mask | stage2_mask


# ---------------------------------------------------------------------------
# Full chunked pipeline with disk saving
# ---------------------------------------------------------------------------


def smiles_to_fps_chunked(
    smiles_iter: Iterable[
        str | tuple[str, str | None] | tuple[int, str, str | None]
    ],
    output_dir: Path | str,
    fp_type: str = "morgan",
    fp_size: int = 2048,
    count: bool = False,
    n_jobs: int = -1,
    sanitize: bool = True,
    chunk_size: int = 100_000,
    fmt: str = "pickle",
    save_mols_dir: Path | str | None = None,
    include_row_mapping: bool = True,
    resume: bool = False,
    progress: bool = True,
    name_prefix: str = "fps",
    **kwargs,
) -> list[Path]:
    """Compute fingerprints in chunks and save results to disk.

    This is the recommended entry point for large datasets.  Processing is
    split into chunks of ``chunk_size`` molecules to limit peak memory usage.
    Each chunk is saved as a separate file (``.npy`` for numpy/packed or
    ``.pkl`` for pickle); a ``metadata.json`` file is written to ``output_dir``
    summarising the run.

    Parameters
    ----------
    smiles_iter:
        Iterable of SMILES records. Each item can be:
        - ``smiles`` string
        - ``(smiles, id)``
        - ``(row_idx, smiles, id)``
    output_dir:
        Directory where chunk files ``{name_prefix}_NNNN`` are written.
    fp_type, fp_size, count:
        Fingerprint configuration.
    n_jobs:
        Parallel workers.
    sanitize:
        Sanitize molecules during parsing.
    chunk_size:
        Number of molecules per chunk (default 100 000).
    fmt:
        Output format: ``"numpy"``, ``"packed"``, or ``"pickle"`` (default).
    save_mols_dir:
        If given, also save each chunk's Mol objects as
        ``{save_mols_dir}/mols_NNNN.pkl``.
    include_row_mapping:
        Include per-chunk row mapping metadata (``chunk_start_index`` and
        ``invalid_indices``) so valid fingerprint rows can be mapped back to
        input row indices.
    resume:
        Skip chunks whose output file already exists and contains metadata with
        ``n_valid``/``n_invalid``.
    progress:
        Show progress bars.
    name_prefix:
        Prefix for output chunk file names.
    **kwargs:
        Extra generator kwargs (e.g. ``radius=3``).

    Returns
    -------
    List of paths to the written FP chunk files.
    """
    count = _normalize_count_for_fp(fp_type, count)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if save_mols_dir is not None:
        Path(save_mols_dir).mkdir(parents=True, exist_ok=True)

    kwargs_frozen = tuple(sorted(kwargs.items()))
    written_fps: list[Path] = []
    chunk: list[tuple[int, str, str | None]] = []
    chunk_idx = 0
    total_valid = 0
    total_invalid = 0

    def _process_chunk(
        records_chunk: list[tuple[int, str, str | None]],
        idx: int,
    ) -> Path:
        nonlocal total_valid, total_invalid

        chunk_start = records_chunk[0][0] if records_chunk else 0
        smiles_chunk = [rec[1] for rec in records_chunk]
        out_path = output_dir / f"{name_prefix}_{idx:04d}{_ext_for_format(fmt)}"
        index_path = _index_sidecar_path(output_dir, name_prefix, idx)

        if resume and out_path.exists():
            existing_meta = _load_existing_chunk_meta(out_path, fmt)
            if existing_meta and {"n_valid", "n_invalid"} <= set(existing_meta):
                n_valid = int(existing_meta["n_valid"])
                n_invalid = int(existing_meta["n_invalid"])
                total_valid += n_valid
                total_invalid += n_invalid
                print(
                    f"  chunk {idx:04d}: skipping existing output "
                    f"{out_path.name} (resume)"
                )
                return out_path

        if save_mols_dir is None:
            ctx = (
                joblib_progress(
                    f"[chunk {idx:04d}] SMILES → fingerprints",
                    total=len(smiles_chunk),
                )
                if progress
                else nullcontext()
            )
            with ctx:
                results = Parallel(n_jobs=n_jobs)(
                    delayed(compute_fp_from_smiles)(
                        smi,
                        fp_type,
                        fp_size,
                        count,
                        sanitize,
                        kwargs_frozen,
                    )
                    for smi in smiles_chunk
                )
        else:
            ctx1 = (
                joblib_progress(
                    f"[chunk {idx:04d}] Stage 1 – parsing SMILES",
                    total=len(smiles_chunk),
                )
                if progress
                else nullcontext()
            )
            with ctx1:
                mols = Parallel(n_jobs=n_jobs)(
                    delayed(parse_smiles)(smi, sanitize) for smi in smiles_chunk
                )

            mols_out = Path(save_mols_dir) / f"mols_{idx:04d}.pkl"
            save_mols(mols, mols_out)

            ctx2 = (
                joblib_progress(
                    f"[chunk {idx:04d}] Stage 2 – computing FPs",
                    total=len(mols),
                )
                if progress
                else nullcontext()
            )
            with ctx2:
                results = Parallel(n_jobs=n_jobs)(
                    delayed(compute_fp_from_mol)(
                        mol, fp_type, fp_size, count, kwargs_frozen
                    )
                    for mol in mols
                )

        invalid_mask = np.array([r is None for r in results], dtype=bool)
        valid_fps = [r for r in results if r is not None]
        n_valid = len(valid_fps)
        n_invalid = int(invalid_mask.sum())
        total_valid += n_valid
        total_invalid += n_invalid

        if valid_fps:
            fps = np.stack(valid_fps)
        else:
            dtype = np.int32 if count else np.uint8
            fps = np.empty((0, fp_size), dtype=dtype)

        valid_rel_idx = np.flatnonzero(~invalid_mask).tolist()
        invalid_rel_idx = np.flatnonzero(invalid_mask).tolist()
        valid_row_idx = [records_chunk[i][0] for i in valid_rel_idx]
        invalid_row_idx = [records_chunk[i][0] for i in invalid_rel_idx]

        chunk_meta = {
            "chunk_idx": idx,
            "chunk_start_index": chunk_start,
            "n_smiles": len(smiles_chunk),
            "n_valid": n_valid,
            "n_invalid": n_invalid,
            "fp_type": fp_type,
            "fp_size": fp_size,
            "count": count,
            "fmt": fmt,
            **dict(kwargs_frozen),
        }
        if include_row_mapping:
            chunk_meta["valid_indices"] = valid_rel_idx
            chunk_meta["invalid_indices"] = invalid_rel_idx
            chunk_meta["valid_row_indices"] = valid_row_idx
            chunk_meta["invalid_row_indices"] = invalid_row_idx
            chunk_meta["index_file"] = index_path.name
        save_fps(fps, out_path, fmt=fmt, metadata=chunk_meta)

        if include_row_mapping:
            rows = [
                {
                    "row_idx": row_idx,
                    "id": item_id,
                    "valid": not bool(is_invalid),
                }
                for (row_idx, _, item_id), is_invalid in zip(
                    records_chunk, invalid_mask, strict=False
                )
            ]
            with open(index_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "chunk_idx": idx,
                        "chunk_start_index": chunk_start,
                        "rows": rows,
                    },
                    f,
                    indent=2,
                )

        print(
            f"  chunk {idx:04d}: {len(smiles_chunk):,} SMILES → "
            f"{n_valid:,} valid, {n_invalid:,} invalid → {out_path.name}"
        )
        return out_path

    for fallback_row_idx, item in enumerate(smiles_iter):
        chunk.append(_normalize_smiles_record(item, fallback_row_idx))
        if len(chunk) >= chunk_size:
            written_fps.append(_process_chunk(chunk, chunk_idx))
            chunk_idx += 1
            chunk = []

    if chunk:
        written_fps.append(_process_chunk(chunk, chunk_idx))

    # Write top-level metadata
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "fp_type": fp_type,
        "fp_size": fp_size,
        "count": count,
        "fmt": fmt,
        "n_chunks": len(written_fps),
        "chunk_size": chunk_size,
        "total_smiles": total_valid + total_invalid,
        "total_valid": total_valid,
        "total_invalid": total_invalid,
        "include_row_mapping": include_row_mapping,
        "resume": resume,
        "n_jobs": n_jobs,
        **dict(kwargs_frozen),
    }
    with open(output_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(
        f"\nDone. {total_valid + total_invalid:,} SMILES processed → "
        f"{total_valid:,} valid, {total_invalid:,} invalid. "
        f"{len(written_fps)} chunk file(s) in {output_dir}/"
    )
    return written_fps


# ---------------------------------------------------------------------------
# fps-from-mols pipeline (Stage 2 only, starting from saved mol files)
# ---------------------------------------------------------------------------


def fps_from_mol_files(
    mol_files: list[Path | str],
    output_dir: Path | str,
    fp_type: str = "morgan",
    fp_size: int = 2048,
    count: bool = False,
    n_jobs: int = -1,
    fmt: str = "pickle",
    include_row_mapping: bool = True,
    resume: bool = False,
    progress: bool = True,
    name_prefix: str = "fps",
    **kwargs,
) -> list[Path]:
    """Compute fingerprints from a sequence of pickled Mol chunk files.

    Parameters
    ----------
    mol_files:
        Ordered list of ``.pkl`` files produced by ``smiles_to_mols_chunked``
        or by the ``mols`` CLI subcommand.

    Returns
    -------
    List of paths to the written FP chunk files.
    """
    count = _normalize_count_for_fp(fp_type, count)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    kwargs_frozen = tuple(sorted(kwargs.items()))
    written: list[Path] = []
    total_valid = 0
    total_invalid = 0
    total_seen = 0

    for chunk_idx, mol_file in enumerate(mol_files):
        out_path = output_dir / f"{name_prefix}_{chunk_idx:04d}{_ext_for_format(fmt)}"
        index_path = _index_sidecar_path(output_dir, name_prefix, chunk_idx)
        if resume and out_path.exists():
            existing_meta = _load_existing_chunk_meta(out_path, fmt)
            if existing_meta and {"n_valid", "n_invalid"} <= set(existing_meta):
                n_valid = int(existing_meta["n_valid"])
                n_invalid = int(existing_meta["n_invalid"])
                total_valid += n_valid
                total_invalid += n_invalid
                n_rows = int(existing_meta.get("n_mols", n_valid + n_invalid))
                total_seen += n_rows
                print(
                    f"  chunk {chunk_idx:04d}: skipping existing output "
                    f"{out_path.name} (resume)"
                )
                written.append(out_path)
                continue

        mols = load_mols(mol_file)

        ctx = (
            joblib_progress(
                f"[chunk {chunk_idx:04d}] Computing FPs from {Path(mol_file).name}",
                total=len(mols),
            )
            if progress
            else nullcontext()
        )
        with ctx:
            results = Parallel(n_jobs=n_jobs)(
                delayed(compute_fp_from_mol)(mol, fp_type, fp_size, count, kwargs_frozen)
                for mol in mols
            )

        invalid_mask = np.array([r is None for r in results], dtype=bool)
        valid_fps = [r for r in results if r is not None]
        n_valid = len(valid_fps)
        n_invalid = int(invalid_mask.sum())
        total_valid += n_valid
        total_invalid += n_invalid

        if valid_fps:
            fps = np.stack(valid_fps)
        else:
            dtype = np.int32 if count else np.uint8
            fps = np.empty((0, fp_size), dtype=dtype)
        chunk_meta = {
            "chunk_idx": chunk_idx,
            "chunk_start_index": total_seen,
            "source": str(mol_file),
            "n_mols": len(mols),
            "n_valid": n_valid,
            "n_invalid": n_invalid,
            "fp_type": fp_type,
            "fp_size": fp_size,
            "count": count,
            "fmt": fmt,
            **dict(kwargs_frozen),
        }
        if include_row_mapping:
            chunk_meta["invalid_indices"] = np.flatnonzero(invalid_mask).tolist()
            chunk_meta["valid_indices"] = np.flatnonzero(~invalid_mask).tolist()
            chunk_meta["invalid_row_indices"] = [
                total_seen + i for i in np.flatnonzero(invalid_mask).tolist()
            ]
            chunk_meta["valid_row_indices"] = [
                total_seen + i for i in np.flatnonzero(~invalid_mask).tolist()
            ]
            chunk_meta["index_file"] = index_path.name
        save_fps(fps, out_path, fmt=fmt, metadata=chunk_meta)
        if include_row_mapping:
            rows = [
                {
                    "row_idx": total_seen + i,
                    "id": None,
                    "valid": not bool(is_invalid),
                }
                for i, is_invalid in enumerate(invalid_mask)
            ]
            with open(index_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "chunk_idx": chunk_idx,
                        "chunk_start_index": total_seen,
                        "rows": rows,
                    },
                    f,
                    indent=2,
                )
        print(f"  chunk {chunk_idx:04d}: {n_valid:,} valid, {n_invalid:,} invalid → {out_path.name}")
        written.append(out_path)
        total_seen += len(mols)

    print(
        f"\nDone. {total_valid + total_invalid:,} molecules → "
        f"{total_valid:,} valid, {total_invalid:,} invalid."
    )
    return written
