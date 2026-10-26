"""Stage 1: SMILES → RDKit Mol objects.

Functions
---------
smiles_to_mols      Parallel SMILES parsing (returns Mol list + invalid mask).
save_mols           Pickle a list of Mol objects to disk.
load_mols           Load pickled Mol objects from disk.
iter_smiles_file    Iterate over SMILES from a .smi / .csv file.
"""

from __future__ import annotations

import csv
import gzip
import pickle
from contextlib import nullcontext
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
from joblib import Parallel, delayed
from joblib_progress import joblib_progress

from rdfp._workers import parse_smiles

# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def smiles_to_mols(
    smiles: list[str],
    n_jobs: int = -1,
    sanitize: bool = True,
    progress: bool = True,
    progress_label: str = "Parsing SMILES",
) -> tuple[list, np.ndarray]:
    """Parse SMILES strings into RDKit Mol objects in parallel.

    Parameters
    ----------
    smiles:
        List of SMILES strings.
    n_jobs:
        Number of parallel jobs (joblib convention: -1 = all CPUs).
    sanitize:
        Whether to sanitize molecules after parsing.
    progress:
        Show a joblib_progress bar.
    progress_label:
        Label shown in the progress bar.

    Returns
    -------
    mols:
        List of RDKit Mol objects, with ``None`` for invalid SMILES.
    invalid_mask:
        Boolean array of shape ``(len(smiles),)``; True where parsing failed.
    """
    ctx = joblib_progress(progress_label, total=len(smiles)) if progress else nullcontext()
    with ctx:
        mols = Parallel(n_jobs=n_jobs)(
            delayed(parse_smiles)(smi, sanitize) for smi in smiles
        )
    invalid_mask = np.array([m is None for m in mols], dtype=bool)
    return mols, invalid_mask


# ---------------------------------------------------------------------------
# Save / load
# ---------------------------------------------------------------------------


def save_mols(mols: list, path: Path | str) -> None:
    """Pickle a list of RDKit Mol objects (or None) to disk.

    The list may contain ``None`` entries for invalid molecules.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(mols, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_mols(path: Path | str) -> list:
    """Load a pickled list of RDKit Mol objects from disk."""
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# SMILES file iteration
# ---------------------------------------------------------------------------


def iter_smiles_file(
    path: Path | str,
    smiles_col: int = 0,
    skip_header: bool | None = None,
    sep: str | None = None,
    limit: int | None = None,
) -> Iterator[str]:
    """Iterate over SMILES strings from a text (optionally .gz) file.

    Parameters
    ----------
    path:
        Path to the SMILES file.
    smiles_col:
        Column index containing the SMILES string (0-based).
    skip_header:
        If ``True``, skip the first line.  If ``None`` (default), auto-detect
        by checking whether the first token of the first line looks like
        "smiles" (case-insensitive).
    sep:
        Column separator.  ``None`` means any whitespace.
    limit:
        Maximum number of SMILES to yield.
    """
    for _, smi, _ in iter_smiles_records(
        path,
        smiles_col=smiles_col,
        id_col=None,
        skip_header=skip_header,
        sep=sep,
        limit=limit,
    ):
        yield smi


def iter_smiles_records(
    path: Path | str,
    smiles_col: int = 0,
    id_col: int | None = None,
    skip_header: bool | None = None,
    sep: str | None = None,
    limit: int | None = None,
) -> Iterator[tuple[int, str, str | None]]:
    """Iterate input records as ``(row_idx, smiles, id)``.

    Accepts a path or caller-owned text stream. With an explicit single-character
    separator, use CSV quoting rules (including quoted CXSMILES and multiline
    fields). With sep=None retain whitespace splitting for traditional SMI files.

    ``row_idx`` is the 0-based index over yielded rows after optional header
    handling, making it stable for fingerprint-to-input mapping.
    """
    if smiles_col < 0 or (id_col is not None and id_col < 0):
        raise ValueError("Column indices must be nonnegative")
    if limit is not None and limit < 0:
        raise ValueError("limit must be nonnegative")
    if sep is not None and len(sep) != 1:
        raise ValueError("sep must be one character or None")
    if limit == 0:
        return
    yielded = 0
    # File-like inputs are caller-owned; useful for gzip/S3 streams.
    context = nullcontext(path) if hasattr(path, "read") else _open_text(Path(path))
    with context as f:
        rows = csv.reader(f, delimiter=sep) if sep is not None else (line.split() for line in f)
        first = True
        for toks in rows:
            if len(toks) <= smiles_col or not toks[smiles_col].strip():
                continue
            if first:
                first = False
                header = skip_header
                if header is None:
                    header = toks[smiles_col].strip().lower() in ("smiles", "smi", "canonical_smiles")
                if header:
                    continue
            smi = toks[smiles_col].strip()
            item_id = toks[id_col].strip() or None if id_col is not None and len(toks) > id_col else None
            yield yielded, smi, item_id
            yielded += 1
            if limit is not None and yielded >= limit:
                return


def count_smiles_file(
    path: Path | str,
    smiles_col: int = 0,
    skip_header: bool | None = None,
    sep: str | None = None,
) -> int:
    """Count the number of SMILES entries in a file (scans the whole file)."""
    return sum(1 for _ in iter_smiles_file(path, smiles_col=smiles_col,
                                            skip_header=skip_header, sep=sep))


def _open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return open(path, encoding="utf-8", newline="")


def _parse_record(
    line: str,
    smiles_col: int,
    id_col: int | None,
    sep: str | None,
) -> tuple[str, str | None] | None:
    toks = line.split(sep)
    if len(toks) <= smiles_col:
        return None
    smi = toks[smiles_col].strip()
    if not smi:
        return None
    if id_col is None or len(toks) <= id_col:
        return smi, None
    return smi, toks[id_col].strip() or None


# ---------------------------------------------------------------------------
# Chunked pipeline (Stage 1 only)
# ---------------------------------------------------------------------------


def smiles_to_mols_chunked(
    smiles_iter: Iterable[str],
    output_dir: Path | str,
    chunk_size: int = 100_000,
    n_jobs: int = -1,
    sanitize: bool = True,
    progress: bool = True,
    name_prefix: str = "mols",
) -> list[Path]:
    """Parse SMILES in chunks and save each chunk as a pickle file.

    This avoids loading all Mol objects into memory at once.

    Parameters
    ----------
    smiles_iter:
        Iterable of SMILES strings.
    output_dir:
        Directory where chunk files are written.
    chunk_size:
        Maximum number of SMILES per chunk.
    n_jobs:
        Parallel workers.
    sanitize:
        Whether to sanitize molecules.
    progress:
        Show progress bars.
    name_prefix:
        Prefix for chunk file names (e.g. ``"mols"`` → ``mols_0000.pkl``).

    Returns
    -------
    List of paths to the written chunk files.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    chunk: list[str] = []

    def _flush(chunk_data: list[str], chunk_idx: int) -> Path:
        mols, invalid_mask = smiles_to_mols(
            chunk_data,
            n_jobs=n_jobs,
            sanitize=sanitize,
            progress=progress,
            progress_label=f"[chunk {chunk_idx:04d}] Parsing SMILES",
        )
        out = output_dir / f"{name_prefix}_{chunk_idx:04d}.pkl"
        save_mols(mols, out)
        n_invalid = int(invalid_mask.sum())
        print(
            f"  chunk {chunk_idx:04d}: {len(chunk_data):,} SMILES → "
            f"{len(chunk_data) - n_invalid:,} valid, {n_invalid:,} invalid → {out.name}"
        )
        return out

    chunk_idx = 0
    for smi in smiles_iter:
        chunk.append(smi)
        if len(chunk) >= chunk_size:
            written.append(_flush(chunk, chunk_idx))
            chunk_idx += 1
            chunk = []

    if chunk:
        written.append(_flush(chunk, chunk_idx))

    return written
