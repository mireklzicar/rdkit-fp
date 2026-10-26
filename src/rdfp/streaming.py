"""Bounded packed batches and atomic, verifiable fingerprint checkpoints.

Checkpoints cover fingerprint generation only. Resumed batches are yielded again:
consumers must track their own committed batch index (and restore their own state).
Use one writer per checkpoint directory. Inputs and parameters must be identical on
resume. No RDKit Mol objects or expanded fingerprint batches cross worker boundaries.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from rdkit import rdBase

from rdfp._generators import make_generator
from rdfp._workers import compute_packed_block
from rdfp.fingerprints import _normalize_smiles_record


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _atomic_json(path, value):
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(_json(value))
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


@dataclass
class PackedBatch:
    """Rows are all input rows; valid_mask maps them onto the compact packed array.

    ``ids`` includes invalid records too, so rejected inputs remain auditable.
    Fingerprint order is exactly the order of True entries in ``valid_mask``.
    """
    index: int
    fps: np.ndarray
    source_rows: np.ndarray
    ids: tuple[str | None, ...]
    valid_mask: np.ndarray
    metadata: dict

    @property
    def valid_rows(self):
        return self.source_rows[self.valid_mask]

    @property
    def valid_ids(self):
        return tuple(item_id for item_id, valid in zip(self.ids, self.valid_mask) if valid)


def load_packed_batch(directory: Path | str, *, verify: bool = True) -> PackedBatch:
    """Read a committed batch without unpacking; verify file hashes by default."""
    directory = Path(directory)
    meta = json.loads((directory / "batch.json").read_text())
    if meta.get("schema") != 1 or meta.get("bitorder") != "big":
        raise ValueError("Unsupported packed batch format")
    if verify:
        for name in ("fps.npy", "rows.npy", "valid.npy", "ids.json.gz"):
            if _sha(directory / name) != meta["sha256"][name]:
                raise ValueError(f"Corrupt batch file: {name}")
    fps = np.load(directory / "fps.npy", mmap_mode="r", allow_pickle=False)
    rows = np.load(directory / "rows.npy", mmap_mode="r", allow_pickle=False)
    valid = np.load(directory / "valid.npy", mmap_mode="r", allow_pickle=False)
    with gzip.open(directory / "ids.json.gz", "rt", encoding="utf-8") as f:
        ids = tuple(json.load(f))
    if (fps.dtype != np.uint8 or fps.shape != (meta["n_valid"], (meta["fp_size"] + 7) // 8)
            or rows.dtype != np.uint64 or rows.shape != (meta["n_rows"],)
            or valid.dtype != bool or valid.shape != rows.shape
            or len(ids) != len(rows) or int(valid.sum()) != len(fps)):
        raise ValueError("Packed batch shape or mapping mismatch")
    return PackedBatch(meta["index"], fps, rows, ids, valid, meta)


def _save_batch(batch, target):
    staging = Path(tempfile.mkdtemp(dir=target.parent, prefix=".tmp-batch-"))
    try:
        np.save(staging / "fps.npy", batch.fps, allow_pickle=False)
        np.save(staging / "rows.npy", batch.source_rows, allow_pickle=False)
        np.save(staging / "valid.npy", batch.valid_mask, allow_pickle=False)
        with gzip.open(staging / "ids.json.gz", "wt", encoding="utf-8") as f:
            json.dump(batch.ids, f, ensure_ascii=False)
        meta = dict(batch.metadata)
        meta["sha256"] = {name: _sha(staging / name) for name in
                          ("fps.npy", "rows.npy", "valid.npy", "ids.json.gz")}
        (staging / "batch.json").write_bytes(_json(meta))
        for path in staging.iterdir():
            with open(path, "rb") as f:
                os.fsync(f.fileno())
        os.rename(staging, target)
        fd = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def iter_packed_batches(
    records, *, batch_size=100_000, worker_block_size=2048, n_jobs=-1,
    fp_type="morgan", fp_size=2048, sanitize=True,
    checkpoint_dir=None, source_id=None, resume=False, **kwargs,
):
    """Yield packed bit fingerprints with bounded memory and input-order mapping.

    Accept the same record forms as ``smiles_to_fps_chunked``. Count fingerprints
    are deliberately unsupported. A persistent joblib pool packs small blocks in
    workers; at most one input batch is dispatched before yielding to the caller.
    A suspended generator does not prefetch further input (natural backpressure).

    With checkpoint_dir, source_id is required and must identify an immutable
    source/version. Completed batch directories are committed by atomic rename.
    Resume validates parameters, RDKit version, each input batch digest, and saved
    file hashes. It yields *all* batches, including restored ones. This does not
    checkpoint an external clustering tree or make consumer side effects atomic.
    Exhausting the iterator writes completion.json; stopping early does not.
    """
    if batch_size <= 0 or worker_block_size <= 0 or fp_size <= 0:
        raise ValueError("Batch sizes and fp_size must be positive")
    if "count" in kwargs:
        if kwargs.pop("count"):
            raise ValueError("Packed streaming supports bit fingerprints only")
    if resume and checkpoint_dir is None:
        raise ValueError("resume requires checkpoint_dir")
    make_generator(fp_type, fp_size, **kwargs)  # fail before consuming input
    config = dict(schema=1, fp_type=fp_type, fp_size=fp_size, sanitize=sanitize,
                  batch_size=batch_size, kwargs=kwargs, bitorder="big",
                  rdkit_version=rdBase.rdkitVersion, source_id=source_id)
    config = json.loads(_json(config))
    root = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if root is not None:
        if not source_id:
            raise ValueError("checkpoint_dir requires a stable source_id")
        root.mkdir(parents=True, exist_ok=True)
        manifest = root / "manifest.json"
        if manifest.exists():
            if not resume:
                raise FileExistsError("Checkpoint exists; use resume=True")
            if json.loads(manifest.read_text()) != config:
                raise ValueError("Checkpoint configuration/source mismatch")
        else:
            if any(root.iterdir()):
                raise ValueError("Checkpoint directory is not empty")
            _atomic_json(manifest, config)
    completed = (json.loads((root / "completion.json").read_text())
                 if root is not None and (root / "completion.json").exists() else None)
    stream = enumerate(records)
    index = total_rows = total_valid = 0
    kwargs_frozen = tuple(sorted(kwargs.items()))
    with Parallel(n_jobs=n_jobs) as parallel:
        while chunk := list(islice(stream, batch_size)):
            if completed is not None and index >= completed["n_batches"]:
                raise ValueError("Input extended relative to completed checkpoint")
            normalized = [_normalize_smiles_record(item, i) for i, item in chunk]
            if any(row < 0 or row >= 2**64 for row, _, _ in normalized):
                raise ValueError("Source row indices must fit uint64")
            digest = hashlib.sha256(_json(normalized)).hexdigest()
            target = root / f"batch_{index:08d}" if root else None
            if target is not None and target.exists():
                batch = load_packed_batch(target)
                if batch.index != index or batch.metadata["fp_size"] != fp_size:
                    raise ValueError("Batch metadata mismatch")
                if batch.metadata["input_sha256"] != digest:
                    raise ValueError(f"Input changed at batch {index}")
            else:
                results = parallel(delayed(compute_packed_block)(
                    [smi for _, smi, _ in normalized[start:start + worker_block_size]],
                    fp_type, fp_size, sanitize, kwargs_frozen,
                ) for start in range(0, len(normalized), worker_block_size))
                fps = np.concatenate([r[0] for r in results])
                valid = np.concatenate([r[1] for r in results])
                batch = PackedBatch(index, fps,
                    np.array([r[0] for r in normalized], dtype=np.uint64),
                    tuple(r[2] for r in normalized), valid,
                    dict(schema=1, index=index, fp_size=fp_size, bitorder="big",
                         n_rows=len(normalized), n_valid=len(fps), input_sha256=digest))
                if target is not None:
                    _save_batch(batch, target)
                del results
            total_rows += len(batch.source_rows)
            total_valid += len(batch.fps)
            yield batch
            index += 1
            del batch, normalized, chunk
        if root is not None:
            completion = dict(n_batches=index, n_rows=total_rows, n_valid=total_valid)
            path = root / "completion.json"
            if (root / f"batch_{index:08d}").exists():
                raise ValueError("Input was truncated relative to checkpoint")
            if path.exists() and json.loads(path.read_text()) != completion:
                raise ValueError("Input length changed relative to completed checkpoint")
            _atomic_json(path, completion)
