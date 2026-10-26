"""Save and load fingerprints in various formats."""

from __future__ import annotations

import gzip
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

# ---------------------------------------------------------------------------
# Bit-packing helpers (mirrors bblean.fingerprints)
# ---------------------------------------------------------------------------


def pack_fps(fps: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Pack a binary (0/1) uint8 fingerprint array using numpy packbits.

    Input shape ``(n, fp_size)`` → output shape ``(n, ceil(fp_size/8))``.
    Padded with zeros if ``fp_size`` is not a multiple of 8.
    """
    return np.packbits(fps, axis=-1)


def unpack_fps(fps: NDArray[np.uint8], n_features: int | None = None) -> NDArray[np.uint8]:
    """Unpack a bit-packed uint8 array back to binary (0/1) uint8.

    Parameters
    ----------
    fps:
        Packed array of shape ``(n, ceil(fp_size/8))``.
    n_features:
        Original number of features.  Required when ``fp_size % 8 != 0``,
        otherwise the result is zero-padded to the nearest multiple of 8.
        For standard sizes (2048, 1024, …) this can be omitted.
    """
    return np.unpackbits(fps, axis=-1, count=n_features)


# ---------------------------------------------------------------------------
# Save / load
# ---------------------------------------------------------------------------


def save_fps(
    fps: NDArray,
    path: Path | str,
    fmt: str = "numpy",
    metadata: dict[str, Any] | None = None,
    compress: bool = False,
) -> None:
    """Save a fingerprint array to disk.

    Parameters
    ----------
    fps:
        Array of shape ``(n, fp_size)``.
    path:
        Output file path.  The extension should match ``fmt``:
        ``.npy`` for numpy/packed, ``.pkl`` for pickle.  Add ``.gz`` or pass
        ``compress=True`` for gzip-compressed output.
    fmt:
        - ``"numpy"``  – plain ``np.save`` (uint8 for bits, int32 for counts).
        - ``"packed"`` – ``np.packbits`` then ``np.save`` (bits only, uint8).
        - ``"pickle"`` – ``pickle.dump`` of a dict with array + metadata.
    metadata:
        Extra metadata stored alongside the array (for ``"pickle"`` format and
        as a companion ``<path>.json`` file for numpy/packed).
    compress:
        Gzip-compress the output file and any JSON sidecar.  When true, callers
        should typically use ``.gz`` output paths (for example ``.npy.gz`` or
        ``.pkl.gz``).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if compress and path.suffix != ".gz":
        path = path.with_name(f"{path.name}.gz")

    if fmt == "numpy":
        with _open_binary(path, "wb") as f:
            np.save(f, fps)
        if metadata:
            _save_json(metadata, _companion_json_path(path))

    elif fmt == "packed":
        if not np.issubdtype(fps.dtype, np.unsignedinteger) and not np.issubdtype(
            fps.dtype, np.integer
        ):
            raise TypeError(f"Packed format requires integer dtype, got {fps.dtype}")
        if not np.all((fps == 0) | (fps == 1)):
            raise ValueError(
                "Packed format requires binary fingerprints containing only 0/1 values."
            )
        packed = pack_fps(fps.astype(np.uint8, copy=False))
        with _open_binary(path, "wb") as f:
            np.save(f, packed)
        if metadata:
            _save_json(metadata, _companion_json_path(path))

    elif fmt == "pickle":
        payload: dict[str, Any] = {"fps": fps, **(metadata or {})}
        with _open_binary(path, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    else:
        raise ValueError(f"Unknown format {fmt!r}. Choose from: numpy, packed, pickle")


def load_fps(
    path: Path | str,
    fmt: str = "numpy",
    n_features: int | None = None,
    *,
    unpack: bool = True,
    mmap_mode: str | None = None,
) -> tuple[NDArray, dict[str, Any]]:
    """Load fingerprints from disk.

    For packed input, ``unpack=False`` preserves packed bytes. Set
    ``mmap_mode="r"`` to map an uncompressed NumPy file without reading it all
    into RAM. Gzip and pickle cannot be memory-mapped.

    Returns
    -------
    fps:
        Fingerprint array.
    metadata:
        Dict of companion metadata (empty if none was saved).
    """
    path = Path(path)
    if mmap_mode is not None and (path.suffix == ".gz" or fmt == "pickle"):
        raise ValueError("mmap_mode requires an uncompressed numpy/packed file")

    if fmt == "numpy":
        if mmap_mode is not None:
            fps = np.load(path, mmap_mode=mmap_mode, allow_pickle=False)
        else:
            with _open_binary(path, "rb") as f:
                fps = np.load(f, allow_pickle=False)
        meta = _load_json_if_exists(_companion_json_path(path))
        return fps, meta

    elif fmt == "packed":
        if mmap_mode is not None:
            packed = np.load(path, mmap_mode=mmap_mode, allow_pickle=False)
        else:
            with _open_binary(path, "rb") as f:
                packed = np.load(f, allow_pickle=False)
        meta = _load_json_if_exists(_companion_json_path(path))
        n_feat = (
            n_features
            or meta.get("n_features")
            or _load_json_if_exists(_metadata_path(path.parent, compressed=path.suffix == ".gz")).get("fp_size")
        )
        fps = unpack_fps(packed, n_features=n_feat) if unpack else packed
        return fps, meta

    elif fmt == "pickle":
        with _open_binary(path, "rb") as f:
            payload = pickle.load(f)
        fps = payload.pop("fps")
        return fps, payload

    else:
        raise ValueError(f"Unknown format {fmt!r}. Choose from: numpy, packed, pickle")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _open_binary(path: Path, mode: str):
    if path.suffix == ".gz":
        return gzip.open(path, mode)
    return open(path, mode)


def _open_text(path: Path, mode: str):
    if path.suffix == ".gz":
        return gzip.open(path, mode, encoding="utf-8")
    return open(path, mode, encoding="utf-8")


def _companion_json_path(path: Path) -> Path:
    if path.suffix == ".gz":
        return path.with_suffix("").with_suffix(".json.gz")
    return path.with_suffix(".json")


def _metadata_path(directory: Path, *, compressed: bool) -> Path:
    return directory / ("metadata.json.gz" if compressed else "metadata.json")


def _alternate_json_path(path: Path) -> Path:
    if path.suffix == ".gz":
        return path.with_suffix("")
    return path.with_suffix(f"{path.suffix}.gz")


def _save_json(data: dict, path: Path) -> None:
    with _open_text(path, "wt") as f:
        json.dump(data, f, indent=2, default=_json_default)


def _load_json_if_exists(path: Path) -> dict[str, Any]:
    for candidate in (path, _alternate_json_path(path)):
        if candidate.exists():
            with _open_text(candidate, "rt") as f:
                return json.load(f)
    return {}


def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")
