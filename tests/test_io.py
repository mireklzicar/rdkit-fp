from __future__ import annotations

import numpy as np
import pytest

import rdfp


def test_pack_unpack_roundtrip_with_n_features() -> None:
    fps = np.array([[1, 0, 1, 1, 0], [0, 1, 0, 0, 1]], dtype=np.uint8)
    packed = rdfp.pack_fps(fps)
    unpacked = rdfp.unpack_fps(packed, n_features=5)
    np.testing.assert_array_equal(unpacked, fps)


def test_packed_format_rejects_non_binary(tmp_path) -> None:
    fps = np.array([[0, 2, 1]], dtype=np.int32)
    with pytest.raises(ValueError, match="binary fingerprints"):
        rdfp.save_fps(fps, tmp_path / "fps.npy", fmt="packed")


def test_compressed_numpy_roundtrip_with_json_sidecar(tmp_path) -> None:
    fps = np.array([[1, 0, 1], [0, 1, 0]], dtype=np.uint8)
    path = tmp_path / "fps.npy.gz"
    rdfp.save_fps(
        fps,
        path,
        fmt="numpy",
        metadata={"chunk_idx": 0, "n_valid": 2, "n_invalid": 0},
        compress=True,
    )

    loaded_fps, loaded_meta = rdfp.load_fps(path, fmt="numpy")
    np.testing.assert_array_equal(loaded_fps, fps)
    assert loaded_meta["chunk_idx"] == 0
    assert (tmp_path / "fps.json.gz").exists()
