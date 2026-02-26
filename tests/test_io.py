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

