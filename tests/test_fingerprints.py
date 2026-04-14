from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

import rdfp
from rdfp._workers import parse_smiles


def test_smiles_to_fps_fast_path_matches_two_stage(tmp_path: Path) -> None:
    smiles = ["CCO", "not_a_smiles", "c1ccccc1"]
    common = {
        "fp_type": "morgan",
        "fp_size": 128,
        "radius": 2,
        "n_jobs": 1,
        "progress": False,
    }

    fps_fast, mask_fast = rdfp.smiles_to_fps(smiles, **common)
    fps_two, mask_two = rdfp.smiles_to_fps(
        smiles,
        save_mols_path=tmp_path / "mols.pkl",
        **common,
    )

    np.testing.assert_array_equal(mask_fast, mask_two)
    np.testing.assert_array_equal(fps_fast, fps_two)


def test_pattern_count_warns_and_falls_back_to_bits() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fps, invalid_mask = rdfp.smiles_to_fps(
            ["CCO"],
            fp_type="pattern",
            fp_size=128,
            count=True,
            n_jobs=1,
            progress=False,
        )

    assert not invalid_mask.any()
    assert fps.dtype == np.uint8
    assert caught
    assert "do not support count mode" in str(caught[0].message)


def test_chunked_outputs_include_compact_invalid_metadata(tmp_path: Path) -> None:
    smiles = [(0, "CCO", "a"), (1, "bad_smiles", "b"), (2, "O", "c")]
    out_dir = tmp_path / "fps_chunked"
    rdfp.smiles_to_fps_chunked(
        iter(smiles),
        output_dir=out_dir,
        fp_type="morgan",
        fp_size=128,
        chunk_size=2,
        n_jobs=1,
        fmt="pickle",
        include_row_mapping=True,
        progress=False,
    )

    _, meta0 = rdfp.load_fps(out_dir / "fps_0000.pkl", fmt="pickle")
    _, meta1 = rdfp.load_fps(out_dir / "fps_0001.pkl", fmt="pickle")
    top = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))

    assert meta0["chunk_start_index"] == 0
    assert meta0["n_rows"] == 2
    assert meta0["invalid_indices"] == [1]
    assert meta0["invalid_row_indices"] == [1]
    assert meta1["chunk_start_index"] == 2
    assert meta1["n_rows"] == 1
    assert meta1["invalid_indices"] == []
    assert top["include_row_mapping"] is True
    assert not (out_dir / "fps_0000.index.json").exists()
    assert not (out_dir / "fps_0001.index.json").exists()


def test_chunked_outputs_skip_sidecars_by_default(tmp_path: Path) -> None:
    out_dir = tmp_path / "fps_chunked_default"
    rdfp.smiles_to_fps_chunked(
        ["CCO", "bad_smiles"],
        output_dir=out_dir,
        fp_type="morgan",
        fp_size=128,
        chunk_size=2,
        n_jobs=1,
        fmt="pickle",
        progress=False,
    )

    assert (out_dir / "metadata.json").exists()
    _, meta = rdfp.load_fps(out_dir / "fps_0000.pkl", fmt="pickle")
    assert meta["n_invalid"] == 1
    assert meta["invalid_indices"] == []
    assert meta["invalid_row_indices"] == []


def test_fps_from_mols_count_empty_chunk_dtype(tmp_path: Path) -> None:
    mols_path = tmp_path / "mols_0000.pkl"
    rdfp.save_mols([parse_smiles("CCO"), None], mols_path)

    out_dir = tmp_path / "fps"
    rdfp.fps_from_mol_files(
        [mols_path],
        output_dir=out_dir,
        fp_type="morgan",
        fp_size=64,
        count=True,
        n_jobs=1,
        fmt="pickle",
        include_row_mapping=True,
        progress=False,
    )
    fps, meta = rdfp.load_fps(out_dir / "fps_0000.pkl", fmt="pickle")
    assert fps.dtype == np.int32
    assert meta["invalid_indices"] == [1]
    assert meta["n_rows"] == 2

    empty_mols = tmp_path / "mols_0001.pkl"
    rdfp.save_mols([None], empty_mols)
    out_dir_empty = tmp_path / "fps_empty"
    rdfp.fps_from_mol_files(
        [empty_mols],
        output_dir=out_dir_empty,
        fp_type="morgan",
        fp_size=64,
        count=True,
        n_jobs=1,
        fmt="pickle",
        progress=False,
    )
    empty_fps, _ = rdfp.load_fps(out_dir_empty / "fps_0000.pkl", fmt="pickle")
    assert empty_fps.dtype == np.int32
    assert empty_fps.shape == (0, 64)


def test_packed_chunk_json_contains_compact_invalid_summary(tmp_path: Path) -> None:
    out_dir = tmp_path / "fps_packed"
    rdfp.smiles_to_fps_chunked(
        ["CCO", "bad_smiles"],
        output_dir=out_dir,
        fp_type="morgan",
        fp_size=128,
        chunk_size=2,
        n_jobs=1,
        fmt="packed",
        include_row_mapping=True,
        progress=False,
    )

    meta = json.loads((out_dir / "fps_0000.json").read_text(encoding="utf-8"))
    assert meta == {
        "chunk_idx": 0,
        "chunk_start_index": 0,
        "n_rows": 2,
        "n_valid": 1,
        "n_invalid": 1,
        "invalid_indices": [1],
        "invalid_row_indices": [1],
    }
    assert not (out_dir / "fps_0000.index.json").exists()

    fps, loaded_meta = rdfp.load_fps(out_dir / "fps_0000.npy", fmt="packed")
    assert fps.shape == (1, 128)
    assert loaded_meta == meta


def test_chunked_resume_skips_existing(tmp_path: Path, capsys) -> None:
    smiles = ["CCO", "O"]
    out_dir = tmp_path / "fps_resume"
    rdfp.smiles_to_fps_chunked(
        smiles,
        output_dir=out_dir,
        fp_type="morgan",
        fp_size=64,
        chunk_size=1,
        n_jobs=1,
        fmt="pickle",
        progress=False,
    )
    capsys.readouterr()

    rdfp.smiles_to_fps_chunked(
        smiles,
        output_dir=out_dir,
        fp_type="morgan",
        fp_size=64,
        chunk_size=1,
        n_jobs=1,
        fmt="pickle",
        progress=False,
        resume=True,
    )
    out = capsys.readouterr().out
    assert "skipping existing output" in out
