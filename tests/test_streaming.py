import io
import json

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

import rdfp


def test_csv_quotes_multiline_and_zero_limit():
    source = io.StringIO('"smiles",id\n"C[C@H](O)C |&1:1,2|","a,b"\nCCO,"two\nlines"\n')
    rows = list(rdfp.iter_smiles_records(source, sep=",", id_col=1))
    assert rows == [(0, "C[C@H](O)C |&1:1,2|", "a,b"), (1, "CCO", "two\nlines")]
    assert not source.closed
    assert list(rdfp.iter_smiles_records(io.StringIO("CCO,a\n"), sep=",", limit=0)) == []


@pytest.mark.parametrize("jobs", [1, 2])
def test_stream_matches_rdkit_and_mapping(jobs):
    records = [(2**32 + i, smi, str(i)) for i, smi in enumerate(["CCO", "invalid", "N", "c1ccccc1", "O"])]
    batches = list(rdfp.iter_packed_batches(records, n_jobs=jobs, batch_size=2, fp_size=2051, radius=2))
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2051)
    expected = np.stack([np.packbits(gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s))) for _, s, _ in records if s != "invalid"])
    np.testing.assert_array_equal(np.concatenate([b.fps for b in batches]), expected)
    assert [i for b in batches for i in b.valid_ids] == ["0", "2", "3", "4"]
    assert batches[0].valid_rows.tolist() == [2**32]
    assert batches[0].valid_mask.tolist() == [True, False]


def test_no_prefetch_and_empty_invalid():
    seen = []
    def inputs():
        for i in range(10):
            seen.append(i)
            yield "bad"
    stream = rdfp.iter_packed_batches(inputs(), batch_size=2, n_jobs=1)
    batch = next(stream)
    assert seen == [0, 1]
    assert batch.fps.shape == (0, 256)
    stream.close()
    assert list(rdfp.iter_packed_batches([], n_jobs=1)) == []
    with pytest.raises(ValueError, match="bit fingerprints"):
        list(rdfp.iter_packed_batches(["CCO"], count=True))


def test_resume_interrupted_changed_and_corrupt(tmp_path):
    args = dict(batch_size=2, n_jobs=1, checkpoint_dir=tmp_path, source_id="fixture-v1")
    records = ["CCO", "bad", "N", "O", "CC"]
    stream = rdfp.iter_packed_batches(records, **args)
    first = next(stream)
    stream.close()
    assert not (tmp_path / "completion.json").exists()
    batches = list(rdfp.iter_packed_batches(records, resume=True, **args))
    np.testing.assert_array_equal(first.fps, batches[0].fps)
    assert json.loads((tmp_path / "completion.json").read_text())["n_rows"] == 5
    with pytest.raises(ValueError, match="configuration"):
        list(rdfp.iter_packed_batches(records, radius=3, resume=True, **args))
    with pytest.raises(ValueError, match="Input changed"):
        list(rdfp.iter_packed_batches(["CC", *records[1:]], resume=True, **args))
    with pytest.raises(ValueError, match="truncated"):
        list(rdfp.iter_packed_batches(records[:2], resume=True, **args))
    with pytest.raises(ValueError, match="Input changed|extended"):
        list(rdfp.iter_packed_batches(records + ["O", "N"], resume=True, **args))
    with pytest.raises(FileExistsError):
        list(rdfp.iter_packed_batches(records, **args))
    with open(tmp_path / "batch_00000000" / "fps.npy", "ab") as f:
        f.write(b"damage")
    with pytest.raises(ValueError, match="Corrupt"):
        list(rdfp.iter_packed_batches(records, resume=True, **args))


def test_packed_load_without_expansion(tmp_path):
    bits = np.array([[1, 0, 1, 0, 0, 1, 1, 0]], dtype=np.uint8)
    path = tmp_path / "fps.npy"
    rdfp.save_fps(bits, path, fmt="packed")
    packed, _ = rdfp.load_fps(path, fmt="packed", unpack=False, mmap_mode="r")
    assert isinstance(packed, np.memmap)
    assert packed.tolist() == [[166]]
    expanded, _ = rdfp.load_fps(path, fmt="packed")
    np.testing.assert_array_equal(expanded, bits)
