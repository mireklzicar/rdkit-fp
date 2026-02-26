from __future__ import annotations

import gzip
from pathlib import Path

import rdfp


def test_iter_smiles_file_auto_header_detection(tmp_path: Path) -> None:
    p = tmp_path / "smiles.smi"
    p.write_text("smiles id\nCCO 1\nO 2\n", encoding="utf-8")

    smiles = list(rdfp.iter_smiles_file(p))
    assert smiles == ["CCO", "O"]


def test_iter_smiles_file_no_header_and_limit(tmp_path: Path) -> None:
    p = tmp_path / "smiles.smi"
    p.write_text("CCO 1\nO 2\nN 3\n", encoding="utf-8")

    smiles = list(rdfp.iter_smiles_file(p, limit=2))
    assert smiles == ["CCO", "O"]


def test_iter_smiles_records_with_id_and_gzip(tmp_path: Path) -> None:
    p = tmp_path / "smiles.smi.gz"
    with gzip.open(p, "wt", encoding="utf-8") as f:
        f.write("smiles id\nCCO mol1\nO mol2\n")

    rows = list(rdfp.iter_smiles_records(p, smiles_col=0, id_col=1))
    assert rows == [(0, "CCO", "mol1"), (1, "O", "mol2")]
