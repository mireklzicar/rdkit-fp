from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import rdfp


def test_cli_version_matches_package_version() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "rdfp", "--version"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert proc.stdout.strip() == f"rdfp {rdfp.__version__}"


def test_cli_warns_and_switches_packed_count(tmp_path: Path) -> None:
    smiles_file = Path(__file__).resolve().parents[1] / "examples" / "chembl_1k.smi"
    out_dir = tmp_path / "fps"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "rdfp",
            "fps",
            str(smiles_file),
            str(out_dir),
            "--format",
            "packed",
            "--count",
            "--limit",
            "1",
            "--no-progress",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert "packed format does not support count fingerprints" in proc.stderr.lower()
    assert (out_dir / "fps_0000.npy").exists()


def test_cli_default_shortcut_without_subcommand(tmp_path: Path) -> None:
    smiles_file = Path(__file__).resolve().parents[1] / "examples" / "chembl_1k.smi"
    out_dir = tmp_path / "fps"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "rdfp",
            str(smiles_file),
            str(out_dir),
            "--preset",
            "ecfp4",
            "--limit",
            "2",
            "--no-progress",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert (out_dir / "fps_0000.npy").exists()
    assert (out_dir / "fps_0000.json").exists()
    assert (out_dir / "metadata.json").exists()
    assert not (out_dir / "fps_0000.index.json").exists()


def test_cli_can_write_gzip_outputs(tmp_path: Path) -> None:
    smiles_file = Path(__file__).resolve().parents[1] / "examples" / "chembl_1k.smi"
    out_dir = tmp_path / "fps_gz"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "rdfp",
            "fps",
            str(smiles_file),
            str(out_dir),
            "--format",
            "numpy",
            "--gzip",
            "--limit",
            "2",
            "--no-progress",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert (out_dir / "fps_0000.npy.gz").exists()
    assert (out_dir / "fps_0000.json.gz").exists()
    assert (out_dir / "metadata.json.gz").exists()
