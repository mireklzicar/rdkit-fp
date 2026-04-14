#!/usr/bin/env python3
"""Benchmark rdkit-fp storage formats on a precomputed fingerprint matrix.

The benchmark computes ECFP4 fingerprints for the input SMILES file once, then
measures only the output-writing overhead for each format:

- numpy
- numpy + gzip
- packed
- packed + gzip
- pickle
- pickle + gzip
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402

import rdfp  # noqa: E402


@dataclass(frozen=True)
class BenchmarkCase:
    label: str
    fmt: str
    compress: bool


CASES: tuple[BenchmarkCase, ...] = (
    BenchmarkCase("numpy", "numpy", False),
    BenchmarkCase("numpy + gzip", "numpy", True),
    BenchmarkCase("packed", "packed", False),
    BenchmarkCase("packed + gzip", "packed", True),
    BenchmarkCase("pickle", "pickle", False),
    BenchmarkCase("pickle + gzip", "pickle", True),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark rdkit-fp output sizes and write/compression time on a "
            "precomputed fingerprint matrix."
        )
    )
    parser.add_argument(
        "--smiles",
        type=Path,
        default=ROOT / "examples" / "chembl_1k.smi",
        help="Input SMILES file used to build the in-memory benchmark matrix.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=25,
        help="Number of timed repetitions per format (default: 25).",
    )
    parser.add_argument(
        "--warmups",
        type=int,
        default=1,
        help="Warm-up runs per format before timed repetitions (default: 1).",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help=(
            "Workers used for the one-time RDKit fingerprint computation. "
            "This stage is excluded from timing."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON instead of a Markdown table.",
    )
    return parser.parse_args()


def load_smiles(path: Path) -> list[str]:
    records = list(rdfp.iter_smiles_records(path))
    return [smiles for _, smiles, _ in records]


def build_metadata(
    fps: np.ndarray,
    invalid_mask: np.ndarray,
    *,
    fmt: str,
) -> tuple[dict[str, object], dict[str, object]]:
    invalid_indices = np.flatnonzero(invalid_mask).astype(int).tolist()
    total_rows = int(invalid_mask.shape[0])
    total_invalid = len(invalid_indices)
    total_valid = int(fps.shape[0])

    chunk_meta: dict[str, object] = {
        "chunk_idx": 0,
        "chunk_start_index": 0,
        "n_rows": total_rows,
        "n_valid": total_valid,
        "n_invalid": total_invalid,
        "invalid_indices": [],
        "invalid_row_indices": [],
    }
    run_meta: dict[str, object] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "fp_type": "morgan",
        "fp_size": int(fps.shape[1]),
        "count": False,
        "fmt": fmt,
        "n_chunks": 1,
        "chunk_size": total_rows,
        "total_smiles": total_rows,
        "total_valid": total_valid,
        "total_invalid": total_invalid,
        "include_row_mapping": False,
        "resume": False,
        "n_jobs": 1,
        "radius": 2,
    }
    return chunk_meta, run_meta


def write_json(path: Path, payload: dict[str, object]) -> None:
    if path.suffix == ".gz":
        import gzip

        with gzip.open(path, "wt", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        return
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def write_case_output(
    out_dir: Path,
    fps: np.ndarray,
    case: BenchmarkCase,
    chunk_meta: dict[str, object],
    run_meta: dict[str, object],
) -> list[Path]:
    suffix = ".pkl" if case.fmt == "pickle" else ".npy"
    if case.compress:
        suffix = f"{suffix}.gz"
    data_path = out_dir / f"fps_0000{suffix}"

    rdfp.save_fps(fps, data_path, fmt=case.fmt, metadata=chunk_meta, compress=case.compress)
    metadata_name = "metadata.json.gz" if case.compress else "metadata.json"
    write_json(out_dir / metadata_name, run_meta)
    return sorted(out_dir.iterdir())


def measure_case(
    fps: np.ndarray,
    invalid_mask: np.ndarray,
    case: BenchmarkCase,
    repeats: int,
    warmups: int,
) -> dict[str, object]:
    chunk_meta, run_meta = build_metadata(fps, invalid_mask, fmt=case.fmt)
    timings: list[float] = []
    size_bytes: int | None = None

    total_runs = warmups + repeats
    for run_idx in range(total_runs):
        with tempfile.TemporaryDirectory(prefix="rdfp-bench-") as tmpdir:
            out_dir = Path(tmpdir)
            started = time.perf_counter()
            paths = write_case_output(out_dir, fps, case, chunk_meta, run_meta)
            elapsed = time.perf_counter() - started
            current_size = sum(path.stat().st_size for path in paths)

        if size_bytes is None:
            size_bytes = current_size
        elif size_bytes != current_size:
            raise RuntimeError(
                f"Size drift detected for {case.label}: {size_bytes} vs {current_size}"
            )

        if run_idx >= warmups:
            timings.append(elapsed)

    if size_bytes is None:
        raise RuntimeError(f"No benchmark data collected for {case.label}")

    return {
        "label": case.label,
        "fmt": case.fmt,
        "compressed": case.compress,
        "size_bytes": size_bytes,
        "size_human": human_bytes(size_bytes),
        "time_seconds_median": statistics.median(timings),
        "time_seconds_mean": statistics.mean(timings),
        "time_human_median": human_milliseconds(statistics.median(timings)),
        "time_human_mean": human_milliseconds(statistics.mean(timings)),
    }


def human_bytes(value: int) -> str:
    units = ("B", "KiB", "MiB", "GiB")
    size = float(value)
    for unit in units:
        if size < 1024.0 or unit == units[-1]:
            if unit == "B":
                return f"{int(size)} {unit}"
            return f"{size:.2f} {unit}"
        size /= 1024.0
    raise AssertionError("unreachable")


def human_milliseconds(seconds: float) -> str:
    milliseconds = seconds * 1000.0
    return f"{milliseconds:.1f} ms"


def print_markdown_table(results: list[dict[str, object]], args: argparse.Namespace) -> None:
    smiles_path = Path(args.smiles).resolve()
    print(
        f"Benchmark dataset: `{smiles_path}` | repeats: `{args.repeats}` "
        f"| warmups: `{args.warmups}`"
    )
    print(
        "Fingerprint generation is done once up front and excluded from the "
        "timings below."
    )
    print()
    print("| Format | Output size | Processing time |")
    print("|--------|-------------|-----------------|")
    for result in results:
        print(
            f"| `{result['label']}` | {result['size_human']} | "
            f"{result['time_human_median']} |"
        )


def main() -> None:
    args = parse_args()
    smiles_path = args.smiles.resolve()
    smiles = load_smiles(smiles_path)

    fps, invalid_mask = rdfp.smiles_to_fps(
        smiles,
        fp_type="morgan",
        fp_size=2048,
        radius=2,
        n_jobs=args.n_jobs,
        progress=False,
    )
    if invalid_mask.any():
        raise ValueError(
            f"Benchmark input contains {int(invalid_mask.sum())} invalid SMILES; "
            "expected a clean benchmark set."
        )

    results = [
        measure_case(
            fps,
            invalid_mask,
            case,
            repeats=args.repeats,
            warmups=args.warmups,
        )
        for case in CASES
    ]

    if args.json:
        payload = {
            "smiles_path": str(smiles_path),
            "repeats": args.repeats,
            "warmups": args.warmups,
            "n_smiles": len(smiles),
            "fp_shape": list(fps.shape),
            "results": results,
        }
        json.dump(payload, sys.stdout, indent=2)
        print()
        return

    print_markdown_table(results, args)


if __name__ == "__main__":
    main()
