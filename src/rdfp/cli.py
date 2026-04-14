"""Command-line interface for rdfp.

Subcommands
-----------
mols            Stage 1: SMILES file → pickled Mol chunks.
fps             Both stages: SMILES file → FP chunks (optionally also saves mols).
fps-from-mols   Stage 2: pickled Mol chunks → FP chunks.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rdfp import __version__
from rdfp._generators import SUPPORTED_FP_TYPES

FP_PRESETS: dict[str, dict] = {
    "ecfp4": {
        "fp_type": "morgan",
        "fp_size": 2048,
        "radius": 2,
        "include_chirality": False,
    },
    "ecfp6": {
        "fp_type": "morgan",
        "fp_size": 2048,
        "radius": 3,
        "include_chirality": False,
    },
    "rdkit": {"fp_type": "rdkit", "fp_size": 2048},
    "ap": {"fp_type": "atom_pair", "fp_size": 2048},
    "tt": {"fp_type": "topological_torsion", "fp_size": 2048},
    "pattern": {"fp_type": "pattern", "fp_size": 2048},
}


def _apply_preset(args: argparse.Namespace) -> None:
    preset = FP_PRESETS[args.preset]
    if args.fp_type is None:
        args.fp_type = preset["fp_type"]
    if args.fp_size is None:
        args.fp_size = preset.get("fp_size", 2048)
    if args.radius is None:
        args.radius = preset.get("radius", 2)
    if args.include_chirality is None:
        args.include_chirality = preset.get("include_chirality", False)


def _normalize_argv(argv: list[str] | None) -> list[str]:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        return args
    known_subcommands = {"fps", "mols", "fps-from-mols", "demo"}
    if args[0] in known_subcommands or args[0].startswith("-"):
        return args
    if len(args) >= 2 and not args[1].startswith("-"):
        return ["fps", *args]
    return args

# ---------------------------------------------------------------------------
# Shared argument groups
# ---------------------------------------------------------------------------


def _add_io_args(p: argparse.ArgumentParser) -> None:
    """Input file and common output arguments."""
    p.add_argument(
        "input",
        type=Path,
        help="Input SMILES file (supports .gz; first column used by default).",
    )
    p.add_argument(
        "output",
        type=Path,
        help="Output directory where chunk files are written.",
    )
    p.add_argument(
        "--smiles-col",
        "--input-smiles-col",
        type=int,
        dest="smiles_col",
        default=0,
        metavar="N",
        help="0-based column index of the SMILES string (default: 0).",
    )
    p.add_argument(
        "--id-col",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Optional 0-based column index with input IDs. "
            "Chunk metadata stores invalid row indices only."
        ),
    )
    p.add_argument(
        "--sep",
        default=None,
        metavar="SEP",
        help="Column separator (default: any whitespace).",
    )
    p.add_argument(
        "--skip-header",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Skip the first line of the input file. "
            "Auto-detected from column name by default."
        ),
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Process at most N SMILES (for testing).",
    )
    p.add_argument(
        "--no-sanitize",
        action="store_true",
        help="Disable RDKit molecule sanitization.",
    )


def _add_parallel_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--n-jobs",
        "--workers",
        type=int,
        dest="n_jobs",
        default=-1,
        metavar="N",
        help="Number of parallel workers (-1 = all CPUs, default: -1).",
    )
    p.add_argument(
        "--chunk-size",
        "--chunk",
        type=int,
        dest="chunk_size",
        default=100_000,
        metavar="N",
        help="Molecules per processing chunk (default: 100 000).",
    )
    p.add_argument(
        "--no-progress",
        action="store_true",
        help="Suppress progress bars.",
    )


def _add_fp_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--preset",
        choices=list(FP_PRESETS),
        default="ecfp4",
        help="Preset profile (default: ecfp4).",
    )
    p.add_argument(
        "--fp-type",
        choices=list(SUPPORTED_FP_TYPES),
        default=None,
        help="Fingerprint type override (default comes from --preset).",
    )
    p.add_argument(
        "--fp-size",
        type=int,
        default=None,
        metavar="N",
        help="Fingerprint length override (default comes from --preset).",
    )
    p.add_argument(
        "--radius",
        type=int,
        default=None,
        metavar="R",
        help="Morgan radius override (default comes from --preset).",
    )
    p.add_argument(
        "--include-chirality",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Include chirality (default comes from --preset).",
    )
    p.add_argument(
        "--count",
        action="store_true",
        help="Compute count fingerprints instead of bit fingerprints.",
    )
    p.add_argument(
        "--format",
        choices=["numpy", "packed", "pickle"],
        default="packed",
        dest="fmt",
        help=(
            "Output format: "
            "numpy (.npy, uint8/int32), "
            "packed (.npy, bitpacked uint8, bits only), "
            "pickle (.pkl, dict with metadata). "
            "Default: packed."
        ),
    )
    p.add_argument(
        "--gzip",
        "--compress",
        action="store_true",
        dest="compress",
        help=(
            "Gzip-compress fingerprint chunks and JSON metadata "
            "(.npy.gz/.pkl.gz/.json.gz)."
        ),
    )
    p.add_argument(
        "--name-prefix",
        default="fps",
        metavar="PREFIX",
        help="Prefix for output chunk file names (default: fps).",
    )
    p.add_argument(
        "--include-row-mapping",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Write compact invalid-row metadata for each chunk. "
            "Disabled by default to keep outputs lighter."
        ),
    )


# ---------------------------------------------------------------------------
# Sub-command: mols
# ---------------------------------------------------------------------------


def _cmd_mols(args: argparse.Namespace) -> int:
    from rdfp.mols import (
        count_smiles_file,
        iter_smiles_file,
        smiles_to_mols_chunked,
    )

    input_path: Path = args.input
    if not input_path.exists():
        print(f"ERROR: input file not found: {input_path}", file=sys.stderr)
        return 1

    if args.precount:
        print(f"Counting SMILES in {input_path} …")
        total = count_smiles_file(
            input_path,
            smiles_col=args.smiles_col,
            skip_header=args.skip_header,
            sep=args.sep,
        )
        if args.limit:
            total = min(total, args.limit)
        print(f"  → {total:,} SMILES")

    smiles_iter = iter_smiles_file(
        input_path,
        smiles_col=args.smiles_col,
        skip_header=args.skip_header,
        sep=args.sep,
        limit=args.limit,
    )

    written = smiles_to_mols_chunked(
        smiles_iter,
        output_dir=args.output,
        chunk_size=args.chunk_size,
        n_jobs=args.n_jobs,
        sanitize=not args.no_sanitize,
        progress=not args.no_progress,
        name_prefix=args.name_prefix,
    )
    print(f"Wrote {len(written)} mol chunk file(s) to {args.output}/")
    return 0


def _add_mols_parser(sub) -> None:
    p = sub.add_parser("mols", help="Stage 1: parse SMILES → pickled Mol chunks.")
    _add_io_args(p)
    _add_parallel_args(p)
    p.add_argument("--precount", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--name-prefix", default="mols", metavar="PREFIX")
    p.set_defaults(func=_cmd_mols)


# ---------------------------------------------------------------------------
# Sub-command: fps
# ---------------------------------------------------------------------------


def _cmd_fps(args: argparse.Namespace) -> int:
    from rdfp.fingerprints import smiles_to_fps_chunked
    from rdfp.mols import count_smiles_file, iter_smiles_records

    input_path: Path = args.input
    if not input_path.exists():
        print(f"ERROR: input file not found: {input_path}", file=sys.stderr)
        return 1

    _apply_preset(args)

    if args.count and args.fmt == "packed":
        print(
            "WARNING: packed format does not support count fingerprints; "
            "switching to numpy.",
            file=sys.stderr,
        )
        args.fmt = "numpy"

    if args.fp_type == "pattern" and args.count:
        print(
            "WARNING: pattern fingerprints do not support count mode; "
            "falling back to bit fingerprints.",
            file=sys.stderr,
        )
        args.count = False

    if args.fp_size % 8 != 0 and args.fmt == "packed":
        print(
            f"WARNING: fp_size={args.fp_size} is not a multiple of 8; "
            "packed format will zero-pad. Consider using numpy format.",
            file=sys.stderr,
        )

    if args.precount:
        print(f"Counting SMILES in {input_path} …")
        total = count_smiles_file(
            input_path,
            smiles_col=args.smiles_col,
            skip_header=args.skip_header,
            sep=args.sep,
        )
        if args.limit:
            total = min(total, args.limit)
        print(f"  → {total:,} SMILES")

    smiles_iter = iter_smiles_records(
        input_path,
        smiles_col=args.smiles_col,
        id_col=args.id_col,
        skip_header=args.skip_header,
        sep=args.sep,
        limit=args.limit,
    )

    # Extra generator kwargs
    gen_kwargs: dict = {}
    if args.fp_type == "morgan":
        gen_kwargs["radius"] = args.radius
        gen_kwargs["include_chirality"] = args.include_chirality

    smiles_to_fps_chunked(
        smiles_iter,
        output_dir=args.output,
        fp_type=args.fp_type,
        fp_size=args.fp_size,
        count=args.count,
        n_jobs=args.n_jobs,
        sanitize=not args.no_sanitize,
        chunk_size=args.chunk_size,
        fmt=args.fmt,
        save_mols_dir=args.save_mols,
        include_row_mapping=args.include_row_mapping,
        resume=args.resume,
        progress=not args.no_progress,
        name_prefix=args.name_prefix,
        compress=args.compress,
        **gen_kwargs,
    )
    return 0


def _add_fps_parser(sub) -> None:
    p = sub.add_parser(
        "fps",
        help="Both stages: SMILES file → FP chunks (optionally saves mol objects).",
    )
    _add_io_args(p)
    _add_parallel_args(p)
    _add_fp_args(p)
    p.add_argument(
        "--save-mols",
        type=Path,
        default=None,
        metavar="DIR",
        help="Also save Stage 1 Mol objects to this directory.",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip chunks whose output files already exist.",
    )
    p.add_argument("--precount", action=argparse.BooleanOptionalAction, default=True)
    p.set_defaults(func=_cmd_fps)


# ---------------------------------------------------------------------------
# Sub-command: fps-from-mols
# ---------------------------------------------------------------------------


def _cmd_fps_from_mols(args: argparse.Namespace) -> int:
    from rdfp.fingerprints import fps_from_mol_files

    _apply_preset(args)

    mol_dir = Path(args.mol_dir)
    if not mol_dir.exists():
        print(f"ERROR: mol directory not found: {mol_dir}", file=sys.stderr)
        return 1

    mol_files = sorted(mol_dir.glob(f"{args.mol_prefix}_*.pkl"))
    if not mol_files:
        print(
            f"ERROR: no files matching {args.mol_prefix}_*.pkl in {mol_dir}",
            file=sys.stderr,
        )
        return 1
    print(f"Found {len(mol_files)} mol chunk file(s) in {mol_dir}/")

    if args.count and args.fmt == "packed":
        print(
            "WARNING: packed format does not support count fingerprints; "
            "switching to numpy.",
            file=sys.stderr,
        )
        args.fmt = "numpy"

    if args.fp_type == "pattern" and args.count:
        print(
            "WARNING: pattern fingerprints do not support count mode; "
            "falling back to bit fingerprints.",
            file=sys.stderr,
        )
        args.count = False

    gen_kwargs: dict = {}
    if args.fp_type == "morgan":
        gen_kwargs["radius"] = args.radius
        gen_kwargs["include_chirality"] = args.include_chirality

    fps_from_mol_files(
        mol_files=mol_files,
        output_dir=args.output,
        fp_type=args.fp_type,
        fp_size=args.fp_size,
        count=args.count,
        n_jobs=args.n_jobs,
        fmt=args.fmt,
        include_row_mapping=args.include_row_mapping,
        resume=args.resume,
        progress=not args.no_progress,
        name_prefix=args.name_prefix,
        compress=args.compress,
        **gen_kwargs,
    )
    return 0


def _add_fps_from_mols_parser(sub) -> None:
    p = sub.add_parser(
        "fps-from-mols",
        help="Stage 2 only: pickled Mol chunks → FP chunks.",
    )
    p.add_argument(
        "mol_dir",
        type=Path,
        help="Directory containing pickled Mol chunk files.",
    )
    p.add_argument(
        "output",
        type=Path,
        help="Output directory for FP chunk files.",
    )
    p.add_argument("--mol-prefix", default="mols", metavar="PREFIX")
    p.add_argument(
        "--n-jobs", type=int, default=-1, metavar="N",
        help="Parallel workers (-1 = all CPUs).",
    )
    p.add_argument(
        "--no-progress", action="store_true", help="Suppress progress bars."
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip chunks whose output files already exist.",
    )
    _add_fp_args(p)
    p.set_defaults(func=_cmd_fps_from_mols)


# ---------------------------------------------------------------------------
# Sub-command: demo
# ---------------------------------------------------------------------------


def _cmd_demo(args: argparse.Namespace) -> int:
    from rdfp.fingerprints import smiles_to_fps_chunked

    demo_smiles = [
        "CCO",
        "c1ccccc1",
        "CC(=O)O",
        "not_a_smiles",
    ]

    _apply_preset(args)
    smiles_to_fps_chunked(
        demo_smiles,
        output_dir=args.output,
        fp_type=args.fp_type,
        fp_size=args.fp_size,
        count=args.count,
        n_jobs=args.n_jobs,
        sanitize=True,
        chunk_size=args.chunk_size,
        fmt=args.fmt,
        include_row_mapping=args.include_row_mapping,
        resume=False,
        progress=not args.no_progress,
        name_prefix="fps",
        compress=args.compress,
        radius=args.radius,
        include_chirality=args.include_chirality,
    )
    print(f"Demo output written to {args.output}/")
    return 0


def _add_demo_parser(sub) -> None:
    p = sub.add_parser("demo", help="Run a tiny built-in demo dataset.")
    p.add_argument(
        "output",
        type=Path,
        nargs="?",
        default=Path("rdfp-demo-output"),
        help="Output directory (default: rdfp-demo-output).",
    )
    _add_parallel_args(p)
    _add_fp_args(p)
    p.set_defaults(func=_cmd_demo)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    normalized_argv = _normalize_argv(argv)
    parser = argparse.ArgumentParser(
        prog="rdfp",
        description=(
            "Parallel RDKit fingerprint computation.\n\n"
            "Quick start:\n"
            "  rdfp INPUT.smi OUTPUT_DIR/\n\n"
            "Supported fingerprint types:\n"
            + "\n".join(f"  {k:24s} {v}" for k, v in SUPPORTED_FP_TYPES.items())
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"rdfp {__version__}")

    sub = parser.add_subparsers(dest="subcommand", metavar="SUBCOMMAND")
    sub.required = True

    _add_mols_parser(sub)
    _add_fps_parser(sub)
    _add_fps_from_mols_parser(sub)
    _add_demo_parser(sub)

    args = parser.parse_args(normalized_argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
