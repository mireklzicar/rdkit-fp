"""rdkit-fp – parallel fingerprint computation using the RDKit generator API."""

from __future__ import annotations

from rdfp._generators import SUPPORTED_FP_TYPES, make_generator
from rdfp.fingerprints import (
    fps_from_mol_files,
    mols_to_fps,
    smiles_to_fps,
    smiles_to_fps_chunked,
)
from rdfp.io import load_fps, pack_fps, save_fps, unpack_fps
from rdfp.mols import (
    count_smiles_file,
    iter_smiles_file,
    iter_smiles_records,
    load_mols,
    save_mols,
    smiles_to_mols,
    smiles_to_mols_chunked,
)
from rdfp.streaming import PackedBatch, iter_packed_batches, load_packed_batch

__version__ = "0.1.0"

__all__ = [
    "PackedBatch",
    "iter_packed_batches",
    "load_packed_batch",
    # generators
    "SUPPORTED_FP_TYPES",
    "make_generator",
    # stage 1
    "smiles_to_mols",
    "smiles_to_mols_chunked",
    "save_mols",
    "load_mols",
    "iter_smiles_file",
    "iter_smiles_records",
    "count_smiles_file",
    # stage 2
    "mols_to_fps",
    "fps_from_mol_files",
    # combined
    "smiles_to_fps",
    "smiles_to_fps_chunked",
    # io
    "save_fps",
    "load_fps",
    "pack_fps",
    "unpack_fps",
]
