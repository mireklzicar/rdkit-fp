"""Module-level worker functions for joblib parallelism.

All functions here are defined at module level so they can be pickled by
joblib's loky/multiprocessing backends.

RDKit fingerprint generators (Boost.Python objects) cannot be pickled, so we
create them inside the worker and cache them per-process in ``_GEN_CACHE``.
With joblib's loky backend, worker processes are reused across tasks, so the
cache is populated once per worker process rather than once per task.
"""

from __future__ import annotations

import numpy as np

# Per-process generator cache: (fp_type, fp_size, kwargs_frozen) -> generator
_GEN_CACHE: dict[tuple, object] = {}


def _get_gen(fp_type: str, fp_size: int, kwargs_frozen: tuple):
    """Get or create a cached fingerprint generator (per-process)."""
    key = (fp_type, fp_size, kwargs_frozen)
    if key not in _GEN_CACHE:
        from rdfp._generators import make_generator

        _GEN_CACHE[key] = make_generator(fp_type, fp_size, **dict(kwargs_frozen))
    return _GEN_CACHE[key]


# ---------------------------------------------------------------------------
# Stage 1 worker: SMILES → Mol
# ---------------------------------------------------------------------------


def parse_smiles(smi: str, sanitize: bool = True):
    """Parse a SMILES string and return an RDKit Mol object (or None on failure)."""
    from rdkit.Chem import MolFromSmiles

    return MolFromSmiles(smi, sanitize=sanitize)


# ---------------------------------------------------------------------------
# Stage 2 workers: Mol → fingerprint
# ---------------------------------------------------------------------------


def compute_fp_from_mol(
    mol,
    fp_type: str,
    fp_size: int,
    count: bool,
    kwargs_frozen: tuple,
) -> np.ndarray | None:
    """Compute a fingerprint for a single Mol object.

    Parameters
    ----------
    mol:
        RDKit Mol object, or None (returns None).
    fp_type, fp_size, count, kwargs_frozen:
        Fingerprint configuration.

    Returns
    -------
    numpy array of shape ``(fp_size,)`` or None if mol is None.
    """
    if mol is None:
        return None
    gen = _get_gen(fp_type, fp_size, kwargs_frozen)
    if count:
        return gen.GetCountFingerprintAsNumPy(mol).astype(np.int32, copy=False)
    return gen.GetFingerprintAsNumPy(mol)


def compute_fp_from_smiles(
    smi: str,
    fp_type: str,
    fp_size: int,
    count: bool,
    sanitize: bool,
    kwargs_frozen: tuple,
) -> np.ndarray | None:
    """Parse a SMILES string and compute its fingerprint in one step.

    Combining both stages in a single worker avoids pickling Mol objects
    between processes when intermediate mol objects are not needed.

    Returns
    -------
    numpy array of shape ``(fp_size,)`` or None if the SMILES is invalid.
    """
    from rdkit.Chem import MolFromSmiles

    mol = MolFromSmiles(smi, sanitize=sanitize)
    if mol is None:
        return None
    gen = _get_gen(fp_type, fp_size, kwargs_frozen)
    if count:
        return gen.GetCountFingerprintAsNumPy(mol).astype(np.int32, copy=False)
    return gen.GetFingerprintAsNumPy(mol)


def compute_packed_block(records, fp_type, fp_size, sanitize, kwargs_frozen):
    """Pack in the worker; never transfer a batch of expanded bits to the parent."""
    valid = np.zeros(len(records), dtype=bool)
    packed = np.empty((len(records), (fp_size + 7) // 8), dtype=np.uint8)
    n = 0
    for i, smi in enumerate(records):
        fp = compute_fp_from_smiles(smi, fp_type, fp_size, False, sanitize, kwargs_frozen)
        if fp is not None:
            packed[n] = np.packbits(fp, bitorder="big")
            valid[i] = True
            n += 1
    return packed[:n].copy(), valid
