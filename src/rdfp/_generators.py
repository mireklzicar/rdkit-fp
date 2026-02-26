"""RDKit fingerprint generator factory using the rdFingerprintGenerator API."""

from __future__ import annotations

import numpy as np
from rdkit.Chem import rdFingerprintGenerator

# Supported fp types and their human-readable descriptions
SUPPORTED_FP_TYPES: dict[str, str] = {
    "morgan": "Morgan/ECFP (circular) fingerprint",
    "rdkit": "RDKit topological fingerprint",
    "atom_pair": "Atom-pair fingerprint",
    "topological_torsion": "Topological torsion fingerprint",
    "pattern": "Pattern fingerprint (substructure screening, rdmolops.PatternFingerprint)",
}


class _PatternFingerprintGenerator:
    """Thin wrapper around ``rdmolops.PatternFingerprint`` that exposes the
    same ``GetFingerprintAsNumPy`` / ``GetCountFingerprintAsNumPy`` interface
    as an ``rdFingerprintGenerator`` object.

    Pattern fingerprints are bit-only; count fingerprints are not supported
    and fall back to the bit version.
    """

    def __init__(self, fp_size: int = 2048) -> None:
        self._fp_size = fp_size

    def GetFingerprintAsNumPy(self, mol) -> np.ndarray:
        from rdkit.Chem.rdmolops import PatternFingerprint
        from rdkit.DataStructs import ConvertToNumpyArray

        fp = PatternFingerprint(mol, fpSize=self._fp_size)
        arr = np.zeros(self._fp_size, dtype=np.uint8)
        ConvertToNumpyArray(fp, arr)
        return arr

    # Pattern FPs have no counts — fall back to bit version
    def GetCountFingerprintAsNumPy(self, mol) -> np.ndarray:
        return self.GetFingerprintAsNumPy(mol)


def make_generator(fp_type: str, fp_size: int, **kwargs):
    """Create an rdFingerprintGenerator instance.

    Parameters
    ----------
    fp_type:
        One of ``morgan``, ``rdkit``, ``atom_pair``, ``topological_torsion``,
        ``pattern``.
    fp_size:
        Output fingerprint length in bits.
    **kwargs:
        Type-specific options (see below).

    Morgan-specific kwargs
    ---------------------
    radius : int, default 2
    include_chirality : bool, default False
    use_bond_types : bool, default True
    include_ring_membership : bool, default True

    RDKit-specific kwargs
    --------------------
    min_path : int, default 1
    max_path : int, default 7
    """
    if fp_type == "morgan":
        return rdFingerprintGenerator.GetMorganGenerator(
            fpSize=fp_size,
            radius=kwargs.get("radius", 2),
            includeChirality=kwargs.get("include_chirality", False),
            useBondTypes=kwargs.get("use_bond_types", True),
            includeRingMembership=kwargs.get("include_ring_membership", True),
        )
    elif fp_type == "rdkit":
        return rdFingerprintGenerator.GetRDKitFPGenerator(
            fpSize=fp_size,
            minPath=kwargs.get("min_path", 1),
            maxPath=kwargs.get("max_path", 7),
        )
    elif fp_type == "atom_pair":
        return rdFingerprintGenerator.GetAtomPairGenerator(
            fpSize=fp_size,
            includeChirality=kwargs.get("include_chirality", False),
        )
    elif fp_type == "topological_torsion":
        return rdFingerprintGenerator.GetTopologicalTorsionGenerator(
            fpSize=fp_size,
            includeChirality=kwargs.get("include_chirality", False),
        )
    elif fp_type == "pattern":
        return _PatternFingerprintGenerator(fp_size=fp_size)
    else:
        supported = ", ".join(SUPPORTED_FP_TYPES)
        raise ValueError(f"Unknown fp_type {fp_type!r}. Choose from: {supported}")
