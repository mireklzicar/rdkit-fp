[![PyPI - Version](https://img.shields.io/pypi/v/rdfp)](https://pypi.org/project/rdfp/)
[![CI](https://github.com/mireklzicar/rdkit-fp/actions/workflows/ci.yml/badge.svg)](https://github.com/mireklzicar/rdkit-fp/actions/workflows/ci.yml)

# rdkit-fp

Parallel RDKit fingerprints with a beginner one-liner and an advanced staged pipeline.

## Install

```bash
pip install rdfp
```

## Quickstart (10 seconds)

```bash
rdfp examples/chembl_1k.smi outputs/fps/
```

With explicit preset:

```bash
rdfp examples/chembl_1k.smi outputs/fps/ --preset ecfp4
```

This default command is equivalent to `rdfp fps INPUT OUTPUT`.

## Common CLI usage

Simple run with explicit workers/chunk size:

```bash
rdfp examples/chembl_1k.smi outputs/fps/ --workers -1 --chunk 100000
```

Use IDs from a column and keep stable row mapping metadata:

```bash
rdfp data/compounds.smi outputs/fps/ --smiles-col 0 --id-col 1
```

Resume a stopped large run:

```bash
rdfp data/compounds.smi outputs/fps/ --resume
```

Run built-in demo data:

```bash
rdfp demo
```

## Presets

| Preset | Meaning |
|--------|---------|
| `ecfp4` *(default)* | Morgan radius 2, 2048 bits |
| `ecfp6` | Morgan radius 3, 2048 bits |
| `rdkit` | RDKit topological, 2048 bits |
| `ap` | Atom-pair, 2048 bits |
| `tt` | Topological torsion, 2048 bits |
| `pattern` | Pattern fingerprint, 2048 bits |

You can override preset values with explicit flags (`--fp-type`, `--fp-size`, `--radius`, `--include-chirality`).

## Advanced lane

Stage 1 only (SMILES -> mols):

```bash
rdfp mols examples/chembl_1k.smi outputs/mols/
```

Stage 2 only (mols -> fingerprints):

```bash
rdfp fps-from-mols outputs/mols/ outputs/fps_from_mols/ --resume
```

Both stages with mol persistence:

```bash
rdfp fps examples/chembl_1k.smi outputs/fps/ --save-mols outputs/mols/
```

## Helpful flags

- `--workers` (alias of `--n-jobs`)
- `--chunk` (alias of `--chunk-size`)
- `--preset ecfp4|ecfp6|rdkit|ap|tt|pattern`
- `--input-smiles-col` (alias of `--smiles-col`)
- `--id-col N` parse an input ID column if present
- `--resume` skip existing chunk outputs
- `--include-row-mapping` include compact invalid-row metadata in each chunk
- `--format numpy|packed|pickle` (`pickle` default)

## Python API

```python
from pathlib import Path
import rdfp

smiles_path = Path("examples/chembl_1k.smi")
rdfp.smiles_to_fps_chunked(
    rdfp.iter_smiles_records(smiles_path),
    output_dir="outputs/fps_api/",
    fp_type="morgan",
    fp_size=2048,
    radius=2,
    fmt="pickle",
    n_jobs=-1,
    chunk_size=100_000,
    include_row_mapping=False,
    resume=True,
)
```

## Output layout

`pickle` output (default):

```
outputs/fps/
  fps_0000.pkl
  fps_0001.pkl
  metadata.json
```

Each chunk stores only valid fingerprints in `fps`, and `metadata.json` summarizes totals for the whole run.

If you enable `--include-row-mapping`, each chunk stores compact invalid-row metadata (`invalid_indices` and `invalid_row_indices`) alongside the chunk instead of writing a separate `.index.json` file.

## Compatibility and packaging

- Repo name stays `rdkit-fp`.
- Install/import/CLI are centered on `rdfp`.
- `rdkit_fp` remains as a compatibility alias for existing code.

## Release flow

- CI runs on pushes/PRs to `main`.
- PyPI publish runs from tags matching `v*` (for example `v0.1.1`).
