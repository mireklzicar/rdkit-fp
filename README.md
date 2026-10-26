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

Write gzip-compressed NumPy chunks:

```bash
rdfp examples/chembl_1k.smi outputs/fps_gz/ --format numpy --gzip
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
- `--format numpy|packed|pickle` (`packed` default)
- `--gzip` gzip-compress chunk outputs and JSON metadata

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
    fmt="packed",
    n_jobs=-1,
    chunk_size=100_000,
    include_row_mapping=False,
    resume=True,
)
```

## Output layout

`packed` output (default):

```
outputs/fps/
  fps_0000.npy
  fps_0000.json
  fps_0001.npy
  fps_0001.json
  metadata.json
```

Each chunk stores only valid fingerprints in `fps`, and `metadata.json` summarizes totals for the whole run.

If you enable `--include-row-mapping`, each chunk stores compact invalid-row metadata (`invalid_indices` and `invalid_row_indices`) alongside the chunk instead of writing a separate `.index.json` file.

Compressed output with `--gzip`:

```
outputs/fps_gz/
  fps_0000.npy.gz
  fps_0000.json.gz
  fps_0001.npy.gz
  fps_0001.json.gz
  metadata.json.gz
```

For `numpy` and `packed`, each chunk keeps its compact JSON sidecar (`fps_0000.json` or `fps_0000.json.gz`).

## Storage Benchmark

Reproducible benchmark script:

```bash
python scripts/benchmark_storage_formats.py --repeats 25 --warmups 2
```

This benchmark uses `examples/chembl_1k.smi`, computes ECFP4 once up front, and reports storage-only overhead for writing the output files.

| Format | Output size | Processing time |
|--------|-------------|-----------------|
| `numpy` | 200.6 KiB | 0.2 ms |
| `numpy + gzip` | 6.6 KiB | 16.9 ms |
| `packed` | 25.6 KiB | 0.2 ms |
| `packed + gzip` | 5.6 KiB | 16.7 ms |
| `pickle` | 200.6 KiB | 0.1 ms |
| `pickle + gzip` | 6.6 KiB | 17.6 ms |

On this benchmark, `packed` is the smallest uncompressed format and `packed + gzip` is the smallest overall. `numpy` and `pickle` are effectively tied for uncompressed bit fingerprints because both store the full unpacked `uint8` matrix.

## Compatibility and packaging

- Repo name stays `rdkit-fp`.
- Install/import/CLI are centered on `rdfp`.

## Release flow

- CI runs on pushes/PRs to `main`.
- PyPI publish runs from tags matching `v*` (for example `v0.1.1`).

### Streaming packed batches

For a consumer such as BBLean, generate packed bytes directly without writing an
intermediate fingerprint collection. Workers pack each small block before it
crosses the process boundary; the iterator only consumes one batch at a time.
This API supports bit fingerprints, not count fingerprints.

```python
from rdfp import iter_smiles_records, iter_packed_batches

records = iter_smiles_records("molecules.csv.gz", sep=",", id_col=1)
for batch in iter_packed_batches(records, n_jobs=14, batch_size=100_000,
                                radius=2, include_chirality=False):
    # ECFP4, 2048 bits: uint8 array of shape (n_valid, 256), big bit order.
    tree.fit(batch.fps)  # caller-created BBLean tree; rdfp does not depend on it
    # batch.valid_rows and batch.valid_ids follow fingerprint order.
```

Explicit separators use CSV quoting, including commas inside CXSMILES or IDs.
`batch.source_rows`, `batch.ids`, and `batch.valid_mask` preserve invalid records
as well as successful ones. Source rows use uint64. Inputs may also be a
caller-owned text stream or an iterable of `(source_row, smiles, id)` records.

To retain restartable fingerprint shards, add `checkpoint_dir="fingerprints"`
and an immutable `source_id` (for example an object key and its ETag). Restart
with `resume=True` and the same input. Batch directories are committed atomically;
resume checks configuration, RDKit version, input digests, output checksums, and
row mapping. It re-reads input records but avoids recalculating completed batches.
`completion.json` is only written after the iterator is exhausted. Use one writer
per directory; directory rename/fsync semantics assume a local POSIX filesystem.

**A fingerprint checkpoint is not a clustering checkpoint.** Resumed batches are
all yielded again. Either rebuild a fresh consumer from those batches, or restore
its saved state and skip exactly the batch indices it has committed. Do not feed
restored batches into an already fitted tree without tracking consumer progress.

`load_packed_batch(directory)` validates and memory-maps a committed batch. For
older packed `.npy` outputs, use `load_fps(path, fmt="packed", unpack=False,
mmap_mode="r")`. The default `load_fps` behavior still returns expanded bits.

Streaming bounds fingerprint-buffer memory. It does not bound a consumer's
clustering tree or membership storage, and downstream exact similarity search
still needs individual fingerprints somewhere (or must regenerate them).
