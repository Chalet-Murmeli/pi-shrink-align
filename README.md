> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# pi_shrink_align — Polyimide Film Thermal Shrinkage Batch Numeric Engine

Pure Python 3.11 standard-library engine for polyimide (PI) biaxial stretched film MD/TD thermal shrinkage micro-batch sharded aggregation, shift-invariant feature scaling, deterministic regularized gradient updates, oven-zone deviation arbitration, and version-pinned SQLite WAL checkpointing.

## Local Quickstart (Pure Python, Zero Dependencies)

Run all unit tests directly on host Python 3.11+ without creating virtual environments or installing external packages:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

If `pytest` is installed locally, you can also run:

```bash
PYTHONPATH=src pytest -q
```

Run the built-in CLI workflows:

```bash
# End-to-end polyimide roll micro-batch demo with reconciliation and SQLite checkpoint
PYTHONPATH=src python3 -m pi_shrink_align.cli demo

# Streaming throughput and bounded-memory tracemalloc benchmark
PYTHONPATH=src python3 -m pi_shrink_align.cli bench --items 600 --batches 30

# Five-way numeric parity and concurrent rollback isolation fault replay
PYTHONPATH=src python3 -m pi_shrink_align.cli fault-replay

# Start the local HTTP API server on port 18480
PYTHONPATH=src python3 -m pi_shrink_align.cli serve --host 127.0.0.1 --port 18480
```

## Architecture & Module Boundaries

`src/pi_shrink_align/` is organized into eight physically isolated subpackages following a strict acyclic dependency graph:

| Subpackage | Responsibility |
| --- | --- |
| `film_intake` | Roll/zone sensor batch parsing, future-window cutoff filtering, fixed-width padding mask tagging, and zone sharding |
| `tension_scaler` | Version-pinned shift-invariant scaling for MD/TD draw ratios and oven temperatures, sentinel isolation, and constant-feature guard |
| `zone_reducer` | Canonical-key sorted high-precision multi-zone reduction achieving `< 1e-11` numerical equivalence across batching and shard layouts |
| `web_guard` | Cross-zone thermal residual gate, robust oven-zone down-weighting, and safety quarantine arbitration |
| `shrink_updater` | Micro-batch gradient accumulation, L2-regularized shrinkage weight step, norm clipping, and decaying learning-rate schedule |
| `recipe_vault` | SQLite WAL persistence (`film_recipe_versions`, `shrink_checkpoints`, `committed_roll_batches`, `quarantined_zones`) with optimistic locking, idempotent batch commits, and rollback isolation |
| `shrink_reconcile` | Pre/post-batch parity digest verification, observable drift metrics, and anomalous batch hold |
| `film_replay` | Five-way parity fuzzer (single, micro, full, shuffled, sharded), rollback dirty-state replay, and `tracemalloc` benchmark |

## HTTP API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/healthz` | Service health check and active checkpoint summary |
| `GET` | `/routes` | JSON inventory of registered API routes |
| `POST` | `/api/film/batches` | Ingest a polyimide roll sensor micro-batch, run guard & reconciliation, and commit atomically |
| `GET` | `/api/film/versions` | List pinned scaling recipe versions, active checkpoints, and recent roll batches |
| `POST` | `/api/film/rollback` | Roll back active model state to a target checkpoint with dirty-state isolation |
| `GET` | `/api/film/reconcile` | Inspect latest parity reconciliation digest and quarantined oven zones |

## Specifications & Design Notes

- Architecture, DAG constraints, and Phase-2 evolution seams: [docs/DESIGN.md](docs/DESIGN.md)
- Data schemas, numerical tolerances, SQLite tables, and HTTP contracts: [docs/SPEC.md](docs/SPEC.md)

## Optional Container Deployment

A single-container configuration is provided for optional isolated execution on port `18480`:

```bash
docker compose up -d --build
```
