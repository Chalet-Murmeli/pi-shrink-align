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

# Retransmission dedup + late-shard confirmation + concurrent retry acceptance replay
PYTHONPATH=src python3 -m pi_shrink_align.cli shard-replay --items 60 --workers 16 --calls 128
# Aliases: retransmit / retransmit-replay / shard-delivery / delivery-replay / confirm-replay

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
| `shard_delivery` | Retransmission-tolerant shard delivery: canonical sample dedup (duplicate samples + extra empty slots), out-of-order/late shard merging, `open -> confirmable -> confirmed` policy state machine, immutable sealed predictions, per-batch SQLite audit ledger, and concurrent-retry fast path |

## HTTP API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/healthz` | Service health check and active checkpoint summary |
| `GET` | `/routes` | JSON inventory of registered API routes |
| `POST` | `/api/film/batches` | Ingest a polyimide roll sensor micro-batch, run guard & reconciliation, and commit atomically |
| `GET` | `/api/film/versions` | List pinned scaling recipe versions, active checkpoints, and recent roll batches |
| `POST` | `/api/film/rollback` | Roll back active model state to a target checkpoint with dirty-state isolation |
| `GET` | `/api/film/reconcile` | Inspect latest parity reconciliation digest and quarantined oven zones |
| `POST` | `/api/film/delivery/submit` | Deliver one out-of-order shard or a retransmission; canonical dedup ignores duplicate samples and extra empty slots; returns the delivery receipt and current confirmation status (alias paths: `/api/film/deliveries`, `/api/film/shards`) |
| `POST` | `/api/film/delivery/confirm` | Evaluate the completeness/timing policy and seal the immutable batch prediction; `409` with missing shards when not ready (aliases: `/api/film/delivery/confirmation`, `/api/film/confirm`) |
| `GET` | `/api/film/delivery/status?batch_id=...` | Confirmation readiness, missing shards, dedup counters, and current forecast |
| `GET` | `/api/film/delivery/audit?batch_id=...` | Query shard evidence, event trail, and recomputed digest/weight reconciliation basis |
| `GET` | `/api/film/deliveries` | List delivery batch ids in the audit ledger |
| `GET/POST` | `/api/film/predict?batch_id=...` | Fetch the shift-facing provisional (`open`) or sealed (`confirmed`) shrinkage prediction |

### Retransmission & Confirmation Guarantees

- **Stable batch identity**: the effective digest is over the canonical, deduplicated set of active readings keyed by `(roll_id, zone_id, sample_seq, round(event_ts, 6))`. Adding empty/padded slots, repeating samples, or permuting rows never changes it; the legacy `POST /api/film/batches` path applies the same normalization and serves a replay cache hit with the original checkpoint.
- **Clean-batch parity**: duplicate collapses use a deterministic content winner, and the sealed prediction runs the same Decimal canonical pipeline as the clean whole batch (`max diff = 0` on the built-in scenario, contract tolerance `1e-11`).
- **Timely provisional forecast**: while shards are still missing, `GET /api/film/predict` returns a finite provisional forecast over the merged set; the shift never waits for the last shard.
- **Judged confirmation**: `ConfirmPolicy` declares expected shard ids, quorum, minimum active samples, and an optional deadline. `confirmation_status` reports `can_confirm` plus machine-readable reasons and missing shards. A late missing shard delivered before sealing participates in the merge.
- **Immutable confirmation**: after `confirm`, every retransmission (shuffled, duplicated, empty-padded, raw dicts, per-shard replay, or concurrent) returns the original sealed prediction with `rewritten=false`; genuinely new keys after sealing are recorded as `late_after_confirm` audit evidence without rewriting the forecast.
- **Auditable basis**: `delivery_batches` / `delivery_shards` / `delivery_events` SQLite tables record per-shard digests, canonical keys, collapse/ignore counts, every replay, and the sealed prediction snapshot; `GET /api/film/delivery/audit` recomputes the digest and reruns the canonical reference.
- **Concurrent performance**: confirmed replays take a lock-protected fingerprint fast path that never reruns the reduction; audit writes are grouped into one transaction per submission. The `shard-replay` CLI reports wall time, calls/s, and `tracemalloc` peak KiB for the concurrent storm.

## Specifications & Design Notes

- Architecture, DAG constraints, and Phase-2 evolution seams: [docs/DESIGN.md](docs/DESIGN.md)
- Data schemas, numerical tolerances, SQLite tables, and HTTP contracts: [docs/SPEC.md](docs/SPEC.md)

## Optional Container Deployment

A single-container configuration is provided for optional isolated execution on port `18480`:

```bash
docker compose up -d --build
```
