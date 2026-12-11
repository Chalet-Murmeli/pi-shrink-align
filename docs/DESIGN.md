# pi_shrink_align — System Design

## 1. Domain Context

Polyimide (PI) biaxial stretched film manufacturing subjects a cast polyamic acid web to sequential machine-direction (MD) and transverse-direction (TD) stretching followed by multi-zone high-temperature imidization and heat-setting ovens (`340 °C – 420 °C`). Residual thermal shrinkage (`observed_shrink_pct`) depends nonlinearly on gauge thickness, MD/TD draw ratios, zone temperature, dwell duration, and residual moisture.

During continuous roll production, telemetry arrives as variable-sized micro-batches sharded by oven zone (`OVEN-Z1` .. `OVEN-Z6`) and often padded to fixed-width buffers for downstream tabular consumers. Without strict numerical discipline, ordinary floating-point accumulation drifts across shard counts, micro-batch boundaries, and input shuffles, while high-offset oven temperature sensors or constant-thickness production campaigns can cause catastrophic cancellation or division-by-zero failures.

## 2. Subpackage DAG Architecture

All eight functional subpackages live under `src/pi_shrink_align/` with strict physical isolation. Cross-package imports are restricted to public facades (`__init__`, `contracts`, `service`), forming a strict directed acyclic graph:

```text
film_intake        recipe_vault
     \               /     |     \
      v             v      |      \
     tension_scaler        |       |
            |              |       |
            v              |       |
       zone_reducer        |       |
        /        \         |       |
       v          v        v       |
  shrink_updater  web_guard        |
         \         |       |       |
          v        v       v       v
              shrink_reconcile
                     |
                     v
                film_replay
```

1. **`film_intake`**: Parses raw roll/zone records, rejects future timestamps (`event_ts > cutoff_ts`), tags padded/empty slots for zero-contribution masking, and partitions streams into fixed-width micro-batches or per-zone shards.
2. **`tension_scaler`**: Loads the pinned `FilmRecipeVersion` from `recipe_vault`, isolates sensor fault sentinels (`-999.0`, `-9999.0`, `99999.0`, non-finite values), estimates anchor-shifted moments without catastrophic cancellation under large offsets, and guards constant features with a minimum standard-deviation floor.
3. **`zone_reducer`**: Performs canonical-key sorted high-precision `Decimal` reduction of weighted gradients, weighted residuals, and sufficient statistics so single-sample, micro-batch, full-batch, shuffled, and multi-zone sharded reductions agree within `< 1e-11`.
4. **`web_guard`**: Computes robust cross-zone deviation scores using median absolute deviation, assigns smooth reliability weights to anomalous oven zones, and emits quarantine decisions persisted to `recipe_vault`.
5. **`shrink_updater`**: Accumulates weighted micro-batch gradient numerators and valid weight denominators in exact decimal precision before applying a single L2-regularized, norm-clipped, learning-rate-decayed parameter step.
6. **`recipe_vault`**: Manages SQLite WAL persistence across four tables (`film_recipe_versions`, `shrink_checkpoints`, `committed_roll_batches`, `quarantined_zones`) with `BEGIN IMMEDIATE` optimistic version locking, idempotent batch commit replay, and atomic rollback isolation.
7. **`shrink_reconcile`**: Cross-checks every candidate micro-batch update against a canonical single-pass reference reduction, computes observable pre/post RMSE and weight drift digests, and places anomalous batches on hold before persistence.
8. **`film_replay`**: Drives five-way numerical parity fuzzing, concurrent version-conflict and rollback dirty-state replay, and bounded-memory `tracemalloc` streaming benchmarks.
9. **`shard_delivery`** (retransmission/confirmation seam): Canonical-key deduplication of out-of-order shard replays (duplicate samples collapsed, extra empty slots identity-ignored), per-batch shard evidence ledger, the `open -> confirmable -> confirmed` completeness state machine with deadline/quorum policy, immutable sealed predictions, provisional shift forecasts, and a lock-protected confirmed-replay fast path backed by its own SQLite audit ledger (`delivery_batches`, `delivery_shards`, `delivery_events`). It composes the existing scaler/guard/reducer/updater rather than implementing a second numerics path, so deduped shard unions stay exactly aligned with the clean whole batch.

## 3. Core Numerical & State Invariants

- **Five-way Equivalence**: Single-sample accumulation, padded micro-batch accumulation, full-batch reduction, arbitrary row permutations, and multi-zone shard merges produce weights and losses agreeing within `1e-11`.
- **Zero-Contribution Masking**: Padded slots (`is_padded=True`), zero/negative weights, and sensor fault sentinels contribute strictly `0.0` to moments, effective weight, loss, and gradients regardless of arbitrary sentinel payloads.
- **Temporal Cutoff Isolation**: Observations with `event_ts > cutoff_ts` are excluded prior to scaling and reduction so future roll telemetry cannot leak into historical parameter checkpoints.
- **Shift Invariance & Zero-Variance Guard**: Moment estimation subtracts the first valid anchor observation before summing weighted squared deviations, preserving precision under `1e8+` temperature offsets. Constant features yield centered value `0.0` and `scale = 1.0`.
- **Atomic Checkpoint Lifecycle**: Every checkpoint commit verifies `(expected_version_id, expected_step_index)` inside a write transaction; duplicate `(batch_id, payload_digest)` commits return idempotent receipts, conflicting digests raise errors, and rollbacks cleanly retire later checkpoints, batches, and zone quarantines.
- **Retransmission Identity & Confirmation Immutability**: A delivery batch's identity digest is computed only over the canonical deduplicated active reading set, so added padded slots, repeated samples, and row/shard permutations are recognized as the same batch. The confirmation policy explicitly judges readiness (expected shard manifest, quorum, minimum samples, optional deadline); before sealing, late shards merge into the canonical union and the shift can read a provisional forecast. After sealing, the prediction snapshot is immutable: every concurrent or delayed retransmission returns the original digest/weights (`rewritten=false`) and only appends audit evidence; post-confirmation new keys are quarantined into the audit trail as `late_after_confirm` previews rather than rewriting history. Every transition, collapse, ignore, replay, and recomputation is persisted to the delivery audit ledger and reproducible via `GET /api/film/delivery/audit`.

## 4. Phase-2 Evolution Seams

The current module boundaries expose three intentional extension seams for Phase-2 production evolution without rewriting core contracts:

1. **Dynamic Mixed-Width Roll Packing Alignment (`film_intake` -> `zone_reducer`)**: Extend `MicroBatchSlice` with variable-width roll-slit lane descriptors so multi-lane slitting lines with unequal active sensor counts can be packed into contiguous buffers while preserving exact zero-contribution mask invariance.
2. **Canary Dual-Recipe Shadow Evaluation (`tension_scaler` + `recipe_vault` + `shrink_reconcile`)**: Attach an optional shadow `recipe_version` alongside the active production version in `ReconciliationDigest` to compare candidate oven calibration recipes live against production checkpoints with full rollback isolation.
3. **Adaptive Multi-Zone Outlier Down-Weighting (`web_guard` -> `shrink_updater`)**: Replace static per-batch median deviation thresholds with exponentially weighted zone health priors persisted per `zone_id` so chronically drifting heater zones decay smoothly before hard quarantine.
