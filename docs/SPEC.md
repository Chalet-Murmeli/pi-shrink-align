# pi_shrink_align — Technical Specification

## 1. Feature & Observation Schema

Each sensor record (`FilmZoneObservation`) represents one measurement from a polyimide biaxial stretching oven zone:

| Field | Type | Unit / Range | Notes |
| --- | --- | --- | --- |
| `roll_id` | `str` | non-empty | Film roll identifier (e.g. `PI-2026-R041`) |
| `zone_id` | `str` | non-empty | Oven zone identifier (e.g. `OVEN-Z1`) |
| `sample_seq` | `int` | `>= 0` | Monotonic sensor sequence within roll/zone |
| `film_thickness_um` | `float` | `5.0 – 250.0` | Film gauge in micrometers |
| `md_draw_ratio` | `float` | `1.0 – 3.0` | Machine-direction stretch ratio |
| `td_draw_ratio` | `float` | `1.0 – 3.0` | Transverse-direction stretch ratio |
| `oven_temp_c` | `float` | `200.0 – 500.0` (or high-offset shifted) | Oven zone temperature in Celsius |
| `dwell_sec` | `float` | `1.0 – 300.0` | Residence time in seconds |
| `moisture_ppm` | `float` | `0.0 – 2000.0` | Residual moisture in ppm |
| `observed_shrink_pct` | `float` | `0.0 – 5.0` | Measured thermal shrinkage percentage |
| `sample_weight` | `float` | `>= 0.0` | Sample importance weight (`0.0` for masked slots) |
| `is_padded` | `bool` | `true` / `false` | Padding / empty buffer slot marker |
| `event_ts` | `float` | UTC epoch seconds | Sensor capture timestamp |

Canonical ordering key for deterministic reduction:

```text
(roll_id, zone_id, sample_seq, round(event_ts, 6))
```

## 2. Numerical Contracts & Tolerances

- **Five-way Parity Tolerance**: `max_abs_diff <= 1e-11` across `single_sample`, `micro_batch`, `full_batch`, `shuffled`, and `multi_zone_sharded` updates for bias, all 6 feature coefficients, and weighted MSE loss.
- **Large-Offset Shift Invariance**: Adding `+1e8` to `oven_temp_c` preserves weighted variance and scaled z-scores within `1e-10`.
- **Constant Feature Guard**: Any feature with weighted standard deviation `< min_std_floor` (default `1e-9`) sets `scale = 1.0`, `is_constant = True`, and outputs scaled value `0.0`.
- **Sentinel Isolation**: Default sensor fault sentinels `{-999.0, -9999.0, 99999.0}` plus `NaN`/`+/-Inf` mark the record invalid (`valid_mask = False`, `effective_weight = 0.0`, scaled vector `[0.0] * 6`).
- **Gradient Step Formulation**:
  - Prediction: $\hat{y}_i = b + \sum_{j=0}^{5} w_j z_{ij}$
  - Weighted mean gradient over valid records:
    - $g_b = \frac{2}{W} \sum_{i \in \mathcal{V}} w_i (\hat{y}_i - y_i)$
    - $g_j = \frac{2}{W} \sum_{i \in \mathcal{V}} w_i (\hat{y}_i - y_i) z_{ij} + 2 \lambda w_j$
  - Norm clipping: if $\|g\|_2 > G_{\max}$, rescale $g \leftarrow g \cdot \frac{G_{\max}}{\|g\|_2}$.
  - Learning-rate decay: $\eta_t = \frac{\eta_0}{1 + \gamma \cdot t}$ where $t$ is `step_index`.

## 3. SQLite WAL Persistence Schema

Database mode: `PRAGMA journal_mode=WAL`, `PRAGMA synchronous=NORMAL`, `PRAGMA foreign_keys=ON`.

- `film_recipe_versions`: versioned scaling parameters (`version_id`, `recipe_name`, `feature_means_json`, `feature_stds_json`, `sentinels_json`, `min_std_floor`, `is_active`, `created_ts`, `notes`).
- `shrink_checkpoints`: model parameter checkpoints pinned to `version_id` (`checkpoint_id`, `version_id`, `step_index`, `bias`, `coeffs_json`, `l2_reg`, `base_lr`, `batch_digest`, `is_active`, `created_ts`).
- `committed_roll_batches`: idempotency and audit ledger (`batch_id`, `version_id`, `checkpoint_id`, `sample_count`, `effective_weight`, `payload_digest`, `status`, `committed_ts`).
- `quarantined_zones`: isolated oven-zone anomalies linked to batch/checkpoint lifecycle (`quarantine_id`, `batch_id`, `roll_id`, `zone_id`, `reason`, `metric_value`, `threshold`, `created_ts`).

## 4. CLI & HTTP API Contracts

### CLI (`python3 -m pi_shrink_align.cli`)

- `demo`: Runs a multi-zone roll update with reconciliation and SQLite checkpointing, printing a JSON summary.
- `bench --items <N> --batches <B>`: Streams `N` observations across `B` batches under `tracemalloc`, reporting items/sec, peak memory KiB, and parity status.
- `fault-replay`: Executes five-way numeric parity plus optimistic-lock conflict, idempotent replay, and rollback dirty-state verification.
- `serve --host <HOST> --port <PORT>`: Starts `ThreadingHTTPServer` (default port `18480`).

### HTTP Endpoints

- `GET /healthz` -> `200 {"status": "ok", "active_version_id": ..., "active_step_index": ...}`
- `GET /routes` -> `200 {"routes": [...]}`
- `POST /api/film/batches` -> Ingests `{"batch_id", "cutoff_ts", "expected_version_id", "expected_step_index", "micro_batch_size", "records": [...]}`; returns `200` on commit/idempotent replay, `409` on optimistic lock or batch conflict, `422` on reconciliation hold or invalid payload.
- `GET /api/film/versions` -> `200 {"recipes": [...], "active_checkpoint": ..., "checkpoints": [...], "batches": [...]}`
- `POST /api/film/rollback` -> Rolls back to `{"target_checkpoint_id", "reason"}`; returns `200` with restored checkpoint or `404` if missing.
- `GET /api/film/reconcile` -> `200 {"latest_digest": ..., "quarantined_zones": [...]}`

## 5. Shard Delivery, Retransmission, and Confirmation Contracts

Implemented by `pi_shrink_align.shard_delivery` (canonical package; alias packages
`shard_retransmission`, `batch_confirmation`, `retransmission`, `delivery` re-export
the same coordinator).

### 5.1 Identity and deduplication

- Sample identity key: `(roll_id, zone_id, sample_seq, round(event_ts, 6))` (the
  project canonical key).
- A slot is an **empty/zero-contribution slot** when `is_padded=true`, its weight
  is non-finite/`<= 0`, or any target/feature/timestamp is non-finite. Such rows are
  counted as `empty_slot_count` and never enter the effective set or digest.
- Active rows sharing one identity key collapse to one deterministic winner
  (lexicographically smallest full-content blob; ties keep input order). Extra
  copies are counted as `duplicate_rows`; same-key differing content increments
  `conflicting_key_count` and is recorded as a `sample_content_conflict` event.
- `effective_digest = SHA-256(canonical JSON of cutoff + sorted winning rows)` is
  invariant to row order, duplicate copies, and added empty slots; a genuine change
  to an active reading changes it.
- Observations with `event_ts > cutoff_ts` are filtered before dedup and counted
  as `dropped_future_count`.

### 5.2 Confirmation state machine and policy

States: `open` -> `confirmable` -> `confirmed` (terminal for a `batch_id`).

`ConfirmPolicy` fields: `require_all_expected_shards=true`, `min_shard_quorum=1`,
`min_active_samples=1`, `deadline_ts=null`, `confirm_after_deadline=true`,
`parity_tol=1e-11`, `require_clean_reconcile=false`.

`ConfirmationStatus` carries `can_confirm`, machine-readable `reasons`
(`insufficient_active_samples:*`, `shard_quorum_not_met:*`,
`missing_expected_shards:<ids>`, `waiting_for_shard_delivery_deadline`,
`deadline_reached_with_missing_shards:*`,
`batch_confirmed_prediction_is_immutable`), `expected/received/missing_shard_ids`,
and cumulative dedup counters. Confirmation raises
`ConfirmationNotReadyError(batch_id, status)` (HTTP `409`) when the policy is not
satisfied. At or after `deadline_ts`, a quorum batch may seal with missing shards
when `confirm_after_deadline` is set.

### 5.3 Submission receipts and immutability

`ShardDeliveryService.submit(batch_id, records, shard_id, ...)` returns a
`DeliveryReceipt` with `outcome` in
`accepted | merged | shard_replayed | confirmed | confirmed_replay | late_after_confirm`,
`rewritten`, per-payload counts, `confirmation`, and the sealed `prediction` once
available.

- While `open`, submissions merge canonical winners; `get_prediction` returns a
  `PredictionView(status="open")` provisional forecast computed from the merged set
  against the pinned/active recipe (or a deterministic transient recipe).
- `confirm_batch` computes the canonical pipeline on the deduped union and stores an
  immutable `ConfirmedPrediction` (weights, per-key predictions, `prediction_digest`,
  canonical keys, confirmation evidence). The sealed result equals a clean
  whole-batch run within `parity_tol` (the built-in scenario achieves `0.0` diff).
- After sealing, any retransmission whose merged set adds no key returns
  `outcome="confirmed_replay"`, `rewritten=false`, and the same
  `prediction_digest`/weights via the fingerprint fast path (no reduction rerun).
  A payload containing new canonical keys returns `late_after_confirm` with
  `late_new_keys` and an optional preview; the sealed prediction is never mutated.
  Repeated `confirm_batch` calls return the same snapshot.
- The coordinator is thread-safe: per-batch locks serialize state/ledger mutation;
  parsing and fingerprinting run outside the lock. Concurrent retries of one
  batch all receive the identical receipt digest.

### 5.4 Audit ledger tables (SQLite, same WAL pragmas)

- `delivery_batches`: batch identity, state, effective digest, expected shards and
  policy JSON, canonical winning rows JSON, cumulative counters, submission count,
  confirmation timestamp/reason, sealed `confirmed_prediction_json`.
- `delivery_shards`: per logical `(batch_id, shard_id)` first/last seen, submission
  count, row/active/unique/duplicate/empty counts, capped payload digest list,
  canonical key list (upserted).
- `delivery_events`: ordered event stream (`batch_created`, `shard_received`,
  `shard_retransmitted`, `duplicate_samples_collapsed`, `empty_slots_ignored`,
  `future_window_filtered`, `sample_content_conflict`, `shard_merged`,
  `batch_confirmed`, `confirmed_prediction_replayed`, `late_shard_after_confirm`,
  `audit_recomputed`) with JSON detail.

`get_audit_report` / `GET /api/film/delivery/audit` recompute the effective digest
and rerun the canonical reference reduction, reporting
`recomputed_digest_match` and `recomputed_weight_max_diff` plus the full event and
shard evidence.

### 5.5 CLI acceptance replay

`python3 -m pi_shrink_align.cli shard-replay [--items N] [--seed S] [--workers W] [--calls C]`
runs the narrative scenario (five scrambled dirty shards with a withheld late shard,
provisional forecast, late dirty shard, seal vs clean parity, concurrent retransmit
storm, audit recomputation) and prints a JSON `RetransmissionScenarioReport` with
`passed`, per-check `checks`, parity diffs, concurrent latency/calls-per-second,
`concurrent_peak_memory_kib`, and event counts; exit code is `0` only when every
check passes. Aliases: `retransmit`, `retransmit-replay`, `retransmission`,
`shard-delivery`, `delivery-replay`, `confirm-replay`, `shard-fuzz`.
`cli run` aliases `demo`; `cli fuzz` aliases `fault-replay`.
