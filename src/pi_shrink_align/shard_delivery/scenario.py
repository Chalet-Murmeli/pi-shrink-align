"""End-to-end acceptance replay for the retransmission / confirmation story.

The scenario mirrors the approval-floor incident exactly:

1. A clean authoritative roll batch is split into six zone shards.
2. Five shards arrive out of order with duplicated samples and extra empty
   slots; the sixth (late) shard is withheld, so confirmation must stay blocked
   while a provisional forecast is still available to the shift.
3. The late shard arrives carrying duplicate samples and empty slots; the merged
   canonical union must equal the clean whole batch.
4. The batch is confirmed; its sealed prediction must match a canonical clean
   whole-batch reference within the engine parity tolerance.
5. Concurrent retransmissions (shuffled, duplicated, empty-padded, raw dicts,
   per-shard replays) all return the original sealed result and never rewrite it.
6. The audit report recomputes the basis and records every evidence event.

It also measures concurrent-call latency and tracemalloc peak so the
"no latency/memory regression" acceptance criterion has concrete numbers.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import random
import time
import tracemalloc
from dataclasses import asdict
from typing import Any, Dict, List, Sequence, Tuple

from pi_shrink_align.film_intake.contracts import FilmZoneObservation
from pi_shrink_align.film_intake.service import build_padded_slot, canonical_observation_key
from pi_shrink_align.film_replay.service import generate_synthetic_roll_stream

from .contracts import (
    ConfirmPolicy,
    RetransmissionScenarioReport,
    ScenarioCheck,
)
from .engine import BatchPredictionComputer, max_prediction_diff, max_weight_diff
from .serialization import event_counts
from .service import ShardDeliveryService

DEFAULT_ZONES: Tuple[str, ...] = (
    "OVEN-Z1", "OVEN-Z2", "OVEN-Z3", "OVEN-Z4", "OVEN-Z5", "OVEN-Z6",
)
BATCH_ID = "PI-2026-R071-APPROVAL"


def build_clean_approval_batch(
    count: int = 60,
    seed: int = 2611,
    roll_id: str = "PI-2026-R071",
    zones: Sequence[str] = DEFAULT_ZONES,
    base_ts: float = 1_760_000_000.0,
) -> Tuple[Tuple[FilmZoneObservation, ...], float]:
    """Generate the authoritative clean batch (active unique readings only)."""
    stream, cutoff = generate_synthetic_roll_stream(
        count=count,
        seed=seed,
        roll_id=roll_id,
        zones=tuple(zones),
        base_ts=base_ts,
        inject_padded=0,
        inject_future=0,
    )
    clean = tuple(sorted(stream, key=canonical_observation_key))
    return clean, cutoff


def _with_duplicates_and_empties(
    rows: Sequence[FilmZoneObservation],
    rng: random.Random,
    *,
    duplicate_each: bool = False,
    duplicate_count: int = 2,
    empty_count: int = 3,
    empty_seq_base: int = 9_700_000,
) -> List[FilmZoneObservation]:
    """Build a dirty retransmission payload with dup samples and empty slots."""
    payload: List[FilmZoneObservation] = list(rows)
    if duplicate_each:
        for row in list(rows):
            payload.append(row)
    else:
        for row in rng.sample(list(rows), min(duplicate_count, len(rows))):
            payload.append(row)
    rng.shuffle(payload)
    for i in range(empty_count):
        anchor = rows[0]
        payload.append(
            build_padded_slot(
                anchor.roll_id, anchor.zone_id, empty_seq_base + i,
                anchor.event_ts, filler_value=(-999.0 if i % 2 == 0 else 1e9),
            )
        )
    return payload


def run_retransmission_scenario(
    *,
    count: int = 60,
    seed: int = 2611,
    workers: int = 16,
    calls: int = 128,
    parity_tol: float = 1e-11,
    peak_memory_limit_kib: float = 80_000.0,
    elapsed_limit_sec: float = 20.0,
) -> RetransmissionScenarioReport:
    """Execute the full narrative acceptance replay and return its report."""
    checks: List[ScenarioCheck] = []

    def check(name: str, passed: bool, detail: str = "") -> bool:
        checks.append(ScenarioCheck(name=name, passed=bool(passed), detail=detail))
        return bool(passed)

    clean, cutoff = build_clean_approval_batch(count=count, seed=seed)
    zones = DEFAULT_ZONES
    by_zone: Dict[str, List[FilmZoneObservation]] = {z: [] for z in zones}
    for obs in clean:
        by_zone[obs.zone_id].append(obs)
    for z in by_zone:
        by_zone[z].sort(key=canonical_observation_key)

    rng = random.Random(seed + 99)
    # Delivery order is deliberately scrambled; Z5 is the late missing shard.
    delivery_order = ["OVEN-Z3", "OVEN-Z1", "OVEN-Z6", "OVEN-Z2", "OVEN-Z4"]
    late_shard = "OVEN-Z5"

    computer = BatchPredictionComputer(use_guard=True)
    service = ShardDeliveryService(
        computer=computer,
        confirm_policy=ConfirmPolicy(
            require_all_expected_shards=True,
            min_shard_quorum=1,
            min_active_samples=1,
            parity_tol=parity_tol,
        ),
        use_guard=True,
    )

    try:
        # ---- canonical clean whole-batch reference -----------------------
        ref = computer.compute(clean, batch_id="clean-reference", cutoff_ts=cutoff)

        # ---- phase 1: five out-of-order dirty shards, one missing --------
        for idx, zid in enumerate(delivery_order):
            payload = _with_duplicates_and_empties(
                by_zone[zid], rng,
                duplicate_count=2 + (idx % 2),
                empty_count=2 + idx % 3,
                empty_seq_base=9_700_000 + idx * 1000,
            )
            receipt = service.submit(
                BATCH_ID, payload, shard_id=zid,
                expected_shard_ids=zones, cutoff_ts=cutoff,
            )
            if idx == 0:
                check(
                    "first_dirty_shard_accepted",
                    receipt.outcome in ("accepted", "merged", "shard_replayed"),
                    f"outcome={receipt.outcome}",
                )

        status_partial = service.confirmation_status(BATCH_ID)
        check(
            "confirmation_blocked_while_late_shard_missing",
            not status_partial.can_confirm
            and late_shard in status_partial.missing_shard_ids
            and set(delivery_order).issubset(set(status_partial.received_shard_ids)),
            f"can_confirm={status_partial.can_confirm} missing={status_partial.missing_shard_ids}",
        )

        # The shift must have a timely provisional forecast before completion.
        provisional = service.get_prediction(BATCH_ID)
        provisional_finite = (
            provisional.status == "open"
            and all(_finite(v) for v in (provisional.bias, *provisional.coeffs))
            and provisional.valid_count == sum(len(by_zone[z]) for z in delivery_order)
        )
        check(
            "shift_gets_timely_provisional_prediction",
            provisional_finite,
            f"status={provisional.status} valid={provisional.valid_count} "
            f"bias={provisional.bias:.8f} mean={provisional.mean_predicted_shrink:.6f}",
        )

        # ---- phase 2: late shard arrives with duplicates + empties -------
        late_payload = _with_duplicates_and_empties(
            by_zone[late_shard], random.Random(seed + 7),
            duplicate_each=True, empty_count=4, empty_seq_base=9_800_000,
        )
        late_receipt = service.submit(
            BATCH_ID, late_payload, shard_id=late_shard,
            expected_shard_ids=zones, cutoff_ts=cutoff,
        )
        status_complete = service.confirmation_status(BATCH_ID)
        merged_unique = status_complete.unique_active_count
        check(
            "late_shard_completes_canonical_union",
            status_complete.can_confirm
            and not status_complete.missing_shard_ids
            and merged_unique == len(clean),
            f"unique={merged_unique} clean={len(clean)} "
            f"duplicates={status_complete.duplicate_collapsed_count} "
            f"empties={status_complete.empty_ignored_count}",
        )
        check(
            "duplicate_samples_collapsed",
            status_complete.duplicate_collapsed_count > 0,
            f"duplicate_collapsed={status_complete.duplicate_collapsed_count}",
        )
        check(
            "extra_empty_slots_ignored",
            status_complete.empty_ignored_count > 0,
            f"empty_ignored={status_complete.empty_ignored_count}",
        )
        check(
            "late_submission_not_rewriting_open_batch",
            late_receipt.prediction is None and not late_receipt.rewritten,
            f"outcome={late_receipt.outcome}",
        )

        # ---- phase 3: confirm and compare with clean whole batch ---------
        prediction = service.confirm_batch(
            BATCH_ID, reason="all_six_zone_shards_received_and_deduped",
        )
        w_diff = max_weight_diff(
            prediction.bias, prediction.coeffs,
            ref.step.after_weights.bias, ref.step.after_weights.coeffs,
        )
        p_diff = max_prediction_diff(prediction.predictions, ref.predictions)
        check(
            "confirmed_prediction_matches_clean_whole_batch_weights",
            w_diff <= parity_tol,
            f"max_weight_diff={w_diff:.3e} tol={parity_tol:.0e}",
        )
        check(
            "confirmed_per_sample_predictions_match_clean_batch",
            p_diff <= parity_tol,
            f"max_prediction_diff={p_diff:.3e}",
        )
        check(
            "confirmed_digest_equals_clean_effective_digest",
            prediction.effective_digest == ref.effective_digest,
            f"sealed={prediction.effective_digest[:16]} clean={ref.effective_digest[:16]}",
        )
        check(
            "confirmed_valid_count_matches_clean",
            prediction.valid_count == len(clean),
            f"sealed_valid={prediction.valid_count} clean={len(clean)}",
        )

        sealed_digest = prediction.prediction_digest

        # ---- phase 4: concurrent retransmission storm --------------------
        variant_full_shuffled = list(clean)
        random.Random(seed + 11).shuffle(variant_full_shuffled)
        variant_full_shuffled = _with_duplicates_and_empties(
            variant_full_shuffled, random.Random(seed + 12),
            duplicate_count=0, empty_count=5, empty_seq_base=9_850_000,
        )
        variant_duplicated = []
        for row in clean:
            variant_duplicated.append(row)
            variant_duplicated.append(row)
        variant_duplicated = _with_duplicates_and_empties(
            variant_duplicated, random.Random(seed + 13),
            duplicate_count=0, empty_count=2, empty_seq_base=9_860_000,
        )
        variant_dicts = [asdict(o) for o in _with_duplicates_and_empties(
            list(clean), random.Random(seed + 14),
            duplicate_count=3, empty_count=3, empty_seq_base=9_870_000,
        )]

        def storm_call(call_idx: int) -> Tuple[str, str]:
            kind = call_idx % 4
            if kind == 0:
                receipt = service.submit(
                    BATCH_ID, variant_full_shuffled, shard_id="retransmit-shuffled",
                    cutoff_ts=cutoff,
                )
            elif kind == 1:
                receipt = service.submit(
                    BATCH_ID, variant_duplicated, shard_id="retransmit-duplicated",
                    cutoff_ts=cutoff,
                )
            elif kind == 2:
                zid = zones[call_idx % len(zones)]
                payload = _with_duplicates_and_empties(
                    by_zone[zid], random.Random(seed + call_idx),
                    duplicate_each=True, empty_count=2,
                    empty_seq_base=9_900_000 + call_idx,
                )
                receipt = service.submit(
                    BATCH_ID, payload, shard_id=zid, cutoff_ts=cutoff,
                )
            else:
                receipt = service.submit(
                    BATCH_ID, variant_dicts, shard_id="retransmit-raw-dicts",
                    cutoff_ts=cutoff,
                )
            return receipt.outcome, receipt.prediction.prediction_digest if receipt.prediction else ""

        tracemalloc.start()
        t0 = time.perf_counter()
        failures: List[str] = []
        digests: set[str] = set()
        outcomes: Dict[str, int] = {}
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = [pool.submit(storm_call, i) for i in range(calls)]
            for future in futures:
                try:
                    outcome, digest = future.result(timeout=30)
                except Exception as exc:  # noqa: BLE001 - scenario must record any failure
                    failures.append(repr(exc))
                    continue
                outcomes[outcome] = outcomes.get(outcome, 0) + 1
                digests.add(digest)
        elapsed = max(time.perf_counter() - t0, 1e-6)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_kib = peak_bytes / 1024.0

        all_same = (not failures) and digests == {sealed_digest}
        check(
            "concurrent_retransmits_return_original_result",
            all_same,
            f"calls={calls} failures={len(failures)} distinct_digests={len(digests)} "
            f"outcomes={outcomes} first_failure={failures[0] if failures else ''}",
        )
        check(
            "concurrent_retransmit_latency_within_budget",
            elapsed <= elapsed_limit_sec,
            f"elapsed={elapsed:.3f}s budget={elapsed_limit_sec}s "
            f"throughput={calls / elapsed:.1f} calls/s",
        )
        check(
            "concurrent_retransmit_peak_memory_within_budget",
            peak_kib <= peak_memory_limit_kib,
            f"peak={peak_kib:.1f} KiB budget={peak_memory_limit_kib:.0f} KiB",
        )

        # The sealed snapshot itself must be untouched after the storm.
        after_status = service.confirmation_status(BATCH_ID)
        after_view = service.get_prediction(BATCH_ID)
        check(
            "confirmed_prediction_not_rewritten_by_retransmissions",
            after_status.state == "confirmed"
            and after_view.prediction_digest == sealed_digest
            and after_view.bias == prediction.bias
            and after_view.coeffs == prediction.coeffs,
            f"digest_unchanged={after_view.prediction_digest == sealed_digest}",
        )

        # ---- phase 5: audit basis / reconciliation -----------------------
        audit = service.get_audit_report(BATCH_ID)
        counts = dict(event_counts(audit))
        check(
            "audit_recomputation_matches_sealed_basis",
            audit.recomputed_digest_match
            and (audit.recomputed_weight_max_diff is None
                 or audit.recomputed_weight_max_diff <= parity_tol),
            f"digest_match={audit.recomputed_digest_match} "
            f"weight_diff={audit.recomputed_weight_max_diff}",
        )
        required_events = {
            "batch_confirmed",
            "confirmed_prediction_replayed",
            "duplicate_samples_collapsed",
            "empty_slots_ignored",
            "shard_received",
        }
        check(
            "audit_trail_contains_evidence_events",
            required_events.issubset(set(counts)),
            f"event_counts={counts}",
        )
        check(
            "audit_lists_all_six_shards_and_no_missing",
            set(zones).issubset(set(audit.received_shard_ids))
            and not audit.missing_shard_ids
            and all(z in {s.shard_id for s in audit.shards} for z in zones),
            f"received={audit.received_shard_ids}",
        )

        passed = all(c.passed for c in checks)
        return RetransmissionScenarioReport(
            passed=passed,
            checks=tuple(checks),
            batch_id=BATCH_ID,
            clean_sample_count=len(clean),
            expected_shard_ids=tuple(zones),
            delivery_order=tuple(delivery_order),
            late_shard_id=late_shard,
            confirmed=True,
            confirmation_reason=prediction.confirmation_reason,
            clean_effective_digest=ref.effective_digest,
            confirmed_effective_digest=prediction.effective_digest,
            confirmed_prediction_digest=sealed_digest,
            clean_prediction_digest=ref.prediction_digest,
            clean_max_weight_diff=w_diff,
            clean_max_prediction_diff=p_diff,
            unique_after_merge=status_complete.unique_active_count,
            duplicate_rows_collapsed=status_complete.duplicate_collapsed_count,
            empty_slots_ignored=status_complete.empty_ignored_count,
            concurrent_workers=max(1, workers),
            concurrent_calls=calls,
            concurrent_failures=len(failures),
            concurrent_elapsed_sec=round(elapsed, 6),
            concurrent_calls_per_sec=round(calls / elapsed, 2),
            concurrent_peak_memory_kib=round(peak_kib, 2),
            concurrent_all_same_prediction=all_same,
            audit_recomputed_match=audit.recomputed_digest_match,
            audit_weight_max_diff=audit.recomputed_weight_max_diff,
            event_counts=counts,
        )
    finally:
        if tracemalloc.is_tracing():
            tracemalloc.stop()
        service.close()


def scenario_report_to_dict(report: RetransmissionScenarioReport) -> Dict[str, Any]:
    """JSON-friendly report with nested check list."""
    data = asdict(report)
    data["event_counts"] = dict(report.event_counts)
    return data


def _finite(value: float) -> bool:
    import math
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False
