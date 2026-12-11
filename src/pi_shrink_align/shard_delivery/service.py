"""Shard delivery coordinator: deduped aggregation, confirmation, immutability.

Lifecycle per ``batch_id``::

    submit(shard records) --+--> open / confirmable (provisional forecast available)
                             |            |
                             |            v  confirm_batch() / auto_confirm
                             |        confirmed (Prediction sealed, evidence persisted)
                             |            |
                             +--> later retransmit (extra empty slots, duplicate
                                  samples, shuffled order, concurrent retries)
                                  => original receipt + original prediction,
                                     zero rewrite, only audit events appended

The coordinator is thread-safe: each batch has its own lock and all mutable
registry state is guarded by a reentrant lock.  The confirmed replay hot path
only parses + fingerprints the incoming payload and returns the cached sealed
snapshot; it never reruns the Decimal reduction.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
import threading
import time
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

from pi_shrink_align.film_intake.contracts import FilmZoneObservation, IntakeConfig
from pi_shrink_align.film_intake.service import FilmIntakeService

from .contracts import (
    BATCH_STATE_CONFIRMABLE,
    BATCH_STATE_CONFIRMED,
    BATCH_STATE_OPEN,
    ConfirmationNotReadyError,
    ConfirmationStatus,
    ConfirmPolicy,
    ConfirmedPrediction,
    DeliveryAuditReport,
    DeliveryEvent,
    DeliveryReceipt,
    EVENT_BATCH_CREATED,
    EVENT_CONFIRMED,
    EVENT_CONFIRMED_REPLAY,
    EVENT_CONTENT_CONFLICT,
    EVENT_DUPLICATE_COLLAPSED,
    EVENT_EMPTY_SLOTS_IGNORED,
    EVENT_FUTURE_FILTERED,
    EVENT_LATE_AFTER_CONFIRM,
    EVENT_SHARD_MERGED,
    EVENT_SHARD_RECEIVED,
    EVENT_SHARD_RETRANSMITTED,
    OUTCOME_ACCEPTED,
    OUTCOME_CONFIRMED,
    OUTCOME_CONFIRMED_REPLAY,
    OUTCOME_LATE_AFTER_CONFIRM,
    OUTCOME_MERGED,
    OUTCOME_SHARD_REPLAY,
    PredictionView,
    ShardEvidence,
)
from .dedup import (
    compute_effective_digest,
    deduplicate_observations,
    reading_identity_key,
)
from .engine import (
    BatchPredictionComputer,
    max_weight_diff,
)
from .ledger import DeliveryLedger, prediction_to_dict

CanonicalKey = Tuple[str, str, int, float]


@dataclass
class _ShardAccumulator:
    shard_id: str
    first_ts: float
    last_ts: float
    submission_count: int = 0
    record_count_total: int = 0
    active_row_count: int = 0
    duplicate_row_count: int = 0
    empty_slot_count: int = 0
    payload_digests: List[str] = field(default_factory=list)
    key_set: set[CanonicalKey] = field(default_factory=set)

    def to_evidence(self) -> ShardEvidence:
        return ShardEvidence(
            shard_id=self.shard_id,
            first_received_ts=self.first_ts,
            last_received_ts=self.last_ts,
            submission_count=self.submission_count,
            record_count_total=self.record_count_total,
            active_row_count=self.active_row_count,
            unique_key_count=len(self.key_set),
            duplicate_row_count=self.duplicate_row_count,
            empty_slot_count=self.empty_slot_count,
            payload_digests=tuple(self.payload_digests),
            canonical_keys=tuple(sorted(self.key_set)),
        )


@dataclass
class _RuntimeBatch:
    batch_id: str
    policy: ConfirmPolicy
    cutoff_ts: float | None
    created_ts: float
    roll_id: str = ""
    expected_shard_ids: Tuple[str, ...] = ()
    expected_sample_keys: Tuple[CanonicalKey, ...] = ()
    records: Dict[CanonicalKey, FilmZoneObservation] = field(default_factory=dict)
    shards: Dict[str, _ShardAccumulator] = field(default_factory=dict)
    events: List[DeliveryEvent] = field(default_factory=list)
    submission_count: int = 0
    duplicate_total: int = 0
    empty_total: int = 0
    conflict_total: int = 0
    future_total: int = 0
    state: str = BATCH_STATE_OPEN
    confirmed: ConfirmedPrediction | None = None
    provisional: PredictionView | None = None
    provisional_dirty: bool = True
    last_status: ConfirmationStatus | None = None

    def canonical_records(self) -> Tuple[FilmZoneObservation, ...]:
        """Return merged winners in canonical identity order."""
        return tuple(self.records[key] for key in sorted(self.records))


class ShardDeliveryService:
    """Coordinate shard delivery, canonical dedup, confirmation, and replay."""

    def __init__(
        self,
        *,
        computer: BatchPredictionComputer | None = None,
        vault: Any | None = None,
        ledger: DeliveryLedger | None = None,
        ledger_db: str = ":memory:",
        recipe: Any | None = None,
        recipe_version_id: int | None = None,
        start_weights: Any | None = None,
        confirm_policy: ConfirmPolicy | None = None,
        use_guard: bool = True,
        clock: Any = time.time,
    ) -> None:
        self._clock = clock
        self._intake = FilmIntakeService(IntakeConfig(micro_batch_size=8))
        self._global_lock = threading.RLock()
        self._batch_locks_guard = threading.Lock()
        self._batch_locks: Dict[str, threading.Lock] = {}
        self._states: Dict[str, _RuntimeBatch] = {}
        self._ledger = ledger or DeliveryLedger(ledger_db)
        self._owns_ledger = ledger is None
        self._computer = computer or BatchPredictionComputer(vault=vault, use_guard=use_guard)
        self._recipe = recipe
        self._recipe_version_id = recipe_version_id
        self._start_weights = start_weights
        self._default_policy = confirm_policy or ConfirmPolicy()
        if self._default_policy.min_shard_quorum < 1:
            raise ValueError("min_shard_quorum must be >= 1")
        if self._default_policy.min_active_samples < 1:
            raise ValueError("min_active_samples must be >= 1")

    # ------------------------------------------------------------------ #
    # Lifecycle / infrastructure
    # ------------------------------------------------------------------ #

    def close(self) -> None:
        if self._owns_ledger:
            self._ledger.close()

    @property
    def ledger(self) -> DeliveryLedger:
        return self._ledger

    def _batch_lock(self, batch_id: str) -> threading.Lock:
        with self._batch_locks_guard:
            lock = self._batch_locks.get(batch_id)
            if lock is None:
                lock = threading.Lock()
                self._batch_locks[batch_id] = lock
            return lock

    def _now(self, now: float | None) -> float:
        return float(self._clock() if now is None else now)

    def list_batch_ids(self) -> Tuple[str, ...]:
        with self._global_lock:
            live = set(self._states)
        persisted = set(self._ledger.list_batch_ids())
        return tuple(sorted(live | persisted))

    def _add_event(
        self,
        state: _RuntimeBatch,
        *,
        ts: float,
        shard_id: str,
        event_type: str,
        message: str,
        detail: Mapping[str, Any] | None = None,
    ) -> DeliveryEvent:
        event_id = self._ledger.add_event(
            ts=ts, batch_id=state.batch_id, shard_id=shard_id,
            event_type=event_type, message=message, detail=detail or {},
        )
        event = DeliveryEvent(
            event_id=event_id, ts=ts, batch_id=state.batch_id, shard_id=shard_id,
            event_type=event_type, message=message, detail=dict(detail or {}),
        )
        return event

    def _persist_batch(self, state: _RuntimeBatch, now_ts: float) -> None:
        canonical_rows = [self._observation_to_dict(o) for o in state.canonical_records()]
        self._ledger.upsert_batch(
            batch_id=state.batch_id,
            roll_id=state.roll_id,
            state=state.state,
            effective_digest=state.confirmed.effective_digest if state.confirmed else self._current_effective_digest(state),
            cutoff_ts=state.cutoff_ts,
            expected_shard_ids=state.expected_shard_ids,
            policy=self._policy_to_dict(state.policy),
            canonical_rows=canonical_rows,
            unique_sample_count=len(state.records),
            duplicate_total=state.duplicate_total,
            empty_total=state.empty_total,
            conflict_total=state.conflict_total,
            dropped_future_total=state.future_total,
            submission_count=state.submission_count,
            now_ts=now_ts,
            created_ts=state.created_ts,
        )

    @staticmethod
    def _observation_to_dict(obs: FilmZoneObservation) -> Dict[str, Any]:
        return {
            "roll_id": obs.roll_id,
            "zone_id": obs.zone_id,
            "sample_seq": obs.sample_seq,
            "film_thickness_um": obs.film_thickness_um,
            "md_draw_ratio": obs.md_draw_ratio,
            "td_draw_ratio": obs.td_draw_ratio,
            "oven_temp_c": obs.oven_temp_c,
            "dwell_sec": obs.dwell_sec,
            "moisture_ppm": obs.moisture_ppm,
            "observed_shrink_pct": obs.observed_shrink_pct,
            "sample_weight": obs.sample_weight,
            "is_padded": obs.is_padded,
            "event_ts": obs.event_ts,
        }

    @staticmethod
    def _policy_to_dict(policy: ConfirmPolicy) -> Dict[str, Any]:
        return {
            "require_all_expected_shards": policy.require_all_expected_shards,
            "min_shard_quorum": policy.min_shard_quorum,
            "min_active_samples": policy.min_active_samples,
            "deadline_ts": policy.deadline_ts,
            "confirm_after_deadline": policy.confirm_after_deadline,
            "parity_tol": policy.parity_tol,
            "require_clean_reconcile": policy.require_clean_reconcile,
        }

    def _current_effective_digest(self, state: _RuntimeBatch) -> str:
        return compute_effective_digest(state.canonical_records(), cutoff_ts=state.cutoff_ts)

    # ------------------------------------------------------------------ #
    # Confirmation judgement
    # ------------------------------------------------------------------ #

    def evaluate(
        self,
        state: _RuntimeBatch,
        policy: ConfirmPolicy | None = None,
        now: float | None = None,
    ) -> ConfirmationStatus:
        """Pure completeness/timing judgement for a batch state."""
        pol = policy or state.policy
        moment = self._now(now)
        received = tuple(sorted(state.shards.keys()))
        expected = tuple(sorted(set(state.expected_shard_ids)))
        missing = tuple(zid for zid in expected if zid not in state.shards)
        reasons: List[str] = []

        if state.confirmed is not None:
            return ConfirmationStatus(
                batch_id=state.batch_id,
                state=BATCH_STATE_CONFIRMED,
                can_confirm=False,
                reasons=("batch_confirmed_prediction_is_immutable",),
                expected_shard_ids=expected,
                received_shard_ids=received,
                missing_shard_ids=(),
                shard_submission_count=state.submission_count,
                distinct_shard_count=len(state.shards),
                unique_active_count=len(state.records),
                duplicate_collapsed_count=state.duplicate_total,
                empty_ignored_count=state.empty_total,
                conflicting_key_count=state.conflict_total,
                dropped_future_count=state.future_total,
                effective_digest=state.confirmed.effective_digest,
                deadline_ts=pol.deadline_ts,
                now_ts=moment,
            )
        deadline_passed = pol.deadline_ts is not None and moment >= float(pol.deadline_ts)
        if len(state.records) < pol.min_active_samples:
            reasons.append(
                f"insufficient_active_samples:{len(state.records)}<{pol.min_active_samples}"
            )
        if len(state.shards) < pol.min_shard_quorum:
            reasons.append(
                f"shard_quorum_not_met:{len(state.shards)}<{pol.min_shard_quorum}"
            )
        if pol.require_all_expected_shards and missing:
            if deadline_passed and pol.confirm_after_deadline:
                reasons.append(
                    f"deadline_reached_with_missing_shards:{','.join(missing)}"
                )
            else:
                reasons.append(f"missing_expected_shards:{','.join(missing)}")
        if pol.deadline_ts is not None and moment < float(pol.deadline_ts):
            reasons.append("waiting_for_shard_delivery_deadline")

        can_confirm = not any(
            r.startswith(("insufficient_active_samples", "shard_quorum_not_met",
                          "missing_expected_shards", "waiting_for_shard_delivery_deadline"))
            for r in reasons
        )
        # Deadline-with-missing is allowed only when the policy opts in.
        if any(r.startswith("deadline_reached_with_missing_shards") for r in reasons):
            can_confirm = (
                len(state.records) >= pol.min_active_samples
                and len(state.shards) >= pol.min_shard_quorum
            )

        status_state = BATCH_STATE_CONFIRMABLE if can_confirm else BATCH_STATE_OPEN
        return ConfirmationStatus(
            batch_id=state.batch_id,
            state=status_state,
            can_confirm=can_confirm,
            reasons=tuple(reasons),
            expected_shard_ids=expected,
            received_shard_ids=received,
            missing_shard_ids=missing if not (deadline_passed and pol.confirm_after_deadline) else missing,
            shard_submission_count=state.submission_count,
            distinct_shard_count=len(state.shards),
            unique_active_count=len(state.records),
            duplicate_collapsed_count=state.duplicate_total,
            empty_ignored_count=state.empty_total,
            conflicting_key_count=state.conflict_total,
            dropped_future_count=state.future_total,
            effective_digest=self._current_effective_digest(state),
            deadline_ts=pol.deadline_ts,
            now_ts=moment,
        )

    def confirmation_status(
        self, batch_id: str, now: float | None = None
    ) -> ConfirmationStatus:
        """Return the current readiness judgement for a batch."""
        lock = self._batch_lock(batch_id)
        with lock:
            state = self._states.get(str(batch_id))
            if state is None:
                row = self._ledger.get_batch_row(str(batch_id))
                if row is None:
                    raise KeyError(f"unknown delivery batch: {batch_id}")
                raise KeyError(f"delivery batch is not resident in this process: {batch_id}")
            status = self.evaluate(state, now=now)
            state.last_status = status
            return status

    # ------------------------------------------------------------------ #
    # Submission / retransmission
    # ------------------------------------------------------------------ #

    def submit(
        self,
        batch_id: str,
        records: Iterable[FilmZoneObservation | Mapping[str, Any]],
        shard_id: str | None = None,
        *,
        expected_shard_ids: Sequence[str] | None = None,
        expected_sample_keys: Sequence[CanonicalKey] | None = None,
        cutoff_ts: float | None = None,
        policy: ConfirmPolicy | None = None,
        auto_confirm: bool = False,
        now: float | None = None,
    ) -> DeliveryReceipt:
        """Deliver one shard or a full-batch retransmission into a batch."""
        bid = str(batch_id).strip()
        if not bid:
            raise ValueError("batch_id must be a non-empty string")
        moment = self._now(now)

        try:
            parsed = self._intake.parse_stream(records)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid delivery records for batch {bid}: {exc}") from exc

        effective_cutoff = None if cutoff_ts is None else float(cutoff_ts)
        filtered, dropped_future = self._intake.filter_future_window(
            parsed, cutoff_ts=effective_cutoff,
        )
        dedup = deduplicate_observations(filtered, filtered_future_rows=dropped_future)
        submission_digest = self._intake.compute_payload_digest(
            parsed, cutoff_ts=effective_cutoff,
        )

        lock = self._batch_lock(bid)
        with lock:
            state = self._get_or_create_state(
                bid, policy=policy, cutoff_ts=effective_cutoff, now_ts=moment,
            )
            if expected_shard_ids:
                merged_expected = tuple(sorted(set(state.expected_shard_ids) | {str(s) for s in expected_shard_ids}))
                state.expected_shard_ids = merged_expected
            if expected_sample_keys:
                state.expected_sample_keys = tuple(sorted(set(state.expected_sample_keys) | set(expected_sample_keys)))

            sid = str(shard_id).strip() if shard_id is not None and str(shard_id).strip() else (
                f"submission-{state.submission_count + 1:05d}"
            )
            is_known_shard = sid in state.shards
            state.submission_count += 1
            first_submission = state.submission_count == 1

            # ---- merge canonical unique winners into the working set ------
            new_keys: List[CanonicalKey] = []
            conflict_events = 0
            for obs in dedup.unique_records:
                key = reading_identity_key(obs)
                existing = state.records.get(key)
                if existing is None:
                    state.records[key] = obs
                    new_keys.append(key)
                elif existing != obs:
                    # Same canonical identity but different payload content.
                    state.conflict_total += 1
                    conflict_events += 1

            state.duplicate_total += dedup.duplicate_rows
            state.empty_total += dedup.empty_slot_rows
            state.future_total += dedup.filtered_future_rows

            # ---- shard evidence accumulation ----------------------------
            acc = state.shards.get(sid)
            if acc is None:
                acc = _ShardAccumulator(shard_id=sid, first_ts=moment, last_ts=moment)
                state.shards[sid] = acc
            acc.last_ts = moment
            acc.submission_count += 1
            acc.record_count_total += dedup.total_rows
            acc.active_row_count += dedup.active_rows
            acc.duplicate_row_count += dedup.duplicate_rows
            acc.empty_slot_count += dedup.empty_slot_rows
            acc.payload_digests.append(submission_digest)
            if len(acc.payload_digests) > 16:
                # Keep the audit trail bounded for retry storms; the ledger
                # event stream retains per-call digests.
                acc.payload_digests = acc.payload_digests[-16:]
            acc.key_set.update(reading_identity_key(o) for o in dedup.unique_records)

            roll_id = dedup.unique_records[0].roll_id if dedup.unique_records else state.roll_id
            if roll_id and not state.roll_id:
                state.roll_id = roll_id

            # ---- audit events for this delivery -------------------------
            event_ids: List[int] = []
            if first_submission:
                ev = self._add_event(
                    state, ts=moment, shard_id=sid, event_type=EVENT_BATCH_CREATED,
                    message=f"delivery batch {bid} opened by shard {sid}",
                    detail={"expected_shard_ids": list(state.expected_shard_ids),
                            "policy": self._policy_to_dict(state.policy)},
                )
                event_ids.append(ev.event_id)
            ev = self._add_event(
                state, ts=moment, shard_id=sid,
                event_type=EVENT_SHARD_RETRANSMITTED if is_known_shard else EVENT_SHARD_RECEIVED,
                message=(f"shard {sid} retransmitted" if is_known_shard else f"shard {sid} received"),
                detail={
                    "record_count": dedup.total_rows,
                    "active_rows": dedup.active_rows,
                    "unique_count": dedup.unique_count,
                    "new_unique": len(new_keys),
                    "submission_digest": submission_digest,
                },
            )
            event_ids.append(ev.event_id)
            if dedup.duplicate_rows:
                ev = self._add_event(
                    state, ts=moment, shard_id=sid, event_type=EVENT_DUPLICATE_COLLAPSED,
                    message=f"collapsed {dedup.duplicate_rows} duplicate sample row(s)",
                    detail={"duplicate_rows": dedup.duplicate_rows,
                            "exact_duplicate_rows": dedup.exact_duplicate_rows,
                            "duplicate_keys": [list(k) for k in dedup.duplicate_keys[:200]],
                            "duplicate_key_total": len(dedup.duplicate_keys)},
                )
                event_ids.append(ev.event_id)
            if dedup.empty_slot_rows:
                ev = self._add_event(
                    state, ts=moment, shard_id=sid, event_type=EVENT_EMPTY_SLOTS_IGNORED,
                    message=f"ignored {dedup.empty_slot_rows} empty/padded slot(s)",
                    detail={"empty_slot_rows": dedup.empty_slot_rows},
                )
                event_ids.append(ev.event_id)
            if dropped_future:
                ev = self._add_event(
                    state, ts=moment, shard_id=sid, event_type=EVENT_FUTURE_FILTERED,
                    message=f"filtered {dropped_future} future-window observation(s)",
                    detail={"dropped_future": dropped_future, "cutoff_ts": effective_cutoff},
                )
                event_ids.append(ev.event_id)
            if conflict_events:
                ev = self._add_event(
                    state, ts=moment, shard_id=sid, event_type=EVENT_CONTENT_CONFLICT,
                    message=f"{conflict_events} canonical key(s) carried conflicting content",
                    detail={"conflict_keys": [list(k) for k in dedup.conflicting_keys[:200]],
                            "conflict_key_total": dedup.conflicting_key_count},
                )
                event_ids.append(ev.event_id)
            if new_keys:
                ev = self._add_event(
                    state, ts=moment, shard_id=sid, event_type=EVENT_SHARD_MERGED,
                    message=f"merged {len(new_keys)} new canonical reading(s)",
                    detail={"new_keys": [list(k) for k in new_keys[:200]],
                            "new_key_total": len(new_keys)},
                )
                event_ids.append(ev.event_id)

            state.provisional_dirty = True
            status = self.evaluate(state, now=moment)
            state.last_status = status

            # ---- sealed-batch fast path: never rewrite -------------------
            if state.confirmed is not None:
                if new_keys:
                    preview = self._build_view(state, moment)
                    ev = self._add_event(
                        state, ts=moment, shard_id=sid, event_type=EVENT_LATE_AFTER_CONFIRM,
                        message=(
                            f"{len(new_keys)} new reading(s) arrived after confirmation; "
                            "sealed prediction left unchanged"
                        ),
                        detail={"late_new_keys": [list(k) for k in new_keys[:500]],
                                "late_new_key_total": len(new_keys),
                                "sealed_prediction_digest": state.confirmed.prediction_digest,
                                "preview_prediction_digest": preview.prediction_digest},
                    )
                    event_ids.append(ev.event_id)
                    self._persist_batch(state, moment)
                    self._ledger.save_shard_evidence(bid, acc.to_evidence())
                    self._ledger.commit()
                    return DeliveryReceipt(
                        batch_id=bid, shard_id=sid, outcome=OUTCOME_LATE_AFTER_CONFIRM,
                        rewritten=False, record_count=dedup.total_rows,
                        dropped_future_count=dropped_future,
                        empty_slot_count=dedup.empty_slot_rows,
                        duplicate_collapsed_count=dedup.duplicate_rows,
                        conflicting_key_count=dedup.conflicting_key_count,
                        new_unique_count=len(new_keys), total_unique_count=len(state.records),
                        effective_digest=state.confirmed.effective_digest,
                        submission_digest=submission_digest, state=BATCH_STATE_CONFIRMED,
                        confirmation=status, prediction=state.confirmed,
                        late_new_keys=tuple(new_keys), preview=preview,
                        event_ids=tuple(event_ids),
                    )

                ev = self._add_event(
                    state, ts=moment, shard_id=sid, event_type=EVENT_CONFIRMED_REPLAY,
                    message="retransmission matched the confirmed effective batch; returning sealed result",
                    detail={
                        "incoming_effective_digest": status.effective_digest,
                        "sealed_effective_digest": state.confirmed.effective_digest,
                        "prediction_digest": state.confirmed.prediction_digest,
                        "duplicate_rows": dedup.duplicate_rows,
                        "empty_slot_rows": dedup.empty_slot_rows,
                    },
                )
                event_ids.append(ev.event_id)
                # Pure replay: canonical rows are unchanged; refresh scalar audit
                # counters only (avoid rewriting the full row JSON per retry).
                self._ledger.update_batch_counters(
                    bid, state=state.state,
                    effective_digest=state.confirmed.effective_digest,
                    unique_sample_count=len(state.records),
                    duplicate_total=state.duplicate_total, empty_total=state.empty_total,
                    conflict_total=state.conflict_total, dropped_future_total=state.future_total,
                    submission_count=state.submission_count, now_ts=moment,
                )
                self._ledger.save_shard_evidence(bid, acc.to_evidence())
                self._ledger.commit()
                return DeliveryReceipt(
                    batch_id=bid, shard_id=sid, outcome=OUTCOME_CONFIRMED_REPLAY,
                    rewritten=False, record_count=dedup.total_rows,
                    dropped_future_count=dropped_future,
                    empty_slot_count=dedup.empty_slot_rows,
                    duplicate_collapsed_count=dedup.duplicate_rows,
                    conflicting_key_count=dedup.conflicting_key_count,
                    new_unique_count=0, total_unique_count=len(state.records),
                    effective_digest=state.confirmed.effective_digest,
                    submission_digest=submission_digest, state=BATCH_STATE_CONFIRMED,
                    confirmation=status, prediction=state.confirmed,
                    event_ids=tuple(event_ids),
                )

            # ---- open batch: optional auto confirmation ------------------
            if auto_confirm and status.can_confirm:
                prediction = self._seal_locked(
                    state, policy=state.policy, now_ts=moment,
                    reason="auto_confirm_when_policy_satisfied",
                )
                status = self.evaluate(state, now=moment)
                self._ledger.save_shard_evidence(bid, acc.to_evidence())
                self._ledger.commit()
                return DeliveryReceipt(
                    batch_id=bid, shard_id=sid, outcome=OUTCOME_CONFIRMED,
                    rewritten=False, record_count=dedup.total_rows,
                    dropped_future_count=dropped_future,
                    empty_slot_count=dedup.empty_slot_rows,
                    duplicate_collapsed_count=dedup.duplicate_rows,
                    conflicting_key_count=dedup.conflicting_key_count,
                    new_unique_count=len(new_keys), total_unique_count=len(state.records),
                    effective_digest=prediction.effective_digest,
                    submission_digest=submission_digest, state=BATCH_STATE_CONFIRMED,
                    confirmation=status, prediction=prediction,
                    event_ids=tuple(event_ids),
                )

            outcome = OUTCOME_ACCEPTED if first_submission and not is_known_shard else (
                OUTCOME_SHARD_REPLAY if is_known_shard else OUTCOME_MERGED
            )
            self._persist_batch(state, moment)
            self._ledger.save_shard_evidence(bid, acc.to_evidence())
            self._ledger.commit()
            return DeliveryReceipt(
                batch_id=bid, shard_id=sid, outcome=outcome, rewritten=False,
                record_count=dedup.total_rows, dropped_future_count=dropped_future,
                empty_slot_count=dedup.empty_slot_rows,
                duplicate_collapsed_count=dedup.duplicate_rows,
                conflicting_key_count=dedup.conflicting_key_count,
                new_unique_count=len(new_keys), total_unique_count=len(state.records),
                effective_digest=status.effective_digest,
                submission_digest=submission_digest, state=status.state,
                confirmation=status, prediction=None,
                event_ids=tuple(event_ids),
            )

    def _get_or_create_state(
        self,
        batch_id: str,
        *,
        policy: ConfirmPolicy | None,
        cutoff_ts: float | None,
        now_ts: float,
    ) -> _RuntimeBatch:
        with self._global_lock:
            state = self._states.get(batch_id)
            if state is not None:
                # Explicit per-call policy refines the stored policy for this
                # batch; the first declaration is the default otherwise.
                if policy is not None:
                    state.policy = policy
                return state
            resolved_policy = policy or self._default_policy
            state = _RuntimeBatch(
                batch_id=batch_id,
                policy=resolved_policy,
                cutoff_ts=cutoff_ts,
                created_ts=now_ts,
            )
            self._states[batch_id] = state
            return state

    # ------------------------------------------------------------------ #
    # Confirmation sealing
    # ------------------------------------------------------------------ #

    def confirm_batch(
        self,
        batch_id: str,
        *,
        now: float | None = None,
        reason: str = "operator_confirmed",
        policy: ConfirmPolicy | None = None,
    ) -> ConfirmedPrediction:
        """Evaluate readiness and seal the immutable prediction."""
        bid = str(batch_id)
        lock = self._batch_lock(bid)
        with lock:
            state = self._states.get(bid)
            if state is None:
                if self._ledger.get_batch_row(bid) is not None:
                    raise KeyError(f"delivery batch is not resident in this process: {bid}")
                raise KeyError(f"unknown delivery batch: {bid}")
            moment = self._now(now)
            if policy is not None:
                state.policy = policy
            if state.confirmed is not None:
                return state.confirmed
            status = self.evaluate(state, state.policy, moment)
            state.last_status = status
            if not status.can_confirm:
                raise ConfirmationNotReadyError(bid, status)
            prediction = self._seal_locked(state, policy=state.policy, now_ts=moment, reason=reason)
            self._ledger.commit()
            return prediction

    def _seal_locked(
        self,
        state: _RuntimeBatch,
        *,
        policy: ConfirmPolicy,
        now_ts: float,
        reason: str,
    ) -> ConfirmedPrediction:
        records = state.canonical_records()
        if not records:
            status = self.evaluate(state, policy, now_ts)
            raise ConfirmationNotReadyError(state.batch_id, status)

        result = self._computer.compute(
            records,
            batch_id=state.batch_id,
            cutoff_ts=state.cutoff_ts,
            recipe=self._recipe,
            recipe_version_id=self._recipe_version_id,
            start_weights=self._start_weights,
            run_reconcile=False,
        )
        step = result.step
        evidence = (
            f"unique_active_samples={len(records)}",
            f"distinct_shards={len(state.shards)}",
            f"expected_shards={','.join(state.expected_shard_ids) or 'none'}",
            f"received_shards={','.join(sorted(state.shards))}",
            f"duplicates_collapsed={state.duplicate_total}",
            f"empty_slots_ignored={state.empty_total}",
            f"effective_digest={result.effective_digest}",
        )
        prediction = ConfirmedPrediction(
            batch_id=state.batch_id,
            effective_digest=result.effective_digest,
            prediction_digest=result.prediction_digest,
            recipe_version_id=result.recipe_version_id,
            step_index=step.after_weights.step_index,
            bias=step.after_weights.bias,
            coeffs=step.after_weights.coeffs,
            l2_reg=step.after_weights.l2_reg,
            base_lr=step.after_weights.base_lr,
            valid_count=step.valid_count,
            total_weight=step.total_weight,
            weighted_mse=step.weighted_mse,
            rmse=step.weighted_mse ** 0.5 if step.weighted_mse > 0 else 0.0,
            mean_predicted_shrink=result.mean_predicted_shrink,
            canonical_keys=tuple(p.key for p in result.predictions),
            predictions=result.predictions,
            confirmed_ts=now_ts,
            confirmation_reason=reason,
            confirmation_evidence=evidence,
            reconcile_hold=(
                result.reconcile_digest.hold_batch if result.reconcile_digest is not None else False
            ),
            reconcile_digest_hash=(
                result.reconcile_digest.digest_hash if result.reconcile_digest is not None else ""
            ),
        )
        state.confirmed = prediction
        state.state = BATCH_STATE_CONFIRMED
        state.provisional = None
        state.provisional_dirty = False
        # Upsert the batch row first (a first-submission auto-confirm may not
        # have a ledger row yet), then attach the immutable prediction snapshot.
        self._persist_batch(state, now_ts)
        self._ledger.save_confirmed(state.batch_id, prediction)
        self._add_event(
            state, ts=now_ts, shard_id="", event_type=EVENT_CONFIRMED,
            message=f"batch {state.batch_id} confirmed: {reason}",
            detail={
                "reason": reason,
                "prediction_digest": prediction.prediction_digest,
                "effective_digest": prediction.effective_digest,
                "bias": prediction.bias,
                "coeffs": list(prediction.coeffs),
                "valid_count": prediction.valid_count,
                "confirmation_evidence": list(evidence),
            },
        )
        return prediction

    # ------------------------------------------------------------------ #
    # Forecast views and reconciliation
    # ------------------------------------------------------------------ #

    def get_prediction(self, batch_id: str, now: float | None = None) -> PredictionView:
        """Return the sealed forecast, or a fresh provisional forecast."""
        bid = str(batch_id)
        lock = self._batch_lock(bid)
        with lock:
            state = self._states.get(bid)
            if state is None:
                if self._ledger.load_confirmed_prediction(bid) is not None:
                    raise KeyError(
                        f"batch {bid} was confirmed in a previous process; "
                        "open a new service against the ledger to inspect it"
                    )
                raise KeyError(f"unknown delivery batch: {bid}")
            moment = self._now(now)
            if state.confirmed is not None:
                pred = state.confirmed
                return PredictionView(
                    batch_id=bid, status=BATCH_STATE_CONFIRMED,
                    effective_digest=pred.effective_digest,
                    prediction_digest=pred.prediction_digest,
                    recipe_version_id=pred.recipe_version_id,
                    step_index=pred.step_index, bias=pred.bias, coeffs=pred.coeffs,
                    valid_count=pred.valid_count, total_weight=pred.total_weight,
                    weighted_mse=pred.weighted_mse, rmse=pred.rmse,
                    mean_predicted_shrink=pred.mean_predicted_shrink,
                    predictions=pred.predictions,
                    confirmation=self.evaluate(state, now=moment),
                    computed_at=moment,
                )
            return self._build_view(state, moment)

    def _build_view(self, state: _RuntimeBatch, moment: float) -> PredictionView:
        if state.provisional is not None and not state.provisional_dirty:
            return replace(state.provisional, confirmation=self.evaluate(state, now=moment))
        records = state.canonical_records()
        status = self.evaluate(state, now=moment)
        if not records:
            view = PredictionView(
                batch_id=state.batch_id, status=BATCH_STATE_OPEN,
                effective_digest=self._current_effective_digest(state),
                prediction_digest="", recipe_version_id=self._recipe.recipe_version_id if self._recipe else 0,
                step_index=0, bias=self._start_weights.bias if self._start_weights else 0.22,
                coeffs=self._start_weights.coeffs if self._start_weights else (0.0,) * 6,
                valid_count=0, total_weight=0.0, weighted_mse=0.0, rmse=0.0,
                mean_predicted_shrink=0.0, predictions=(), confirmation=status,
                computed_at=moment,
            )
        else:
            result = self._computer.compute(
                records, batch_id=state.batch_id, cutoff_ts=state.cutoff_ts,
                recipe=self._recipe, recipe_version_id=self._recipe_version_id,
                start_weights=self._start_weights, run_reconcile=False,
            )
            step = result.step
            view = PredictionView(
                batch_id=state.batch_id, status=BATCH_STATE_OPEN,
                effective_digest=result.effective_digest,
                prediction_digest=result.prediction_digest,
                recipe_version_id=result.recipe_version_id,
                step_index=step.after_weights.step_index,
                bias=step.after_weights.bias, coeffs=step.after_weights.coeffs,
                valid_count=step.valid_count, total_weight=step.total_weight,
                weighted_mse=step.weighted_mse,
                rmse=(step.weighted_mse ** 0.5 if step.weighted_mse > 0 else 0.0),
                mean_predicted_shrink=result.mean_predicted_shrink,
                predictions=result.predictions, confirmation=status, computed_at=moment,
            )
        state.provisional = view
        state.provisional_dirty = False
        return view

    def get_audit_report(self, batch_id: str, *, recompute: bool = True) -> DeliveryAuditReport:
        """Assemble the full evidence bundle and optionally recompute the basis."""
        bid = str(batch_id)
        lock = self._batch_lock(bid)
        with lock:
            state = self._states.get(bid)
            if state is None:
                row = self._ledger.get_batch_row(bid)
                if row is None:
                    raise KeyError(f"unknown delivery batch: {bid}")
                return self._audit_from_ledger(bid)
            moment = self._clock()
            status = self.evaluate(state, now=moment)

            recomputed_digest_match = True
            weight_diff: float | None = None
            if recompute:
                records = state.canonical_records()
                recomputed_digest = compute_effective_digest(records, cutoff_ts=state.cutoff_ts)
                basis_digest = (
                    state.confirmed.effective_digest if state.confirmed else status.effective_digest
                )
                recomputed_digest_match = recomputed_digest == basis_digest
                if state.confirmed is not None and records:
                    result = self._computer.compute(
                        records, batch_id=f"{bid}-audit", cutoff_ts=state.cutoff_ts,
                        recipe=self._recipe, recipe_version_id=self._recipe_version_id,
                        start_weights=self._start_weights, run_reconcile=False,
                    )
                    weight_diff = max_weight_diff(
                        state.confirmed.bias, state.confirmed.coeffs,
                        result.step.after_weights.bias, result.step.after_weights.coeffs,
                    )
                    if weight_diff > state.policy.parity_tol:
                        recomputed_digest_match = False
                    self._add_event(
                        state, ts=moment, shard_id="", event_type="audit_recomputed",
                        message="audit recomputation compared sealed prediction to canonical rerun",
                        detail={"weight_max_diff": weight_diff,
                                "digest_match": recomputed_digest_match},
                    )
                self._ledger.commit()

            shards = tuple(acc.to_evidence() for acc in sorted(state.shards.values(), key=lambda a: a.shard_id))
            # The SQLite event stream is the authoritative, bounded-memory audit basis.
            events = self._ledger.list_events(bid)
            audit_payload = {
                "batch_id": bid,
                "state": state.state,
                "effective_digest": status.effective_digest,
                "confirmed_digest": state.confirmed.prediction_digest if state.confirmed else None,
                "shards": [
                    {"shard_id": s.shard_id, "submissions": s.submission_count,
                     "keys": s.unique_key_count, "digests": s.payload_digests}
                    for s in shards
                ],
                "events": [(e.event_type, e.shard_id, e.event_id) for e in events],
                "counts": {
                    "unique": len(state.records),
                    "duplicates": state.duplicate_total,
                    "empty": state.empty_total,
                    "conflicts": state.conflict_total,
                    "future": state.future_total,
                },
                "recomputed_digest_match": recomputed_digest_match,
                "recomputed_weight_max_diff": weight_diff,
            }
            audit_digest = hashlib.sha256(
                json.dumps(audit_payload, sort_keys=True, separators=(",", ":"), default=str).encode()
            ).hexdigest()[:24]
            return DeliveryAuditReport(
                batch_id=bid, state=state.state,
                effective_digest=status.effective_digest,
                confirmed=state.confirmed is not None,
                confirmed_prediction_digest=(
                    state.confirmed.prediction_digest if state.confirmed else None
                ),
                recomputed_digest_match=recomputed_digest_match,
                recomputed_weight_max_diff=weight_diff,
                recomputed_parity_tol=state.policy.parity_tol,
                shards=shards, events=events,
                unique_sample_count=len(state.records),
                duplicate_collapsed_total=state.duplicate_total,
                empty_ignored_total=state.empty_total,
                conflicting_key_total=state.conflict_total,
                dropped_future_total=state.future_total,
                expected_shard_ids=status.expected_shard_ids,
                received_shard_ids=status.received_shard_ids,
                missing_shard_ids=status.missing_shard_ids,
                audit_digest=audit_digest,
            )

    def _audit_from_ledger(self, batch_id: str) -> DeliveryAuditReport:
        row = self._ledger.get_batch_row(batch_id)
        if row is None:
            raise KeyError(f"unknown delivery batch: {batch_id}")
        events = self._ledger.list_events(batch_id)
        shards = self._ledger.list_shards(batch_id)
        confirmed = self._ledger.load_confirmed_prediction(batch_id)
        expected = tuple(json.loads(row["expected_shards_json"] or "[]"))
        received = tuple(s.shard_id for s in shards)
        missing = tuple(z for z in expected if z not in received)
        return DeliveryAuditReport(
            batch_id=batch_id, state=str(row["state"]),
            effective_digest=str(row["effective_digest"]),
            confirmed=confirmed is not None,
            confirmed_prediction_digest=confirmed.prediction_digest if confirmed else None,
            recomputed_digest_match=True,
            recomputed_weight_max_diff=None,
            recomputed_parity_tol=ConfirmPolicy().parity_tol,
            shards=shards, events=events,
            unique_sample_count=int(row["unique_sample_count"]),
            duplicate_collapsed_total=int(row["duplicate_collapsed_total"]),
            empty_ignored_total=int(row["empty_ignored_total"]),
            conflicting_key_total=int(row["conflicting_key_total"]),
            dropped_future_total=int(row["dropped_future_total"]),
            expected_shard_ids=expected, received_shard_ids=received,
            missing_shard_ids=missing,
            audit_digest=hashlib.sha256(
                f"{batch_id}|{row['effective_digest']}|{len(events)}".encode()
            ).hexdigest()[:24],
        )

    # ------------------------------------------------------------------ #
    # Convenience
    # ------------------------------------------------------------------ #

    def deliver_complete_batch(
        self,
        batch_id: str,
        records: Iterable[FilmZoneObservation | Mapping[str, Any]],
        *,
        expected_shard_ids: Sequence[str] | None = None,
        cutoff_ts: float | None = None,
        policy: ConfirmPolicy | None = None,
        now: float | None = None,
        confirm: bool = True,
    ) -> DeliveryReceipt:
        """Submit a complete (possibly dirty) batch and optionally seal it."""
        receipt = self.submit(
            batch_id, records, shard_id="full-batch",
            expected_shard_ids=expected_shard_ids, cutoff_ts=cutoff_ts,
            policy=policy, auto_confirm=confirm, now=now,
        )
        if confirm and receipt.prediction is None and receipt.confirmation is not None \
                and receipt.confirmation.can_confirm:
            self.confirm_batch(batch_id, now=now, reason="deliver_complete_batch")
            receipt = self.submit(
                batch_id, records, shard_id="full-batch-replay",
                cutoff_ts=cutoff_ts, now=now,
            )
        return receipt

    def sealed_prediction_dict(self, batch_id: str) -> Dict[str, Any]:
        """Return the sealed prediction as a JSON-ready dict (or raise KeyError)."""
        pred = self._states[batch_id].confirmed if batch_id in self._states else None
        if pred is None:
            pred = self._ledger.load_confirmed_prediction(batch_id)
        if pred is None:
            raise KeyError(f"batch {batch_id} has no confirmed prediction")
        return prediction_to_dict(pred)

    # ------------------------------------------------------------------ #
    # Descriptive method aliases for integrations / terminal probes
    # ------------------------------------------------------------------ #

    def ingest_shard(self, batch_id: str, records: Iterable[FilmZoneObservation | Mapping[str, Any]],
                     shard_id: str | None = None, **kwargs: Any) -> DeliveryReceipt:
        """Alias of :meth:`submit` for shard ingestion vocabulary."""
        return self.submit(batch_id, records, shard_id=shard_id, **kwargs)

    def deliver_shard(self, batch_id: str, records: Iterable[FilmZoneObservation | Mapping[str, Any]],
                      shard_id: str | None = None, **kwargs: Any) -> DeliveryReceipt:
        """Alias of :meth:`submit`."""
        return self.submit(batch_id, records, shard_id=shard_id, **kwargs)

    def retransmit(self, batch_id: str, records: Iterable[FilmZoneObservation | Mapping[str, Any]],
                   shard_id: str | None = None, **kwargs: Any) -> DeliveryReceipt:
        """Alias of :meth:`submit` for retransmission calls."""
        return self.submit(batch_id, records, shard_id=shard_id, **kwargs)

    def confirm(self, batch_id: str, **kwargs: Any) -> ConfirmedPrediction:
        """Alias of :meth:`confirm_batch`."""
        return self.confirm_batch(batch_id, **kwargs)

    def get_status(self, batch_id: str, now: float | None = None) -> ConfirmationStatus:
        """Alias of :meth:`confirmation_status`."""
        return self.confirmation_status(batch_id, now=now)

    def can_confirm(self, batch_id: str, now: float | None = None) -> bool:
        """Return whether the batch currently satisfies its confirmation policy."""
        return self.confirmation_status(batch_id, now=now).can_confirm

    def reconcile(self, batch_id: str, recompute: bool = True) -> DeliveryAuditReport:
        """Alias of :meth:`get_audit_report` (delivery reconciliation basis)."""
        return self.get_audit_report(batch_id, recompute=recompute)

    def predict(self, batch_id: str, now: float | None = None) -> PredictionView:
        """Alias of :meth:`get_prediction` for the shift prediction path."""
        return self.get_prediction(batch_id, now=now)
