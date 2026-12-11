"""Contracts for shard retransmission alignment and batch confirmation lifecycle.

The domain story (PI thin-film approval reporting) requires:

* retransmissions that only add padded/empty slots keep the same batch identity;
* out-of-order shards carrying duplicate samples collapse to one canonical reading
  per ``(roll_id, zone_id, sample_seq, round(event_ts, 6))`` identity;
* a batch moves ``open -> confirmable -> confirmed`` only when the configured
  completeness policy is satisfied;
* once confirmed the prediction snapshot is immutable -- later retransmissions are
  returned as the original result and only recorded as audit evidence;
* every state transition leaves queryable reconciliation evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Tuple

from pi_shrink_align.film_intake.contracts import FilmZoneObservation

# Lifecycle states.
BATCH_STATE_OPEN = "open"
BATCH_STATE_CONFIRMABLE = "confirmable"
BATCH_STATE_CONFIRMED = "confirmed"

# Submit outcomes.
OUTCOME_ACCEPTED = "accepted"  # first submission for a batch
OUTCOME_MERGED = "merged"  # additional unique readings merged while open
OUTCOME_SHARD_REPLAY = "shard_replayed"  # known shard id re-delivered while open
OUTCOME_CONFIRMED = "confirmed"  # this submission sealed the batch (auto confirm)
OUTCOME_CONFIRMED_REPLAY = "confirmed_replay"  # retransmit of a sealed batch
OUTCOME_LATE_AFTER_CONFIRM = "late_after_confirm"  # new keys after sealing

# Audit event types.
EVENT_BATCH_CREATED = "batch_created"
EVENT_SHARD_RECEIVED = "shard_received"
EVENT_SHARD_RETRANSMITTED = "shard_retransmitted"
EVENT_DUPLICATE_COLLAPSED = "duplicate_samples_collapsed"
EVENT_EMPTY_SLOTS_IGNORED = "empty_slots_ignored"
EVENT_FUTURE_FILTERED = "future_window_filtered"
EVENT_CONTENT_CONFLICT = "sample_content_conflict"
EVENT_SHARD_MERGED = "shard_merged"
EVENT_CONFIRMED = "batch_confirmed"
EVENT_CONFIRMED_REPLAY = "confirmed_prediction_replayed"
EVENT_LATE_AFTER_CONFIRM = "late_shard_after_confirm"
EVENT_AUDIT_RECOMPUTED = "audit_recomputed"


class ShardDeliveryError(RuntimeError):
    """Base class for shard delivery coordination failures."""


class ConfirmationNotReadyError(ShardDeliveryError):
    """Raised when a batch cannot be confirmed under its completeness policy."""

    def __init__(self, batch_id: str, status: "ConfirmationStatus") -> None:
        self.batch_id = batch_id
        self.status = status
        reasons = "; ".join(status.reasons) or "completeness policy not satisfied"
        super().__init__(f"batch {batch_id} is not ready for confirmation: {reasons}")


@dataclass(frozen=True)
class ConfirmPolicy:
    """Completeness / timing policy deciding when a batch may be confirmed."""

    #: Every declared expected shard id must have been received before sealing
    #: (unless the deadline has passed and ``confirm_after_deadline`` allows it).
    require_all_expected_shards: bool = True
    #: Minimum number of distinct received shard ids (manifest-independent quorum).
    min_shard_quorum: int = 1
    #: Minimum number of canonical active unique readings in the merged batch.
    min_active_samples: int = 1
    #: Optional wall-clock deadline (epoch seconds). A late missing shard gets
    #: every chance up to this instant; after it, a quorum batch may be sealed.
    deadline_ts: float | None = None
    #: Allow confirmation after ``deadline_ts`` even with missing expected shards.
    confirm_after_deadline: bool = True
    #: Numerical parity tolerance used by audit recomputation.
    parity_tol: float = 1e-11
    #: If True, a reconciliation hold forbids confirmation.
    require_clean_reconcile: bool = False


@dataclass(frozen=True)
class DedupReport:
    """Result of canonical identity deduplication over one delivery payload."""

    total_rows: int
    filtered_future_rows: int
    empty_slot_rows: int
    active_rows: int
    unique_count: int
    #: Extra active rows collapsed onto an existing canonical identity.
    duplicate_rows: int
    #: Collapsed copies whose full content exactly matches the chosen winner.
    exact_duplicate_rows: int
    #: Canonical keys that had conflicting payload content across copies.
    conflicting_key_count: int
    duplicate_keys: Tuple[Tuple[str, str, int, float], ...] = ()
    conflicting_keys: Tuple[Tuple[str, str, int, float], ...] = ()
    #: Deterministic winners sorted by canonical key.
    unique_records: Tuple[FilmZoneObservation, ...] = ()


@dataclass(frozen=True)
class ConfirmationStatus:
    """Observable readiness judgement for one delivery batch."""

    batch_id: str
    state: str
    can_confirm: bool
    reasons: Tuple[str, ...]
    expected_shard_ids: Tuple[str, ...]
    received_shard_ids: Tuple[str, ...]
    missing_shard_ids: Tuple[str, ...]
    shard_submission_count: int
    distinct_shard_count: int
    unique_active_count: int
    duplicate_collapsed_count: int
    empty_ignored_count: int
    conflicting_key_count: int
    dropped_future_count: int
    effective_digest: str
    deadline_ts: float | None
    now_ts: float


@dataclass(frozen=True)
class SamplePrediction:
    """Per-sample shrinkage prediction carried in a sealed batch forecast."""

    key: Tuple[str, str, int, float]
    zone_id: str
    sample_seq: int
    predicted_shrink_pct: float
    observed_shrink_pct: float
    residual: float
    effective_weight: float


@dataclass(frozen=True)
class ConfirmedPrediction:
    """Immutable forecast snapshot sealed for a delivery batch."""

    batch_id: str
    effective_digest: str
    prediction_digest: str
    recipe_version_id: int
    step_index: int
    bias: float
    coeffs: Tuple[float, ...]
    l2_reg: float
    base_lr: float
    valid_count: int
    total_weight: float
    weighted_mse: float
    rmse: float
    mean_predicted_shrink: float
    canonical_keys: Tuple[Tuple[str, str, int, float], ...]
    predictions: Tuple[SamplePrediction, ...] = ()
    confirmed_ts: float = 0.0
    confirmation_reason: str = ""
    confirmation_evidence: Tuple[str, ...] = ()
    reconcile_hold: bool = False
    reconcile_digest_hash: str = ""
    #: Populated by audit recomputation when a reference run is available.
    reference_max_weight_diff: float | None = None


@dataclass(frozen=True)
class PredictionView:
    """Current (provisional or sealed) forecast for the shift crew."""

    batch_id: str
    status: str  # "provisional" | "confirmed"
    effective_digest: str
    prediction_digest: str
    recipe_version_id: int
    step_index: int
    bias: float
    coeffs: Tuple[float, ...]
    valid_count: int
    total_weight: float
    weighted_mse: float
    rmse: float
    mean_predicted_shrink: float
    predictions: Tuple[SamplePrediction, ...]
    confirmation: ConfirmationStatus | None
    computed_at: float


@dataclass(frozen=True)
class ShardEvidence:
    """Accumulated audit evidence for one logical shard id within a batch."""

    shard_id: str
    first_received_ts: float
    last_received_ts: float
    submission_count: int
    record_count_total: int
    active_row_count: int
    unique_key_count: int
    duplicate_row_count: int
    empty_slot_count: int
    payload_digests: Tuple[str, ...]
    canonical_keys: Tuple[Tuple[str, str, int, float], ...]


@dataclass(frozen=True)
class DeliveryEvent:
    """One immutable audit-trail event attached to a delivery batch."""

    event_id: int
    ts: float
    batch_id: str
    shard_id: str
    event_type: str
    message: str
    detail: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DeliveryReceipt:
    """Result of one shard/retransmission submission."""

    batch_id: str
    shard_id: str
    outcome: str
    rewritten: bool
    record_count: int
    dropped_future_count: int
    empty_slot_count: int
    duplicate_collapsed_count: int
    conflicting_key_count: int
    new_unique_count: int
    total_unique_count: int
    effective_digest: str
    submission_digest: str
    state: str
    confirmation: ConfirmationStatus | None
    prediction: ConfirmedPrediction | None
    late_new_keys: Tuple[Tuple[str, str, int, float], ...] = ()
    preview: PredictionView | None = None
    event_ids: Tuple[int, ...] = ()


@dataclass(frozen=True)
class DeliveryAuditReport:
    """Reconciliation bundle proving how a batch prediction was derived."""

    batch_id: str
    state: str
    effective_digest: str
    confirmed: bool
    confirmed_prediction_digest: str | None
    recomputed_digest_match: bool
    recomputed_weight_max_diff: float | None
    recomputed_parity_tol: float
    shards: Tuple[ShardEvidence, ...]
    events: Tuple[DeliveryEvent, ...]
    unique_sample_count: int
    duplicate_collapsed_total: int
    empty_ignored_total: int
    conflicting_key_total: int
    dropped_future_total: int
    expected_shard_ids: Tuple[str, ...]
    received_shard_ids: Tuple[str, ...]
    missing_shard_ids: Tuple[str, ...]
    audit_digest: str


@dataclass(frozen=True)
class ScenarioCheck:
    """One asserted acceptance criterion of the end-to-end retransmission scenario."""

    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class RetransmissionScenarioReport:
    """Outcome of the narrative end-to-end shard retransmission acceptance replay."""

    passed: bool
    checks: Tuple[ScenarioCheck, ...]
    batch_id: str
    clean_sample_count: int
    expected_shard_ids: Tuple[str, ...]
    delivery_order: Tuple[str, ...]
    late_shard_id: str
    confirmed: bool
    confirmation_reason: str
    clean_effective_digest: str
    confirmed_effective_digest: str
    confirmed_prediction_digest: str
    clean_prediction_digest: str
    clean_max_weight_diff: float
    clean_max_prediction_diff: float
    unique_after_merge: int
    duplicate_rows_collapsed: int
    empty_slots_ignored: int
    concurrent_workers: int
    concurrent_calls: int
    concurrent_failures: int
    concurrent_elapsed_sec: float
    concurrent_calls_per_sec: float
    concurrent_peak_memory_kib: float
    concurrent_all_same_prediction: bool
    audit_recomputed_match: bool
    audit_weight_max_diff: float | None
    event_counts: Mapping[str, int]
