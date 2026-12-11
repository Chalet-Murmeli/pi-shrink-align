"""Shard delivery alignment: retransmission dedup, confirmation, and audit.

Public facade for the ninth orchestration subpackage.  The canonical entry point
is :class:`ShardDeliveryService`; several descriptive aliases are exported for
callers that name the capability after retransmission, coordination, or batch
confirmation.
"""

from .contracts import (
    BATCH_STATE_CONFIRMABLE,
    BATCH_STATE_CONFIRMED,
    BATCH_STATE_OPEN,
    ConfirmationNotReadyError,
    ConfirmationStatus,
    ConfirmPolicy,
    ConfirmedPrediction,
    DedupReport,
    DeliveryAuditReport,
    DeliveryEvent,
    DeliveryReceipt,
    ShardDeliveryError,
    OUTCOME_ACCEPTED,
    OUTCOME_CONFIRMED,
    OUTCOME_CONFIRMED_REPLAY,
    OUTCOME_LATE_AFTER_CONFIRM,
    OUTCOME_MERGED,
    OUTCOME_SHARD_REPLAY,
    PredictionView,
    RetransmissionScenarioReport,
    ScenarioCheck,
    ShardEvidence,
)
from .dedup import (
    compute_effective_digest,
    compute_key_set_digest,
    content_blob,
    deduplicate_observations,
    is_effective_reading,
    reading_identity_key,
)
from .engine import BatchPredictionComputer, PredictionComputeResult
from .ledger import DeliveryLedger, prediction_from_dict, prediction_to_dict
from .scenario import (
    build_clean_approval_batch,
    run_retransmission_scenario,
    scenario_report_to_dict,
)
from .serialization import (
    audit_to_dict,
    confirmation_to_dict,
    confirmed_prediction_to_dict,
    prediction_view_to_dict,
    receipt_to_dict,
)
from .service import ShardDeliveryService

# Descriptive aliases for the same coordinator.
ShardRetransmissionService = ShardDeliveryService
ShardDeliveryCoordinator = ShardDeliveryService
DeliveryCoordinator = ShardDeliveryService
BatchConfirmationService = ShardDeliveryService
RetransmissionCoordinator = ShardDeliveryService
DeliveryService = ShardDeliveryService
ShardConfirmationService = ShardDeliveryService
DeliveryConfirmationService = ShardDeliveryService
RetransmissionHandler = ShardDeliveryService

# Scenario entry-point aliases.
run_delivery_scenario = run_retransmission_scenario
run_delivery_replay = run_retransmission_scenario
run_shard_retransmission_replay = run_retransmission_scenario

# Backwards/descriptive aliases for the pure dedup entry point.
dedupe_observations = deduplicate_observations
deduplicate_records = deduplicate_observations
canonical_reading_key = reading_identity_key
compute_batch_effective_digest = compute_effective_digest

__all__ = [
    # service / engine
    "ShardDeliveryService",
    "ShardRetransmissionService",
    "ShardDeliveryCoordinator",
    "DeliveryCoordinator",
    "BatchConfirmationService",
    "RetransmissionCoordinator",
    "DeliveryService",
    "BatchPredictionComputer",
    "PredictionComputeResult",
    "DeliveryLedger",
    # policy / status / records
    "ConfirmPolicy",
    "ConfirmationStatus",
    "ConfirmationNotReadyError",
    "ShardDeliveryError",
    "ConfirmedPrediction",
    "PredictionView",
    "DeliveryReceipt",
    "DeliveryAuditReport",
    "DeliveryEvent",
    "ShardEvidence",
    "DedupReport",
    "ScenarioCheck",
    "RetransmissionScenarioReport",
    # constants
    "BATCH_STATE_OPEN",
    "BATCH_STATE_CONFIRMABLE",
    "BATCH_STATE_CONFIRMED",
    "OUTCOME_ACCEPTED",
    "OUTCOME_MERGED",
    "OUTCOME_SHARD_REPLAY",
    "OUTCOME_CONFIRMED",
    "OUTCOME_CONFIRMED_REPLAY",
    "OUTCOME_LATE_AFTER_CONFIRM",
    # pure helpers
    "deduplicate_observations",
    "dedupe_observations",
    "deduplicate_records",
    "reading_identity_key",
    "canonical_reading_key",
    "is_effective_reading",
    "content_blob",
    "compute_effective_digest",
    "compute_batch_effective_digest",
    "compute_key_set_digest",
    # ledger serialization
    "prediction_to_dict",
    "prediction_from_dict",
    # dict serialization
    "receipt_to_dict",
    "confirmation_to_dict",
    "prediction_view_to_dict",
    "confirmed_prediction_to_dict",
    "audit_to_dict",
    # scenario
    "run_retransmission_scenario",
    "run_delivery_scenario",
    "run_delivery_replay",
    "run_shard_retransmission_replay",
    "build_clean_approval_batch",
    "scenario_report_to_dict",
    # additional coordinator aliases
    "ShardConfirmationService",
    "DeliveryConfirmationService",
    "RetransmissionHandler",
]
