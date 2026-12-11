"""Compatibility alias package for shard retransmission alignment.

The canonical implementation lives in :mod:`pi_shrink_align.shard_delivery`;
this package re-exports its public surface so integrations written against the
"shard retransmission" naming keep working.
"""

from pi_shrink_align.shard_delivery import *  # noqa: F401,F403
from pi_shrink_align.shard_delivery import (  # noqa: F401
    BatchPredictionComputer,
    ConfirmationNotReadyError,
    ConfirmationStatus,
    ConfirmPolicy,
    ConfirmedPrediction,
    DeliveryAuditReport,
    DeliveryLedger,
    DeliveryReceipt,
    RetransmissionScenarioReport,
    ShardDeliveryError,
    ShardDeliveryService,
    ShardRetransmissionService,
    audit_to_dict,
    deduplicate_observations,
    receipt_to_dict,
    run_retransmission_scenario,
)

__all__ = [
    "ShardDeliveryService",
    "ShardRetransmissionService",
    "BatchPredictionComputer",
    "ConfirmPolicy",
    "ConfirmationStatus",
    "ConfirmationNotReadyError",
    "ShardDeliveryError",
    "ConfirmedPrediction",
    "DeliveryReceipt",
    "DeliveryAuditReport",
    "DeliveryLedger",
    "deduplicate_observations",
    "receipt_to_dict",
    "audit_to_dict",
    "run_retransmission_scenario",
    "RetransmissionScenarioReport",
]
