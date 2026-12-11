"""Compatibility alias package for batch confirmation lifecycle handling.

The canonical implementation lives in :mod:`pi_shrink_align.shard_delivery`;
this package re-exports its public surface for callers that name the capability
after batch confirmation.
"""

from pi_shrink_align.shard_delivery import *  # noqa: F401,F403
from pi_shrink_align.shard_delivery import (  # noqa: F401
    BatchConfirmationService,
    BatchPredictionComputer,
    ConfirmationNotReadyError,
    ConfirmationStatus,
    ConfirmPolicy,
    ConfirmedPrediction,
    DeliveryAuditReport,
    DeliveryReceipt,
    PredictionView,
    ShardDeliveryService,
    audit_to_dict,
    confirmation_to_dict,
    prediction_view_to_dict,
    receipt_to_dict,
    run_retransmission_scenario,
)

__all__ = [
    "ShardDeliveryService",
    "BatchConfirmationService",
    "BatchPredictionComputer",
    "ConfirmPolicy",
    "ConfirmationStatus",
    "ConfirmationNotReadyError",
    "ConfirmedPrediction",
    "PredictionView",
    "DeliveryReceipt",
    "DeliveryAuditReport",
    "receipt_to_dict",
    "confirmation_to_dict",
    "prediction_view_to_dict",
    "audit_to_dict",
    "run_retransmission_scenario",
]
