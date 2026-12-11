"""Alias package for the retransmission-alignment capability.

Canonical implementation: :mod:`pi_shrink_align.shard_delivery`.
"""

from pi_shrink_align.shard_delivery import *  # noqa: F401,F403
from pi_shrink_align.shard_delivery import (  # noqa: F401
    ConfirmationNotReadyError,
    ConfirmationStatus,
    ConfirmPolicy,
    ConfirmedPrediction,
    DeliveryReceipt,
    ShardDeliveryService,
    ShardDeliveryService as RetransmissionService,
    ShardDeliveryService as RetransmissionCoordinator,
    deduplicate_observations,
    run_retransmission_scenario,
)

__all__ = [
    "ShardDeliveryService",
    "RetransmissionService",
    "RetransmissionCoordinator",
    "ConfirmPolicy",
    "ConfirmationStatus",
    "ConfirmationNotReadyError",
    "ConfirmedPrediction",
    "DeliveryReceipt",
    "deduplicate_observations",
    "run_retransmission_scenario",
]
