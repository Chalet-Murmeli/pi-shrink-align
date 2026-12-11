"""Module shim: canonical implementation is ``pi_shrink_align.shard_delivery.service``."""

from pi_shrink_align.shard_delivery.service import (
    ShardDeliveryService,
    ShardDeliveryService as ShardRetransmissionService,
    ShardDeliveryService as RetransmissionCoordinator,
)

__all__ = ["ShardDeliveryService", "ShardRetransmissionService", "RetransmissionCoordinator"]
