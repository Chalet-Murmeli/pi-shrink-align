"""Module shim for ``pi_shrink_align.retransmission.service``."""

from pi_shrink_align.shard_delivery.service import (  # noqa: F401
    ShardDeliveryService,
    ShardDeliveryService as RetransmissionService,
)

__all__ = ["ShardDeliveryService", "RetransmissionService"]
