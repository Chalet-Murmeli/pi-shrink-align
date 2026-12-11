"""Module shim for ``pi_shrink_align.delivery.service``."""

from pi_shrink_align.shard_delivery.service import (  # noqa: F401
    ShardDeliveryService,
    ShardDeliveryService as DeliveryService,
)

__all__ = ["ShardDeliveryService", "DeliveryService"]
