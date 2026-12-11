"""Zone reducer subpackage for canonical deterministic multi-zone shard aggregation."""

from .contracts import (
    ReducedBatchSummary,
    ShardSufficientStats,
    ZoneNumericSummary,
)
from .service import ZoneReducerService

__all__ = [
    "ReducedBatchSummary",
    "ShardSufficientStats",
    "ZoneNumericSummary",
    "ZoneReducerService",
]
