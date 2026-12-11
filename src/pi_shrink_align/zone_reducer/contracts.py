"""Contracts for deterministic multi-zone shard reduction and sufficient statistics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class ZoneNumericSummary:
    """Aggregated error and validity metrics for a single polyimide oven zone."""

    zone_id: str
    valid_count: int
    masked_count: int
    total_weight: float
    weighted_mse: float
    rmse: float
    mean_residual: float
    max_abs_residual: float
    valid_ratio: float


@dataclass(frozen=True)
class ShardSufficientStats:
    """High-precision additive sufficient statistics for one shard or micro-batch."""

    shard_id: str
    valid_count: int
    masked_count: int
    total_weight_dec: str
    weighted_grad_bias_dec: str
    weighted_grad_coeffs_dec: Tuple[str, ...]
    weighted_sq_error_dec: str
    weighted_residual_sum_dec: str
    weighted_target_sum_dec: str
    max_abs_residual: float
    zone_ids: Tuple[str, ...]


@dataclass(frozen=True)
class ReducedBatchSummary:
    """Deterministic reduction result across all shards and oven zones."""

    valid_count: int
    masked_count: int
    total_weight: float
    weighted_mse: float
    rmse: float
    mean_grad_bias: float
    mean_grad_coeffs: Tuple[float, ...]
    merged_stats: ShardSufficientStats
    zone_summaries: Tuple[ZoneNumericSummary, ...]
    canonical_digest: str
