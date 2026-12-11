"""Contracts for polyimide oven-zone deviation gating and quarantine arbitration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Tuple


@dataclass(frozen=True)
class WebGuardPolicy:
    """Safety thresholds governing cross-zone down-weighting and quarantine."""

    max_zone_rmse_pct: float = 0.45
    quarantine_rmse_pct: float = 0.90
    max_mad_zscore: float = 4.5
    min_valid_ratio: float = 0.25
    downweight_floor: float = 0.20
    quarantine_weight_zero: bool = True


@dataclass(frozen=True)
class ZoneGuardVerdict:
    """Per-zone arbitration decision with reliability multiplier and reason."""

    zone_id: str
    roll_id: str
    status: str  # "healthy" | "downweighted" | "quarantined"
    reliability_weight: float
    zone_rmse: float
    deviation_zscore: float
    valid_ratio: float
    reason: str = ""


@dataclass(frozen=True)
class QuarantineDecision:
    """Structured oven-zone quarantine entry ready for vault persistence."""

    roll_id: str
    zone_id: str
    reason: str
    metric_value: float
    threshold: float


@dataclass(frozen=True)
class WebGuardReport:
    """Batch-level arbitration summary across all observed polyimide oven zones."""

    verdicts: Tuple[ZoneGuardVerdict, ...]
    zone_multipliers: Mapping[str, float]
    quarantines: Tuple[QuarantineDecision, ...]
    median_zone_rmse: float
    mad_zone_rmse: float
    healthy_zone_count: int
    downweighted_zone_count: int
    quarantined_zone_count: int
    all_zones_quarantined: bool
