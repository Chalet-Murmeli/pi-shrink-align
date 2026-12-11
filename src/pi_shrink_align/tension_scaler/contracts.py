"""Contracts for shift-invariant feature scaling and sentinel-masked records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class FeatureMomentStats:
    """Weighted location and spread statistics for a single film process feature."""

    feature_name: str
    mean: float
    std: float
    anchor_shift: float
    valid_count: int
    total_weight: float
    is_constant: bool


@dataclass(frozen=True)
class ScalerFitSummary:
    """Summary of a fitted scaling recipe across all six polyimide film features."""

    recipe_version_id: int | None
    recipe_name: str
    moments: Tuple[FeatureMomentStats, ...]
    valid_records: int
    excluded_padded_records: int
    excluded_sentinel_records: int
    constant_features: Tuple[str, ...]


@dataclass(frozen=True)
class ScaledFilmRecord:
    """Scaled observation carrying canonical ordering key and explicit validity mask."""

    roll_id: str
    zone_id: str
    sample_seq: int
    event_ts: float
    canonical_key: Tuple[str, str, int, float]
    scaled_features: Tuple[float, ...]
    observed_shrink_pct: float
    effective_weight: float
    valid_mask: bool
    exclusion_reason: str = ""
    recipe_version_id: int = 0


@dataclass(frozen=True)
class ScaledBatchBundle:
    """Collection of scaled film records bound to a single pinned recipe version."""

    recipe_version_id: int
    recipe_name: str
    records: Tuple[ScaledFilmRecord, ...]
    valid_count: int
    padded_count: int
    sentinel_count: int
    total_effective_weight: float
    constant_feature_flags: Tuple[bool, ...]
