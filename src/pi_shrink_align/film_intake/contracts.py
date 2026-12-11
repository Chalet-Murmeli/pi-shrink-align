"""Data contracts for polyimide film roll and oven-zone intake."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

FEATURE_NAMES: Tuple[str, ...] = (
    "film_thickness_um",
    "md_draw_ratio",
    "td_draw_ratio",
    "oven_temp_c",
    "dwell_sec",
    "moisture_ppm",
)


@dataclass(frozen=True)
class FilmZoneObservation:
    """Single sensor observation from a polyimide stretching oven zone."""

    roll_id: str
    zone_id: str
    sample_seq: int
    film_thickness_um: float
    md_draw_ratio: float
    td_draw_ratio: float
    oven_temp_c: float
    dwell_sec: float
    moisture_ppm: float
    observed_shrink_pct: float
    sample_weight: float = 1.0
    is_padded: bool = False
    event_ts: float = 0.0

    def feature_tuple(self) -> Tuple[float, ...]:
        """Return ordered numeric features matching FEATURE_NAMES."""
        return (
            self.film_thickness_um,
            self.md_draw_ratio,
            self.td_draw_ratio,
            self.oven_temp_c,
            self.dwell_sec,
            self.moisture_ppm,
        )


@dataclass(frozen=True)
class IntakeConfig:
    """Configuration governing future-window cutoff and micro-batch padding."""

    cutoff_ts: float | None = None
    micro_batch_size: int = 8
    fixed_width: int | None = None
    pad_filler_value: float = -999.0
    drop_non_positive_weight: bool = False


@dataclass(frozen=True)
class MicroBatchSlice:
    """Fixed- or variable-width slice of observations with explicit mask flags."""

    slice_index: int
    observations: Tuple[FilmZoneObservation, ...]
    active_mask: Tuple[bool, ...]
    active_count: int
    padded_count: int


@dataclass(frozen=True)
class ZoneShard:
    """Partition of observations belonging to a single oven zone."""

    zone_id: str
    observations: Tuple[FilmZoneObservation, ...]
    active_count: int
    padded_count: int


@dataclass(frozen=True)
class IntakeBatchReport:
    """Summary emitted after filtering, masking, and slicing a raw stream."""

    accepted: Tuple[FilmZoneObservation, ...]
    slices: Tuple[MicroBatchSlice, ...]
    shards: Tuple[ZoneShard, ...]
    total_input: int
    dropped_future_count: int
    active_count: int
    padded_count: int
    masked_zero_weight_count: int
    cutoff_ts: float | None = None
    warnings: Tuple[str, ...] = field(default_factory=tuple)
