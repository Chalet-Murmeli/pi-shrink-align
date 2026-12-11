"""Film intake subpackage for roll/zone micro-batch slicing and window gating."""

from .contracts import (
    FEATURE_NAMES,
    FilmZoneObservation,
    IntakeBatchReport,
    IntakeConfig,
    MicroBatchSlice,
    ZoneShard,
)
from .service import (
    FilmIntakeService,
    build_padded_slot,
    canonical_observation_key,
    parse_observation_record,
)

__all__ = [
    "FEATURE_NAMES",
    "FilmIntakeService",
    "FilmZoneObservation",
    "IntakeBatchReport",
    "IntakeConfig",
    "MicroBatchSlice",
    "ZoneShard",
    "build_padded_slot",
    "canonical_observation_key",
    "parse_observation_record",
]
