"""Shrink updater subpackage for micro-batch gradient accumulation and weight steps."""

from .contracts import (
    ShrinkageModelWeights,
    UpdaterConfig,
    WeightStepResult,
)
from .service import GradientAccumulator, ShrinkUpdaterService

__all__ = [
    "GradientAccumulator",
    "ShrinkUpdaterService",
    "ShrinkageModelWeights",
    "UpdaterConfig",
    "WeightStepResult",
]
