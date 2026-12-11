"""Contracts for regularized linear thermal shrinkage weights and updates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class UpdaterConfig:
    """Hyperparameters for L2-regularized gradient updates and stability clipping."""

    l2_reg: float = 1e-3
    base_lr: float = 0.05
    lr_decay: float = 0.02
    max_grad_norm: float = 2.5
    min_lr_floor: float = 1e-4
    feature_dim: int = 6


@dataclass(frozen=True)
class ShrinkageModelWeights:
    """Immutable snapshot of polyimide thermal shrinkage linear model parameters."""

    bias: float
    coeffs: Tuple[float, ...]
    step_index: int
    recipe_version_id: int
    l2_reg: float = 1e-3
    base_lr: float = 0.05


@dataclass(frozen=True)
class WeightStepResult:
    """Detailed outcome of one micro-batch or accumulated parameter update."""

    before_weights: ShrinkageModelWeights
    after_weights: ShrinkageModelWeights
    updated: bool
    effective_lr: float
    raw_grad_bias: float
    raw_grad_coeffs: Tuple[float, ...]
    clipped_grad_bias: float
    clipped_grad_coeffs: Tuple[float, ...]
    raw_grad_norm: float
    was_clipped: bool
    valid_count: int
    total_weight: float
    weighted_mse: float
    weight_l2_delta: float
