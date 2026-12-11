"""Contracts for pre/post-batch numeric parity verification and drift metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class ReconcilePolicy:
    """Numerical parity and drift thresholds governing anomalous batch hold."""

    parity_tol: float = 1e-11
    max_rmse_spike_ratio: float = 1.75
    max_weight_l2_delta: float = 1.5
    max_padding_ratio: float = 0.95
    hold_on_all_zones_quarantined: bool = True


@dataclass(frozen=True)
class ReconciliationDigest:
    """Observable pre/post-batch parity, drift, and hold decision record."""

    batch_id: str
    recipe_version_id: int
    step_before: int
    step_after: int
    valid_count: int
    masked_count: int
    padding_ratio: float
    pre_rmse: float
    post_rmse: float
    rmse_delta: float
    weight_l2_delta: float
    max_grad_component: float
    parity_max_weight_diff: float
    parity_max_grad_diff: float
    parity_loss_diff: float
    quarantined_zone_count: int
    hold_batch: bool
    hold_reasons: Tuple[str, ...]
    digest_hash: str
