"""Micro-batch gradient accumulation, L2 regularization, clipping, and LR decay."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import List, Mapping, Sequence, Tuple

from pi_shrink_align.tension_scaler.contracts import ScaledFilmRecord
from pi_shrink_align.web_guard.contracts import WebGuardReport
from pi_shrink_align.zone_reducer.contracts import ShardSufficientStats
from pi_shrink_align.zone_reducer.service import ZoneReducerService

from .contracts import (
    ShrinkageModelWeights,
    UpdaterConfig,
    WeightStepResult,
)

_DECIMAL_PRECISION = 34


def _dec(value: float) -> Decimal:
    return Decimal.from_float(float(value))


class GradientAccumulator:
    """Accumulates ShardSufficientStats across micro-batches before a single step."""

    def __init__(self, reducer: ZoneReducerService | None = None, feature_dim: int = 6) -> None:
        self._reducer = reducer or ZoneReducerService(feature_dim=feature_dim)
        self._shards: List[ShardSufficientStats] = []

    @property
    def micro_batch_count(self) -> int:
        return len(self._shards)

    def add_shard_stats(self, stats: ShardSufficientStats) -> None:
        """Append pre-reduced shard sufficient statistics to the accumulator."""
        self._shards.append(stats)

    def accumulate_records(
        self,
        records: Sequence[ScaledFilmRecord],
        weights: ShrinkageModelWeights,
        zone_multipliers: Mapping[str, float] | None = None,
        shard_id: str | None = None,
    ) -> ShardSufficientStats:
        """Reduce one micro-batch of scaled records and store its sufficient stats."""
        sid = shard_id or f"micro-{len(self._shards):05d}"
        stats = self._reducer.reduce_shard(
            records=records,
            bias=weights.bias,
            coeffs=weights.coeffs,
            shard_id=sid,
            zone_multipliers=zone_multipliers,
        )
        self._shards.append(stats)
        return stats

    def merge(self) -> ShardSufficientStats:
        """Merge all accumulated micro-batch statistics deterministically."""
        return self._reducer.merge_shards(self._shards, merged_id="accumulated")

    def reset(self) -> None:
        """Clear accumulated shards after applying or discarding a step."""
        self._shards.clear()


class ShrinkUpdaterService:
    """Applies regularized, norm-clipped, decayed gradient steps to shrinkage weights."""

    def __init__(
        self,
        config: UpdaterConfig | None = None,
        reducer: ZoneReducerService | None = None,
    ) -> None:
        self._config = config or UpdaterConfig()
        if self._config.base_lr <= 0.0:
            raise ValueError("base_lr must be positive")
        if self._config.l2_reg < 0.0:
            raise ValueError("l2_reg must be non-negative")
        if self._config.max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be positive")
        if self._config.lr_decay < 0.0:
            raise ValueError("lr_decay must be non-negative")
        self._reducer = reducer or ZoneReducerService(feature_dim=self._config.feature_dim)

    @property
    def config(self) -> UpdaterConfig:
        return self._config

    def compute_effective_lr(self, step_index: int, base_lr: float | None = None) -> float:
        """Compute inverse-time decayed learning rate bounded by min_lr_floor."""
        lr0 = self._config.base_lr if base_lr is None else float(base_lr)
        step = max(0, int(step_index))
        with localcontext() as ctx:
            ctx.prec = _DECIMAL_PRECISION
            lr_d = _dec(lr0) / (Decimal(1) + _dec(self._config.lr_decay) * Decimal(step))
            lr_f = float(lr_d)
        return max(self._config.min_lr_floor, lr_f)

    def apply_sufficient_stats(
        self,
        weights: ShrinkageModelWeights,
        stats: ShardSufficientStats,
    ) -> WeightStepResult:
        """Compute one deterministic parameter step from merged sufficient statistics."""
        dim = self._config.feature_dim
        if len(weights.coeffs) != dim:
            raise ValueError(f"expected {dim} weight coefficients, got {len(weights.coeffs)}")

        summary = self._reducer.summarize_stats(stats)
        effective_lr = self.compute_effective_lr(weights.step_index, base_lr=weights.base_lr)
        if summary.total_weight <= 0.0 or summary.valid_count == 0:
            return WeightStepResult(
                before_weights=weights,
                after_weights=weights,
                updated=False,
                effective_lr=effective_lr,
                raw_grad_bias=0.0,
                raw_grad_coeffs=(0.0,) * dim,
                clipped_grad_bias=0.0,
                clipped_grad_coeffs=(0.0,) * dim,
                raw_grad_norm=0.0,
                was_clipped=False,
                valid_count=0,
                total_weight=0.0,
                weighted_mse=0.0,
                weight_l2_delta=0.0,
            )

        with localcontext() as ctx:
            ctx.prec = _DECIMAL_PRECISION
            total_w_d = Decimal(stats.total_weight_dec)
            l2_d = _dec(weights.l2_reg)
            two = Decimal(2)
            lr_d = _dec(effective_lr)

            raw_gb_d = Decimal(stats.weighted_grad_bias_dec) / total_w_d
            raw_gc_d = [
                (Decimal(stats.weighted_grad_coeffs_dec[idx]) / total_w_d)
                + two * l2_d * _dec(weights.coeffs[idx])
                for idx in range(dim)
            ]

            sq_norm_d = raw_gb_d * raw_gb_d + sum(g * g for g in raw_gc_d)
            grad_norm_d = sq_norm_d.sqrt() if sq_norm_d > 0 else Decimal(0)
            max_norm_d = _dec(self._config.max_grad_norm)

            if grad_norm_d > max_norm_d and grad_norm_d > 0:
                clip_scale_d = max_norm_d / grad_norm_d
                clip_gb_d = raw_gb_d * clip_scale_d
                clip_gc_d = [g * clip_scale_d for g in raw_gc_d]
                was_clipped = True
            else:
                clip_gb_d = raw_gb_d
                clip_gc_d = list(raw_gc_d)
                was_clipped = False

            new_bias_d = _dec(weights.bias) - lr_d * clip_gb_d
            new_coeffs_d = [
                _dec(weights.coeffs[idx]) - lr_d * clip_gc_d[idx]
                for idx in range(dim)
            ]

            delta_sq_d = (new_bias_d - _dec(weights.bias)) ** 2 + sum(
                (new_coeffs_d[idx] - _dec(weights.coeffs[idx])) ** 2 for idx in range(dim)
            )
            delta_l2 = float(delta_sq_d.sqrt()) if delta_sq_d > 0 else 0.0

            after = ShrinkageModelWeights(
                bias=float(new_bias_d),
                coeffs=tuple(float(v) for v in new_coeffs_d),
                step_index=weights.step_index + 1,
                recipe_version_id=weights.recipe_version_id,
                l2_reg=weights.l2_reg,
                base_lr=weights.base_lr,
            )

            raw_gb_f = float(raw_gb_d)
            raw_gc_f = tuple(float(v) for v in raw_gc_d)
            clip_gb_f = float(clip_gb_d)
            clip_gc_f = tuple(float(v) for v in clip_gc_d)
            grad_norm_f = float(grad_norm_d)

        if not (math.isfinite(after.bias) and all(math.isfinite(v) for v in after.coeffs)):
            raise FloatingPointError("non-finite weight encountered after gradient step")

        return WeightStepResult(
            before_weights=weights,
            after_weights=after,
            updated=True,
            effective_lr=effective_lr,
            raw_grad_bias=raw_gb_f,
            raw_grad_coeffs=raw_gc_f,
            clipped_grad_bias=clip_gb_f,
            clipped_grad_coeffs=clip_gc_f,
            raw_grad_norm=grad_norm_f,
            was_clipped=was_clipped,
            valid_count=summary.valid_count,
            total_weight=summary.total_weight,
            weighted_mse=summary.weighted_mse,
            weight_l2_delta=delta_l2,
        )

    def step_from_micro_batches(
        self,
        weights: ShrinkageModelWeights,
        micro_batches: Sequence[Sequence[ScaledFilmRecord]],
        guard_report: WebGuardReport | None = None,
    ) -> WeightStepResult:
        """Accumulate gradients over micro-batches and apply one equivalent update."""
        multipliers = None if guard_report is None else guard_report.zone_multipliers
        acc = GradientAccumulator(reducer=self._reducer, feature_dim=self._config.feature_dim)
        for idx, batch in enumerate(micro_batches):
            acc.accumulate_records(
                records=batch,
                weights=weights,
                zone_multipliers=multipliers,
                shard_id=f"mb-{idx:05d}",
            )
        merged = acc.merge()
        return self.apply_sufficient_stats(weights=weights, stats=merged)

    def step_from_zone_shards(
        self,
        weights: ShrinkageModelWeights,
        records: Sequence[ScaledFilmRecord],
        guard_report: WebGuardReport | None = None,
    ) -> WeightStepResult:
        """Partition scaled records by oven zone, reduce each shard, and update weights."""
        multipliers = None if guard_report is None else guard_report.zone_multipliers
        summary = self._reducer.reduce_all(
            records=records,
            bias=weights.bias,
            coeffs=weights.coeffs,
            partition_by_zone=True,
            zone_multipliers=multipliers,
        )
        return self.apply_sufficient_stats(weights=weights, stats=summary.merged_stats)
