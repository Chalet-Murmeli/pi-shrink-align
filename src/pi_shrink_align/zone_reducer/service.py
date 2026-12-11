"""Canonical-key deterministic high-precision reducer across oven-zone shards."""

from __future__ import annotations

from decimal import Decimal, localcontext
import hashlib
import json
import math
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

from pi_shrink_align.tension_scaler.contracts import ScaledFilmRecord

from .contracts import (
    ReducedBatchSummary,
    ShardSufficientStats,
    ZoneNumericSummary,
)

_DECIMAL_PRECISION = 34


def _dec(value: float) -> Decimal:
    return Decimal.from_float(float(value))


def _dec_str(value: Decimal) -> str:
    return format(value, "f")


class ZoneReducerService:
    """Computes order- and shard-invariant sufficient statistics and gradients."""

    def __init__(self, feature_dim: int = 6) -> None:
        if feature_dim <= 0:
            raise ValueError("feature_dim must be positive")
        self._feature_dim = int(feature_dim)

    @property
    def feature_dim(self) -> int:
        return self._feature_dim

    def predict_record(self, record: ScaledFilmRecord, bias: float, coeffs: Sequence[float]) -> float:
        """Predict thermal shrinkage percentage for a single scaled record."""
        if len(coeffs) != self._feature_dim:
            raise ValueError(f"expected {self._feature_dim} coefficients, got {len(coeffs)}")
        if not record.valid_mask or record.effective_weight <= 0.0:
            return 0.0
        with localcontext() as ctx:
            ctx.prec = _DECIMAL_PRECISION
            pred_d = _dec(bias) + sum((_dec(c) * _dec(z) for c, z in zip(coeffs, record.scaled_features)), Decimal(0))
            return float(pred_d)

    def empty_stats(self, shard_id: str = "empty") -> ShardSufficientStats:
        """Return an additive identity ShardSufficientStats instance."""
        return ShardSufficientStats(shard_id, 0, 0, "0", "0", ("0",) * self._feature_dim, "0", "0", "0", 0.0, ())

    def reduce_shard(
        self,
        records: Sequence[ScaledFilmRecord],
        bias: float,
        coeffs: Sequence[float],
        shard_id: str = "shard-0",
        zone_multipliers: Mapping[str, float] | None = None,
    ) -> ShardSufficientStats:
        """Reduce one shard or micro-batch in canonical key order with exact decimals."""
        if len(coeffs) != self._feature_dim:
            raise ValueError(f"expected {self._feature_dim} coefficients, got {len(coeffs)}")
        ordered = sorted(records, key=lambda rec: rec.canonical_key)
        valid_count, masked_count, max_abs_res = 0, 0, 0.0
        zone_set = set()

        with localcontext() as ctx:
            ctx.prec = _DECIMAL_PRECISION
            bias_d = _dec(bias)
            coeffs_d = [_dec(c) for c in coeffs]
            two = Decimal(2)
            total_w_d, grad_b_d, sq_err_d, res_sum_d, target_sum_d = (Decimal(0),) * 5
            grad_c_d = [Decimal(0) for _ in range(self._feature_dim)]

            for rec in ordered:
                zone_set.add(rec.zone_id)
                if not rec.valid_mask or rec.effective_weight <= 0.0:
                    masked_count += 1
                    continue
                z_mult = 1.0 if zone_multipliers is None else float(zone_multipliers.get(rec.zone_id, 1.0))
                if not math.isfinite(z_mult) or z_mult <= 0.0:
                    masked_count += 1
                    continue

                w_d = _dec(rec.effective_weight) * _dec(z_mult)
                y_d = _dec(rec.observed_shrink_pct)
                z_d_vec = [_dec(val) for val in rec.scaled_features]
                pred_d = bias_d
                for idx in range(self._feature_dim):
                    pred_d += coeffs_d[idx] * z_d_vec[idx]
                err_d = pred_d - y_d
                max_abs_res = max(max_abs_res, float(abs(err_d)))

                total_w_d += w_d
                two_w_err = two * w_d * err_d
                grad_b_d += two_w_err
                for idx in range(self._feature_dim):
                    grad_c_d[idx] += two_w_err * z_d_vec[idx]
                sq_err_d += w_d * err_d * err_d
                res_sum_d += w_d * err_d
                target_sum_d += w_d * y_d
                valid_count += 1

            return ShardSufficientStats(
                shard_id, valid_count, masked_count, _dec_str(total_w_d), _dec_str(grad_b_d),
                tuple(_dec_str(v) for v in grad_c_d), _dec_str(sq_err_d), _dec_str(res_sum_d),
                _dec_str(target_sum_d), max_abs_res, tuple(sorted(zone_set)),
            )

    def merge_shards(self, shards: Iterable[ShardSufficientStats], merged_id: str = "merged") -> ShardSufficientStats:
        """Deterministically merge arbitrary shard sufficient stats in sorted order."""
        shard_list = sorted(shards, key=lambda st: (st.shard_id, st.zone_ids, st.valid_count))
        if not shard_list:
            return self.empty_stats(shard_id=merged_id)
        valid_total, masked_total, max_abs_res = 0, 0, 0.0
        zone_set = set()

        with localcontext() as ctx:
            ctx.prec = _DECIMAL_PRECISION
            total_w_d, grad_b_d, sq_err_d, res_sum_d, target_sum_d = (Decimal(0),) * 5
            grad_c_d = [Decimal(0) for _ in range(self._feature_dim)]
            for st in shard_list:
                if len(st.weighted_grad_coeffs_dec) != self._feature_dim:
                    raise ValueError("shard gradient dimension mismatch")
                valid_total += st.valid_count
                masked_total += st.masked_count
                max_abs_res = max(max_abs_res, st.max_abs_residual)
                zone_set.update(st.zone_ids)
                total_w_d += Decimal(st.total_weight_dec)
                grad_b_d += Decimal(st.weighted_grad_bias_dec)
                for idx in range(self._feature_dim):
                    grad_c_d[idx] += Decimal(st.weighted_grad_coeffs_dec[idx])
                sq_err_d += Decimal(st.weighted_sq_error_dec)
                res_sum_d += Decimal(st.weighted_residual_sum_dec)
                target_sum_d += Decimal(st.weighted_target_sum_dec)

            return ShardSufficientStats(
                merged_id, valid_total, masked_total, _dec_str(total_w_d), _dec_str(grad_b_d),
                tuple(_dec_str(v) for v in grad_c_d), _dec_str(sq_err_d), _dec_str(res_sum_d),
                _dec_str(target_sum_d), max_abs_res, tuple(sorted(zone_set)),
            )

    def summarize_stats(
        self, stats: ShardSufficientStats, zone_summaries: Sequence[ZoneNumericSummary] = ()
    ) -> ReducedBatchSummary:
        """Finalize normalized loss, RMSE, mean gradients, and canonical digest."""
        with localcontext() as ctx:
            ctx.prec = _DECIMAL_PRECISION
            total_w_d = Decimal(stats.total_weight_dec)
            if total_w_d <= 0:
                mean_grad_b, mean_grad_c = 0.0, (0.0,) * self._feature_dim
                weighted_mse, rmse, total_w_f = 0.0, 0.0, 0.0
            else:
                mean_grad_b = float(Decimal(stats.weighted_grad_bias_dec) / total_w_d)
                mean_grad_c = tuple(float(Decimal(v) / total_w_d) for v in stats.weighted_grad_coeffs_dec)
                mse_d = Decimal(stats.weighted_sq_error_dec) / total_w_d
                weighted_mse, rmse, total_w_f = float(mse_d), (float(mse_d.sqrt()) if mse_d > 0 else 0.0), float(total_w_d)

        payload = {
            "valid_count": stats.valid_count, "total_weight": round(total_w_f, 12),
            "weighted_mse": round(weighted_mse, 12), "mean_grad_bias": round(mean_grad_b, 12),
            "mean_grad_coeffs": [round(val, 12) for val in mean_grad_c],
        }
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
        return ReducedBatchSummary(
            stats.valid_count, stats.masked_count, total_w_f, weighted_mse, rmse,
            mean_grad_b, mean_grad_c, stats, tuple(zone_summaries), digest,
        )

    def summarize_by_zone(
        self, records: Sequence[ScaledFilmRecord], bias: float, coeffs: Sequence[float]
    ) -> Tuple[ZoneNumericSummary, ...]:
        """Compute per-zone RMSE, residual bias, and validity ratios deterministically."""
        grouped: Dict[str, List[ScaledFilmRecord]] = {}
        for rec in records:
            grouped.setdefault(rec.zone_id, []).append(rec)
        summaries: List[ZoneNumericSummary] = []
        for zone_id in sorted(grouped):
            st = self.reduce_shard(grouped[zone_id], bias=bias, coeffs=coeffs, shard_id=f"zone:{zone_id}")
            total_slots = st.valid_count + st.masked_count
            valid_ratio = (st.valid_count / total_slots) if total_slots > 0 else 0.0
            with localcontext() as ctx:
                ctx.prec = _DECIMAL_PRECISION
                w_d = Decimal(st.total_weight_dec)
                if w_d > 0:
                    mse_d = Decimal(st.weighted_sq_error_dec) / w_d
                    mse_f, rmse_f = float(mse_d), (float(mse_d.sqrt()) if mse_d > 0 else 0.0)
                    mean_res, w_f = float(Decimal(st.weighted_residual_sum_dec) / w_d), float(w_d)
                else:
                    mse_f, rmse_f, mean_res, w_f = 0.0, 0.0, 0.0, 0.0
            summaries.append(
                ZoneNumericSummary(
                    zone_id, st.valid_count, st.masked_count, w_f, mse_f, rmse_f,
                    mean_res, st.max_abs_residual, valid_ratio,
                )
            )
        return tuple(summaries)

    def reduce_all(
        self,
        records: Sequence[ScaledFilmRecord],
        bias: float,
        coeffs: Sequence[float],
        partition_by_zone: bool = False,
        zone_multipliers: Mapping[str, float] | None = None,
    ) -> ReducedBatchSummary:
        """Reduce records either globally or across per-zone shards with exact parity."""
        zone_summaries = self.summarize_by_zone(records, bias=bias, coeffs=coeffs)
        if not partition_by_zone:
            st = self.reduce_shard(records, bias, coeffs, "global", zone_multipliers)
            return self.summarize_stats(st, zone_summaries=zone_summaries)
        grouped: Dict[str, List[ScaledFilmRecord]] = {}
        for rec in records:
            grouped.setdefault(rec.zone_id, []).append(rec)
        shard_stats = [
            self.reduce_shard(grouped[zid], bias, coeffs, f"zone:{zid}", zone_multipliers)
            for zid in sorted(grouped)
        ]
        return self.summarize_stats(self.merge_shards(shard_stats, "zone-merged"), zone_summaries=zone_summaries)
