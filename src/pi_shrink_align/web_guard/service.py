"""Cross-zone thermal deviation gate, outlier down-weighting, and quarantine service."""

from __future__ import annotations

import math
from typing import Dict, List, Mapping, Sequence, Tuple

from pi_shrink_align.tension_scaler.contracts import ScaledFilmRecord
from pi_shrink_align.zone_reducer.contracts import ZoneNumericSummary

from .contracts import (
    QuarantineDecision,
    WebGuardPolicy,
    WebGuardReport,
    ZoneGuardVerdict,
)


def _median(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 == 1 else 0.5 * (ordered[mid - 1] + ordered[mid])


class WebGuardService:
    """Evaluates oven-zone thermal shrinkage residuals and isolates outlier zones."""

    def __init__(self, policy: WebGuardPolicy | None = None) -> None:
        self._policy = policy or WebGuardPolicy()
        if self._policy.max_zone_rmse_pct <= 0.0 or self._policy.quarantine_rmse_pct <= 0.0:
            raise ValueError("RMSE thresholds must be positive")
        if self._policy.quarantine_rmse_pct < self._policy.max_zone_rmse_pct:
            raise ValueError("quarantine_rmse_pct must be >= max_zone_rmse_pct")
        if not (0.0 <= self._policy.downweight_floor <= 1.0):
            raise ValueError("downweight_floor must lie in [0.0, 1.0]")

    @property
    def policy(self) -> WebGuardPolicy:
        return self._policy

    def resolve_zone_rolls(self, records: Sequence[ScaledFilmRecord]) -> Dict[str, str]:
        """Map each zone_id to its canonical roll_id from the batch records."""
        roll_by_zone: Dict[str, str] = {}
        for rec in sorted(records, key=lambda item: item.canonical_key):
            roll_by_zone.setdefault(rec.zone_id, rec.roll_id)
        return roll_by_zone

    def compute_robust_spread(self, zone_summaries: Sequence[ZoneNumericSummary]) -> Tuple[float, float]:
        """Compute cross-zone median RMSE and scaled median absolute deviation."""
        active_rmses = [zs.rmse for zs in zone_summaries if zs.valid_count > 0 and math.isfinite(zs.rmse)]
        if not active_rmses:
            return 0.0, 0.0
        med = _median(active_rmses)
        return med, _median([abs(val - med) for val in active_rmses])

    def _quarantine(
        self, summary: ZoneNumericSummary, roll_id: str, reason: str,
        metric: float, threshold: float, zscore: float = 0.0, weight: float | None = None,
    ) -> Tuple[ZoneGuardVerdict, QuarantineDecision]:
        rel_w = (0.0 if self._policy.quarantine_weight_zero else self._policy.downweight_floor) if weight is None else weight
        verdict = ZoneGuardVerdict(
            summary.zone_id, roll_id, "quarantined", rel_w, summary.rmse, zscore, summary.valid_ratio, reason,
        )
        decision = QuarantineDecision(roll_id, summary.zone_id, reason, metric, threshold)
        return verdict, decision

    def evaluate_zone(
        self,
        summary: ZoneNumericSummary,
        roll_id: str,
        median_rmse: float,
        mad_rmse: float,
        zone_count: int,
    ) -> Tuple[ZoneGuardVerdict, QuarantineDecision | None]:
        """Arbitrate a single oven zone into healthy, downweighted, or quarantined."""
        p = self._policy
        if summary.valid_count == 0:
            return self._quarantine(summary, roll_id, "zero_valid_observations", summary.valid_ratio, p.min_valid_ratio, weight=0.0)
        if not math.isfinite(summary.rmse):
            return self._quarantine(summary, roll_id, "non_finite_zone_rmse", 1e9, p.quarantine_rmse_pct, zscore=float("inf"), weight=0.0)
        if summary.valid_ratio < p.min_valid_ratio:
            return self._quarantine(summary, roll_id, "valid_ratio_below_safety_floor", summary.valid_ratio, p.min_valid_ratio)

        mad_scale = max(1.4826 * mad_rmse, 1e-6)
        zscore = (summary.rmse - median_rmse) / mad_scale if zone_count >= 3 else 0.0

        if summary.rmse >= p.quarantine_rmse_pct:
            return self._quarantine(summary, roll_id, "zone_rmse_exceeds_quarantine_limit", summary.rmse, p.quarantine_rmse_pct, zscore)
        if zone_count >= 3 and zscore >= p.max_mad_zscore and summary.rmse > p.max_zone_rmse_pct:
            return self._quarantine(summary, roll_id, "cross_zone_mad_outlier_quarantine", zscore, p.max_mad_zscore, zscore)

        if summary.rmse > p.max_zone_rmse_pct or (zone_count >= 3 and zscore > 0.65 * p.max_mad_zscore):
            span = max(p.quarantine_rmse_pct - p.max_zone_rmse_pct, 1e-6)
            linear_decay = max(1.0 - max(summary.rmse - p.max_zone_rmse_pct, 0.0) / span, p.downweight_floor)
            if zone_count >= 3 and zscore > 0.65 * p.max_mad_zscore:
                z_decay = max(p.max_mad_zscore / max(zscore * 1.5, 1e-6), p.downweight_floor)
                weight = min(linear_decay, z_decay)
            else:
                weight = linear_decay
            weight = round(max(p.downweight_floor, min(1.0, weight)), 6)
            verdict = ZoneGuardVerdict(
                summary.zone_id, roll_id, "downweighted", weight, summary.rmse,
                zscore, summary.valid_ratio, "elevated_thermal_residual_downweighted",
            )
            return verdict, None

        return (
            ZoneGuardVerdict(summary.zone_id, roll_id, "healthy", 1.0, summary.rmse, zscore, summary.valid_ratio, ""),
            None,
        )

    def arbitrate_zones(
        self,
        zone_summaries: Sequence[ZoneNumericSummary],
        roll_by_zone: Mapping[str, str] | None = None,
    ) -> WebGuardReport:
        """Arbitrate all oven zones and emit reliability multipliers + quarantines."""
        ordered = sorted(zone_summaries, key=lambda item: item.zone_id)
        median_rmse, mad_rmse = self.compute_robust_spread(ordered)
        active_zone_count = sum(1 for zs in ordered if zs.valid_count > 0)

        verdicts: List[ZoneGuardVerdict] = []
        multipliers: Dict[str, float] = {}
        quarantines: List[QuarantineDecision] = []
        for zs in ordered:
            roll_id = "UNKNOWN-ROLL" if roll_by_zone is None else roll_by_zone.get(zs.zone_id, "UNKNOWN-ROLL")
            verdict, decision = self.evaluate_zone(zs, roll_id, median_rmse, mad_rmse, active_zone_count)
            verdicts.append(verdict)
            multipliers[zs.zone_id] = verdict.reliability_weight
            if decision is not None:
                quarantines.append(decision)

        healthy_n = sum(1 for v in verdicts if v.status == "healthy")
        downweighted_n = sum(1 for v in verdicts if v.status == "downweighted")
        quarantined_n = sum(1 for v in verdicts if v.status == "quarantined")
        return WebGuardReport(
            tuple(verdicts), multipliers, tuple(quarantines), median_rmse, mad_rmse,
            healthy_n, downweighted_n, quarantined_n, bool(verdicts) and quarantined_n == len(verdicts),
        )

    def to_vault_quarantine_tuples(self, report: WebGuardReport) -> Tuple[Tuple[str, str, str, float, float], ...]:
        """Serialize quarantine decisions into tuples accepted by RecipeVaultService."""
        return tuple((q.roll_id, q.zone_id, q.reason, q.metric_value, q.threshold) for q in report.quarantines)
