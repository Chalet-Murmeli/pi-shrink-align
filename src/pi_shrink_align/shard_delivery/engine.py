"""Canonical prediction computation for a deduplicated delivery set.

The delivery layer never invents a second numerical path: it feeds the same
version-pinned shift-invariant scaler, cross-zone guard, Decimal canonical
reducer, and regularized updater used by the rest of the engine.  Because the
reducer is order/shard invariant and the delivery set is the deduped canonical
union, a sealed delivery prediction is numerically identical to running the
clean whole batch through the same pipeline (``<= 1e-11`` parity).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Mapping, Sequence

from pi_shrink_align.film_intake.contracts import FilmZoneObservation
from pi_shrink_align.recipe_vault.contracts import FilmRecipeVersion
from pi_shrink_align.recipe_vault.service import RecipeVaultService
from pi_shrink_align.shrink_reconcile.contracts import ReconciliationDigest
from pi_shrink_align.shrink_reconcile.service import ShrinkReconcileService
from pi_shrink_align.shrink_updater.contracts import ShrinkageModelWeights, WeightStepResult
from pi_shrink_align.shrink_updater.service import ShrinkUpdaterService
from pi_shrink_align.tension_scaler.service import TensionScalerService
from pi_shrink_align.web_guard.contracts import WebGuardReport
from pi_shrink_align.web_guard.service import WebGuardService
from pi_shrink_align.zone_reducer.service import ZoneReducerService

from .contracts import SamplePrediction
from .dedup import compute_effective_digest, reading_identity_key

DEFAULT_START_WEIGHTS = ShrinkageModelWeights(
    bias=0.22,
    coeffs=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    step_index=0,
    recipe_version_id=0,
    l2_reg=1e-3,
    base_lr=0.05,
)


@dataclass(frozen=True)
class PredictionComputeResult:
    """Everything needed to seal or display a delivery prediction."""

    step: WeightStepResult
    predictions: tuple[SamplePrediction, ...]
    mean_predicted_shrink: float
    prediction_digest: str
    effective_digest: str
    recipe_version_id: int
    guard_report: WebGuardReport | None
    reconcile_digest: ReconciliationDigest | None


def build_prediction_digest(
    *,
    effective_digest: str,
    bias: float,
    coeffs: Sequence[float],
    step_index: int,
    predictions: Sequence[SamplePrediction],
) -> str:
    """Stable digest over the sealed weights and per-sample forecasts."""
    payload = {
        "effective_digest": effective_digest,
        "step_index": int(step_index),
        "bias": round(float(bias), 12),
        "coeffs": [round(float(c), 12) for c in coeffs],
        "rows": [
            [list(p.key), round(float(p.predicted_shrink_pct), 12)]
            for p in predictions
        ],
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


class BatchPredictionComputer:
    """Stateless-ish facade over the existing numerical pipeline."""

    def __init__(
        self,
        *,
        vault: RecipeVaultService | None = None,
        scaler: TensionScalerService | None = None,
        reducer: ZoneReducerService | None = None,
        updater: ShrinkUpdaterService | None = None,
        guard: WebGuardService | None = None,
        reconciler: ShrinkReconcileService | None = None,
        default_start_weights: ShrinkageModelWeights | None = None,
        use_guard: bool = True,
    ) -> None:
        self._vault = vault
        self._reducer = reducer or ZoneReducerService(feature_dim=6)
        self._updater = updater or ShrinkUpdaterService(reducer=self._reducer)
        self._scaler = scaler or TensionScalerService(vault=vault)
        self._guard = guard or WebGuardService()
        self._reconciler = reconciler
        self._default_weights = default_start_weights or DEFAULT_START_WEIGHTS
        self._use_guard = bool(use_guard)

    @property
    def reducer(self) -> ZoneReducerService:
        return self._reducer

    @property
    def updater(self) -> ShrinkUpdaterService:
        return self._updater

    def resolve_recipe(
        self,
        recipe: FilmRecipeVersion | None = None,
        recipe_version_id: int | None = None,
        observations: Sequence[FilmZoneObservation] = (),
        batch_id: str = "delivery",
    ) -> FilmRecipeVersion:
        """Resolve an explicit/pinned recipe, the vault active recipe, or fit one."""
        if recipe is not None:
            return recipe
        if recipe_version_id is not None:
            return self._scaler.resolve_recipe(recipe_version_id=int(recipe_version_id))
        if self._vault is not None:
            return self._vault.get_recipe_version()
        # Standalone delivery use: fit a deterministic transient recipe on the
        # canonical deduped set, exactly like the five-way parity harness does.
        fitted, _summary = self._scaler.fit_and_register_recipe(
            observations, recipe_name=f"delivery-transient-{batch_id}", activate=False,
        )
        return fitted

    def compute(
        self,
        observations: Sequence[FilmZoneObservation],
        *,
        batch_id: str = "delivery",
        cutoff_ts: float | None = None,
        recipe: FilmRecipeVersion | None = None,
        recipe_version_id: int | None = None,
        start_weights: ShrinkageModelWeights | None = None,
        run_reconcile: bool | None = None,
    ) -> PredictionComputeResult:
        """Run the canonical pipeline on already-deduplicated observations."""
        records_in = tuple(observations)
        effective_digest = compute_effective_digest(records_in, cutoff_ts=cutoff_ts)
        active_recipe = self.resolve_recipe(
            recipe=recipe,
            recipe_version_id=recipe_version_id,
            observations=records_in,
            batch_id=batch_id,
        )
        bundle = self._scaler.transform_batch(records_in, recipe=active_recipe)

        w0 = start_weights or self._default_weights
        if int(w0.recipe_version_id or 0) != int(active_recipe.version_id):
            w0 = ShrinkageModelWeights(
                bias=w0.bias,
                coeffs=w0.coeffs,
                step_index=w0.step_index,
                recipe_version_id=active_recipe.version_id,
                l2_reg=w0.l2_reg,
                base_lr=w0.base_lr,
            )

        guard_report: WebGuardReport | None = None
        if self._use_guard:
            zone_summaries = self._reducer.summarize_by_zone(
                bundle.records, bias=w0.bias, coeffs=w0.coeffs,
            )
            roll_by_zone = self._guard.resolve_zone_rolls(bundle.records)
            guard_report = self._guard.arbitrate_zones(zone_summaries, roll_by_zone)

        step = self._updater.step_from_zone_shards(
            w0, bundle.records, guard_report=guard_report,
        )

        predictions: list[SamplePrediction] = []
        weight_sum = 0.0
        weighted_pred_sum = 0.0
        for rec in sorted(bundle.records, key=lambda item: item.canonical_key):
            if not rec.valid_mask or rec.effective_weight <= 0.0:
                continue
            y_hat = self._reducer.predict_record(
                rec, step.after_weights.bias, step.after_weights.coeffs,
            )
            residual = y_hat - rec.observed_shrink_pct
            predictions.append(
                SamplePrediction(
                    key=rec.canonical_key,
                    zone_id=rec.zone_id,
                    sample_seq=rec.sample_seq,
                    predicted_shrink_pct=float(y_hat),
                    observed_shrink_pct=float(rec.observed_shrink_pct),
                    residual=float(residual),
                    effective_weight=float(rec.effective_weight),
                )
            )
            weight_sum += rec.effective_weight
            weighted_pred_sum += rec.effective_weight * y_hat
        mean_pred = (weighted_pred_sum / weight_sum) if weight_sum > 0 else 0.0

        prediction_digest = build_prediction_digest(
            effective_digest=effective_digest,
            bias=step.after_weights.bias,
            coeffs=step.after_weights.coeffs,
            step_index=step.after_weights.step_index,
            predictions=predictions,
        )

        reconcile_digest: ReconciliationDigest | None = None
        should_reconcile = self._reconciler is not None if run_reconcile is None else run_reconcile
        if should_reconcile and self._reconciler is not None:
            reconcile_digest = self._reconciler.reconcile_batch(
                batch_id, bundle.records, step, guard_report=guard_report,
            )

        return PredictionComputeResult(
            step=step,
            predictions=tuple(predictions),
            mean_predicted_shrink=float(mean_pred),
            prediction_digest=prediction_digest,
            effective_digest=effective_digest,
            recipe_version_id=active_recipe.version_id,
            guard_report=guard_report,
            reconcile_digest=reconcile_digest,
        )


def max_weight_diff(
    bias_a: float,
    coeffs_a: Sequence[float],
    bias_b: float,
    coeffs_b: Sequence[float],
) -> float:
    """Max absolute parameter difference between two model snapshots."""
    diffs = [abs(float(bias_a) - float(bias_b))]
    diffs.extend(abs(float(a) - float(b)) for a, b in zip(coeffs_a, coeffs_b))
    return max(diffs) if diffs else 0.0


def max_prediction_diff(
    predictions_a: Sequence[SamplePrediction],
    predictions_b: Sequence[SamplePrediction],
) -> float:
    """Max absolute forecast difference aligned by canonical key."""
    by_key = {p.key: p.predicted_shrink_pct for p in predictions_b}
    worst = 0.0
    for pred in predictions_a:
        other = by_key.get(pred.key)
        if other is not None and math.isfinite(other):
            worst = max(worst, abs(pred.predicted_shrink_pct - other))
    return worst


def keys_of(records: Sequence[FilmZoneObservation]) -> Tuple[Tuple[str, str, int, float], ...]:
    """Canonical sorted key tuple for a record sequence."""
    return tuple(sorted((reading_identity_key(o) for o in records)))


def digest_detail(mapping: Mapping[str, Any]) -> str:
    """Stable JSON helper for event details."""
    return json.dumps(mapping, sort_keys=True, separators=(",", ":"), default=str)
