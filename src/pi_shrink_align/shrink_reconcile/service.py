"""Pre/post-batch numeric parity reconciliation and anomalous batch hold service."""

from __future__ import annotations

import hashlib
import json
import math
from typing import List, Sequence, Tuple

from pi_shrink_align.shrink_updater.contracts import ShrinkageModelWeights, WeightStepResult
from pi_shrink_align.shrink_updater.service import ShrinkUpdaterService
from pi_shrink_align.tension_scaler.contracts import ScaledFilmRecord
from pi_shrink_align.web_guard.contracts import WebGuardReport
from pi_shrink_align.zone_reducer.service import ZoneReducerService

from .contracts import ReconcilePolicy, ReconciliationDigest


def _max_weight_diff(a: ShrinkageModelWeights, b: ShrinkageModelWeights) -> float:
    diffs = [abs(a.bias - b.bias)] + [abs(x - y) for x, y in zip(a.coeffs, b.coeffs)]
    return max(diffs) if diffs else 0.0


def _max_grad_diff(a: WeightStepResult, b: WeightStepResult) -> float:
    diffs = [abs(a.clipped_grad_bias - b.clipped_grad_bias)] + [
        abs(x - y) for x, y in zip(a.clipped_grad_coeffs, b.clipped_grad_coeffs)
    ]
    return max(diffs) if diffs else 0.0


class ShrinkReconcileService:
    """Verifies candidate batch updates against canonical reference reductions."""

    def __init__(
        self,
        policy: ReconcilePolicy | None = None,
        reducer: ZoneReducerService | None = None,
        updater: ShrinkUpdaterService | None = None,
    ) -> None:
        self._policy = policy or ReconcilePolicy()
        if self._policy.parity_tol <= 0.0:
            raise ValueError("parity_tol must be positive")
        self._reducer = reducer or ZoneReducerService()
        self._updater = updater or ShrinkUpdaterService(reducer=self._reducer)
        self._latest_digest: ReconciliationDigest | None = None

    @property
    def policy(self) -> ReconcilePolicy:
        return self._policy

    @property
    def latest_digest(self) -> ReconciliationDigest | None:
        return self._latest_digest

    def _compute_reference_step(
        self,
        before_weights: ShrinkageModelWeights,
        records: Sequence[ScaledFilmRecord],
        guard_report: WebGuardReport | None,
    ) -> WeightStepResult:
        """Compute canonical single-pass full-batch reference update for parity check."""
        multipliers = None if guard_report is None else guard_report.zone_multipliers
        ref_summary = self._reducer.reduce_all(
            records=records,
            bias=before_weights.bias,
            coeffs=before_weights.coeffs,
            partition_by_zone=False,
            zone_multipliers=multipliers,
        )
        return self._updater.apply_sufficient_stats(
            weights=before_weights,
            stats=ref_summary.merged_stats,
        )

    def _is_step_finite(self, step: WeightStepResult) -> bool:
        after = step.after_weights
        scalars = [
            after.bias,
            step.weighted_mse,
            step.weight_l2_delta,
            step.clipped_grad_bias,
            step.raw_grad_norm,
            *after.coeffs,
            *step.clipped_grad_coeffs,
        ]
        return all(math.isfinite(v) for v in scalars)

    def reconcile_batch(
        self,
        batch_id: str,
        records: Sequence[ScaledFilmRecord],
        candidate_step: WeightStepResult,
        guard_report: WebGuardReport | None = None,
        reference_step: WeightStepResult | None = None,
    ) -> ReconciliationDigest:
        """Reconcile candidate update against canonical reference and evaluate hold gates."""
        before = candidate_step.before_weights
        after = candidate_step.after_weights
        multipliers = None if guard_report is None else guard_report.zone_multipliers

        ref_step = reference_step or self._compute_reference_step(
            before_weights=before,
            records=records,
            guard_report=guard_report,
        )
        pre_summary = self._reducer.reduce_all(
            records=records,
            bias=before.bias,
            coeffs=before.coeffs,
            partition_by_zone=False,
            zone_multipliers=multipliers,
        )
        post_summary = self._reducer.reduce_all(
            records=records,
            bias=after.bias,
            coeffs=after.coeffs,
            partition_by_zone=False,
            zone_multipliers=multipliers,
        )

        total_records = len(records)
        masked_count = sum(1 for r in records if not r.valid_mask or r.effective_weight <= 0.0)
        valid_count = total_records - masked_count
        padding_ratio = (masked_count / total_records) if total_records > 0 else 0.0

        parity_w_diff = _max_weight_diff(after, ref_step.after_weights)
        parity_g_diff = _max_grad_diff(candidate_step, ref_step)
        parity_loss_diff = abs(candidate_step.weighted_mse - ref_step.weighted_mse)
        grad_components = [abs(candidate_step.clipped_grad_bias)] + [
            abs(v) for v in candidate_step.clipped_grad_coeffs
        ]
        max_grad_component = max(grad_components) if grad_components else 0.0
        quarantined_zones = 0 if guard_report is None else guard_report.quarantined_zone_count

        hold_reasons: List[str] = []
        if not self._is_step_finite(candidate_step):
            hold_reasons.append("non_finite_candidate_parameters")
        if parity_w_diff > self._policy.parity_tol:
            hold_reasons.append(
                f"weight_parity_drift:{parity_w_diff:.3e}>{self._policy.parity_tol:.3e}"
            )
        if parity_g_diff > self._policy.parity_tol:
            hold_reasons.append(
                f"gradient_parity_drift:{parity_g_diff:.3e}>{self._policy.parity_tol:.3e}"
            )
        if parity_loss_diff > self._policy.parity_tol:
            hold_reasons.append(
                f"loss_parity_drift:{parity_loss_diff:.3e}>{self._policy.parity_tol:.3e}"
            )
        if (
            guard_report is not None
            and self._policy.hold_on_all_zones_quarantined
            and guard_report.all_zones_quarantined
        ):
            hold_reasons.append("all_oven_zones_quarantined")
        if pre_summary.rmse > 1e-9 and post_summary.rmse > pre_summary.rmse * self._policy.max_rmse_spike_ratio:
            hold_reasons.append(
                f"post_rmse_spike:{post_summary.rmse:.6f}>{pre_summary.rmse * self._policy.max_rmse_spike_ratio:.6f}"
            )
        if candidate_step.weight_l2_delta > self._policy.max_weight_l2_delta:
            hold_reasons.append(
                f"weight_jump_exceeds_limit:{candidate_step.weight_l2_delta:.6f}"
            )
        if total_records > 0 and valid_count > 0 and padding_ratio > self._policy.max_padding_ratio:
            hold_reasons.append(
                f"excessive_padding_ratio:{padding_ratio:.4f}>{self._policy.max_padding_ratio:.4f}"
            )

        rmse_delta = post_summary.rmse - pre_summary.rmse
        payload = {
            "batch_id": batch_id,
            "recipe_version_id": after.recipe_version_id,
            "step_before": before.step_index,
            "step_after": after.step_index,
            "pre_rmse": round(pre_summary.rmse, 10),
            "post_rmse": round(post_summary.rmse, 10),
            "parity_w_diff": round(parity_w_diff, 14),
            "hold_reasons": hold_reasons,
        }
        digest_hash = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:20]

        digest = ReconciliationDigest(
            batch_id=batch_id,
            recipe_version_id=after.recipe_version_id,
            step_before=before.step_index,
            step_after=after.step_index,
            valid_count=valid_count,
            masked_count=masked_count,
            padding_ratio=padding_ratio,
            pre_rmse=pre_summary.rmse,
            post_rmse=post_summary.rmse,
            rmse_delta=rmse_delta,
            weight_l2_delta=candidate_step.weight_l2_delta,
            max_grad_component=max_grad_component,
            parity_max_weight_diff=parity_w_diff,
            parity_max_grad_diff=parity_g_diff,
            parity_loss_diff=parity_loss_diff,
            quarantined_zone_count=quarantined_zones,
            hold_batch=bool(hold_reasons),
            hold_reasons=tuple(hold_reasons),
            digest_hash=digest_hash,
        )
        self._latest_digest = digest
        return digest

    def digest_to_dict(self, digest: ReconciliationDigest | None = None) -> dict:
        """Convert a ReconciliationDigest into a JSON-serializable dictionary."""
        target = self._latest_digest if digest is None else digest
        if target is None:
            return {}
        return {
            "batch_id": target.batch_id,
            "recipe_version_id": target.recipe_version_id,
            "step_before": target.step_before,
            "step_after": target.step_after,
            "valid_count": target.valid_count,
            "masked_count": target.masked_count,
            "padding_ratio": round(target.padding_ratio, 6),
            "pre_rmse": round(target.pre_rmse, 8),
            "post_rmse": round(target.post_rmse, 8),
            "rmse_delta": round(target.rmse_delta, 8),
            "weight_l2_delta": round(target.weight_l2_delta, 8),
            "max_grad_component": round(target.max_grad_component, 8),
            "parity_max_weight_diff": target.parity_max_weight_diff,
            "parity_max_grad_diff": target.parity_max_grad_diff,
            "parity_loss_diff": target.parity_loss_diff,
            "quarantined_zone_count": target.quarantined_zone_count,
            "hold_batch": target.hold_batch,
            "hold_reasons": list(target.hold_reasons),
            "digest_hash": target.digest_hash,
        }
