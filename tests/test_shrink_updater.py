"""Unit tests for micro-batch gradient accumulation, L2 shrinkage step, clipping, and decay."""

from __future__ import annotations

import math
import unittest

from pi_shrink_align.film_intake import FilmIntakeService, IntakeConfig
from pi_shrink_align.film_replay import generate_synthetic_roll_stream
from pi_shrink_align.shrink_updater import (
    ShrinkUpdaterService,
    ShrinkageModelWeights,
    UpdaterConfig,
)
from pi_shrink_align.tension_scaler import TensionScalerService
from pi_shrink_align.web_guard import WebGuardService
from pi_shrink_align.zone_reducer import ZoneReducerService


class TestShrinkUpdater(unittest.TestCase):
    def _scaled_records(self, outlier_zone: str | None = None):
        raw, cutoff = generate_synthetic_roll_stream(
            count=36, seed=4101, inject_padded=4, inject_future=2, outlier_zone=outlier_zone
        )
        intake = FilmIntakeService(IntakeConfig(cutoff_ts=cutoff, micro_batch_size=6))
        rep = intake.ingest(raw)
        scaler = TensionScalerService()
        recipe, _ = scaler.fit_and_register_recipe(rep.accepted, recipe_name="upd-test")
        return scaler.transform_batch(rep.accepted, recipe=recipe).records

    def test_gradient_clipping_and_lr_decay_bounds(self) -> None:
        records = self._scaled_records()
        cfg = UpdaterConfig(l2_reg=1e-2, base_lr=0.10, lr_decay=0.25, max_grad_norm=0.20, min_lr_floor=0.01)
        updater = ShrinkUpdaterService(config=cfg)

        lr_0 = updater.compute_effective_lr(0)
        lr_4 = updater.compute_effective_lr(4)
        lr_far = updater.compute_effective_lr(10_000)
        self.assertAlmostEqual(lr_0, 0.10, places=12)
        self.assertAlmostEqual(lr_4, 0.05, places=12)
        self.assertEqual(lr_far, 0.01)

        far_weights = ShrinkageModelWeights(
            bias=5.0, coeffs=(3.0, -2.5, 2.0, -3.5, 1.5, -1.0), step_index=0, recipe_version_id=1, l2_reg=0.01, base_lr=0.10
        )
        step = updater.step_from_micro_batches(far_weights, [records])
        self.assertTrue(step.was_clipped)
        clipped_norm = math.sqrt(step.clipped_grad_bias ** 2 + sum(g * g for g in step.clipped_grad_coeffs))
        self.assertAlmostEqual(clipped_norm, cfg.max_grad_norm, places=10)
        self.assertGreater(step.raw_grad_norm, cfg.max_grad_norm)

    def test_micro_batch_accumulation_matches_full_batch_and_sharded(self) -> None:
        records = self._scaled_records()
        updater = ShrinkUpdaterService()
        w0 = ShrinkageModelWeights(bias=0.20, coeffs=(0.01, -0.02, 0.01, 0.02, -0.01, 0.005), step_index=2, recipe_version_id=1)

        full_step = updater.step_from_micro_batches(w0, [records])
        micro_batches = [records[i : i + 5] for i in range(0, len(records), 5)]
        mb_step = updater.step_from_micro_batches(w0, micro_batches)
        sharded_step = updater.step_from_zone_shards(w0, records)

        for other in (mb_step, sharded_step):
            self.assertEqual(other.after_weights.step_index, full_step.after_weights.step_index)
            self.assertLessEqual(abs(other.after_weights.bias - full_step.after_weights.bias), 1e-12)
            for a, b in zip(other.after_weights.coeffs, full_step.after_weights.coeffs):
                self.assertLessEqual(abs(a - b), 1e-12)

    def test_l2_regularization_applies_to_coeffs_not_bias(self) -> None:
        records = self._scaled_records()
        w_no_l2 = ShrinkageModelWeights(bias=0.25, coeffs=(0.5,) * 6, step_index=0, recipe_version_id=1, l2_reg=0.0, base_lr=0.05)
        w_with_l2 = ShrinkageModelWeights(bias=0.25, coeffs=(0.5,) * 6, step_index=0, recipe_version_id=1, l2_reg=0.2, base_lr=0.05)
        updater = ShrinkUpdaterService(UpdaterConfig(max_grad_norm=100.0))

        s0 = updater.step_from_micro_batches(w_no_l2, [records])
        s1 = updater.step_from_micro_batches(w_with_l2, [records])
        self.assertAlmostEqual(s0.raw_grad_bias, s1.raw_grad_bias, places=12)
        for g0, g1 in zip(s0.raw_grad_coeffs, s1.raw_grad_coeffs):
            self.assertAlmostEqual(g1 - g0, 2.0 * 0.2 * 0.5, places=12)

    def test_empty_or_masked_batch_performs_safe_noop(self) -> None:
        records = [r for r in self._scaled_records() if not r.valid_mask]
        w0 = ShrinkageModelWeights(bias=0.33, coeffs=(0.1,) * 6, step_index=4, recipe_version_id=2)
        updater = ShrinkUpdaterService()
        res = updater.step_from_micro_batches(w0, [records])
        self.assertFalse(res.updated)
        self.assertEqual(res.after_weights, w0)
        self.assertEqual(res.weight_l2_delta, 0.0)

    def test_guard_multipliers_isolate_outlier_zone_from_update(self) -> None:
        records = self._scaled_records(outlier_zone="OVEN-Z4")
        reducer = ZoneReducerService()
        guard = WebGuardService()
        updater = ShrinkUpdaterService(reducer=reducer)
        w0 = ShrinkageModelWeights(bias=0.22, coeffs=(0.0,) * 6, step_index=0, recipe_version_id=1)

        z_sums = reducer.summarize_by_zone(records, bias=w0.bias, coeffs=w0.coeffs)
        g_rep = guard.arbitrate_zones(z_sums)
        self.assertEqual(g_rep.zone_multipliers["OVEN-Z4"], 0.0)

        unguarded = updater.step_from_zone_shards(w0, records)
        guarded = updater.step_from_zone_shards(w0, records, guard_report=g_rep)
        self.assertLess(guarded.weighted_mse, unguarded.weighted_mse * 0.25)

    def test_dimension_mismatch_raises_value_error(self) -> None:
        records = self._scaled_records()
        bad_w = ShrinkageModelWeights(bias=0.2, coeffs=(0.0, 0.0), step_index=0, recipe_version_id=1)
        updater = ShrinkUpdaterService()
        with self.assertRaises(ValueError):
            updater.step_from_micro_batches(bad_w, [records])


if __name__ == "__main__":
    unittest.main()
