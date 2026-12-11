"""Unit tests for pre/post-batch numeric parity reconciliation and anomalous holds."""

from __future__ import annotations

import dataclasses
import unittest

from pi_shrink_align.film_intake import FilmIntakeService, IntakeConfig
from pi_shrink_align.film_replay import generate_synthetic_roll_stream
from pi_shrink_align.shrink_reconcile import ReconcilePolicy, ShrinkReconcileService
from pi_shrink_align.shrink_updater import ShrinkUpdaterService, ShrinkageModelWeights
from pi_shrink_align.tension_scaler import TensionScalerService
from pi_shrink_align.web_guard import WebGuardService
from pi_shrink_align.zone_reducer import ZoneReducerService


class TestShrinkReconcile(unittest.TestCase):
    def _prepare_step(self, count: int = 32, inject_padded: int = 3, outlier_zone: str | None = None):
        raw, cutoff = generate_synthetic_roll_stream(
            count=count, seed=5101, inject_padded=inject_padded, inject_future=2, outlier_zone=outlier_zone
        )
        intake = FilmIntakeService(IntakeConfig(cutoff_ts=cutoff, micro_batch_size=6))
        rep = intake.ingest(raw)
        scaler = TensionScalerService()
        recipe, _ = scaler.fit_and_register_recipe(rep.accepted, recipe_name="rec-test")
        records = scaler.transform_batch(rep.accepted, recipe=recipe).records
        w0 = ShrinkageModelWeights(bias=0.22, coeffs=(0.0,) * 6, step_index=0, recipe_version_id=1)
        updater = ShrinkUpdaterService()
        step = updater.step_from_zone_shards(w0, records)
        return records, step

    def test_anomalous_batch_triggers_reconcile_hold(self) -> None:
        records, clean_step = self._prepare_step()
        corrupted_after = dataclasses.replace(
            clean_step.after_weights,
            bias=clean_step.after_weights.bias + 1e-4,
        )
        corrupted_step = dataclasses.replace(clean_step, after_weights=corrupted_after)

        reconciler = ShrinkReconcileService(policy=ReconcilePolicy(parity_tol=1e-11))
        digest = reconciler.reconcile_batch("batch-drift", records, corrupted_step)
        self.assertTrue(digest.hold_batch)
        self.assertGreater(digest.parity_max_weight_diff, 1e-11)
        self.assertTrue(any("weight_parity_drift" in r for r in digest.hold_reasons))

    def test_clean_sharded_update_passes_parity_reconciliation(self) -> None:
        records, clean_step = self._prepare_step()
        reconciler = ShrinkReconcileService(policy=ReconcilePolicy(parity_tol=1e-11))
        digest = reconciler.reconcile_batch("batch-clean", records, clean_step)
        self.assertFalse(digest.hold_batch)
        self.assertEqual(digest.hold_reasons, ())
        self.assertLessEqual(digest.parity_max_weight_diff, 1e-11)
        self.assertLessEqual(digest.parity_max_grad_diff, 1e-11)
        self.assertLessEqual(digest.parity_loss_diff, 1e-11)

    def test_all_zones_quarantined_triggers_hold(self) -> None:
        records, clean_step = self._prepare_step(count=12, inject_padded=0)
        reducer = ZoneReducerService()
        guard = WebGuardService()
        bad_w = ShrinkageModelWeights(bias=5.0, coeffs=(0.0,) * 6, step_index=0, recipe_version_id=1)
        z_sums = reducer.summarize_by_zone(records, bias=bad_w.bias, coeffs=bad_w.coeffs)
        g_rep = guard.arbitrate_zones(z_sums)
        self.assertTrue(g_rep.all_zones_quarantined)

        updater = ShrinkUpdaterService(reducer=reducer)
        step = updater.step_from_zone_shards(bad_w, records, guard_report=g_rep)
        reconciler = ShrinkReconcileService(reducer=reducer, updater=updater)
        digest = reconciler.reconcile_batch("batch-all-q", records, step, guard_report=g_rep)
        self.assertTrue(digest.hold_batch)
        self.assertIn("all_oven_zones_quarantined", digest.hold_reasons)

    def test_post_rmse_spike_triggers_hold(self) -> None:
        records, clean_step = self._prepare_step()
        spiked_after = dataclasses.replace(clean_step.after_weights, bias=4.5)
        spiked_step = dataclasses.replace(clean_step, after_weights=spiked_after, weight_l2_delta=4.28)
        reconciler = ShrinkReconcileService(policy=ReconcilePolicy(max_rmse_spike_ratio=1.2))
        digest = reconciler.reconcile_batch(
            "batch-spike", records, spiked_step, reference_step=spiked_step
        )
        self.assertTrue(digest.hold_batch)
        self.assertTrue(any("post_rmse_spike" in r for r in digest.hold_reasons))

    def test_excessive_padding_ratio_triggers_hold(self) -> None:
        records, clean_step = self._prepare_step(count=2, inject_padded=40)
        reconciler = ShrinkReconcileService(policy=ReconcilePolicy(max_padding_ratio=0.80))
        digest = reconciler.reconcile_batch("batch-pad-heavy", records, clean_step)
        self.assertTrue(digest.hold_batch)
        self.assertTrue(any("excessive_padding_ratio" in r for r in digest.hold_reasons))

    def test_digest_serialization_and_latest_tracking(self) -> None:
        records, clean_step = self._prepare_step()
        reconciler = ShrinkReconcileService()
        self.assertEqual(reconciler.digest_to_dict(), {})
        digest = reconciler.reconcile_batch("batch-json", records, clean_step)
        as_map = reconciler.digest_to_dict()
        self.assertEqual(as_map["batch_id"], "batch-json")
        self.assertEqual(as_map["digest_hash"], digest.digest_hash)
        self.assertFalse(as_map["hold_batch"])


if __name__ == "__main__":
    unittest.main()
