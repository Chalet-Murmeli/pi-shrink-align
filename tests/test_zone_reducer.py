"""Unit tests for canonical deterministic multi-zone shard reduction."""

from __future__ import annotations

import random
import unittest

from pi_shrink_align.film_intake import FilmIntakeService, IntakeConfig
from pi_shrink_align.film_replay import generate_synthetic_roll_stream
from pi_shrink_align.tension_scaler import TensionScalerService
from pi_shrink_align.zone_reducer import ZoneReducerService


class TestZoneReducer(unittest.TestCase):
    def _build_scaled_bundle(self):
        raw, cutoff = generate_synthetic_roll_stream(count=40, seed=3101, inject_padded=5, inject_future=2)
        intake = FilmIntakeService(IntakeConfig(cutoff_ts=cutoff, micro_batch_size=6))
        rep = intake.ingest(raw)
        scaler = TensionScalerService()
        recipe, _ = scaler.fit_and_register_recipe(rep.accepted, recipe_name="reducer-test")
        return scaler.transform_batch(rep.accepted, recipe=recipe)

    def test_five_way_aggregation_parity(self) -> None:
        bundle = self._build_scaled_bundle()
        reducer = ZoneReducerService(feature_dim=6)
        bias = 0.21
        coeffs = (0.04, -0.03, 0.02, 0.05, -0.01, 0.015)

        full_summary = reducer.reduce_all(bundle.records, bias=bias, coeffs=coeffs, partition_by_zone=False)
        sharded_summary = reducer.reduce_all(bundle.records, bias=bias, coeffs=coeffs, partition_by_zone=True)

        single_shards = [
            reducer.reduce_shard([rec], bias=bias, coeffs=coeffs, shard_id=f"s-{i:04d}")
            for i, rec in enumerate(bundle.records)
        ]
        single_summary = reducer.summarize_stats(reducer.merge_shards(single_shards))

        micro_shards = [
            reducer.reduce_shard(bundle.records[i : i + 7], bias=bias, coeffs=coeffs, shard_id=f"m-{i:04d}")
            for i in range(0, len(bundle.records), 7)
        ]
        micro_summary = reducer.summarize_stats(reducer.merge_shards(micro_shards))

        shuffled = list(bundle.records)
        random.Random(99).shuffle(shuffled)
        shuffled_summary = reducer.reduce_all(shuffled, bias=bias, coeffs=coeffs, partition_by_zone=False)

        for other in (sharded_summary, single_summary, micro_summary, shuffled_summary):
            self.assertEqual(other.valid_count, full_summary.valid_count)
            self.assertLessEqual(abs(other.weighted_mse - full_summary.weighted_mse), 1e-12)
            self.assertLessEqual(abs(other.mean_grad_bias - full_summary.mean_grad_bias), 1e-12)
            for a, b in zip(other.mean_grad_coeffs, full_summary.mean_grad_coeffs):
                self.assertLessEqual(abs(a - b), 1e-12)
            self.assertEqual(other.canonical_digest, full_summary.canonical_digest)

    def test_padded_and_zero_weight_records_contribute_strictly_zero(self) -> None:
        bundle = self._build_scaled_bundle()
        reducer = ZoneReducerService()
        bias = 0.25
        coeffs = (0.02, 0.01, -0.01, 0.03, 0.0, 0.01)

        all_sum = reducer.reduce_all(bundle.records, bias=bias, coeffs=coeffs)
        valid_only = [r for r in bundle.records if r.valid_mask]
        valid_sum = reducer.reduce_all(valid_only, bias=bias, coeffs=coeffs)

        self.assertGreater(all_sum.masked_count, 0)
        self.assertEqual(all_sum.valid_count, valid_sum.valid_count)
        self.assertAlmostEqual(all_sum.weighted_mse, valid_sum.weighted_mse, places=14)
        self.assertAlmostEqual(all_sum.mean_grad_bias, valid_sum.mean_grad_bias, places=14)
        self.assertEqual(all_sum.canonical_digest, valid_sum.canonical_digest)

    def test_zone_multipliers_downweight_and_exclude_zero_zones(self) -> None:
        bundle = self._build_scaled_bundle()
        reducer = ZoneReducerService()
        multipliers = {"OVEN-Z1": 1.0, "OVEN-Z2": 0.5, "OVEN-Z3": 1.0, "OVEN-Z4": 0.0}
        res = reducer.reduce_all(
            bundle.records,
            bias=0.22,
            coeffs=(0.0,) * 6,
            partition_by_zone=True,
            zone_multipliers=multipliers,
        )
        z4_valid = sum(1 for r in bundle.records if r.valid_mask and r.zone_id == "OVEN-Z4")
        total_valid = sum(1 for r in bundle.records if r.valid_mask)
        self.assertEqual(res.valid_count, total_valid - z4_valid)

    def test_empty_and_all_masked_shard_returns_zero_stats(self) -> None:
        bundle = self._build_scaled_bundle()
        masked_only = [r for r in bundle.records if not r.valid_mask]
        reducer = ZoneReducerService()
        empty_sum = reducer.reduce_all([], bias=0.2, coeffs=(0.0,) * 6)
        masked_sum = reducer.reduce_all(masked_only, bias=0.2, coeffs=(0.0,) * 6)
        for summary in (empty_sum, masked_sum):
            self.assertEqual(summary.valid_count, 0)
            self.assertEqual(summary.total_weight, 0.0)
            self.assertEqual(summary.weighted_mse, 0.0)
            self.assertEqual(summary.mean_grad_coeffs, (0.0,) * 6)

    def test_per_zone_numeric_summary_metrics(self) -> None:
        bundle = self._build_scaled_bundle()
        reducer = ZoneReducerService()
        zones = reducer.summarize_by_zone(bundle.records, bias=0.22, coeffs=(0.0,) * 6)
        self.assertEqual([z.zone_id for z in zones], ["OVEN-Z1", "OVEN-Z2", "OVEN-Z3", "OVEN-Z4"])
        for z in zones:
            self.assertGreater(z.valid_count, 0)
            self.assertGreaterEqual(z.rmse, 0.0)
            self.assertLessEqual(z.valid_ratio, 1.0)

    def test_merge_shards_independent_of_merge_order(self) -> None:
        bundle = self._build_scaled_bundle()
        reducer = ZoneReducerService()
        shards = [
            reducer.reduce_shard(bundle.records[i : i + 10], bias=0.2, coeffs=(0.01,) * 6, shard_id=f"p{i}")
            for i in range(0, len(bundle.records), 10)
        ]
        m1 = reducer.summarize_stats(reducer.merge_shards(shards))
        m2 = reducer.summarize_stats(reducer.merge_shards(list(reversed(shards))))
        self.assertEqual(m1.canonical_digest, m2.canonical_digest)
        self.assertEqual(m1.mean_grad_coeffs, m2.mean_grad_coeffs)


if __name__ == "__main__":
    unittest.main()
