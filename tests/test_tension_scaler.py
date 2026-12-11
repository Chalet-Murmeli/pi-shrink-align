"""Unit tests for shift-invariant tension scaling, sentinels, and zero-variance guard."""

from __future__ import annotations

import math
import unittest

from pi_shrink_align.film_intake import FilmZoneObservation, build_padded_slot
from pi_shrink_align.recipe_vault import RecipeVaultService
from pi_shrink_align.tension_scaler import TensionScalerService


def _sample_records(temp_offset: float = 0.0, constant_thickness: bool = False) -> list[FilmZoneObservation]:
    rows = []
    for i in range(10):
        rows.append(
            FilmZoneObservation(
                roll_id="PI-2026-R10",
                zone_id=f"OVEN-Z{(i % 3) + 1}",
                sample_seq=i,
                film_thickness_um=25.0 if constant_thickness else (20.0 + i * 2.5),
                md_draw_ratio=1.20 + i * 0.03,
                td_draw_ratio=1.15 + (i % 4) * 0.05,
                oven_temp_c=370.0 + i * 3.25 + temp_offset,
                dwell_sec=40.0 + i * 1.5,
                moisture_ppm=140.0 + i * 7.0,
                observed_shrink_pct=0.20 + i * 0.02,
                sample_weight=1.0 + (i % 3) * 0.5,
                is_padded=False,
                event_ts=1000.0 + i * 10.0,
            )
        )
    return rows


class TestTensionScaler(unittest.TestCase):
    def test_large_offset_oven_temp_shift_invariance(self) -> None:
        base_rows = _sample_records(temp_offset=0.0)
        shifted_rows = _sample_records(temp_offset=1e8)
        scaler = TensionScalerService()

        recipe_base, fit_base = scaler.fit_and_register_recipe(base_rows, recipe_name="base")
        recipe_shift, fit_shift = scaler.fit_and_register_recipe(shifted_rows, recipe_name="shifted")

        self.assertAlmostEqual(fit_base.moments[3].std, fit_shift.moments[3].std, places=10)
        self.assertAlmostEqual(recipe_base.feature_stds[3], recipe_shift.feature_stds[3], places=10)

        bundle_base = scaler.transform_batch(base_rows, recipe=recipe_base)
        bundle_shift = scaler.transform_batch(shifted_rows, recipe=recipe_shift)
        for rb, rs in zip(bundle_base.records, bundle_shift.records):
            for zb, zs in zip(rb.scaled_features, rs.scaled_features):
                self.assertAlmostEqual(zb, zs, delta=1e-8)

    def test_zero_variance_constant_thickness_guard(self) -> None:
        rows = _sample_records(constant_thickness=True)
        scaler = TensionScalerService()
        recipe, summary = scaler.fit_and_register_recipe(rows, recipe_name="const-gauge")
        self.assertIn("film_thickness_um", summary.constant_features)
        self.assertTrue(summary.moments[0].is_constant)

        bundle = scaler.transform_batch(rows, recipe=recipe)
        self.assertTrue(bundle.constant_feature_flags[0])
        for rec in bundle.records:
            self.assertTrue(rec.valid_mask)
            self.assertEqual(rec.scaled_features[0], 0.0)
            self.assertTrue(all(math.isfinite(v) for v in rec.scaled_features))

    def test_sentinel_and_padded_records_excluded_from_moments_and_transform(self) -> None:
        clean_rows = _sample_records()
        dirty_rows = list(clean_rows) + [
            build_padded_slot("PI-2026-R10", "OVEN-Z1", 99, 1200.0, filler_value=1e12),
            FilmZoneObservation(
                roll_id="PI-2026-R10",
                zone_id="OVEN-Z2",
                sample_seq=100,
                film_thickness_um=25.0,
                md_draw_ratio=1.3,
                td_draw_ratio=1.2,
                oven_temp_c=-999.0,
                dwell_sec=45.0,
                moisture_ppm=150.0,
                observed_shrink_pct=0.25,
                sample_weight=5.0,
                is_padded=False,
                event_ts=1210.0,
            ),
            FilmZoneObservation(
                roll_id="PI-2026-R10",
                zone_id="OVEN-Z3",
                sample_seq=101,
                film_thickness_um=25.0,
                md_draw_ratio=1.3,
                td_draw_ratio=1.2,
                oven_temp_c=380.0,
                dwell_sec=45.0,
                moisture_ppm=math.nan,
                observed_shrink_pct=0.25,
                sample_weight=2.0,
                is_padded=False,
                event_ts=1220.0,
            ),
        ]
        scaler = TensionScalerService()
        r_clean, _ = scaler.fit_and_register_recipe(clean_rows, recipe_name="clean")
        r_dirty, fit_dirty = scaler.fit_and_register_recipe(dirty_rows, recipe_name="dirty")

        self.assertEqual(fit_dirty.valid_records, len(clean_rows))
        self.assertEqual(fit_dirty.excluded_padded_records, 1)
        self.assertEqual(fit_dirty.excluded_sentinel_records, 2)
        for mc, md in zip(r_clean.feature_means, r_dirty.feature_means):
            self.assertAlmostEqual(mc, md, places=12)

        bundle = scaler.transform_batch(dirty_rows, recipe=r_dirty)
        self.assertEqual(bundle.valid_count, len(clean_rows))
        self.assertEqual(bundle.padded_count, 1)
        self.assertEqual(bundle.sentinel_count, 2)
        for rec in bundle.records[-3:]:
            self.assertFalse(rec.valid_mask)
            self.assertEqual(rec.effective_weight, 0.0)
            self.assertEqual(rec.scaled_features, (0.0,) * 6)

    def test_recipe_version_pinned_reads_from_vault(self) -> None:
        vault = RecipeVaultService(":memory:")
        try:
            scaler = TensionScalerService(vault=vault)
            r1, _ = scaler.fit_and_register_recipe(_sample_records(temp_offset=0.0), recipe_name="v1")
            r2, _ = scaler.fit_and_register_recipe(_sample_records(temp_offset=50.0), recipe_name="v2")
            self.assertNotEqual(r1.version_id, r2.version_id)

            active_bundle = scaler.transform_batch(_sample_records(temp_offset=50.0))
            self.assertEqual(active_bundle.recipe_version_id, r2.version_id)

            pinned_bundle = scaler.transform_batch(_sample_records(temp_offset=0.0), recipe_version_id=r1.version_id)
            self.assertEqual(pinned_bundle.recipe_version_id, r1.version_id)
        finally:
            vault.close()

    def test_all_masked_batch_produces_safe_defaults(self) -> None:
        padded = [build_padded_slot("PI-R0", "OVEN-Z1", i, 100.0 + i) for i in range(4)]
        scaler = TensionScalerService()
        recipe, summary = scaler.fit_and_register_recipe(padded, recipe_name="empty-valid")
        self.assertEqual(summary.valid_records, 0)
        self.assertEqual(len(summary.constant_features), 6)
        bundle = scaler.transform_batch(padded, recipe=recipe)
        self.assertEqual(bundle.valid_count, 0)
        self.assertEqual(bundle.total_effective_weight, 0.0)

    def test_invalid_recipe_dimensions_raise_value_error(self) -> None:
        vault = RecipeVaultService(":memory:")
        try:
            bad = vault.register_recipe_version("bad-dim", [1.0, 2.0], [1.0, 1.0])
            scaler = TensionScalerService(vault=vault)
            with self.assertRaises(ValueError):
                scaler.transform_batch(_sample_records()[:2], recipe=bad)
        finally:
            vault.close()


if __name__ == "__main__":
    unittest.main()
