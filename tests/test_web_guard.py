"""Unit tests for cross-zone oven deviation arbitration and quarantine."""

from __future__ import annotations

import unittest

from pi_shrink_align.web_guard import WebGuardPolicy, WebGuardService
from pi_shrink_align.zone_reducer import ZoneNumericSummary


def _zone(zone_id: str, rmse: float, valid: int = 10, masked: int = 0) -> ZoneNumericSummary:
    total = valid + masked
    return ZoneNumericSummary(
        zone_id=zone_id,
        valid_count=valid,
        masked_count=masked,
        total_weight=float(valid),
        weighted_mse=rmse * rmse,
        rmse=rmse,
        mean_residual=rmse * 0.5,
        max_abs_residual=rmse * 1.4,
        valid_ratio=(valid / total) if total > 0 else 0.0,
    )


class TestWebGuard(unittest.TestCase):
    def test_healthy_zones_receive_unit_multipliers(self) -> None:
        guard = WebGuardService(WebGuardPolicy(max_zone_rmse_pct=0.45, quarantine_rmse_pct=0.90))
        zones = [
            _zone("OVEN-Z1", 0.08),
            _zone("OVEN-Z2", 0.09),
            _zone("OVEN-Z3", 0.11),
            _zone("OVEN-Z4", 0.10),
        ]
        rep = guard.arbitrate_zones(zones, roll_by_zone={z.zone_id: "PI-R1" for z in zones})
        self.assertEqual(rep.healthy_zone_count, 4)
        self.assertEqual(rep.quarantined_zone_count, 0)
        self.assertFalse(rep.all_zones_quarantined)
        self.assertEqual(dict(rep.zone_multipliers), {z.zone_id: 1.0 for z in zones})

    def test_extreme_outlier_oven_zone_quarantined(self) -> None:
        guard = WebGuardService()
        zones = [
            _zone("OVEN-Z1", 0.07),
            _zone("OVEN-Z2", 0.08),
            _zone("OVEN-Z3", 0.09),
            _zone("OVEN-Z4", 1.85),
        ]
        rep = guard.arbitrate_zones(zones, roll_by_zone={z.zone_id: "PI-R2" for z in zones})
        self.assertEqual(rep.healthy_zone_count, 3)
        self.assertEqual(rep.quarantined_zone_count, 1)
        self.assertEqual(rep.zone_multipliers["OVEN-Z4"], 0.0)
        self.assertEqual(rep.quarantines[0].zone_id, "OVEN-Z4")
        self.assertEqual(rep.quarantines[0].roll_id, "PI-R2")

    def test_elevated_zone_smoothly_downweighted(self) -> None:
        guard = WebGuardService(WebGuardPolicy(max_zone_rmse_pct=0.40, quarantine_rmse_pct=0.90, downweight_floor=0.20))
        zones = [
            _zone("OVEN-Z1", 0.32),
            _zone("OVEN-Z2", 0.39),
            _zone("OVEN-Z3", 0.58),
        ]
        rep = guard.arbitrate_zones(zones)
        self.assertEqual(rep.downweighted_zone_count, 1)
        self.assertEqual(rep.quarantined_zone_count, 0)
        w = rep.zone_multipliers["OVEN-Z3"]
        self.assertGreaterEqual(w, 0.20)
        self.assertLess(w, 1.0)

    def test_low_valid_ratio_zone_quarantined(self) -> None:
        guard = WebGuardService(WebGuardPolicy(min_valid_ratio=0.30))
        zones = [
            _zone("OVEN-Z1", 0.08, valid=10, masked=0),
            _zone("OVEN-Z2", 0.08, valid=2, masked=18),
        ]
        rep = guard.arbitrate_zones(zones)
        self.assertEqual(rep.quarantined_zone_count, 1)
        self.assertEqual(rep.quarantines[0].reason, "valid_ratio_below_safety_floor")
        self.assertEqual(rep.zone_multipliers["OVEN-Z2"], 0.0)

    def test_all_zones_quarantined_flag_and_vault_tuples(self) -> None:
        guard = WebGuardService()
        zones = [_zone("OVEN-Z1", 2.1), _zone("OVEN-Z2", 0.0, valid=0, masked=8)]
        rep = guard.arbitrate_zones(zones, roll_by_zone={"OVEN-Z1": "R9", "OVEN-Z2": "R9"})
        self.assertTrue(rep.all_zones_quarantined)
        tuples = guard.to_vault_quarantine_tuples(rep)
        self.assertEqual(len(tuples), 2)
        self.assertEqual(tuples[0][0], "R9")

    def test_policy_validation_rejects_invalid_thresholds(self) -> None:
        with self.assertRaises(ValueError):
            WebGuardService(WebGuardPolicy(max_zone_rmse_pct=0.8, quarantine_rmse_pct=0.4))
        with self.assertRaises(ValueError):
            WebGuardService(WebGuardPolicy(downweight_floor=1.5))


if __name__ == "__main__":
    unittest.main()
