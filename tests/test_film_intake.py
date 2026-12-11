"""Unit tests for polyimide film intake slicing, masking, and future cutoff."""

from __future__ import annotations

import math
import unittest

from pi_shrink_align.film_intake import (
    FilmIntakeService,
    FilmZoneObservation,
    IntakeConfig,
    build_padded_slot,
    parse_observation_record,
)


def _make_obs(
    seq: int,
    zone_id: str = "OVEN-Z1",
    event_ts: float = 1000.0,
    weight: float = 1.0,
    is_padded: bool = False,
) -> FilmZoneObservation:
    return FilmZoneObservation(
        roll_id="PI-2026-R01",
        zone_id=zone_id,
        sample_seq=seq,
        film_thickness_um=25.0 + seq * 0.5,
        md_draw_ratio=1.30,
        td_draw_ratio=1.25,
        oven_temp_c=380.0 + seq,
        dwell_sec=45.0,
        moisture_ppm=150.0,
        observed_shrink_pct=0.25 + seq * 0.01,
        sample_weight=weight,
        is_padded=is_padded,
        event_ts=event_ts,
    )


class TestFilmIntake(unittest.TestCase):
    def test_parse_observation_record_validates_fields(self) -> None:
        raw = {
            "roll_id": "PI-R09",
            "zone_id": "OVEN-Z2",
            "sample_seq": 7,
            "film_thickness_um": 38.0,
            "md_draw_ratio": 1.4,
            "td_draw_ratio": 1.3,
            "oven_temp_c": 392.5,
            "dwell_sec": 50.0,
            "moisture_ppm": 120.0,
            "observed_shrink_pct": 0.31,
            "sample_weight": 1.5,
            "event_ts": 1760000100.0,
        }
        obs = parse_observation_record(raw)
        self.assertEqual(obs.roll_id, "PI-R09")
        self.assertEqual(obs.zone_id, "OVEN-Z2")
        self.assertEqual(obs.sample_seq, 7)
        self.assertAlmostEqual(obs.oven_temp_c, 392.5)
        with self.assertRaises(ValueError):
            parse_observation_record({**raw, "roll_id": ""})
        with self.assertRaises(ValueError):
            parse_observation_record({k: v for k, v in raw.items() if k != "oven_temp_c"})

    def test_future_window_cutoff_isolation(self) -> None:
        cutoff = 1050.0
        records = [
            _make_obs(1, event_ts=1000.0),
            _make_obs(2, event_ts=1050.0),
            _make_obs(3, event_ts=1050.001),
            _make_obs(4, event_ts=2000.0),
            _make_obs(5, event_ts=math.nan),
        ]
        svc = FilmIntakeService(IntakeConfig(cutoff_ts=cutoff, micro_batch_size=4))
        rep = svc.ingest(records)
        self.assertEqual(rep.dropped_future_count, 3)
        self.assertEqual([obs.sample_seq for obs in rep.accepted], [1, 2])
        self.assertEqual(rep.active_count, 2)

    def test_padded_slots_zero_contribution_tagging(self) -> None:
        records = [
            _make_obs(1, weight=1.5, is_padded=False),
            _make_obs(2, weight=9.0, is_padded=True),
            _make_obs(3, weight=0.0, is_padded=False),
            _make_obs(4, weight=-2.0, is_padded=False),
            build_padded_slot("PI-2026-R01", "OVEN-Z1", 5, 1000.0, filler_value=1e12),
        ]
        svc = FilmIntakeService(IntakeConfig(micro_batch_size=5))
        rep = svc.ingest(records)
        self.assertEqual(rep.active_count, 1)
        self.assertEqual(rep.padded_count, 4)
        self.assertEqual(rep.masked_zero_weight_count, 2)
        for obs in rep.accepted:
            if obs.sample_seq != 1:
                self.assertTrue(obs.is_padded)
                self.assertEqual(obs.sample_weight, 0.0)
                self.assertFalse(svc.is_slot_active(obs))

    def test_fixed_width_micro_batch_slicing(self) -> None:
        records = [_make_obs(i, event_ts=1000.0 + i) for i in range(5)]
        svc = FilmIntakeService(IntakeConfig(micro_batch_size=3, fixed_width=4, pad_filler_value=-999.0))
        rep = svc.ingest(records)
        self.assertEqual(len(rep.slices), 2)
        self.assertEqual(len(rep.slices[0].observations), 4)
        self.assertEqual(rep.slices[0].active_count, 3)
        self.assertEqual(rep.slices[0].padded_count, 1)
        self.assertEqual(len(rep.slices[1].observations), 4)
        self.assertEqual(rep.slices[1].active_count, 2)
        self.assertEqual(rep.slices[1].padded_count, 2)

    def test_zone_shard_deterministic_partitioning(self) -> None:
        records = [
            _make_obs(3, zone_id="OVEN-Z3"),
            _make_obs(2, zone_id="OVEN-Z1"),
            _make_obs(1, zone_id="OVEN-Z1"),
            _make_obs(4, zone_id="OVEN-Z2"),
        ]
        svc = FilmIntakeService()
        shards = svc.partition_zone_shards(records)
        self.assertEqual([s.zone_id for s in shards], ["OVEN-Z1", "OVEN-Z2", "OVEN-Z3"])
        self.assertEqual([o.sample_seq for o in shards[0].observations], [1, 2])

    def test_payload_digest_invariant_to_row_order(self) -> None:
        records = [_make_obs(i, zone_id=f"OVEN-Z{(i % 3) + 1}", event_ts=1000.0 + i) for i in range(6)]
        svc = FilmIntakeService()
        d_fwd = svc.compute_payload_digest(records, cutoff_ts=2000.0)
        d_rev = svc.compute_payload_digest(list(reversed(records)), cutoff_ts=2000.0)
        self.assertEqual(d_fwd, d_rev)
        self.assertNotEqual(d_fwd, svc.compute_payload_digest(records, cutoff_ts=2001.0))


if __name__ == "__main__":
    unittest.main()
