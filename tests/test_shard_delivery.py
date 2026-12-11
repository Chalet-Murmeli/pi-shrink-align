"""Tests for shard retransmission dedup, confirmation lifecycle, immutability,
concurrent retry parity, audit evidence, HTTP routes, and CLI replay."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import io
import json
import threading
import unittest
from unittest import mock

from pi_shrink_align.cli import main as cli_main
from pi_shrink_align.film_intake.contracts import FilmZoneObservation
from pi_shrink_align.film_intake.service import build_padded_slot
from pi_shrink_align.film_replay import FilmReplayService, generate_synthetic_roll_stream
from pi_shrink_align.http_api import ShrinkAlignApp, dispatch_request
from pi_shrink_align.shard_delivery import (
    ConfirmationNotReadyError,
    ConfirmPolicy,
    ShardDeliveryService,
    deduplicate_observations,
    run_retransmission_scenario,
)
from pi_shrink_align.shard_delivery.dedup import compute_effective_digest
from pi_shrink_align.shard_delivery.engine import BatchPredictionComputer, max_weight_diff
from pi_shrink_align.shard_retransmission import ShardRetransmissionService
from pi_shrink_align.batch_confirmation import BatchConfirmationService
from pi_shrink_align.retransmission import RetransmissionService


def _obs(seq: int, zone: str = "OVEN-Z1", *, roll: str = "PI-TEST-R1", ts: float = 1_760_000_000.0) -> FilmZoneObservation:
    return FilmZoneObservation(
        roll, zone, seq, 30.0 + seq * 0.2, 1.3, 1.25, 380.0 + seq, 45.0, 150.0,
        0.3 + seq * 0.01, 1.0, False, ts + seq * 10.0,
    )


class TestDedupIdentity(unittest.TestCase):
    def test_duplicate_samples_and_empty_slots_collapse_to_canonical_set(self) -> None:
        rows = [
            _obs(1), _obs(1), _obs(2, "OVEN-Z2"),
            build_padded_slot("PI-TEST-R1", "OVEN-Z1", 900_001, 1_760_000_010.0, 1e9),
            FilmZoneObservation(
                "PI-TEST-R1", "OVEN-Z1", 3, 31.0, 1.3, 1.25, 383.0, 45.0, 150.0,
                0.33, 0.0, False, 1_760_000_030.0,
            ),
        ]
        report = deduplicate_observations(rows)
        self.assertEqual(report.total_rows, 5)
        self.assertEqual(report.empty_slot_rows, 2)  # explicit padded + zero weight
        self.assertEqual(report.active_rows, 3)
        self.assertEqual(report.unique_count, 2)
        self.assertEqual(report.duplicate_rows, 1)
        self.assertEqual([o.sample_seq for o in report.unique_records], [1, 2])

    def test_digest_invariant_to_order_duplicates_and_extra_empty_slots(self) -> None:
        clean = [_obs(i, zone=f"OVEN-Z{(i % 3) + 1}") for i in range(8)]
        d_clean = compute_effective_digest(clean, cutoff_ts=1_760_000_500.0)
        dirty = list(reversed(clean)) + [clean[0], clean[3]]
        dirty += [build_padded_slot("PI-TEST-R1", "OVEN-Z1", 9_000_000 + i, 1_760_000_000.0) for i in range(5)]
        report = deduplicate_observations(dirty)
        d_dirty = compute_effective_digest(report.unique_records, cutoff_ts=1_760_000_500.0)
        self.assertEqual(d_clean, d_dirty)
        self.assertEqual(report.unique_count, 8)
        self.assertEqual(report.duplicate_rows, 2)
        self.assertEqual(report.empty_slot_rows, 5)

    def test_conflicting_same_key_is_counted_and_winner_is_order_independent(self) -> None:
        a = _obs(1)
        b = FilmZoneObservation(
            a.roll_id, a.zone_id, a.sample_seq, a.film_thickness_um + 1.0,
            a.md_draw_ratio, a.td_draw_ratio, a.oven_temp_c, a.dwell_sec,
            a.moisture_ppm, a.observed_shrink_pct, a.sample_weight, a.is_padded, a.event_ts,
        )
        r1 = deduplicate_observations([a, b])
        r2 = deduplicate_observations([b, a])
        self.assertEqual(r1.conflicting_key_count, 1)
        self.assertEqual(r2.conflicting_key_count, 1)
        self.assertEqual(r1.unique_records[0], r2.unique_records[0])


class TestDeliveryLifecycleParity(unittest.TestCase):
    def _build_scenario_parts(self, count: int = 24, seed: int = 2611):
        from pi_shrink_align.shard_delivery.scenario import build_clean_approval_batch

        zones = ("OVEN-Z1", "OVEN-Z2", "OVEN-Z3", "OVEN-Z4")
        clean, cutoff = build_clean_approval_batch(count=count, seed=seed, zones=zones)
        by_zone = {z: [o for o in clean if o.zone_id == z] for z in zones}
        return zones, clean, cutoff, by_zone

    def test_partial_delivery_blocks_confirm_but_gives_provisional_prediction(self) -> None:
        zones, clean, cutoff, by_zone = self._build_scenario_parts()
        service = ShardDeliveryService(
            confirm_policy=ConfirmPolicy(require_all_expected_shards=True),
        )
        try:
            for zid in zones[:-1]:
                payload = list(by_zone[zid]) + [by_zone[zid][0]]
                payload += [build_padded_slot(clean[0].roll_id, zid, 9_100_000, cutoff)]
                receipt = service.submit(
                    "batch-life", payload, shard_id=zid,
                    expected_shard_ids=zones, cutoff_ts=cutoff,
                )
                self.assertFalse(receipt.rewritten)

            status = service.confirmation_status("batch-life")
            self.assertFalse(status.can_confirm)
            self.assertEqual(status.missing_shard_ids, (zones[-1],))
            self.assertEqual(set(status.received_shard_ids), set(zones[:-1]))

            view = service.get_prediction("batch-life")
            self.assertEqual(view.status, "open")
            self.assertEqual(view.valid_count, sum(len(by_zone[z]) for z in zones[:-1]))
            self.assertTrue(all(math_finite(v) for v in (view.bias, *view.coeffs)))

            with self.assertRaises(ConfirmationNotReadyError) as ctx:
                service.confirm_batch("batch-life")
            self.assertEqual(ctx.exception.status.missing_shard_ids, (zones[-1],))
        finally:
            service.close()

    def test_late_dirty_shard_then_confirm_matches_clean_whole_batch_exactly(self) -> None:
        zones, clean, cutoff, by_zone = self._build_scenario_parts()
        computer = BatchPredictionComputer(use_guard=True)
        service = ShardDeliveryService(
            computer=computer,
            confirm_policy=ConfirmPolicy(require_all_expected_shards=True),
        )
        try:
            for zid in zones[:-1]:
                service.submit(
                    "batch-parity", list(by_zone[zid]) + [by_zone[zid][0], by_zone[zid][-1]],
                    shard_id=zid, expected_shard_ids=zones, cutoff_ts=cutoff,
                )
            late_rows = list(by_zone[zones[-1]])
            dirty_late = late_rows + late_rows  # every sample duplicated
            dirty_late += [build_padded_slot(clean[0].roll_id, zones[-1], 9_200_000 + i, cutoff) for i in range(4)]
            receipt = service.submit(
                "batch-parity", dirty_late, shard_id=zones[-1],
                expected_shard_ids=zones, cutoff_ts=cutoff,
            )
            self.assertEqual(receipt.outcome, "merged")
            status = service.confirmation_status("batch-parity")
            self.assertTrue(status.can_confirm)
            self.assertEqual(status.unique_active_count, len(clean))
            self.assertGreater(status.duplicate_collapsed_count, 0)
            self.assertGreater(status.empty_ignored_count, 0)

            reference = computer.compute(clean, batch_id="clean-ref", cutoff_ts=cutoff)
            prediction = service.confirm_batch("batch-parity", reason="all-shards-in")
            w_diff = max_weight_diff(
                prediction.bias, prediction.coeffs,
                reference.step.after_weights.bias, reference.step.after_weights.coeffs,
            )
            self.assertLessEqual(w_diff, 1e-11)
            self.assertEqual(prediction.effective_digest, reference.effective_digest)
            self.assertEqual(prediction.prediction_digest, reference.prediction_digest)
            self.assertEqual(prediction.valid_count, len(clean))

            # Audit recomputation reproduces the sealed basis.
            audit = service.get_audit_report("batch-parity")
            self.assertTrue(audit.recomputed_digest_match)
            self.assertIsNotNone(audit.recomputed_weight_max_diff)
            self.assertLessEqual(audit.recomputed_weight_max_diff, 1e-11)
            event_types = {e.event_type for e in audit.events}
            self.assertIn("batch_confirmed", event_types)
            self.assertIn("duplicate_samples_collapsed", event_types)
            self.assertIn("empty_slots_ignored", event_types)
        finally:
            service.close()

    def test_confirmed_prediction_is_immutable_under_all_retransmission_variants(self) -> None:
        zones, clean, cutoff, _ = self._build_scenario_parts(count=20, seed=3301)
        service2 = ShardDeliveryService(
            confirm_policy=ConfirmPolicy(require_all_expected_shards=False, min_shard_quorum=1),
        )
        try:
            service2.submit("batch-sealed-2", clean, shard_id="full", cutoff_ts=cutoff, auto_confirm=True)
            sealed = service2.confirm_batch("batch-sealed-2")
            original_digest = sealed.prediction_digest
            original_bias = sealed.bias
            original_coeffs = sealed.coeffs

            variants = []
            shuffled = list(clean)
            import random
            random.Random(1).shuffle(shuffled)
            variants.append(("shuffled-plus-empties", shuffled + [
                build_padded_slot(clean[0].roll_id, "OVEN-Z1", 9_300_000 + i, cutoff) for i in range(7)]))
            variants.append(("duplicated", [row for row in clean for _ in range(2)]))
            variants.append(("raw-dicts", [asdict(o) for o in clean]))
            for name, payload in variants:
                r = service2.submit("batch-sealed-2", payload, shard_id=f"retry-{name}", cutoff_ts=cutoff)
                self.assertEqual(r.outcome, "confirmed_replay", name)
                self.assertFalse(r.rewritten, name)
                self.assertEqual(r.prediction.prediction_digest, original_digest, name)
                self.assertEqual(r.prediction.bias, original_bias, name)
                self.assertEqual(r.prediction.coeffs, original_coeffs, name)

            # A genuinely new reading after sealing is evidence-only.
            late = _obs(999, zone="OVEN-Z6", ts=cutoff - 20_000)
            self.assertLess(late.event_ts, cutoff)
            r_late = service2.submit("batch-sealed-2", [late], shard_id="very-late", cutoff_ts=cutoff)
            self.assertEqual(r_late.outcome, "late_after_confirm")
            self.assertEqual(r_late.prediction.prediction_digest, original_digest)
            self.assertIn((late.roll_id, late.zone_id, late.sample_seq, round(late.event_ts, 6)), r_late.late_new_keys)
            view = service2.get_prediction("batch-sealed-2")
            self.assertEqual(view.prediction_digest, original_digest)
        finally:
            service2.close()

    def test_deadline_policy_allows_partial_confirm_after_deadline(self) -> None:
        service = ShardDeliveryService()
        try:
            rows = [_obs(i) for i in range(6)]
            policy = ConfirmPolicy(
                require_all_expected_shards=True, deadline_ts=1000.0, confirm_after_deadline=True,
            )
            service.submit(
                "batch-deadline", rows[:3], shard_id="S1",
                expected_shard_ids=["S1", "S2"], policy=policy, now=500.0,
            )
            early = service.confirmation_status("batch-deadline", now=500.0)
            self.assertFalse(early.can_confirm)
            late = service.confirmation_status("batch-deadline", now=1000.0)
            self.assertTrue(late.can_confirm)
            pred = service.confirm_batch("batch-deadline", now=1000.0, reason="deadline-quorum")
            self.assertEqual(pred.valid_count, 3)
        finally:
            service.close()


class TestConcurrentRetransmission(unittest.TestCase):
    def test_concurrent_identical_retries_all_return_original_result(self) -> None:
        clean, cutoff = generate_synthetic_roll_stream(count=32, seed=4242, inject_padded=0, inject_future=0)
        service = ShardDeliveryService(confirm_policy=ConfirmPolicy(require_all_expected_shards=False))
        try:
            service.submit("batch-conc", clean, shard_id="full", cutoff_ts=cutoff, auto_confirm=True)
            sealed = service.confirm_batch("batch-conc")
            target_digest = sealed.prediction_digest

            dirty = list(clean)
            dirty += [clean[0], clean[5], clean[10]]
            dirty += [build_padded_slot(clean[0].roll_id, "OVEN-Z1", 9_400_000 + i, cutoff) for i in range(4)]
            barrier = threading.Barrier(16)

            def worker(i: int):
                barrier.wait()
                receipt = service.submit(
                    "batch-conc", dirty if i % 2 else list(reversed(dirty)),
                    shard_id="concurrent-retry", cutoff_ts=cutoff,
                )
                return receipt.outcome, receipt.prediction.prediction_digest if receipt.prediction else None

            with ThreadPoolExecutor(max_workers=16) as pool:
                results = list(pool.map(worker, range(96)))
            self.assertEqual({outcome for outcome, _ in results}, {"confirmed_replay"})
            self.assertEqual({digest for _, digest in results}, {target_digest})

            # Concurrent confirm calls are idempotent and return the same seal.
            def confirm_worker(_: int):
                return service.confirm_batch("batch-conc").prediction_digest

            with ThreadPoolExecutor(max_workers=8) as pool:
                confirm_digests = list(pool.map(confirm_worker, range(16)))
            self.assertEqual(set(confirm_digests), {target_digest})

            audit = service.get_audit_report("batch-conc")
            replay_events = [e for e in audit.events if e.event_type == "confirmed_prediction_replayed"]
            self.assertGreaterEqual(len(replay_events), 96)
        finally:
            service.close()

    def test_concurrent_first_submissions_with_auto_confirm_share_one_seal(self) -> None:
        clean, cutoff = generate_synthetic_roll_stream(count=24, seed=4343, inject_padded=0, inject_future=0)
        service = ShardDeliveryService(confirm_policy=ConfirmPolicy(require_all_expected_shards=False))
        try:
            barrier = threading.Barrier(12)

            def worker(_: int):
                barrier.wait()
                receipt = service.submit(
                    "batch-race", clean, shard_id="full", cutoff_ts=cutoff, auto_confirm=True,
                )
                return receipt.outcome, receipt.prediction.prediction_digest if receipt.prediction else None

            with ThreadPoolExecutor(max_workers=12) as pool:
                results = list(pool.map(worker, range(48)))
            digests = {d for _, d in results}
            self.assertEqual(len(digests), 1)
            self.assertIn("confirmed", {o for o, _ in results} | {"confirmed_replay"})
            sealed = service.confirm_batch("batch-race")
            self.assertEqual(sealed.prediction_digest, next(iter(digests)))
        finally:
            service.close()


class TestHttpAndCliIntegration(unittest.TestCase):
    def test_http_batches_accept_retransmit_with_extra_empty_slots_and_duplicates(self) -> None:
        app = ShrinkAlignApp(db_path=":memory:", auto_seed=True)
        try:
            _, health = dispatch_request("GET", "/healthz", None, app)
            stream, cutoff = generate_synthetic_roll_stream(count=20, seed=5151, inject_padded=2, inject_future=1)
            base = [asdict(o) for o in stream]
            payload = {
                "batch_id": "http-retrans", "cutoff_ts": cutoff,
                "expected_version_id": health["active_version_id"],
                "expected_step_index": 0, "micro_batch_size": 5, "fixed_width": 6,
                "records": base,
            }
            c1, r1 = dispatch_request("POST", "/api/film/batches", payload, app)
            self.assertEqual(int(c1), 200, r1)
            self.assertEqual(r1["status"], "committed")
            ckpt_id = r1["checkpoint"]["checkpoint_id"]

            extra_empty = [
                asdict(build_padded_slot("PI-2026-R1101", "OVEN-Z1", 9_500_000 + i, cutoff - 100.0, 1e9))
                for i in range(6)
            ]
            import copy
            retrans = list(base) + extra_empty + [copy.deepcopy(base[i]) for i in (0, 3, 6)]
            import random
            random.Random(9).shuffle(retrans)
            retry_payload = dict(payload)
            retry_payload["records"] = retrans
            c2, r2 = dispatch_request("POST", "/api/film/batches", retry_payload, app)
            self.assertEqual(int(c2), 200, r2)
            self.assertTrue(r2["idempotent_replay"])
            self.assertEqual(r2["checkpoint"]["checkpoint_id"], ckpt_id)
            self.assertEqual(r2["dedup"]["unique_active_count"], 20)
            self.assertGreaterEqual(r2["dedup"]["empty_slot_count"], 8)

            def hit(_: int):
                code, body = dispatch_request("POST", "/api/film/batches", retry_payload, app)
                return int(code), body["checkpoint"]["checkpoint_id"]
            with ThreadPoolExecutor(max_workers=16) as pool:
                concurrent = list(pool.map(hit, range(48)))
            self.assertTrue(all(code == 200 and cid == ckpt_id for code, cid in concurrent))
        finally:
            app.close()

    def test_http_delivery_routes_lifecycle_and_audit(self) -> None:
        app = ShrinkAlignApp(db_path=":memory:", auto_seed=True)
        try:
            clean, cutoff = generate_synthetic_roll_stream(count=24, seed=5252, inject_padded=0, inject_future=0)
            records = [asdict(o) for o in clean]
            c, r = dispatch_request("POST", "/api/film/delivery/submit", {
                "batch_id": "http-delivery", "records": records[:12], "shard_id": "S1",
                "expected_shard_ids": ["S1", "S2"], "cutoff_ts": cutoff,
            }, app)
            self.assertEqual(int(c), 200)
            self.assertFalse(r["delivery"]["confirmation"]["can_confirm"])

            c, r = dispatch_request("POST", "/api/film/delivery/confirm", {"batch_id": "http-delivery"}, app)
            self.assertEqual(int(c), 409)
            self.assertIn("missing_expected_shards:S2", r["confirmation"]["reasons"][0])

            c, r = dispatch_request("POST", "/api/film/delivery/submit", {
                "batch_id": "http-delivery", "records": records[12:] + records[:2],
                "shard_id": "S2", "expected_shard_ids": ["S1", "S2"], "cutoff_ts": cutoff,
            }, app)
            self.assertEqual(int(c), 200)
            self.assertTrue(r["delivery"]["confirmation"]["can_confirm"])

            c, r = dispatch_request("POST", "/api/film/delivery/confirm", {
                "batch_id": "http-delivery", "reason": "http-shift-seal",
            }, app)
            self.assertEqual(int(c), 200, r)
            digest = r["prediction"]["prediction_digest"]
            self.assertEqual(r["prediction"]["valid_count"], 24)

            c, st = dispatch_request("GET", "/api/film/delivery/status?batch_id=http-delivery", None, app)
            self.assertEqual(int(c), 200)
            self.assertEqual(st["confirmation"]["state"], "confirmed")
            self.assertEqual(st["prediction"]["prediction_digest"], digest)

            c, au = dispatch_request("GET", "/api/film/delivery/audit?batch_id=http-delivery", None, app)
            self.assertEqual(int(c), 200)
            self.assertTrue(au["recomputed_digest_match"])
            self.assertEqual(au["recomputed_weight_max_diff"], 0.0)

            c, pr = dispatch_request("GET", "/api/film/predict?batch_id=http-delivery", None, app)
            self.assertEqual(int(c), 200)
            self.assertEqual(pr["status"], "confirmed")

            c, missing = dispatch_request("GET", "/api/film/delivery/audit?batch_id=ghost", None, app)
            self.assertEqual(int(c), 404)
            c, bad = dispatch_request("POST", "/api/film/delivery/submit", {"batch_id": "", "records": []}, app)
            self.assertEqual(int(c), 422)

            _, routes = dispatch_request("GET", "/routes", None, app)
            paths = {item["path"] for item in routes["routes"]}
            self.assertIn("/api/film/delivery/submit", paths)
            self.assertIn("/api/film/delivery/confirm", paths)
            self.assertIn("/api/film/delivery/audit", paths)
            self.assertIn("/api/film/predict", paths)
        finally:
            app.close()

    def test_cli_shard_replay_command_and_alias_exit_zero(self) -> None:
        for argv in (
            ["shard-replay", "--items", "24", "--workers", "4", "--calls", "16"],
            ["retransmit", "--items", "20", "--workers", "2", "--calls", "8"],
        ):
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = cli_main(argv)
            self.assertEqual(rc, 0, buf.getvalue()[-2000:])
            parsed = json.loads(buf.getvalue())
            self.assertTrue(parsed["passed"], [c for c in parsed["checks"] if not c["passed"]])
            self.assertGreaterEqual(parsed["clean_max_weight_diff"], 0.0)
            self.assertEqual(parsed["concurrent_failures"], 0)
            self.assertTrue(parsed["concurrent_all_same_prediction"])
            self.assertTrue(parsed["audit_recomputed_match"])

    def test_film_replay_service_delegates_shard_scenario(self) -> None:
        report = FilmReplayService().run_shard_retransmission_replay(count=20, calls=8, workers=2)
        self.assertTrue(report.passed)
        self.assertEqual(report.clean_sample_count, 20)


class TestPackageAliases(unittest.TestCase):
    def test_alias_packages_resolve_to_canonical_service(self) -> None:
        self.assertIs(ShardRetransmissionService, ShardDeliveryService)
        self.assertIs(BatchConfirmationService, ShardDeliveryService)
        self.assertIs(RetransmissionService, ShardDeliveryService)

    def test_standalone_scenario_report_passes_with_small_load(self) -> None:
        report = run_retransmission_scenario(count=18, workers=2, calls=8)
        self.assertTrue(report.passed)
        self.assertTrue(all(check.passed for check in report.checks))


def math_finite(value: float) -> bool:
    import math
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


if __name__ == "__main__":
    unittest.main()
