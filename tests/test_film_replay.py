"""Unit tests for five-way parity replay, rollback replay, and memory benchmark."""

from __future__ import annotations

import unittest

from pi_shrink_align.film_replay import FilmReplayService, generate_synthetic_roll_stream


class TestFilmReplay(unittest.TestCase):
    def test_five_way_parity_standard_regime(self) -> None:
        replay = FilmReplayService(parity_tol=1e-11)
        rep = replay.run_five_way_parity(count=44, seed=1101, micro_batch_size=7, oven_temp_offset=0.0)
        self.assertTrue(rep.passed)
        self.assertEqual(len(rep.outcomes), 5)
        self.assertLessEqual(rep.max_weight_diff, 1e-11)
        self.assertLessEqual(rep.max_grad_diff, 1e-11)
        self.assertLessEqual(rep.max_loss_diff, 1e-11)
        self.assertEqual(rep.dropped_future_count, 4)

    def test_five_way_parity_large_oven_offset_regime(self) -> None:
        replay = FilmReplayService(parity_tol=1e-11)
        rep = replay.run_five_way_parity(count=44, seed=1102, micro_batch_size=5, oven_temp_offset=1e8)
        self.assertTrue(rep.passed)
        self.assertEqual(rep.oven_temp_offset, 1e8)
        self.assertLessEqual(rep.max_weight_diff, 1e-11)

    def test_rollback_dirty_state_isolation_replay(self) -> None:
        replay = FilmReplayService()
        rep = replay.run_rollback_isolation_replay(seed=1101)
        self.assertTrue(rep.passed)
        self.assertTrue(rep.stale_lock_rejected)
        self.assertTrue(rep.idempotent_replay_verified)
        self.assertTrue(rep.conflict_digest_rejected)
        self.assertTrue(rep.rollback_restored_exact_weights)
        self.assertTrue(rep.dirty_quarantines_isolated)
        self.assertTrue(rep.post_rollback_commit_succeeded)
        self.assertEqual(rep.final_step_index, rep.restored_step_index + 1)

    def test_streaming_memory_benchmark_bounded_peak(self) -> None:
        replay = FilmReplayService()
        bench = replay.run_memory_benchmark(num_items=120, num_batches=6, seed=1101)
        self.assertEqual(bench.total_items, 120)
        self.assertEqual(bench.total_batches, 6)
        self.assertEqual(bench.valid_items_processed, 120)
        self.assertGreater(bench.items_per_sec, 0.0)
        self.assertLess(bench.peak_memory_kib, 25_000.0)
        self.assertLessEqual(bench.parity_max_diff, 1e-11)

    def test_synthetic_stream_injects_expected_faults(self) -> None:
        stream, cutoff = generate_synthetic_roll_stream(
            count=20, seed=7, inject_padded=3, inject_future=2, outlier_zone="OVEN-Z2"
        )
        self.assertEqual(len(stream), 25)
        self.assertEqual(sum(1 for o in stream if o.is_padded), 3)
        self.assertEqual(sum(1 for o in stream if o.event_ts > cutoff), 2)
        z2_vals = [o.observed_shrink_pct for o in stream if not o.is_padded and o.zone_id == "OVEN-Z2" and o.event_ts <= cutoff]
        self.assertTrue(all(v > 2.0 for v in z2_vals))

    def test_invalid_benchmark_args_raise_value_error(self) -> None:
        replay = FilmReplayService()
        with self.assertRaises(ValueError):
            replay.run_memory_benchmark(num_items=0, num_batches=5)
        with self.assertRaises(ValueError):
            replay.run_memory_benchmark(num_items=100, num_batches=0)


if __name__ == "__main__":
    unittest.main()
