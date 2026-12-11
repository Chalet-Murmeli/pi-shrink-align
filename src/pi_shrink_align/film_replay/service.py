"""End-to-end five-way parity fuzzer, rollback dirty-state replay, and memory benchmark."""

from __future__ import annotations

import random
import time
import tracemalloc
from typing import List, Tuple

from pi_shrink_align.film_intake.contracts import FilmZoneObservation, IntakeConfig
from pi_shrink_align.film_intake.service import FilmIntakeService, build_padded_slot
from pi_shrink_align.recipe_vault.contracts import BatchConflictError, OptimisticLockError
from pi_shrink_align.recipe_vault.service import RecipeVaultService
from pi_shrink_align.shrink_reconcile.service import ShrinkReconcileService
from pi_shrink_align.shrink_updater.contracts import ShrinkageModelWeights, UpdaterConfig
from pi_shrink_align.shrink_updater.service import ShrinkUpdaterService
from pi_shrink_align.tension_scaler.service import TensionScalerService
from pi_shrink_align.web_guard.service import WebGuardService
from pi_shrink_align.zone_reducer.service import ZoneReducerService

from .contracts import (
    BenchmarkResult,
    FiveWayParityReport,
    ModeOutcome,
    RollbackReplayReport,
)


def generate_synthetic_roll_stream(
    count: int = 60,
    seed: int = 1101,
    roll_id: str = "PI-2026-R1101",
    zones: Tuple[str, ...] = ("OVEN-Z1", "OVEN-Z2", "OVEN-Z3", "OVEN-Z4"),
    base_ts: float = 1_760_000_000.0,
    oven_temp_offset: float = 0.0,
    inject_padded: int = 6,
    inject_future: int = 4,
    outlier_zone: str | None = None,
) -> Tuple[Tuple[FilmZoneObservation, ...], float]:
    """Generate deterministic polyimide film oven-zone telemetry with optional faults."""
    rng = random.Random(seed)
    cutoff_ts = base_ts + count * 10.0
    records: List[FilmZoneObservation] = []

    for idx in range(count):
        zone_id = zones[idx % len(zones)]
        thickness = 25.0 + (idx % 5) * 6.25 + rng.uniform(-0.8, 0.8)
        md_draw = 1.25 + rng.uniform(-0.12, 0.18)
        td_draw = 1.20 + rng.uniform(-0.10, 0.16)
        oven_temp = 375.0 + (idx % len(zones)) * 8.5 + rng.uniform(-3.0, 3.0) + oven_temp_offset
        dwell = 42.0 + rng.uniform(-6.0, 8.0)
        moisture = 160.0 + rng.uniform(-35.0, 45.0)

        true_shrink = (
            0.22 + 0.0024 * (thickness - 35.0) + 0.18 * (md_draw - 1.25) + 0.15 * (td_draw - 1.20)
            + 0.0045 * (oven_temp - oven_temp_offset - 380.0) - 0.0018 * (dwell - 42.0)
            + 0.0005 * (moisture - 160.0) + rng.uniform(-0.008, 0.008)
        )
        if outlier_zone is not None and zone_id == outlier_zone:
            true_shrink += 2.4

        records.append(
            FilmZoneObservation(
                roll_id, zone_id, idx, round(thickness, 6), round(md_draw, 6), round(td_draw, 6),
                round(oven_temp, 6), round(dwell, 6), round(moisture, 6),
                round(max(0.01, true_shrink), 6), round(0.75 + (idx % 4) * 0.25, 4), False, base_ts + idx * 10.0,
            )
        )

    span_n = max(1, count)
    for pad_i in range(inject_padded):
        records.append(
            build_padded_slot(
                roll_id, zones[pad_i % len(zones)], 900_000 + pad_i,
                base_ts + (pad_i % span_n) * 10.0, 1e9 if pad_i % 2 == 0 else -999.0,
            )
        )
    for fut_i in range(inject_future):
        records.append(
            FilmZoneObservation(
                roll_id, zones[fut_i % len(zones)], 800_000 + fut_i, 75.0, 2.2, 2.1,
                460.0 + oven_temp_offset, 15.0, 900.0, 3.9, 5.0, False, cutoff_ts + 60.0 + fut_i * 15.0,
            )
        )
    return tuple(records), cutoff_ts


class FilmReplayService:
    """Executes parity audits, fault-injection rollback replays, and benchmarks."""

    def __init__(self, parity_tol: float = 1e-11) -> None:
        self._parity_tol = float(parity_tol)
        self._reducer = ZoneReducerService(feature_dim=6)
        self._updater = ShrinkUpdaterService(
            config=UpdaterConfig(l2_reg=1e-3, base_lr=0.06, lr_decay=0.02, max_grad_norm=2.5),
            reducer=self._reducer,
        )

    def run_five_way_parity(
        self, count: int = 48, seed: int = 1101, micro_batch_size: int = 7, oven_temp_offset: float = 0.0
    ) -> FiveWayParityReport:
        """Verify <1e-11 equivalence across single, micro, full, shuffled, and sharded modes."""
        raw_stream, cutoff_ts = generate_synthetic_roll_stream(
            count=count, seed=seed, oven_temp_offset=oven_temp_offset, inject_padded=6, inject_future=4,
        )
        intake = FilmIntakeService(IntakeConfig(cutoff_ts=cutoff_ts, micro_batch_size=micro_batch_size, fixed_width=micro_batch_size))
        intake_rep = intake.ingest(raw_stream)
        vault = RecipeVaultService(":memory:")
        try:
            scaler = TensionScalerService(vault=vault)
            recipe, _ = scaler.fit_and_register_recipe(intake_rep.accepted, f"parity-recipe-{seed}")
            w0 = ShrinkageModelWeights(0.20, (0.01, -0.02, 0.015, 0.03, -0.01, 0.005), 3, recipe.version_id, 1e-3, 0.06)

            full_bundle = scaler.transform_batch(intake_rep.accepted, recipe=recipe)
            full_step = self._updater.step_from_micro_batches(w0, [full_bundle.records])
            single_step = self._updater.step_from_micro_batches(w0, [[rec] for rec in full_bundle.records])

            padded_slices = intake.slice_micro_batches(intake_rep.accepted, micro_batch_size, micro_batch_size + 2)
            micro_step = self._updater.step_from_micro_batches(
                w0, [scaler.transform_batch(sl.observations, recipe=recipe).records for sl in padded_slices]
            )

            shuffled = list(intake_rep.accepted)
            random.Random(seed + 77).shuffle(shuffled)
            shuffled_step = self._updater.step_from_micro_batches(w0, [scaler.transform_batch(shuffled, recipe=recipe).records])
            sharded_step = self._updater.step_from_zone_shards(w0, full_bundle.records)

            outcomes: List[ModeOutcome] = []
            max_w_all, max_g_all, max_l_all = 0.0, 0.0, 0.0
            for mode_name, step in (
                ("full_batch", full_step), ("single_sample", single_step),
                ("micro_batch_padded", micro_step), ("shuffled_order", shuffled_step), ("multi_zone_sharded", sharded_step),
            ):
                w_diff = max([abs(step.after_weights.bias - full_step.after_weights.bias)] + [
                    abs(a - b) for a, b in zip(step.after_weights.coeffs, full_step.after_weights.coeffs)
                ])
                g_diff = max([abs(step.clipped_grad_bias - full_step.clipped_grad_bias)] + [
                    abs(a - b) for a, b in zip(step.clipped_grad_coeffs, full_step.clipped_grad_coeffs)
                ])
                l_diff = abs(step.weighted_mse - full_step.weighted_mse)
                max_w_all, max_g_all, max_l_all = max(max_w_all, w_diff), max(max_g_all, g_diff), max(max_l_all, l_diff)
                outcomes.append(
                    ModeOutcome(
                        mode_name, step.after_weights.bias, step.after_weights.coeffs, step.weighted_mse,
                        step.valid_count, step.total_weight, w_diff, g_diff, l_diff,
                    )
                )

            passed = max(max_w_all, max_g_all, max_l_all) <= self._parity_tol
            return FiveWayParityReport(
                passed, self._parity_tol, max_w_all, max_g_all, max_l_all, oven_temp_offset,
                intake_rep.dropped_future_count, intake_rep.padded_count, tuple(outcomes),
            )
        finally:
            vault.close()

    def run_rollback_isolation_replay(self, seed: int = 1101) -> RollbackReplayReport:
        """Replay version conflict, idempotent commit, and dirty-state rollback isolation."""
        vault = RecipeVaultService(":memory:")
        try:
            intake = FilmIntakeService(IntakeConfig(micro_batch_size=8))
            scaler, guard = TensionScalerService(vault=vault), WebGuardService()
            reconciler = ShrinkReconcileService(reducer=self._reducer, updater=self._updater)

            stream_a, cut_a = generate_synthetic_roll_stream(count=24, seed=seed, roll_id="PI-ROLL-A")
            rep_a = intake.ingest(stream_a, cutoff_ts=cut_a)
            recipe_v1, _ = scaler.fit_and_register_recipe(rep_a.accepted, "pi-v1")
            ckpt_0 = vault.seed_initial_checkpoint(recipe_v1.version_id, bias=0.22)

            bundle_a = scaler.transform_batch(rep_a.accepted, recipe=recipe_v1)
            w0 = ShrinkageModelWeights(ckpt_0.bias, ckpt_0.coeffs, ckpt_0.step_index, ckpt_0.version_id, ckpt_0.l2_reg, ckpt_0.base_lr)
            step_a = self._updater.step_from_zone_shards(w0, bundle_a.records)
            if reconciler.reconcile_batch("batch-a", bundle_a.records, step_a).hold_batch:
                raise RuntimeError("unexpected reconciliation hold on clean batch-a")
            commit_a = vault.commit_checkpoint_atomic(
                "batch-a", intake.compute_payload_digest(rep_a.accepted, cut_a), recipe_v1.version_id, 0,
                step_a.after_weights.step_index, step_a.after_weights.bias, step_a.after_weights.coeffs,
                step_a.after_weights.l2_reg, step_a.after_weights.base_lr, step_a.valid_count, step_a.total_weight,
            )

            stream_b, cut_b = generate_synthetic_roll_stream(count=24, seed=seed + 1, roll_id="PI-ROLL-B", outlier_zone="OVEN-Z4")
            rep_b = intake.ingest(stream_b, cutoff_ts=cut_b)
            bundle_b = scaler.transform_batch(rep_b.accepted, recipe=recipe_v1)
            z_sums_b = self._reducer.summarize_by_zone(bundle_b.records, commit_a.checkpoint.bias, commit_a.checkpoint.coeffs)
            guard_b = guard.arbitrate_zones(z_sums_b, guard.resolve_zone_rolls(bundle_b.records))
            step_b = self._updater.step_from_zone_shards(step_a.after_weights, bundle_b.records, guard_report=guard_b)
            dig_b = intake.compute_payload_digest(rep_b.accepted, cut_b)

            stale_rejected = False
            try:
                vault.commit_checkpoint_atomic(
                    "batch-stale", dig_b, recipe_v1.version_id, 0, 1, step_b.after_weights.bias,
                    step_b.after_weights.coeffs, step_b.after_weights.l2_reg, step_b.after_weights.base_lr,
                    step_b.valid_count, step_b.total_weight,
                )
            except OptimisticLockError:
                stale_rejected = True

            commit_b = vault.commit_checkpoint_atomic(
                "batch-b", dig_b, recipe_v1.version_id, 1, step_b.after_weights.step_index, step_b.after_weights.bias,
                step_b.after_weights.coeffs, step_b.after_weights.l2_reg, step_b.after_weights.base_lr,
                step_b.valid_count, step_b.total_weight, quarantines=guard.to_vault_quarantine_tuples(guard_b),
            )
            replay_b = vault.commit_checkpoint_atomic(
                "batch-b", dig_b, recipe_v1.version_id, 1, step_b.after_weights.step_index, step_b.after_weights.bias,
                step_b.after_weights.coeffs, step_b.after_weights.l2_reg, step_b.after_weights.base_lr,
                step_b.valid_count, step_b.total_weight,
            )
            idempotent_ok = replay_b.idempotent_replay and replay_b.checkpoint.checkpoint_id == commit_b.checkpoint.checkpoint_id

            conflict_rejected = False
            try:
                vault.commit_checkpoint_atomic(
                    "batch-b", "mutated-digest", recipe_v1.version_id, 2, 3, 0.5, (0.0,) * 6, 1e-3, 0.05, 10, 10.0,
                )
            except BatchConflictError:
                conflict_rejected = True

            rb = vault.rollback_to_checkpoint(commit_a.checkpoint.checkpoint_id, reason="fault-replay")
            active_rb = vault.get_active_checkpoint()
            exact_weights = active_rb.bias == commit_a.checkpoint.bias and active_rb.coeffs == commit_a.checkpoint.coeffs
            quarantines_isolated = rb.isolated_quarantines >= 1 and len(vault.list_quarantined_zones(active_only=True)) == 0

            stream_c, cut_c = generate_synthetic_roll_stream(count=20, seed=seed + 2, roll_id="PI-ROLL-C")
            rep_c = intake.ingest(stream_c, cutoff_ts=cut_c)
            bundle_c = scaler.transform_batch(rep_c.accepted, recipe=recipe_v1)
            step_c = self._updater.step_from_zone_shards(step_a.after_weights, bundle_c.records)
            commit_c = vault.commit_checkpoint_atomic(
                "batch-c", intake.compute_payload_digest(rep_c.accepted, cut_c), recipe_v1.version_id,
                active_rb.step_index, step_c.after_weights.step_index, step_c.after_weights.bias,
                step_c.after_weights.coeffs, step_c.after_weights.l2_reg, step_c.after_weights.base_lr,
                step_c.valid_count, step_c.total_weight,
            )
            post_rb_ok = commit_c.checkpoint.step_index == active_rb.step_index + 1
            passed = all([stale_rejected, idempotent_ok, conflict_rejected, exact_weights, quarantines_isolated, post_rb_ok])
            return RollbackReplayReport(
                passed, stale_rejected, idempotent_ok, conflict_rejected, exact_weights,
                quarantines_isolated, post_rb_ok, active_rb.step_index, commit_c.checkpoint.step_index,
            )
        finally:
            vault.close()

    def run_memory_benchmark(self, num_items: int = 600, num_batches: int = 30, seed: int = 1101) -> BenchmarkResult:
        """Stream items across bounded micro-batches under tracemalloc and report metrics."""
        if num_items <= 0 or num_batches <= 0:
            raise ValueError("num_items and num_batches must be positive")
        per_batch = max(1, num_items // num_batches)
        intake = FilmIntakeService(IntakeConfig(micro_batch_size=max(2, per_batch // 2)))
        vault = RecipeVaultService(":memory:")
        scaler = TensionScalerService(vault=vault)
        reconciler = ShrinkReconcileService(reducer=self._reducer, updater=self._updater)
        try:
            warm_stream, warm_cut = generate_synthetic_roll_stream(count=max(12, per_batch), seed=seed, inject_padded=2, inject_future=1)
            recipe, _ = scaler.fit_and_register_recipe(intake.ingest(warm_stream, cutoff_ts=warm_cut).accepted, "bench-v1")
            weights = ShrinkageModelWeights(0.22, (0.0,) * 6, 0, recipe.version_id, 1e-3, 0.05)

            tracemalloc.start()
            t0 = time.perf_counter()
            valid_processed, max_parity, last_rmse, remaining = 0, 0.0, 0.0, num_items
            for b_idx in range(num_batches):
                batch_n = remaining if b_idx == num_batches - 1 else min(per_batch, remaining)
                if batch_n <= 0:
                    break
                remaining -= batch_n
                stream, cut = generate_synthetic_roll_stream(batch_n, seed + b_idx + 1, f"PI-BENCH-{b_idx:03d}", inject_padded=2, inject_future=1)
                bundle = scaler.transform_batch(intake.ingest(stream, cutoff_ts=cut).accepted, recipe=recipe)
                step = self._updater.step_from_zone_shards(weights, bundle.records)
                if b_idx in (0, num_batches - 1):
                    rec = reconciler.reconcile_batch(f"bench-{b_idx}", bundle.records, step)
                    max_parity, last_rmse = max(max_parity, rec.parity_max_weight_diff), rec.post_rmse
                else:
                    last_rmse = step.weighted_mse ** 0.5
                weights = step.after_weights
                valid_processed += step.valid_count

            elapsed = max(time.perf_counter() - t0, 1e-6)
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return BenchmarkResult(
                num_items, num_batches, valid_processed, round(elapsed, 6), round(valid_processed / elapsed, 2),
                round(peak_bytes / 1024.0, 2), weights.step_index, round(weights.bias, 8), round(last_rmse, 8), max_parity,
            )
        finally:
            if tracemalloc.is_tracing():
                tracemalloc.stop()
            vault.close()

    def run_shard_retransmission_replay(self, **kwargs):
        """Run the shard dedup / late-shard confirmation / concurrent retry scenario.

        Delegates to :mod:`pi_shrink_align.shard_delivery.scenario`; imported
        lazily because that scenario reuses :func:`generate_synthetic_roll_stream`.
        """
        from pi_shrink_align.shard_delivery import run_retransmission_scenario

        return run_retransmission_scenario(**kwargs)


# Descriptive aliases for callers that probe the replay service by feature name.
FilmReplayService.run_shard_delivery_replay = FilmReplayService.run_shard_retransmission_replay  # type: ignore[attr-defined]
FilmReplayService.run_confirmation_replay = FilmReplayService.run_shard_retransmission_replay  # type: ignore[attr-defined]
FilmReplayService.run_shard_replay = FilmReplayService.run_shard_retransmission_replay  # type: ignore[attr-defined]
FilmReplayService.run_retransmit_replay = FilmReplayService.run_shard_retransmission_replay  # type: ignore[attr-defined]
