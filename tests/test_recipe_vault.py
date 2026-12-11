"""Unit tests for SQLite WAL recipe vault, optimistic locking, idempotency, and rollback."""

from __future__ import annotations

import os
import sqlite3
import tempfile
import unittest

from pi_shrink_align.recipe_vault import (
    BatchConflictError,
    OptimisticLockError,
    RecipeVaultService,
)


class TestRecipeVault(unittest.TestCase):
    def _seed_vault(self, db_path: str = ":memory:"):
        vault = RecipeVaultService(db_path=db_path)
        recipe = vault.register_recipe_version(
            recipe_name="pi-v1",
            feature_means=(30.0, 1.3, 1.2, 380.0, 42.0, 150.0),
            feature_stds=(5.0, 0.1, 0.1, 10.0, 5.0, 25.0),
        )
        ckpt0 = vault.seed_initial_checkpoint(version_id=recipe.version_id, bias=0.22)
        return vault, recipe, ckpt0

    def test_optimistic_lock_idempotency_and_rollback_isolation(self) -> None:
        vault, recipe, _ = self._seed_vault()
        try:
            c1 = vault.commit_checkpoint_atomic(
                batch_id="roll-b1",
                payload_digest="dig-b1",
                expected_version_id=recipe.version_id,
                expected_step_index=0,
                new_step_index=1,
                bias=0.24,
                coeffs=(0.01, 0.02, 0.03, 0.04, -0.01, 0.005),
                l2_reg=1e-3,
                base_lr=0.05,
                sample_count=20,
                effective_weight=22.5,
            )
            self.assertFalse(c1.idempotent_replay)

            # Stale step_index=0 must be rejected without mutating state
            with self.assertRaises(OptimisticLockError):
                vault.commit_checkpoint_atomic(
                    batch_id="roll-stale",
                    payload_digest="dig-stale",
                    expected_version_id=recipe.version_id,
                    expected_step_index=0,
                    new_step_index=1,
                    bias=0.99,
                    coeffs=(0.5,) * 6,
                    l2_reg=1e-3,
                    base_lr=0.05,
                    sample_count=10,
                    effective_weight=10.0,
                )

            c2 = vault.commit_checkpoint_atomic(
                batch_id="roll-b2",
                payload_digest="dig-b2",
                expected_version_id=recipe.version_id,
                expected_step_index=1,
                new_step_index=2,
                bias=0.31,
                coeffs=(0.08, 0.09, 0.04, 0.07, -0.02, 0.01),
                l2_reg=1e-3,
                base_lr=0.05,
                sample_count=18,
                effective_weight=19.0,
                quarantines=[("PI-R2", "OVEN-Z4", "zone_rmse_exceeds_quarantine_limit", 1.7, 0.9)],
            )
            self.assertEqual(c2.quarantined_count, 1)
            self.assertEqual(len(vault.list_quarantined_zones(active_only=True)), 1)

            # Idempotent replay of roll-b2 returns existing receipt without advancing step
            replay = vault.commit_checkpoint_atomic(
                batch_id="roll-b2",
                payload_digest="dig-b2",
                expected_version_id=recipe.version_id,
                expected_step_index=1,
                new_step_index=2,
                bias=0.31,
                coeffs=(0.08, 0.09, 0.04, 0.07, -0.02, 0.01),
                l2_reg=1e-3,
                base_lr=0.05,
                sample_count=18,
                effective_weight=19.0,
            )
            self.assertTrue(replay.idempotent_replay)
            self.assertEqual(replay.checkpoint.checkpoint_id, c2.checkpoint.checkpoint_id)

            # Rollback to c1 isolates c2 checkpoint, batch, and quarantine
            rb = vault.rollback_to_checkpoint(c1.checkpoint.checkpoint_id, reason="verify-isolation")
            self.assertEqual(rb.deactivated_checkpoints, 1)
            self.assertEqual(rb.rolled_back_batches, 1)
            self.assertEqual(rb.isolated_quarantines, 1)

            active = vault.get_active_checkpoint()
            self.assertEqual(active.checkpoint_id, c1.checkpoint.checkpoint_id)
            self.assertEqual(active.bias, 0.24)
            self.assertEqual(len(vault.list_quarantined_zones(active_only=True)), 0)
            self.assertEqual(len(vault.list_committed_batches(include_rolled_back=False)), 1)
        finally:
            vault.close()

    def test_wal_mode_enabled_for_disk_database(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = os.path.join(tmp, "pi_vault.sqlite3")
            vault, _, _ = self._seed_vault(db_path=db_file)
            try:
                conn = sqlite3.connect(db_file)
                try:
                    mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
                finally:
                    conn.close()
                self.assertEqual(str(mode).lower(), "wal")
            finally:
                vault.close()

    def test_recipe_version_activation_and_pinned_lookup(self) -> None:
        vault, r1, _ = self._seed_vault()
        try:
            r2 = vault.register_recipe_version(
                recipe_name="pi-v2",
                feature_means=(35.0, 1.35, 1.25, 390.0, 45.0, 140.0),
                feature_stds=(4.0, 0.12, 0.12, 9.0, 4.0, 20.0),
                activate=True,
            )
            self.assertEqual(vault.get_recipe_version().version_id, r2.version_id)
            self.assertEqual(vault.get_recipe_version(r1.version_id).recipe_name, "pi-v1")
            self.assertEqual(len(vault.list_recipe_versions()), 2)
        finally:
            vault.close()

    def test_conflicting_batch_digest_raises_error(self) -> None:
        vault, recipe, _ = self._seed_vault()
        try:
            vault.commit_checkpoint_atomic(
                batch_id="dup-id",
                payload_digest="digest-original",
                expected_version_id=recipe.version_id,
                expected_step_index=0,
                new_step_index=1,
                bias=0.23,
                coeffs=(0.0,) * 6,
                l2_reg=1e-3,
                base_lr=0.05,
                sample_count=12,
                effective_weight=12.0,
            )
            with self.assertRaises(BatchConflictError):
                vault.commit_checkpoint_atomic(
                    batch_id="dup-id",
                    payload_digest="digest-tampered",
                    expected_version_id=recipe.version_id,
                    expected_step_index=1,
                    new_step_index=2,
                    bias=0.24,
                    coeffs=(0.0,) * 6,
                    l2_reg=1e-3,
                    base_lr=0.05,
                    sample_count=12,
                    effective_weight=12.0,
                )
        finally:
            vault.close()

    def test_rollback_unknown_checkpoint_raises_key_error(self) -> None:
        vault, _, _ = self._seed_vault()
        try:
            with self.assertRaises(KeyError):
                vault.rollback_to_checkpoint(99999)
        finally:
            vault.close()

    def test_rolled_back_batch_id_can_be_recommitted_cleanly(self) -> None:
        vault, recipe, ckpt0 = self._seed_vault()
        try:
            vault.commit_checkpoint_atomic(
                batch_id="retryable-batch",
                payload_digest="dig-old",
                expected_version_id=recipe.version_id,
                expected_step_index=0,
                new_step_index=1,
                bias=0.29,
                coeffs=(0.05,) * 6,
                l2_reg=1e-3,
                base_lr=0.05,
                sample_count=12,
                effective_weight=12.0,
            )
            vault.rollback_to_checkpoint(ckpt0.checkpoint_id, reason="retry")
            res = vault.commit_checkpoint_atomic(
                batch_id="retryable-batch",
                payload_digest="dig-new-clean",
                expected_version_id=recipe.version_id,
                expected_step_index=0,
                new_step_index=1,
                bias=0.235,
                coeffs=(0.01,) * 6,
                l2_reg=1e-3,
                base_lr=0.05,
                sample_count=12,
                effective_weight=12.0,
            )
            self.assertFalse(res.idempotent_replay)
            self.assertEqual(res.checkpoint.bias, 0.235)
        finally:
            vault.close()


if __name__ == "__main__":
    unittest.main()
