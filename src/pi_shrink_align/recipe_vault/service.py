"""SQLite WAL vault with optimistic locking, idempotent commits, and rollback isolation."""

from __future__ import annotations

import json
import sqlite3
import time
from typing import Iterable, Sequence, Tuple

from .contracts import (
    BatchCommitReceipt,
    BatchConflictError,
    CommittedRollBatch,
    FilmRecipeVersion,
    OptimisticLockError,
    QuarantinedZoneRecord,
    RollbackReport,
    ShrinkCheckpointRecord,
)

DEFAULT_SENTINELS: Tuple[float, ...] = (-999.0, -9999.0, 99999.0)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS film_recipe_versions (
    version_id INTEGER PRIMARY KEY AUTOINCREMENT, recipe_name TEXT NOT NULL,
    feature_means_json TEXT NOT NULL, feature_stds_json TEXT NOT NULL,
    sentinels_json TEXT NOT NULL, min_std_floor REAL NOT NULL,
    is_active INTEGER NOT NULL, created_ts REAL NOT NULL, notes TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS shrink_checkpoints (
    checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT, version_id INTEGER NOT NULL,
    step_index INTEGER NOT NULL, bias REAL NOT NULL, coeffs_json TEXT NOT NULL,
    l2_reg REAL NOT NULL, base_lr REAL NOT NULL, batch_digest TEXT NOT NULL,
    is_active INTEGER NOT NULL, created_ts REAL NOT NULL,
    FOREIGN KEY(version_id) REFERENCES film_recipe_versions(version_id)
);
CREATE TABLE IF NOT EXISTS committed_roll_batches (
    batch_id TEXT PRIMARY KEY, version_id INTEGER NOT NULL, checkpoint_id INTEGER NOT NULL,
    sample_count INTEGER NOT NULL, effective_weight REAL NOT NULL,
    payload_digest TEXT NOT NULL, status TEXT NOT NULL, committed_ts REAL NOT NULL,
    FOREIGN KEY(version_id) REFERENCES film_recipe_versions(version_id),
    FOREIGN KEY(checkpoint_id) REFERENCES shrink_checkpoints(checkpoint_id)
);
CREATE TABLE IF NOT EXISTS quarantined_zones (
    quarantine_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT NOT NULL,
    roll_id TEXT NOT NULL, zone_id TEXT NOT NULL, reason TEXT NOT NULL,
    metric_value REAL NOT NULL, threshold REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'active', created_ts REAL NOT NULL
);
"""


class RecipeVaultService:
    """SQLite WAL repository for scaling recipes, checkpoints, batches, and quarantines."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.executescript(_SCHEMA_SQL)

    @property
    def db_path(self) -> str:
        return self._db_path

    def close(self) -> None:
        self._conn.close()

    def _row_to_recipe(self, r: sqlite3.Row) -> FilmRecipeVersion:
        return FilmRecipeVersion(
            int(r["version_id"]), str(r["recipe_name"]),
            tuple(float(v) for v in json.loads(r["feature_means_json"])),
            tuple(float(v) for v in json.loads(r["feature_stds_json"])),
            tuple(float(v) for v in json.loads(r["sentinels_json"])),
            float(r["min_std_floor"]), bool(r["is_active"]), float(r["created_ts"]), str(r["notes"]),
        )

    def _row_to_checkpoint(self, r: sqlite3.Row) -> ShrinkCheckpointRecord:
        return ShrinkCheckpointRecord(
            int(r["checkpoint_id"]), int(r["version_id"]), int(r["step_index"]), float(r["bias"]),
            tuple(float(v) for v in json.loads(r["coeffs_json"])), float(r["l2_reg"]),
            float(r["base_lr"]), str(r["batch_digest"]), bool(r["is_active"]), float(r["created_ts"]),
        )

    def _row_to_batch(self, r: sqlite3.Row) -> CommittedRollBatch:
        return CommittedRollBatch(
            str(r["batch_id"]), int(r["version_id"]), int(r["checkpoint_id"]), int(r["sample_count"]),
            float(r["effective_weight"]), str(r["payload_digest"]), str(r["status"]), float(r["committed_ts"]),
        )

    def _row_to_quarantine(self, r: sqlite3.Row) -> QuarantinedZoneRecord:
        return QuarantinedZoneRecord(
            int(r["quarantine_id"]), str(r["batch_id"]), str(r["roll_id"]), str(r["zone_id"]),
            str(r["reason"]), float(r["metric_value"]), float(r["threshold"]), float(r["created_ts"]),
        )

    def register_recipe_version(
        self,
        recipe_name: str,
        feature_means: Sequence[float],
        feature_stds: Sequence[float],
        sentinels: Sequence[float] = DEFAULT_SENTINELS,
        min_std_floor: float = 1e-9,
        activate: bool = True,
        notes: str = "",
        created_ts: float | None = None,
    ) -> FilmRecipeVersion:
        """Persist a new scaling recipe version and optionally mark it active."""
        if len(feature_means) != len(feature_stds) or not feature_means:
            raise ValueError("feature_means and feature_stds must be non-empty and equal length")
        ts = time.time() if created_ts is None else float(created_ts)
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            if activate:
                self._conn.execute("UPDATE film_recipe_versions SET is_active = 0;")
            cur = self._conn.execute(
                "INSERT INTO film_recipe_versions (recipe_name, feature_means_json, feature_stds_json, "
                "sentinels_json, min_std_floor, is_active, created_ts, notes) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    recipe_name, json.dumps([float(v) for v in feature_means]),
                    json.dumps([float(v) for v in feature_stds]), json.dumps([float(v) for v in sentinels]),
                    float(min_std_floor), 1 if activate else 0, ts, notes,
                ),
            )
            row = self._conn.execute("SELECT * FROM film_recipe_versions WHERE version_id = ?", (cur.lastrowid,)).fetchone()
            self._conn.execute("COMMIT;")
            return self._row_to_recipe(row)
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def get_recipe_version(self, version_id: int | None = None) -> FilmRecipeVersion:
        """Fetch an explicit recipe version or the currently active recipe."""
        if version_id is None:
            row = self._conn.execute(
                "SELECT * FROM film_recipe_versions WHERE is_active = 1 ORDER BY version_id DESC LIMIT 1"
            ).fetchone()
        else:
            row = self._conn.execute("SELECT * FROM film_recipe_versions WHERE version_id = ?", (int(version_id),)).fetchone()
        if row is None:
            raise KeyError(f"recipe version not found: {version_id}")
        return self._row_to_recipe(row)

    def list_recipe_versions(self) -> Tuple[FilmRecipeVersion, ...]:
        rows = self._conn.execute("SELECT * FROM film_recipe_versions ORDER BY version_id ASC").fetchall()
        return tuple(self._row_to_recipe(r) for r in rows)

    def seed_initial_checkpoint(
        self,
        version_id: int,
        bias: float = 0.25,
        coeffs: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        l2_reg: float = 1e-3,
        base_lr: float = 0.05,
        created_ts: float | None = None,
    ) -> ShrinkCheckpointRecord:
        """Create step-0 baseline checkpoint pinned to an existing recipe version."""
        ts = time.time() if created_ts is None else float(created_ts)
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            self._conn.execute("UPDATE shrink_checkpoints SET is_active = 0;")
            cur = self._conn.execute(
                "INSERT INTO shrink_checkpoints (version_id, step_index, bias, coeffs_json, l2_reg, "
                "base_lr, batch_digest, is_active, created_ts) VALUES (?, 0, ?, ?, ?, ?, 'seed-init', 1, ?)",
                (int(version_id), float(bias), json.dumps([float(v) for v in coeffs]), float(l2_reg), float(base_lr), ts),
            )
            row = self._conn.execute("SELECT * FROM shrink_checkpoints WHERE checkpoint_id = ?", (cur.lastrowid,)).fetchone()
            self._conn.execute("COMMIT;")
            return self._row_to_checkpoint(row)
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def get_active_checkpoint(self) -> ShrinkCheckpointRecord:
        row = self._conn.execute(
            "SELECT * FROM shrink_checkpoints WHERE is_active = 1 ORDER BY checkpoint_id DESC LIMIT 1"
        ).fetchone()
        if row is None:
            raise KeyError("no active shrinkage checkpoint available")
        return self._row_to_checkpoint(row)

    def list_checkpoints(self) -> Tuple[ShrinkCheckpointRecord, ...]:
        rows = self._conn.execute("SELECT * FROM shrink_checkpoints ORDER BY checkpoint_id ASC").fetchall()
        return tuple(self._row_to_checkpoint(r) for r in rows)

    def list_committed_batches(self, include_rolled_back: bool = True) -> Tuple[CommittedRollBatch, ...]:
        sql = "SELECT * FROM committed_roll_batches "
        if not include_rolled_back:
            sql += "WHERE status = 'committed' "
        rows = self._conn.execute(sql + "ORDER BY committed_ts ASC, batch_id ASC").fetchall()
        return tuple(self._row_to_batch(r) for r in rows)

    def list_quarantined_zones(self, active_only: bool = True) -> Tuple[QuarantinedZoneRecord, ...]:
        sql = "SELECT * FROM quarantined_zones " + ("WHERE status = 'active' " if active_only else "")
        rows = self._conn.execute(sql + "ORDER BY quarantine_id ASC").fetchall()
        return tuple(self._row_to_quarantine(r) for r in rows)

    def commit_checkpoint_atomic(
        self,
        batch_id: str,
        payload_digest: str,
        expected_version_id: int,
        expected_step_index: int,
        new_step_index: int,
        bias: float,
        coeffs: Sequence[float],
        l2_reg: float,
        base_lr: float,
        sample_count: int,
        effective_weight: float,
        quarantines: Iterable[Tuple[str, str, str, float, float]] = (),
        committed_ts: float | None = None,
    ) -> BatchCommitReceipt:
        """Atomically commit a batch checkpoint with optimistic locking and idempotency."""
        ts = time.time() if committed_ts is None else float(committed_ts)
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            existing = self._conn.execute("SELECT * FROM committed_roll_batches WHERE batch_id = ?", (batch_id,)).fetchone()
            if existing is not None:
                if existing["status"] == "committed":
                    if existing["payload_digest"] != payload_digest:
                        raise BatchConflictError(f"batch {batch_id} already committed with a different payload digest")
                    ckpt = self._conn.execute(
                        "SELECT * FROM shrink_checkpoints WHERE checkpoint_id = ?", (existing["checkpoint_id"],)
                    ).fetchone()
                    self._conn.execute("COMMIT;")
                    return BatchCommitReceipt(batch_id, self._row_to_checkpoint(ckpt), True, 0)
                self._conn.execute("DELETE FROM committed_roll_batches WHERE batch_id = ? AND status = 'rolled_back'", (batch_id,))

            active_recipe = self._conn.execute(
                "SELECT version_id FROM film_recipe_versions WHERE is_active = 1 ORDER BY version_id DESC LIMIT 1"
            ).fetchone()
            active_ckpt = self._conn.execute(
                "SELECT * FROM shrink_checkpoints WHERE is_active = 1 ORDER BY checkpoint_id DESC LIMIT 1"
            ).fetchone()
            if active_recipe is None or active_ckpt is None:
                raise OptimisticLockError("vault has no active recipe or checkpoint")
            if int(active_recipe["version_id"]) != int(expected_version_id):
                raise OptimisticLockError(f"recipe version mismatch: expected {expected_version_id}, active {active_recipe['version_id']}")
            if int(active_ckpt["step_index"]) != int(expected_step_index):
                raise OptimisticLockError(f"checkpoint step mismatch: expected {expected_step_index}, active {active_ckpt['step_index']}")

            self._conn.execute("UPDATE shrink_checkpoints SET is_active = 0;")
            ckpt_cur = self._conn.execute(
                "INSERT INTO shrink_checkpoints (version_id, step_index, bias, coeffs_json, l2_reg, "
                "base_lr, batch_digest, is_active, created_ts) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)",
                (int(expected_version_id), int(new_step_index), float(bias), json.dumps([float(v) for v in coeffs]),
                 float(l2_reg), float(base_lr), payload_digest, ts),
            )
            ckpt_id = int(ckpt_cur.lastrowid)
            self._conn.execute(
                "INSERT INTO committed_roll_batches (batch_id, version_id, checkpoint_id, sample_count, "
                "effective_weight, payload_digest, status, committed_ts) VALUES (?, ?, ?, ?, ?, ?, 'committed', ?)",
                (batch_id, int(expected_version_id), ckpt_id, int(sample_count), float(effective_weight), payload_digest, ts),
            )
            q_count = 0
            for roll_id, zone_id, reason, metric_val, threshold in quarantines:
                self._conn.execute(
                    "INSERT INTO quarantined_zones (batch_id, roll_id, zone_id, reason, metric_value, "
                    "threshold, status, created_ts) VALUES (?, ?, ?, ?, ?, ?, 'active', ?)",
                    (batch_id, roll_id, zone_id, reason, float(metric_val), float(threshold), ts),
                )
                q_count += 1
            new_ckpt = self._conn.execute("SELECT * FROM shrink_checkpoints WHERE checkpoint_id = ?", (ckpt_id,)).fetchone()
            self._conn.execute("COMMIT;")
            return BatchCommitReceipt(batch_id, self._row_to_checkpoint(new_ckpt), False, q_count)
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def rollback_to_checkpoint(self, target_checkpoint_id: int, reason: str = "operator rollback") -> RollbackReport:
        """Atomically restore an earlier checkpoint and isolate subsequent state."""
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            target = self._conn.execute(
                "SELECT * FROM shrink_checkpoints WHERE checkpoint_id = ?", (int(target_checkpoint_id),)
            ).fetchone()
            if target is None:
                raise KeyError(f"target checkpoint not found: {target_checkpoint_id}")
            later_ids = [
                int(r["checkpoint_id"]) for r in self._conn.execute(
                    "SELECT checkpoint_id FROM shrink_checkpoints WHERE checkpoint_id > ?", (int(target_checkpoint_id),)
                ).fetchall()
            ]
            rolled_back_batches, isolated_quarantines = 0, 0
            if later_ids:
                ph = ",".join("?" for _ in later_ids)
                batch_ids = [
                    str(r["batch_id"]) for r in self._conn.execute(
                        f"SELECT batch_id FROM committed_roll_batches WHERE checkpoint_id IN ({ph}) AND status = 'committed'", later_ids
                    ).fetchall()
                ]
                rolled_back_batches = self._conn.execute(
                    f"UPDATE committed_roll_batches SET status = 'rolled_back' WHERE checkpoint_id IN ({ph}) AND status = 'committed'",
                    later_ids,
                ).rowcount
                if batch_ids:
                    bph = ",".join("?" for _ in batch_ids)
                    isolated_quarantines = self._conn.execute(
                        f"UPDATE quarantined_zones SET status = 'rolled_back' WHERE batch_id IN ({bph}) AND status = 'active'",
                        batch_ids,
                    ).rowcount

            self._conn.execute("UPDATE shrink_checkpoints SET is_active = 0;")
            self._conn.execute("UPDATE shrink_checkpoints SET is_active = 1 WHERE checkpoint_id = ?", (int(target_checkpoint_id),))
            self._conn.execute("UPDATE film_recipe_versions SET is_active = 0;")
            self._conn.execute("UPDATE film_recipe_versions SET is_active = 1 WHERE version_id = ?", (int(target["version_id"]),))
            restored = self._conn.execute("SELECT * FROM shrink_checkpoints WHERE checkpoint_id = ?", (int(target_checkpoint_id),)).fetchone()
            self._conn.execute("COMMIT;")
            return RollbackReport(
                self._row_to_checkpoint(restored), int(restored["version_id"]),
                len(later_ids), rolled_back_batches, isolated_quarantines, reason,
            )
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise
