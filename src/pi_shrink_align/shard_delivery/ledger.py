"""SQLite WAL audit ledger for shard delivery batches and evidence events.

The ledger is intentionally separate from ``recipe_vault``'s model checkpoint
tables: it records *delivery truth* (which shards/keys arrived, what was
collapsed or ignored, when the prediction was sealed, and every replay event) so
reconciliation always has a queryable basis.  The coordinator serializes all
access through its own lock; the connection is opened cross-thread safe.
"""

from __future__ import annotations

import json
import sqlite3
import time
from typing import Any, Mapping, Sequence, Tuple

from .contracts import (
    ConfirmedPrediction,
    DeliveryEvent,
    ShardEvidence,
    SamplePrediction,
)

_LEDGER_SCHEMA = """
CREATE TABLE IF NOT EXISTS delivery_batches (
    batch_id TEXT PRIMARY KEY,
    roll_id TEXT NOT NULL DEFAULT '',
    state TEXT NOT NULL,
    effective_digest TEXT NOT NULL DEFAULT '',
    cutoff_ts REAL,
    expected_shards_json TEXT NOT NULL DEFAULT '[]',
    policy_json TEXT NOT NULL DEFAULT '{}',
    canonical_rows_json TEXT NOT NULL DEFAULT '[]',
    unique_sample_count INTEGER NOT NULL DEFAULT 0,
    duplicate_collapsed_total INTEGER NOT NULL DEFAULT 0,
    empty_ignored_total INTEGER NOT NULL DEFAULT 0,
    conflicting_key_total INTEGER NOT NULL DEFAULT 0,
    dropped_future_total INTEGER NOT NULL DEFAULT 0,
    shard_submission_count INTEGER NOT NULL DEFAULT 0,
    confirmed_ts REAL,
    confirmation_reason TEXT NOT NULL DEFAULT '',
    confirmed_prediction_json TEXT NOT NULL DEFAULT '{}',
    created_ts REAL NOT NULL,
    updated_ts REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS delivery_shards (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id TEXT NOT NULL,
    shard_id TEXT NOT NULL,
    first_received_ts REAL NOT NULL,
    last_received_ts REAL NOT NULL,
    submission_count INTEGER NOT NULL DEFAULT 0,
    record_count_total INTEGER NOT NULL DEFAULT 0,
    active_row_count INTEGER NOT NULL DEFAULT 0,
    unique_key_count INTEGER NOT NULL DEFAULT 0,
    duplicate_row_count INTEGER NOT NULL DEFAULT 0,
    empty_slot_count INTEGER NOT NULL DEFAULT 0,
    payload_digests_json TEXT NOT NULL DEFAULT '[]',
    canonical_keys_json TEXT NOT NULL DEFAULT '[]',
    UNIQUE(batch_id, shard_id)
);
CREATE TABLE IF NOT EXISTS delivery_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    batch_id TEXT NOT NULL,
    shard_id TEXT NOT NULL DEFAULT '',
    event_type TEXT NOT NULL,
    message TEXT NOT NULL DEFAULT '',
    detail_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_delivery_events_batch ON delivery_events(batch_id, event_id);
CREATE INDEX IF NOT EXISTS idx_delivery_shards_batch ON delivery_shards(batch_id);
"""


def prediction_to_dict(prediction: ConfirmedPrediction) -> dict[str, Any]:
    """JSON-ready snapshot of a sealed prediction."""
    return {
        "batch_id": prediction.batch_id,
        "effective_digest": prediction.effective_digest,
        "prediction_digest": prediction.prediction_digest,
        "recipe_version_id": prediction.recipe_version_id,
        "step_index": prediction.step_index,
        "bias": prediction.bias,
        "coeffs": list(prediction.coeffs),
        "l2_reg": prediction.l2_reg,
        "base_lr": prediction.base_lr,
        "valid_count": prediction.valid_count,
        "total_weight": prediction.total_weight,
        "weighted_mse": prediction.weighted_mse,
        "rmse": prediction.rmse,
        "mean_predicted_shrink": prediction.mean_predicted_shrink,
        "canonical_keys": [list(key) for key in prediction.canonical_keys],
        "predictions": [
            {
                "key": list(p.key),
                "zone_id": p.zone_id,
                "sample_seq": p.sample_seq,
                "predicted_shrink_pct": p.predicted_shrink_pct,
                "observed_shrink_pct": p.observed_shrink_pct,
                "residual": p.residual,
                "effective_weight": p.effective_weight,
            }
            for p in prediction.predictions
        ],
        "confirmed_ts": prediction.confirmed_ts,
        "confirmation_reason": prediction.confirmation_reason,
        "confirmation_evidence": list(prediction.confirmation_evidence),
        "reconcile_hold": prediction.reconcile_hold,
        "reconcile_digest_hash": prediction.reconcile_digest_hash,
        "reference_max_weight_diff": prediction.reference_max_weight_diff,
    }


def prediction_from_dict(data: Mapping[str, Any]) -> ConfirmedPrediction:
    """Reconstruct a sealed prediction from a ledger JSON snapshot."""
    predictions = tuple(
        SamplePrediction(
            key=tuple(item["key"]),
            zone_id=str(item["zone_id"]),
            sample_seq=int(item["sample_seq"]),
            predicted_shrink_pct=float(item["predicted_shrink_pct"]),
            observed_shrink_pct=float(item["observed_shrink_pct"]),
            residual=float(item["residual"]),
            effective_weight=float(item["effective_weight"]),
        )
        for item in data.get("predictions", ())
    )
    return ConfirmedPrediction(
        batch_id=str(data["batch_id"]),
        effective_digest=str(data["effective_digest"]),
        prediction_digest=str(data["prediction_digest"]),
        recipe_version_id=int(data.get("recipe_version_id", 0)),
        step_index=int(data.get("step_index", 0)),
        bias=float(data["bias"]),
        coeffs=tuple(float(v) for v in data.get("coeffs", ())),
        l2_reg=float(data.get("l2_reg", 1e-3)),
        base_lr=float(data.get("base_lr", 0.05)),
        valid_count=int(data.get("valid_count", 0)),
        total_weight=float(data.get("total_weight", 0.0)),
        weighted_mse=float(data.get("weighted_mse", 0.0)),
        rmse=float(data.get("rmse", 0.0)),
        mean_predicted_shrink=float(data.get("mean_predicted_shrink", 0.0)),
        canonical_keys=tuple(tuple(k) for k in data.get("canonical_keys", ())),
        predictions=predictions,
        confirmed_ts=float(data.get("confirmed_ts", 0.0)),
        confirmation_reason=str(data.get("confirmation_reason", "")),
        confirmation_evidence=tuple(data.get("confirmation_evidence", ())),
        reconcile_hold=bool(data.get("reconcile_hold", False)),
        reconcile_digest_hash=str(data.get("reconcile_digest_hash", "")),
        reference_max_weight_diff=(
            None if data.get("reference_max_weight_diff") is None
            else float(data["reference_max_weight_diff"])
        ),
    )


class DeliveryLedger:
    """Append-friendly SQLite audit store for delivery lifecycle evidence."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        if db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.executescript(_LEDGER_SCHEMA)
        self._conn.commit()

    @property
    def db_path(self) -> str:
        return self._db_path

    def close(self) -> None:
        try:
            self._conn.commit()
        finally:
            self._conn.close()

    def commit(self) -> None:
        """Commit the current group of audit writes (one transaction per call)."""
        self._conn.commit()

    def rollback(self) -> None:
        """Discard an unfinished audit transaction after a failed delivery."""
        self._conn.rollback()

    # ---- batch rows -------------------------------------------------------

    def upsert_batch(self, *, batch_id: str, roll_id: str, state: str,
                     effective_digest: str, cutoff_ts: float | None,
                     expected_shard_ids: Sequence[str], policy: Mapping[str, Any],
                     canonical_rows: Sequence[Mapping[str, Any]],
                     unique_sample_count: int, duplicate_total: int,
                     empty_total: int, conflict_total: int, dropped_future_total: int,
                     submission_count: int, now_ts: float,
                     created_ts: float | None = None) -> None:
        self._conn.execute(
            """
            INSERT INTO delivery_batches (batch_id, roll_id, state, effective_digest, cutoff_ts,
                expected_shards_json, policy_json, canonical_rows_json, unique_sample_count,
                duplicate_collapsed_total, empty_ignored_total, conflicting_key_total,
                dropped_future_total, shard_submission_count, created_ts, updated_ts)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(batch_id) DO UPDATE SET
                roll_id=excluded.roll_id, state=excluded.state,
                effective_digest=excluded.effective_digest, cutoff_ts=excluded.cutoff_ts,
                expected_shards_json=excluded.expected_shards_json, policy_json=excluded.policy_json,
                canonical_rows_json=excluded.canonical_rows_json,
                unique_sample_count=excluded.unique_sample_count,
                duplicate_collapsed_total=excluded.duplicate_collapsed_total,
                empty_ignored_total=excluded.empty_ignored_total,
                conflicting_key_total=excluded.conflicting_key_total,
                dropped_future_total=excluded.dropped_future_total,
                shard_submission_count=excluded.shard_submission_count,
                updated_ts=excluded.updated_ts
            """,
            (
                batch_id, roll_id, state, effective_digest, cutoff_ts,
                json.dumps(list(expected_shard_ids), sort_keys=True),
                json.dumps(dict(policy), sort_keys=True, default=str),
                json.dumps(list(canonical_rows), sort_keys=True, default=str),
                int(unique_sample_count), int(duplicate_total), int(empty_total),
                int(conflict_total), int(dropped_future_total), int(submission_count),
                float(created_ts if created_ts is not None else now_ts), float(now_ts),
            ),
        )

    def update_batch_counters(
        self,
        batch_id: str,
        *,
        state: str,
        effective_digest: str,
        unique_sample_count: int,
        duplicate_total: int,
        empty_total: int,
        conflict_total: int,
        dropped_future_total: int,
        submission_count: int,
        now_ts: float,
    ) -> None:
        """Lightweight scalar refresh for pure retransmission replays."""
        self._conn.execute(
            "UPDATE delivery_batches SET state = ?, effective_digest = ?, "
            "unique_sample_count = ?, duplicate_collapsed_total = ?, empty_ignored_total = ?, "
            "conflicting_key_total = ?, dropped_future_total = ?, shard_submission_count = ?, "
            "updated_ts = ? WHERE batch_id = ?",
            (
                state, effective_digest, int(unique_sample_count), int(duplicate_total),
                int(empty_total), int(conflict_total), int(dropped_future_total),
                int(submission_count), float(now_ts), batch_id,
            ),
        )

    def save_confirmed(self, batch_id: str, prediction: ConfirmedPrediction) -> None:
        self._conn.execute(
            "UPDATE delivery_batches SET state = ?, confirmed_ts = ?, confirmation_reason = ?, "
            "confirmed_prediction_json = ?, updated_ts = ? WHERE batch_id = ?",
            (
                "confirmed", prediction.confirmed_ts, prediction.confirmation_reason,
                json.dumps(prediction_to_dict(prediction), sort_keys=True, default=str),
                prediction.confirmed_ts, batch_id,
            ),
        )

    def get_batch_row(self, batch_id: str) -> sqlite3.Row | None:
        return self._conn.execute(
            "SELECT * FROM delivery_batches WHERE batch_id = ?", (batch_id,)
        ).fetchone()

    def list_batch_ids(self) -> Tuple[str, ...]:
        rows = self._conn.execute(
            "SELECT batch_id FROM delivery_batches ORDER BY created_ts ASC, batch_id ASC"
        ).fetchall()
        return tuple(str(r["batch_id"]) for r in rows)

    def load_confirmed_prediction(self, batch_id: str) -> ConfirmedPrediction | None:
        row = self.get_batch_row(batch_id)
        if row is None:
            return None
        raw = str(row["confirmed_prediction_json"] or "")
        if not raw or raw == "{}":
            return None
        return prediction_from_dict(json.loads(raw))

    # ---- shard evidence ---------------------------------------------------

    def save_shard_evidence(self, batch_id: str, evidence: ShardEvidence) -> None:
        self._conn.execute(
            """
            INSERT INTO delivery_shards (batch_id, shard_id, first_received_ts, last_received_ts,
                submission_count, record_count_total, active_row_count, unique_key_count,
                duplicate_row_count, empty_slot_count, payload_digests_json, canonical_keys_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(batch_id, shard_id) DO UPDATE SET
                first_received_ts=excluded.first_received_ts,
                last_received_ts=excluded.last_received_ts,
                submission_count=excluded.submission_count,
                record_count_total=excluded.record_count_total,
                active_row_count=excluded.active_row_count,
                unique_key_count=excluded.unique_key_count,
                duplicate_row_count=excluded.duplicate_row_count,
                empty_slot_count=excluded.empty_slot_count,
                payload_digests_json=excluded.payload_digests_json,
                canonical_keys_json=excluded.canonical_keys_json
            """,
            (
                batch_id,
                evidence.shard_id, evidence.first_received_ts, evidence.last_received_ts,
                evidence.submission_count, evidence.record_count_total,
                evidence.active_row_count, evidence.unique_key_count,
                evidence.duplicate_row_count, evidence.empty_slot_count,
                json.dumps(list(evidence.payload_digests)),
                json.dumps([list(k) for k in evidence.canonical_keys]),
            ),
        )

    def list_shards(self, batch_id: str) -> Tuple[ShardEvidence, ...]:
        rows = self._conn.execute(
            "SELECT * FROM delivery_shards WHERE batch_id = ? ORDER BY shard_id ASC", (batch_id,)
        ).fetchall()
        result: list[ShardEvidence] = []
        for row in rows:
            result.append(
                ShardEvidence(
                    shard_id=str(row["shard_id"]),
                    first_received_ts=float(row["first_received_ts"]),
                    last_received_ts=float(row["last_received_ts"]),
                    submission_count=int(row["submission_count"]),
                    record_count_total=int(row["record_count_total"]),
                    active_row_count=int(row["active_row_count"]),
                    unique_key_count=int(row["unique_key_count"]),
                    duplicate_row_count=int(row["duplicate_row_count"]),
                    empty_slot_count=int(row["empty_slot_count"]),
                    payload_digests=tuple(json.loads(row["payload_digests_json"] or "[]")),
                    canonical_keys=tuple(tuple(k) for k in json.loads(row["canonical_keys_json"] or "[]")),
                )
            )
        return tuple(result)

    # ---- events -----------------------------------------------------------

    def add_event(self, *, ts: float, batch_id: str, shard_id: str, event_type: str,
                  message: str = "", detail: Mapping[str, Any] | None = None) -> int:
        cur = self._conn.execute(
            "INSERT INTO delivery_events (ts, batch_id, shard_id, event_type, message, detail_json) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                float(ts), batch_id, shard_id, event_type, message,
                json.dumps(dict(detail or {}), sort_keys=True, default=str),
            ),
        )
        return int(cur.lastrowid)

    def list_events(self, batch_id: str) -> Tuple[DeliveryEvent, ...]:
        rows = self._conn.execute(
            "SELECT * FROM delivery_events WHERE batch_id = ? ORDER BY event_id ASC", (batch_id,)
        ).fetchall()
        return tuple(
            DeliveryEvent(
                event_id=int(r["event_id"]), ts=float(r["ts"]), batch_id=str(r["batch_id"]),
                shard_id=str(r["shard_id"]), event_type=str(r["event_type"]),
                message=str(r["message"]), detail=json.loads(r["detail_json"] or "{}"),
            )
            for r in rows
        )

    def event_type_counts(self, batch_id: str) -> Mapping[str, int]:
        rows = self._conn.execute(
            "SELECT event_type, COUNT(*) AS n FROM delivery_events WHERE batch_id = ? "
            "GROUP BY event_type ORDER BY event_type",
            (batch_id,),
        ).fetchall()
        return {str(r["event_type"]): int(r["n"]) for r in rows}

    def now(self) -> float:
        return time.time()
