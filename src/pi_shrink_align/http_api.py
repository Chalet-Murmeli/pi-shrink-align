"""Stdlib ThreadingHTTPServer API and direct request dispatcher for pi_shrink_align."""

from __future__ import annotations

from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from typing import Any, Dict, Mapping, Tuple

from pi_shrink_align.film_intake.contracts import IntakeConfig
from pi_shrink_align.film_intake.service import FilmIntakeService
from pi_shrink_align.film_replay.service import generate_synthetic_roll_stream
from pi_shrink_align.recipe_vault.contracts import BatchConflictError, OptimisticLockError
from pi_shrink_align.recipe_vault.service import RecipeVaultService
from pi_shrink_align.shard_delivery import (
    BatchPredictionComputer,
    ConfirmationNotReadyError,
    ConfirmPolicy as DeliveryConfirmPolicy,
    ShardDeliveryService,
    audit_to_dict,
    confirmation_to_dict,
    confirmed_prediction_to_dict,
    prediction_view_to_dict,
    receipt_to_dict,
)
from pi_shrink_align.shard_delivery.dedup import deduplicate_observations
from pi_shrink_align.shrink_reconcile.contracts import ReconcilePolicy
from pi_shrink_align.shrink_reconcile.service import ShrinkReconcileService
from pi_shrink_align.shrink_updater.contracts import ShrinkageModelWeights, UpdaterConfig
from pi_shrink_align.shrink_updater.service import ShrinkUpdaterService
from pi_shrink_align.tension_scaler.service import TensionScalerService
from pi_shrink_align.web_guard.contracts import WebGuardPolicy
from pi_shrink_align.web_guard.service import WebGuardService
from pi_shrink_align.zone_reducer.service import ZoneReducerService
from urllib.parse import parse_qs, urlparse

REGISTERED_ROUTES: Tuple[Dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service liveness and active checkpoint summary"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API route inventory"},
    {"method": "POST", "path": "/api/film/batches", "summary": "Ingest, reconcile, and commit a roll micro-batch"},
    {"method": "GET", "path": "/api/film/versions", "summary": "List scaling recipes, checkpoints, and roll batches"},
    {"method": "POST", "path": "/api/film/rollback", "summary": "Roll back active checkpoint with dirty-state isolation"},
    {"method": "GET", "path": "/api/film/reconcile", "summary": "Inspect latest parity digest and quarantined zones"},
    {"method": "POST", "path": "/api/film/delivery/submit", "summary": "Deliver an out-of-order shard or retransmission with canonical dedup"},
    {"method": "POST", "path": "/api/film/delivery/confirm", "summary": "Judge completeness policy and seal the immutable batch prediction"},
    {"method": "GET", "path": "/api/film/delivery/status", "summary": "Inspect confirmation readiness and missing shards"},
    {"method": "GET", "path": "/api/film/delivery/audit", "summary": "Query dedup/shard/event evidence and recomputed reconciliation basis"},
    {"method": "GET", "path": "/api/film/deliveries", "summary": "List delivery batch ids in the shard coordination ledger"},
    {"method": "GET", "path": "/api/film/predict", "summary": "Fetch the current provisional or confirmed shift prediction"},
    {"method": "POST", "path": "/api/film/predict", "summary": "Fetch the current provisional or confirmed shift prediction"},
)


class ShrinkAlignApp:
    """Thread-safe application controller backing HTTP routes and CLI workflows."""

    def __init__(
        self,
        db_path: str = ":memory:",
        auto_seed: bool = True,
        guard_policy: WebGuardPolicy | None = None,
        reconcile_policy: ReconcilePolicy | None = None,
        updater_config: UpdaterConfig | None = None,
        delivery_ledger_db: str | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._db_path = db_path
        self._vault = RecipeVaultService(db_path=db_path)
        self._intake = FilmIntakeService(IntakeConfig(micro_batch_size=8))
        self._scaler = TensionScalerService(vault=self._vault)
        self._reducer = ZoneReducerService(feature_dim=6)
        self._guard = WebGuardService(policy=guard_policy)
        self._updater = ShrinkUpdaterService(config=updater_config, reducer=self._reducer)
        self._reconciler = ShrinkReconcileService(reconcile_policy, self._reducer, self._updater)
        # Fast idempotent replay cache for /api/film/batches keyed by the
        # normalized effective (deduped, empty-slot-free) batch digest.
        self._batch_response_cache: Dict[str, Dict[str, Any]] = {}
        if auto_seed:
            self._ensure_seeded()
        # Shard delivery / confirmation coordinator shares the numerical
        # services but keeps its own audit ledger and lifecycle locks.
        ledger_path = delivery_ledger_db
        if ledger_path is None:
            ledger_path = ":memory:" if db_path == ":memory:" else f"{db_path}.delivery.sqlite3"
        delivery_computer = BatchPredictionComputer(
            vault=self._vault,
            scaler=self._scaler,
            reducer=self._reducer,
            updater=self._updater,
            guard=self._guard,
            use_guard=True,
        )
        self._delivery = ShardDeliveryService(
            computer=delivery_computer,
            ledger_db=ledger_path,
            confirm_policy=DeliveryConfirmPolicy(),
        )

    def close(self) -> None:
        try:
            self._delivery.close()
        finally:
            self._vault.close()

    def _ensure_seeded(self) -> None:
        if self._vault.list_recipe_versions():
            return
        baseline, cutoff_ts = generate_synthetic_roll_stream(24, 1101, "PI-2026-CALIB-001", inject_padded=2, inject_future=1)
        intake_rep = self._intake.ingest(baseline, cutoff_ts=cutoff_ts)
        recipe, _ = self._scaler.fit_and_register_recipe(
            intake_rep.accepted, "pi-biaxial-baseline-v1", notes="initial calibration recipe"
        )
        self._vault.seed_initial_checkpoint(
            recipe.version_id, 0.22, (0.0,) * 6, self._updater.config.l2_reg, self._updater.config.base_lr,
        )

    def healthz(self) -> Dict[str, Any]:
        with self._lock:
            ckpt = self._vault.get_active_checkpoint()
            recipe = self._vault.get_recipe_version(ckpt.version_id)
            return {
                "status": "ok", "service": "pi_shrink_align",
                "active_version_id": recipe.version_id, "active_recipe_name": recipe.recipe_name,
                "active_checkpoint_id": ckpt.checkpoint_id, "active_step_index": ckpt.step_index,
            }

    def list_versions(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "active_checkpoint": asdict(self._vault.get_active_checkpoint()),
                "recipes": [asdict(r) for r in self._vault.list_recipe_versions()],
                "checkpoints": [asdict(c) for c in self._vault.list_checkpoints()],
                "batches": [asdict(b) for b in self._vault.list_committed_batches()],
            }

    def reconcile_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "latest_digest": self._reconciler.digest_to_dict(),
                "quarantined_zones": [asdict(q) for q in self._vault.list_quarantined_zones(active_only=True)],
            }

    def ingest_batch(self, payload: Mapping[str, Any]) -> Tuple[int, Dict[str, Any]]:
        """Process, guard, reconcile, and atomically commit one film sensor batch.

        Retransmission tolerance: the batch identity digest is computed over the
        canonical deduplicated set of active readings only.  Extra padded/empty
        slots, repeated sample copies, and row permutations therefore do not
        change the identity; concurrent or repeated retries of the same effective
        batch return the original committed receipt via the replay cache.
        """
        batch_id = str(payload.get("batch_id", "")).strip()
        records_raw = payload.get("records")
        if not batch_id:
            return HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "batch_id is required"}
        if not isinstance(records_raw, list) or not records_raw:
            return HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "records must be a non-empty list"}

        cutoff_val = None if payload.get("cutoff_ts") is None else float(payload["cutoff_ts"])
        mb_size = int(payload.get("micro_batch_size", 8))
        fixed_width = None if payload.get("fixed_width") is None else int(payload["fixed_width"])

        # Cheap normalization + canonical dedup BEFORE taking the heavy lock so
        # concurrent retransmit workers share no serialization on parsing.
        try:
            parsed_records = self._intake.parse_stream(records_raw)
            filtered_records, dropped_future = self._intake.filter_future_window(
                parsed_records, cutoff_ts=cutoff_val,
            )
            dedup = deduplicate_observations(filtered_records)
        except (TypeError, ValueError) as exc:
            return HTTPStatus.UNPROCESSABLE_ENTITY, {"error": f"invalid records: {exc}"}

        effective_digest = self._intake.compute_payload_digest(
            dedup.unique_records, cutoff_ts=cutoff_val,
        )
        dedup_info = {
            "input_rows": dedup.total_rows,
            "dropped_future_count": dropped_future,
            "empty_slot_count": dedup.empty_slot_rows,
            "duplicate_collapsed_count": dedup.duplicate_rows,
            "conflicting_key_count": dedup.conflicting_key_count,
            "unique_active_count": dedup.unique_count,
            "effective_digest": effective_digest,
        }

        with self._lock:
            cached = self._batch_response_cache.get(batch_id)
            if cached is not None and cached.get("effective_digest") == effective_digest:
                replay_body = dict(cached["body"])
                replay_body["status"] = "idempotent_replay"
                replay_body["idempotent_replay"] = True
                replay_body["replay_cache_hit"] = True
                replay_body["dedup"] = dedup_info
                return HTTPStatus.OK, replay_body

            active_ckpt = self._vault.get_active_checkpoint()
            expected_v = int(payload.get("expected_version_id", active_ckpt.version_id))
            expected_step = int(payload.get("expected_step_index", active_ckpt.step_index))
            try:
                intake_rep = self._intake.ingest(
                    dedup.unique_records, cutoff_val, mb_size, fixed_width,
                )
            except (TypeError, ValueError) as exc:
                return HTTPStatus.UNPROCESSABLE_ENTITY, {"error": f"invalid records: {exc}"}

            recipe = self._vault.get_recipe_version(version_id=expected_v)
            bundle = self._scaler.transform_batch(intake_rep.accepted, recipe=recipe)
            w_before = ShrinkageModelWeights(
                active_ckpt.bias, active_ckpt.coeffs, active_ckpt.step_index,
                active_ckpt.version_id, active_ckpt.l2_reg, active_ckpt.base_lr,
            )
            z_sums = self._reducer.summarize_by_zone(bundle.records, w_before.bias, w_before.coeffs)
            guard_rep = self._guard.arbitrate_zones(z_sums, self._guard.resolve_zone_rolls(bundle.records))
            micro_bundles = [self._scaler.transform_batch(sl.observations, recipe=recipe).records for sl in intake_rep.slices]
            step = self._updater.step_from_micro_batches(w_before, micro_bundles, guard_report=guard_rep)
            rec_digest = self._reconciler.reconcile_batch(batch_id, bundle.records, step, guard_report=guard_rep)

            if rec_digest.hold_batch:
                return HTTPStatus.UNPROCESSABLE_ENTITY, {
                    "status": "held", "batch_id": batch_id,
                    "reconcile": self._reconciler.digest_to_dict(rec_digest),
                    "quarantined_zones": [asdict(q) for q in guard_rep.quarantines],
                    "dedup": dedup_info,
                }

            try:
                receipt = self._vault.commit_checkpoint_atomic(
                    batch_id, effective_digest, expected_v, expected_step, step.after_weights.step_index,
                    step.after_weights.bias, step.after_weights.coeffs, step.after_weights.l2_reg,
                    step.after_weights.base_lr, step.valid_count, step.total_weight,
                    quarantines=self._guard.to_vault_quarantine_tuples(guard_rep),
                )
            except (OptimisticLockError, BatchConflictError) as exc:
                return HTTPStatus.CONFLICT, {"error": str(exc), "batch_id": batch_id}

            body = {
                "status": "idempotent_replay" if receipt.idempotent_replay else "committed",
                "batch_id": receipt.batch_id, "idempotent_replay": receipt.idempotent_replay,
                "dropped_future_count": dropped_future,
                "checkpoint": asdict(receipt.checkpoint),
                "reconcile": self._reconciler.digest_to_dict(rec_digest),
                "quarantined_count": receipt.quarantined_count,
                "dedup": dedup_info,
            }
            self._batch_response_cache[batch_id] = {
                "effective_digest": effective_digest,
                "body": dict(body),
            }
            return HTTPStatus.OK, body

    def rollback_checkpoint(self, payload: Mapping[str, Any]) -> Tuple[int, Dict[str, Any]]:
        """Execute atomic rollback to a requested checkpoint_id."""
        if "target_checkpoint_id" not in payload:
            return HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "target_checkpoint_id is required"}
        try:
            target_id = int(payload["target_checkpoint_id"])
        except (TypeError, ValueError):
            return HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "target_checkpoint_id must be an integer"}
        reason = str(payload.get("reason", "api rollback"))
        with self._lock:
            try:
                report = self._vault.rollback_to_checkpoint(target_id, reason=reason)
            except KeyError as exc:
                return HTTPStatus.NOT_FOUND, {"error": str(exc)}
            # Checkpoint lineage changed: cached batch responses must not be
            # replayed against the rolled-back model state.
            self._batch_response_cache.clear()
            return HTTPStatus.OK, {
                "status": "rolled_back", "restored_checkpoint": asdict(report.restored_checkpoint),
                "restored_version_id": report.restored_version_id,
                "deactivated_checkpoints": report.deactivated_checkpoints,
                "rolled_back_batches": report.rolled_back_batches,
                "isolated_quarantines": report.isolated_quarantines, "reason": report.reason,
            }

    # ------------------------------------------------------------------ #
    # Shard delivery / confirmation API
    # ------------------------------------------------------------------ #

    @staticmethod
    def _delivery_policy(payload: Mapping[str, Any]) -> DeliveryConfirmPolicy | None:
        raw_policy = payload.get("confirm_policy")
        if not isinstance(raw_policy, Mapping):
            raw_policy = payload.get("policy")
        if not isinstance(raw_policy, Mapping):
            return None
        allowed = {
            "require_all_expected_shards", "min_shard_quorum", "min_active_samples",
            "deadline_ts", "confirm_after_deadline", "parity_tol",
            "require_clean_reconcile",
        }
        kwargs = {k: v for k, v in raw_policy.items() if k in allowed}
        if "deadline_ts" in kwargs and kwargs["deadline_ts"] is not None:
            kwargs["deadline_ts"] = float(kwargs["deadline_ts"])
        return DeliveryConfirmPolicy(**kwargs)

    def delivery_submit(self, payload: Mapping[str, Any]) -> Tuple[int, Dict[str, Any]]:
        """Accept a shard/retransmission and return its delivery receipt."""
        batch_id = str(payload.get("batch_id", "")).strip()
        records = payload.get("records")
        if not batch_id:
            return HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "batch_id is required"}
        if not isinstance(records, list) or not records:
            return HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "records must be a non-empty list"}
        expected = payload.get("expected_shard_ids")
        if expected is not None and not isinstance(expected, (list, tuple)):
            return HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "expected_shard_ids must be a list"}
        try:
            policy = self._delivery_policy(payload)
            with self._lock:
                receipt = self._delivery.submit(
                    batch_id,
                    records,
                    shard_id=payload.get("shard_id") or None,
                    expected_shard_ids=expected,
                    cutoff_ts=None if payload.get("cutoff_ts") is None else float(payload["cutoff_ts"]),
                    policy=policy,
                    auto_confirm=bool(payload.get("auto_confirm", False)),
                    now=payload.get("now"),
                )
        except (TypeError, ValueError) as exc:
            return HTTPStatus.UNPROCESSABLE_ENTITY, {"error": f"invalid delivery payload: {exc}"}
        return HTTPStatus.OK, {"status": receipt.outcome, "delivery": receipt_to_dict(receipt)}

    def delivery_confirm(self, payload: Mapping[str, Any]) -> Tuple[int, Dict[str, Any]]:
        """Evaluate the confirmation policy and seal the batch prediction."""
        batch_id = str(payload.get("batch_id", "")).strip()
        if not batch_id:
            return HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "batch_id is required"}
        try:
            policy = self._delivery_policy(payload)
            with self._lock:
                prediction = self._delivery.confirm_batch(
                    batch_id,
                    now=payload.get("now"),
                    reason=str(payload.get("reason", "api_confirm")),
                    policy=policy,
                )
        except ConfirmationNotReadyError as exc:
            return HTTPStatus.CONFLICT, {
                "error": str(exc), "batch_id": batch_id,
                "confirmation": confirmation_to_dict(exc.status),
            }
        except KeyError as exc:
            return HTTPStatus.NOT_FOUND, {"error": str(exc), "batch_id": batch_id}
        except (TypeError, ValueError) as exc:
            return HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(exc)}
        return HTTPStatus.OK, {
            "status": "confirmed", "batch_id": batch_id,
            "prediction": confirmed_prediction_to_dict(prediction),
        }

    def delivery_status(self, batch_id: str | None) -> Tuple[int, Dict[str, Any]]:
        if not batch_id:
            return HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "batch_id query parameter is required"}
        try:
            with self._lock:
                status = self._delivery.confirmation_status(batch_id)
                view = self._delivery.get_prediction(batch_id)
        except KeyError as exc:
            return HTTPStatus.NOT_FOUND, {"error": str(exc), "batch_id": batch_id}
        return HTTPStatus.OK, {
            "batch_id": batch_id,
            "confirmation": confirmation_to_dict(status),
            "prediction": prediction_view_to_dict(view),
        }

    def delivery_audit(self, batch_id: str | None) -> Tuple[int, Dict[str, Any]]:
        if not batch_id:
            return HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "batch_id query parameter is required"}
        try:
            with self._lock:
                report = self._delivery.get_audit_report(batch_id)
        except KeyError as exc:
            return HTTPStatus.NOT_FOUND, {"error": str(exc), "batch_id": batch_id}
        return HTTPStatus.OK, audit_to_dict(report)

    def delivery_predict(self, batch_id: str | None) -> Tuple[int, Dict[str, Any]]:
        if not batch_id:
            return HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "batch_id is required"}
        try:
            with self._lock:
                view = self._delivery.get_prediction(batch_id)
        except KeyError as exc:
            return HTTPStatus.NOT_FOUND, {"error": str(exc), "batch_id": batch_id}
        return HTTPStatus.OK, prediction_view_to_dict(view)

    def list_deliveries(self) -> Tuple[int, Dict[str, Any]]:
        with self._lock:
            return HTTPStatus.OK, {"batch_ids": list(self._delivery.list_batch_ids())}


def dispatch_request(
    method: str, path: str, body: Mapping[str, Any] | bytes | str | None, app: ShrinkAlignApp
) -> Tuple[int, Dict[str, Any]]:
    """In-process HTTP dispatcher for fast unit tests and ThreadingHTTPServer handlers."""
    verb = method.upper()
    parsed_url = urlparse(path)
    route = parsed_url.path.rstrip("/") or "/"
    query = parse_qs(parsed_url.query)

    def _query_param(name: str) -> str | None:
        values = query.get(name)
        return values[0] if values else None

    parsed_body: Mapping[str, Any] = {}
    if isinstance(body, (bytes, bytearray)) and body:
        try:
            parsed_body = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": f"invalid JSON body: {exc}"}
    elif isinstance(body, str) and body.strip():
        try:
            parsed_body = json.loads(body)
        except json.JSONDecodeError as exc:
            return HTTPStatus.BAD_REQUEST, {"error": f"invalid JSON body: {exc}"}
    elif isinstance(body, Mapping):
        parsed_body = body

    if verb == "GET" and route == "/healthz":
        return HTTPStatus.OK, app.healthz()
    if verb == "GET" and route == "/routes":
        return HTTPStatus.OK, {"routes": list(REGISTERED_ROUTES)}
    if verb == "GET" and route == "/api/film/versions":
        return HTTPStatus.OK, app.list_versions()
    if verb == "GET" and route == "/api/film/reconcile":
        return HTTPStatus.OK, app.reconcile_status()
    if verb == "POST" and route == "/api/film/batches":
        return app.ingest_batch(parsed_body)
    if verb == "POST" and route == "/api/film/rollback":
        return app.rollback_checkpoint(parsed_body)

    # Shard delivery / confirmation surface (canonical + alias paths).
    if verb == "POST" and route in (
        "/api/film/delivery/submit",
        "/api/film/deliveries",
        "/api/film/shards",
    ):
        return app.delivery_submit(parsed_body)
    if verb == "POST" and route in (
        "/api/film/delivery/confirm",
        "/api/film/delivery/confirmation",
        "/api/film/confirmation",
        "/api/film/confirm",
        "/api/film/batches/confirm",
    ):
        return app.delivery_confirm(parsed_body)
    if verb == "GET" and route in (
        "/api/film/delivery/status",
        "/api/film/delivery",
        "/api/film/shards",
    ):
        batch_id = _query_param("batch_id")
        if batch_id is None and isinstance(parsed_body, Mapping):
            batch_id = parsed_body.get("batch_id")
        return app.delivery_status(batch_id)
    if verb == "GET" and route == "/api/film/delivery/audit":
        return app.delivery_audit(_query_param("batch_id"))
    if verb == "GET" and route == "/api/film/deliveries":
        return app.list_deliveries()
    if route == "/api/film/predict" and verb in ("GET", "POST"):
        batch_id = _query_param("batch_id")
        if batch_id is None and isinstance(parsed_body, Mapping):
            batch_id = parsed_body.get("batch_id")
        return app.delivery_predict(batch_id)

    return HTTPStatus.NOT_FOUND, {"error": f"route not found: {verb} {route}"}


def create_http_server(
    host: str = "127.0.0.1", port: int = 18480, app: ShrinkAlignApp | None = None
) -> Tuple[ThreadingHTTPServer, ShrinkAlignApp]:
    """Create a configured ThreadingHTTPServer bound to host:port."""
    controller = app or ShrinkAlignApp()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _handle(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(length) if length > 0 else b""
            status, data = dispatch_request(method, self.path, raw, controller)
            encoded = json.dumps(data, sort_keys=True).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            self._handle("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._handle("POST")

    return ThreadingHTTPServer((host, int(port)), _Handler), controller
