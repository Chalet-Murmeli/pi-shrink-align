"""Unit tests for HTTP API dispatcher, ephemeral-port server smoke test, and CLI."""

from __future__ import annotations

from dataclasses import asdict
import io
import json
import threading
import unittest
from unittest import mock
from urllib.request import urlopen

from pi_shrink_align.cli import main as cli_main
from pi_shrink_align.film_replay import generate_synthetic_roll_stream
from pi_shrink_align.http_api import (
    ShrinkAlignApp,
    create_http_server,
    dispatch_request,
)


class TestCliAndApi(unittest.TestCase):
    def _batch_payload(self, batch_id: str, seed: int, version_id: int, step_index: int) -> dict:
        stream, cutoff = generate_synthetic_roll_stream(count=20, seed=seed, inject_padded=2, inject_future=1)
        return {
            "batch_id": batch_id,
            "cutoff_ts": cutoff,
            "expected_version_id": version_id,
            "expected_step_index": step_index,
            "micro_batch_size": 5,
            "fixed_width": 6,
            "records": [asdict(obs) for obs in stream],
        }

    def test_dispatch_healthz_routes_and_versions(self) -> None:
        app = ShrinkAlignApp(db_path=":memory:", auto_seed=True)
        try:
            code, health = dispatch_request("GET", "/healthz", None, app)
            self.assertEqual(int(code), 200)
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["active_step_index"], 0)

            code_r, routes = dispatch_request("GET", "/routes", None, app)
            self.assertEqual(int(code_r), 200)
            paths = {item["path"] for item in routes["routes"]}
            self.assertIn("/api/film/batches", paths)
            self.assertIn("/api/film/rollback", paths)

            code_v, versions = dispatch_request("GET", "/api/film/versions", None, app)
            self.assertEqual(int(code_v), 200)
            self.assertEqual(len(versions["recipes"]), 1)
            self.assertEqual(len(versions["checkpoints"]), 1)
        finally:
            app.close()

    def test_dispatch_batch_commit_idempotency_and_conflict(self) -> None:
        app = ShrinkAlignApp(db_path=":memory:", auto_seed=True)
        try:
            _, h0 = dispatch_request("GET", "/healthz", None, app)
            payload = self._batch_payload("api-b1", 6101, h0["active_version_id"], 0)

            c1, res1 = dispatch_request("POST", "/api/film/batches", payload, app)
            self.assertEqual(int(c1), 200)
            self.assertEqual(res1["status"], "committed")
            self.assertEqual(res1["dropped_future_count"], 1)

            # Idempotent retry of same payload
            c2, res2 = dispatch_request("POST", "/api/film/batches", payload, app)
            self.assertEqual(int(c2), 200)
            self.assertTrue(res2["idempotent_replay"])

            # Stale expected_step_index=0 for a new batch_id returns 409 Conflict
            stale = self._batch_payload("api-b2-stale", 6102, h0["active_version_id"], 0)
            c3, res3 = dispatch_request("POST", "/api/film/batches", stale, app)
            self.assertEqual(int(c3), 409)
            self.assertIn("error", res3)
        finally:
            app.close()

    def test_dispatch_rollback_restores_checkpoint_and_reconcile_endpoint(self) -> None:
        app = ShrinkAlignApp(db_path=":memory:", auto_seed=True)
        try:
            _, h0 = dispatch_request("GET", "/healthz", None, app)
            ckpt0_id = h0["active_checkpoint_id"]
            p1 = self._batch_payload("api-rb-1", 6201, h0["active_version_id"], 0)
            c1, _ = dispatch_request("POST", "/api/film/batches", p1, app)
            self.assertEqual(int(c1), 200)

            cr, rec_data = dispatch_request("GET", "/api/film/reconcile", None, app)
            self.assertEqual(int(cr), 200)
            self.assertEqual(rec_data["latest_digest"]["batch_id"], "api-rb-1")

            cb, rb_data = dispatch_request(
                "POST",
                "/api/film/rollback",
                {"target_checkpoint_id": ckpt0_id, "reason": "unit-test"},
                app,
            )
            self.assertEqual(int(cb), 200)
            self.assertEqual(rb_data["restored_checkpoint"]["checkpoint_id"], ckpt0_id)
            self.assertEqual(rb_data["rolled_back_batches"], 1)
        finally:
            app.close()

    def test_dispatch_invalid_inputs_and_unknown_route(self) -> None:
        app = ShrinkAlignApp(db_path=":memory:", auto_seed=True)
        try:
            c_bad_json, _ = dispatch_request("POST", "/api/film/batches", b"{bad-json", app)
            self.assertEqual(int(c_bad_json), 400)

            c_empty, _ = dispatch_request("POST", "/api/film/batches", {"batch_id": "", "records": []}, app)
            self.assertEqual(int(c_empty), 422)

            c_nf, _ = dispatch_request("GET", "/api/does-not-exist", None, app)
            self.assertEqual(int(c_nf), 404)

            c_rb_nf, _ = dispatch_request("POST", "/api/film/rollback", {"target_checkpoint_id": 999}, app)
            self.assertEqual(int(c_rb_nf), 404)
        finally:
            app.close()

    def test_live_ephemeral_port_http_smoke(self) -> None:
        app = ShrinkAlignApp(db_path=":memory:", auto_seed=True)
        server, _ = create_http_server(host="127.0.0.1", port=0, app=app)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3.0) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["status"], "ok")
                self.assertEqual(body["service"], "pi_shrink_align")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)
            app.close()

    def test_cli_demo_bench_and_fault_replay_exit_zero(self) -> None:
        for argv, key in (
            (["demo"], "http_status"),
            (["bench", "--items", "60", "--batches", "3"], "items_per_sec"),
            (["fault-replay"], "overall_passed"),
        ):
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = cli_main(argv)
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertIn(key, parsed)


if __name__ == "__main__":
    unittest.main()
