"""Command-line interface for polyimide film thermal shrinkage batch numeric alignment."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
import sys
from typing import Any, Dict, Sequence

from pi_shrink_align.film_replay.service import (
    FilmReplayService,
    generate_synthetic_roll_stream,
)
from pi_shrink_align.http_api import (
    ShrinkAlignApp,
    create_http_server,
    dispatch_request,
)
from pi_shrink_align.shard_delivery import (
    run_retransmission_scenario,
    scenario_report_to_dict,
)


def run_demo_workflow(db_path: str = ":memory:") -> Dict[str, Any]:
    """Execute end-to-end roll micro-batch ingestion, reconciliation, and checkpointing."""
    app = ShrinkAlignApp(db_path=db_path, auto_seed=True)
    try:
        health = app.healthz()
        observations, cutoff_ts = generate_synthetic_roll_stream(
            count=36,
            seed=2026,
            roll_id="PI-2026-DEMO-R01",
            oven_temp_offset=0.0,
            inject_padded=4,
            inject_future=3,
        )
        payload = {
            "batch_id": "demo-batch-001",
            "cutoff_ts": cutoff_ts,
            "expected_version_id": health["active_version_id"],
            "expected_step_index": health["active_step_index"],
            "micro_batch_size": 6,
            "fixed_width": 8,
            "records": [asdict(obs) for obs in observations],
        }
        status_code, commit_res = dispatch_request("POST", "/api/film/batches", payload, app)
        _, versions_res = dispatch_request("GET", "/api/film/versions", None, app)
        return {
            "command": "demo",
            "http_status": int(status_code),
            "commit": commit_res,
            "checkpoint_count": len(versions_res["checkpoints"]),
            "recipe_count": len(versions_res["recipes"]),
        }
    finally:
        app.close()


def run_bench_workflow(items: int = 600, batches: int = 30) -> Dict[str, Any]:
    """Execute streaming throughput and bounded-memory tracemalloc benchmark."""
    replay = FilmReplayService()
    result = replay.run_memory_benchmark(num_items=items, num_batches=batches)
    return {
        "command": "bench",
        **asdict(result),
    }


def run_fault_replay_workflow() -> Dict[str, Any]:
    """Run five-way parity (standard & large-offset) and rollback dirty-state replay."""
    replay = FilmReplayService(parity_tol=1e-11)
    parity_std = replay.run_five_way_parity(count=48, seed=1101, micro_batch_size=7, oven_temp_offset=0.0)
    parity_shifted = replay.run_five_way_parity(
        count=48,
        seed=1102,
        micro_batch_size=7,
        oven_temp_offset=1e8,
    )
    rollback_rep = replay.run_rollback_isolation_replay(seed=1101)
    overall_passed = parity_std.passed and parity_shifted.passed and rollback_rep.passed
    return {
        "command": "fault-replay",
        "overall_passed": overall_passed,
        "five_way_parity_standard": asdict(parity_std),
        "five_way_parity_large_offset": asdict(parity_shifted),
        "rollback_isolation": asdict(rollback_rep),
    }


def run_shard_replay_workflow(
    items: int = 60,
    seed: int = 2611,
    workers: int = 16,
    calls: int = 128,
) -> Dict[str, Any]:
    """Run the retransmission dedup / confirmation / concurrency acceptance replay."""
    report = run_retransmission_scenario(
        count=items, seed=seed, workers=workers, calls=calls,
    )
    payload = scenario_report_to_dict(report)
    payload["command"] = "shard-replay"
    return payload


#: CLI aliases accepted for terminal probing; normalized to canonical subcommands.
_SUBCOMMAND_ALIASES: Dict[str, str] = {
    "run": "demo",
    "fuzz": "fault-replay",
    "replay": "shard-replay",
    "retransmit": "shard-replay",
    "retrans": "shard-replay",
    "retransmit-replay": "shard-replay",
    "retransmission": "shard-replay",
    "shard": "shard-replay",
    "shard-retry": "shard-replay",
    "shard-delivery": "shard-replay",
    "shard-fuzz": "shard-replay",
    "delivery": "shard-replay",
    "delivery-replay": "shard-replay",
    "confirm": "shard-replay",
    "confirm-replay": "shard-replay",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pi_shrink_align",
        description="Polyimide biaxial stretched film thermal shrinkage batch numeric engine",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end roll batch alignment demo")
    p_demo.add_argument("--db", default=":memory:", help="Optional SQLite DB path")

    p_bench = sub.add_parser("bench", help="Run streaming tracemalloc benchmark")
    p_bench.add_argument("--items", type=int, default=600, help="Total sensor observations")
    p_bench.add_argument("--batches", type=int, default=30, help="Number of streaming batches")

    sub.add_parser("fault-replay", help="Run 5-way parity and rollback isolation replay")

    p_shard = sub.add_parser(
        "shard-replay",
        help="Replay retransmission dedup, late-shard confirmation, and concurrent retry verification",
    )
    p_shard.add_argument("--items", type=int, default=60, help="Clean authoritative sample count")
    p_shard.add_argument("--seed", type=int, default=2611, help="Deterministic scenario seed")
    p_shard.add_argument("--workers", type=int, default=16, help="Concurrent retransmission workers")
    p_shard.add_argument("--calls", type=int, default=128, help="Concurrent retransmission calls")

    p_serve = sub.add_parser("serve", help="Run ThreadingHTTPServer API")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host")
    p_serve.add_argument("--port", type=int, default=18480, help="Bind port")
    p_serve.add_argument(
        "--db",
        default=os.environ.get("PI_SHRINK_DB_PATH", ":memory:"),
        help="SQLite WAL path",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] in _SUBCOMMAND_ALIASES:
        raw_argv[0] = _SUBCOMMAND_ALIASES[raw_argv[0]]
    parser = build_parser()
    args = parser.parse_args(raw_argv)

    if args.subcommand == "demo":
        output = run_demo_workflow(db_path=args.db)
        print(json.dumps(output, indent=2, sort_keys=True))
        return 0 if output["http_status"] == 200 else 1

    if args.subcommand == "bench":
        output = run_bench_workflow(items=args.items, batches=args.batches)
        print(json.dumps(output, indent=2, sort_keys=True))
        return 0

    if args.subcommand == "fault-replay":
        output = run_fault_replay_workflow()
        print(json.dumps(output, indent=2, sort_keys=True))
        return 0 if output["overall_passed"] else 1

    if args.subcommand == "shard-replay":
        output = run_shard_replay_workflow(
            items=args.items, seed=args.seed, workers=args.workers, calls=args.calls,
        )
        print(json.dumps(output, indent=2, sort_keys=True))
        return 0 if output["passed"] else 1

    if args.subcommand == "serve":
        app = ShrinkAlignApp(db_path=args.db, auto_seed=True)
        server, _ = create_http_server(host=args.host, port=args.port, app=app)
        print(
            json.dumps(
                {"status": "listening", "host": args.host, "port": args.port, "db": args.db},
                sort_keys=True,
            ),
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            app.close()
        return 0

    parser.error(f"unknown subcommand: {args.subcommand}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
