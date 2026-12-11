"""Contracts for five-way parity replay, rollback isolation replay, and benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class ModeOutcome:
    """Result captured from one batching/sharding execution mode."""

    mode_name: str
    bias: float
    coeffs: Tuple[float, ...]
    weighted_mse: float
    valid_count: int
    total_weight: float
    max_weight_diff_vs_full: float
    max_grad_diff_vs_full: float
    loss_diff_vs_full: float


@dataclass(frozen=True)
class FiveWayParityReport:
    """Aggregated equivalence audit across single, micro, full, shuffled, and sharded modes."""

    passed: bool
    tolerance: float
    max_weight_diff: float
    max_grad_diff: float
    max_loss_diff: float
    oven_temp_offset: float
    dropped_future_count: int
    padded_slot_count: int
    outcomes: Tuple[ModeOutcome, ...]


@dataclass(frozen=True)
class RollbackReplayReport:
    """Audit report for optimistic lock conflict, idempotency, and rollback isolation."""

    passed: bool
    stale_lock_rejected: bool
    idempotent_replay_verified: bool
    conflict_digest_rejected: bool
    rollback_restored_exact_weights: bool
    dirty_quarantines_isolated: bool
    post_rollback_commit_succeeded: bool
    restored_step_index: int
    final_step_index: int


@dataclass(frozen=True)
class BenchmarkResult:
    """Throughput and bounded-memory tracemalloc benchmark summary."""

    total_items: int
    total_batches: int
    valid_items_processed: int
    elapsed_sec: float
    items_per_sec: float
    peak_memory_kib: float
    final_step_index: int
    final_bias: float
    final_rmse: float
    parity_max_diff: float
