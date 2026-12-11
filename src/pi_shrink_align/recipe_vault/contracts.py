"""Persistence contracts for versioned scaling recipes and shrinkage checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


class OptimisticLockError(RuntimeError):
    """Raised when expected recipe version or checkpoint step does not match DB state."""


class BatchConflictError(RuntimeError):
    """Raised when an existing batch_id is re-submitted with a different payload digest."""


@dataclass(frozen=True)
class FilmRecipeVersion:
    """Immutable scaling recipe version pinned to model checkpoints."""

    version_id: int
    recipe_name: str
    feature_means: Tuple[float, ...]
    feature_stds: Tuple[float, ...]
    sentinels: Tuple[float, ...]
    min_std_floor: float
    is_active: bool
    created_ts: float
    notes: str = ""


@dataclass(frozen=True)
class ShrinkCheckpointRecord:
    """Persisted regularized linear thermal shrinkage model checkpoint."""

    checkpoint_id: int
    version_id: int
    step_index: int
    bias: float
    coeffs: Tuple[float, ...]
    l2_reg: float
    base_lr: float
    batch_digest: str
    is_active: bool
    created_ts: float


@dataclass(frozen=True)
class CommittedRollBatch:
    """Ledger entry for a committed or rolled-back roll sensor batch."""

    batch_id: str
    version_id: int
    checkpoint_id: int
    sample_count: int
    effective_weight: float
    payload_digest: str
    status: str
    committed_ts: float


@dataclass(frozen=True)
class QuarantinedZoneRecord:
    """Audit record for an oven zone quarantined due to deviation or low validity."""

    quarantine_id: int
    batch_id: str
    roll_id: str
    zone_id: str
    reason: str
    metric_value: float
    threshold: float
    created_ts: float


@dataclass(frozen=True)
class BatchCommitReceipt:
    """Receipt returned after an atomic or idempotent roll batch commit."""

    batch_id: str
    checkpoint: ShrinkCheckpointRecord
    idempotent_replay: bool
    quarantined_count: int


@dataclass(frozen=True)
class RollbackReport:
    """Result of an atomic rollback to an earlier checkpoint."""

    restored_checkpoint: ShrinkCheckpointRecord
    restored_version_id: int
    deactivated_checkpoints: int
    rolled_back_batches: int
    isolated_quarantines: int
    reason: str
