"""Canonical identity deduplication and effective-batch fingerprinting.

The retransmission storms in the approval workflow carry the same valid readings
several times (out-of-order shards, overlapping shard replays) plus a handful of
extra empty/padded slots.  Identity is the project's canonical observation key
``(roll_id, zone_id, sample_seq, round(event_ts, 6))``; padded or non-positive
weight slots have no identity contribution and are ignored entirely.

All functions here are pure (no I/O, no shared state) so they are safe to call
from concurrent retransmission workers and keep the hot retry path O(rows).
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Iterable, Sequence, Tuple

from pi_shrink_align.film_intake.contracts import FilmZoneObservation
from pi_shrink_align.film_intake.service import canonical_observation_key

from .contracts import DedupReport

CanonicalKey = Tuple[str, str, int, float]

# Feature/value columns participating in full-content identity, in stable order.
_CONTENT_FIELDS: Tuple[str, ...] = (
    "roll_id",
    "zone_id",
    "sample_seq",
    "film_thickness_um",
    "md_draw_ratio",
    "td_draw_ratio",
    "oven_temp_c",
    "dwell_sec",
    "moisture_ppm",
    "observed_shrink_pct",
    "sample_weight",
    "is_padded",
    "event_ts",
)


def reading_identity_key(obs: FilmZoneObservation) -> CanonicalKey:
    """Return the canonical sample identity used for duplicate collapse."""
    return canonical_observation_key(obs)


def is_effective_reading(obs: FilmZoneObservation) -> bool:
    """True iff the slot carries a finite, positively weighted real measurement.

    This mirrors ``FilmIntakeService.is_slot_active`` (padded tags, non-positive
    weights, non-finite targets/features/timestamps are zero-contribution slots).
    """
    if obs.is_padded:
        return False
    try:
        weight = float(obs.sample_weight)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(weight) or weight <= 0.0:
        return False
    if not math.isfinite(obs.observed_shrink_pct) or not math.isfinite(obs.event_ts):
        return False
    return all(math.isfinite(float(v)) for v in obs.feature_tuple())


def content_blob(obs: FilmZoneObservation) -> str:
    """Deterministic full-content serialization used to detect key conflicts."""
    payload = [getattr(obs, name) for name in _CONTENT_FIELDS]
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def canonical_row_digest(obs: FilmZoneObservation) -> str:
    """Short stable digest of one canonical reading's full content."""
    return hashlib.sha256(content_blob(obs).encode("utf-8")).hexdigest()[:16]


def deduplicate_observations(
    records: Iterable[FilmZoneObservation],
    *,
    filtered_future_rows: int = 0,
) -> DedupReport:
    """Collapse repeated canonical identities and drop zero-contribution slots.

    The winning copy for each key is chosen deterministically as the
    lexicographically smallest full-content blob, so the result is independent
    of input row order and of how many times a shard was replayed.
    """
    rows = tuple(records)
    empty_rows = [obs for obs in rows if not is_effective_reading(obs)]
    active_rows = [obs for obs in rows if is_effective_reading(obs)]

    groups: dict[CanonicalKey, list[FilmZoneObservation]] = {}
    for obs in active_rows:
        groups.setdefault(reading_identity_key(obs), []).append(obs)

    winners: list[FilmZoneObservation] = []
    duplicate_keys: list[CanonicalKey] = []
    conflicting_keys: list[CanonicalKey] = []
    duplicate_extra = 0
    exact_extra = 0

    for key in sorted(groups):
        copies = groups[key]
        blobs = [content_blob(copy) for copy in copies]
        # Deterministic winner: lexicographically smallest full-content blob;
        # ties keep the original grouping order.
        winner_idx = min(range(len(copies)), key=lambda idx: blobs[idx])
        winner = copies[winner_idx]
        winner_blob = blobs[winner_idx]
        extra = len(copies) - 1
        if extra > 0:
            duplicate_keys.append(key)
            duplicate_extra += extra
            exact_extra += sum(1 for idx, blob in enumerate(blobs)
                               if idx != winner_idx and blob == winner_blob)
        if len(set(blobs)) > 1:
            conflicting_keys.append(key)
        winners.append(winner)

    winners.sort(key=reading_identity_key)
    return DedupReport(
        total_rows=len(rows),
        filtered_future_rows=int(filtered_future_rows),
        empty_slot_rows=len(empty_rows),
        active_rows=len(active_rows),
        unique_count=len(winners),
        duplicate_rows=duplicate_extra,
        exact_duplicate_rows=exact_extra,
        conflicting_key_count=len(conflicting_keys),
        duplicate_keys=tuple(duplicate_keys),
        conflicting_keys=tuple(conflicting_keys),
        unique_records=tuple(winners),
    )


def compute_effective_digest(
    unique_records: Sequence[FilmZoneObservation],
    cutoff_ts: float | None = None,
) -> str:
    """Hash the canonical deduped effective reading set of a batch.

    Extra empty/padded slots and duplicate copies never move this digest; row
    order never moves it either.  A genuine change to an active reading does.
    """
    def _fmt(value: float, ndigits: int = 10) -> Any:
        return round(float(value), ndigits) if math.isfinite(float(value)) else "nan"

    rows = [
        [
            obs.roll_id,
            obs.zone_id,
            obs.sample_seq,
            *(_fmt(v) for v in obs.feature_tuple()),
            _fmt(obs.observed_shrink_pct),
            _fmt(obs.sample_weight),
            bool(obs.is_padded),
            _fmt(obs.event_ts, 6),
        ]
        for obs in sorted(unique_records, key=reading_identity_key)
    ]
    blob = json.dumps(
        {"cutoff_ts": cutoff_ts, "rows": rows},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def compute_key_set_digest(keys: Sequence[CanonicalKey]) -> str:
    """Digest of the ordered canonical key set (audit basis for completeness)."""
    ordered = sorted(keys)
    blob = json.dumps(ordered, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:24]
