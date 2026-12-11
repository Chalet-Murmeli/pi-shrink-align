"""Roll/zone observation parsing, future cutoff filtering, masking, and sharding."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
from typing import Any, Iterable, List, Mapping, Sequence, Tuple

from .contracts import (
    FilmZoneObservation,
    IntakeBatchReport,
    IntakeConfig,
    MicroBatchSlice,
    ZoneShard,
)


def canonical_observation_key(obs: FilmZoneObservation) -> Tuple[str, str, int, float]:
    """Build deterministic sort key for an observation across shuffles and shards."""
    ts_val = round(obs.event_ts, 6) if math.isfinite(obs.event_ts) else -1.0
    return (obs.roll_id, obs.zone_id, obs.sample_seq, ts_val)


def build_padded_slot(
    roll_id: str,
    zone_id: str,
    sample_seq: int,
    event_ts: float,
    filler_value: float = -999.0,
) -> FilmZoneObservation:
    """Construct an explicitly tagged padding slot with zero sample weight."""
    return FilmZoneObservation(
        roll_id, zone_id, sample_seq, filler_value, filler_value, filler_value,
        filler_value, filler_value, filler_value, filler_value, 0.0, True, event_ts,
    )


def _coerce_float(raw: Mapping[str, Any], key: str, default: float | None = None) -> float:
    if key not in raw or raw[key] is None:
        if default is not None:
            return float(default)
        raise ValueError(f"missing required numeric field: {key}")
    try:
        return float(raw[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid float value for field {key}: {raw[key]!r}") from exc


def parse_observation_record(raw: Mapping[str, Any], fallback_seq: int = 0) -> FilmZoneObservation:
    """Parse a mapping payload into a validated FilmZoneObservation."""
    roll_id = str(raw.get("roll_id", "")).strip()
    zone_id = str(raw.get("zone_id", "")).strip()
    if not roll_id or not zone_id:
        raise ValueError("roll_id and zone_id must be non-empty strings")
    try:
        sample_seq = int(raw.get("sample_seq", fallback_seq))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid sample_seq: {raw.get('sample_seq')!r}") from exc
    is_padded = bool(raw.get("is_padded", False))
    weight = 0.0 if is_padded else _coerce_float(raw, "sample_weight", default=1.0)
    return FilmZoneObservation(
        roll_id=roll_id,
        zone_id=zone_id,
        sample_seq=sample_seq,
        film_thickness_um=_coerce_float(raw, "film_thickness_um"),
        md_draw_ratio=_coerce_float(raw, "md_draw_ratio"),
        td_draw_ratio=_coerce_float(raw, "td_draw_ratio"),
        oven_temp_c=_coerce_float(raw, "oven_temp_c"),
        dwell_sec=_coerce_float(raw, "dwell_sec"),
        moisture_ppm=_coerce_float(raw, "moisture_ppm"),
        observed_shrink_pct=_coerce_float(raw, "observed_shrink_pct"),
        sample_weight=weight,
        is_padded=is_padded,
        event_ts=_coerce_float(raw, "event_ts", default=0.0),
    )


class FilmIntakeService:
    """Filters, masks, pads, slices, and shards polyimide roll sensor streams."""

    def __init__(self, config: IntakeConfig | None = None) -> None:
        self._config = config or IntakeConfig()
        if self._config.micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be positive")
        if self._config.fixed_width is not None and self._config.fixed_width <= 0:
            raise ValueError("fixed_width must be positive when specified")

    @property
    def config(self) -> IntakeConfig:
        return self._config

    def is_slot_active(self, obs: FilmZoneObservation) -> bool:
        """Return True iff observation is unpadded, positively weighted, and finite."""
        if obs.is_padded or not math.isfinite(obs.sample_weight) or obs.sample_weight <= 0.0:
            return False
        if not math.isfinite(obs.observed_shrink_pct) or not math.isfinite(obs.event_ts):
            return False
        return all(math.isfinite(v) for v in obs.feature_tuple())

    def parse_stream(
        self, records: Iterable[FilmZoneObservation | Mapping[str, Any]]
    ) -> Tuple[FilmZoneObservation, ...]:
        """Normalize an iterable of raw dicts or observations into typed records."""
        parsed: List[FilmZoneObservation] = []
        for idx, item in enumerate(records):
            if isinstance(item, FilmZoneObservation):
                parsed.append(item)
            elif isinstance(item, Mapping):
                parsed.append(parse_observation_record(item, fallback_seq=idx))
            else:
                raise TypeError(f"unsupported observation item type: {type(item).__name__}")
        return tuple(parsed)

    def normalize_slot(self, obs: FilmZoneObservation) -> Tuple[FilmZoneObservation, bool]:
        """Ensure padded or non-positive-weight slots carry exact zero weight."""
        if obs.is_padded:
            return (obs if obs.sample_weight == 0.0 else replace(obs, sample_weight=0.0)), False
        if not math.isfinite(obs.sample_weight) or obs.sample_weight <= 0.0:
            return replace(obs, sample_weight=0.0, is_padded=True), True
        return obs, False

    def filter_future_window(
        self, observations: Sequence[FilmZoneObservation], cutoff_ts: float | None = None
    ) -> Tuple[Tuple[FilmZoneObservation, ...], int]:
        """Exclude observations strictly after cutoff_ts to prevent future leakage."""
        effective_cutoff = self._config.cutoff_ts if cutoff_ts is None else cutoff_ts
        if effective_cutoff is None:
            return tuple(observations), 0
        kept = [o for o in observations if math.isfinite(o.event_ts) and o.event_ts <= effective_cutoff]
        return tuple(kept), len(observations) - len(kept)

    def slice_micro_batches(
        self,
        observations: Sequence[FilmZoneObservation],
        micro_batch_size: int | None = None,
        fixed_width: int | None = None,
    ) -> Tuple[MicroBatchSlice, ...]:
        """Chunk observations into micro-batches with optional fixed-width padding."""
        batch_sz = micro_batch_size or self._config.micro_batch_size
        if batch_sz <= 0:
            raise ValueError("micro_batch_size must be positive")
        target_width = self._config.fixed_width if fixed_width is None else fixed_width
        if target_width is not None and target_width < batch_sz:
            raise ValueError("fixed_width cannot be smaller than micro_batch_size")

        slices: List[MicroBatchSlice] = []
        for slice_idx, start in enumerate(range(0, len(observations), batch_sz)):
            chunk = list(observations[start : start + batch_sz])
            if target_width is not None and len(chunk) < target_width:
                anchor = chunk[-1]
                for offset in range(target_width - len(chunk)):
                    chunk.append(
                        build_padded_slot(
                            anchor.roll_id, anchor.zone_id, 1_000_000 + slice_idx * 1000 + offset,
                            anchor.event_ts, self._config.pad_filler_value,
                        )
                    )
            mask = tuple(self.is_slot_active(item) for item in chunk)
            active_n = sum(1 for flag in mask if flag)
            slices.append(MicroBatchSlice(slice_idx, tuple(chunk), mask, active_n, len(chunk) - active_n))
        return tuple(slices)

    def partition_zone_shards(self, observations: Sequence[FilmZoneObservation]) -> Tuple[ZoneShard, ...]:
        """Group observations deterministically by oven zone_id."""
        buckets: dict[str, List[FilmZoneObservation]] = {}
        for obs in observations:
            buckets.setdefault(obs.zone_id, []).append(obs)
        shards: List[ZoneShard] = []
        for zone_id in sorted(buckets):
            rows = tuple(sorted(buckets[zone_id], key=canonical_observation_key))
            active_n = sum(1 for item in rows if self.is_slot_active(item))
            shards.append(ZoneShard(zone_id, rows, active_n, len(rows) - active_n))
        return tuple(shards)

    def ingest(
        self,
        records: Iterable[FilmZoneObservation | Mapping[str, Any]],
        cutoff_ts: float | None = None,
        micro_batch_size: int | None = None,
        fixed_width: int | None = None,
    ) -> IntakeBatchReport:
        """Execute full intake pipeline: parse, cutoff-filter, mask, slice, and shard."""
        parsed = self.parse_stream(records)
        effective_cutoff = self._config.cutoff_ts if cutoff_ts is None else cutoff_ts
        filtered, dropped_future = self.filter_future_window(parsed, cutoff_ts=effective_cutoff)
        normalized: List[FilmZoneObservation] = []
        masked_zero_weight = 0
        for obs in filtered:
            item, was_zero = self.normalize_slot(obs)
            if was_zero:
                masked_zero_weight += 1
                if self._config.drop_non_positive_weight:
                    continue
            normalized.append(item)

        accepted = tuple(normalized)
        slices = self.slice_micro_batches(accepted, micro_batch_size=micro_batch_size, fixed_width=fixed_width)
        shards = self.partition_zone_shards(accepted)
        active_total = sum(1 for item in accepted if self.is_slot_active(item))
        warnings: List[str] = []
        if dropped_future > 0:
            warnings.append(f"excluded {dropped_future} future-window observations")
        if active_total == 0 and accepted:
            warnings.append("all accepted slots are padded or masked")
        return IntakeBatchReport(
            accepted=accepted, slices=slices, shards=shards, total_input=len(parsed),
            dropped_future_count=dropped_future, active_count=active_total,
            padded_count=len(accepted) - active_total, masked_zero_weight_count=masked_zero_weight,
            cutoff_ts=effective_cutoff, warnings=tuple(warnings),
        )

    def compute_payload_digest(
        self, observations: Sequence[FilmZoneObservation], cutoff_ts: float | None = None
    ) -> str:
        """Compute canonical SHA-256 digest insensitive to input row order."""
        def _fmt(v: float, ndigits: int = 10) -> Any:
            return round(v, ndigits) if math.isfinite(v) else "nan"

        rows = [
            [
                o.roll_id, o.zone_id, o.sample_seq, *(_fmt(v) for v in o.feature_tuple()),
                _fmt(o.observed_shrink_pct), _fmt(o.sample_weight), o.is_padded, _fmt(o.event_ts, 6),
            ]
            for o in sorted(observations, key=canonical_observation_key)
        ]
        blob = json.dumps({"cutoff_ts": cutoff_ts, "rows": rows}, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(blob).hexdigest()
