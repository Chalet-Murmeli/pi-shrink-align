"""JSON-serializable dictionaries for shard delivery contracts."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Mapping

from .contracts import (
    ConfirmationStatus,
    ConfirmedPrediction,
    DeliveryAuditReport,
    DeliveryReceipt,
    PredictionView,
)
from .ledger import prediction_to_dict


def _key_list(key: Any) -> list[Any]:
    return [list(part) if isinstance(part, tuple) else part for part in key] if isinstance(key, tuple) else list(key)


def confirmation_to_dict(status: ConfirmationStatus | None) -> dict[str, Any] | None:
    if status is None:
        return None
    return {
        "batch_id": status.batch_id,
        "state": status.state,
        "can_confirm": status.can_confirm,
        "reasons": list(status.reasons),
        "expected_shard_ids": list(status.expected_shard_ids),
        "received_shard_ids": list(status.received_shard_ids),
        "missing_shard_ids": list(status.missing_shard_ids),
        "shard_submission_count": status.shard_submission_count,
        "distinct_shard_count": status.distinct_shard_count,
        "unique_active_count": status.unique_active_count,
        "duplicate_collapsed_count": status.duplicate_collapsed_count,
        "empty_ignored_count": status.empty_ignored_count,
        "conflicting_key_count": status.conflicting_key_count,
        "dropped_future_count": status.dropped_future_count,
        "effective_digest": status.effective_digest,
        "deadline_ts": status.deadline_ts,
        "now_ts": status.now_ts,
    }


def prediction_view_to_dict(view: PredictionView) -> dict[str, Any]:
    return {
        "batch_id": view.batch_id,
        "status": view.status,
        "effective_digest": view.effective_digest,
        "prediction_digest": view.prediction_digest,
        "recipe_version_id": view.recipe_version_id,
        "step_index": view.step_index,
        "bias": view.bias,
        "coeffs": list(view.coeffs),
        "valid_count": view.valid_count,
        "total_weight": view.total_weight,
        "weighted_mse": view.weighted_mse,
        "rmse": view.rmse,
        "mean_predicted_shrink": view.mean_predicted_shrink,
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
            for p in view.predictions
        ],
        "confirmation": confirmation_to_dict(view.confirmation),
        "computed_at": view.computed_at,
    }


def confirmed_prediction_to_dict(prediction: ConfirmedPrediction) -> dict[str, Any]:
    return prediction_to_dict(prediction)


def receipt_to_dict(receipt: DeliveryReceipt) -> dict[str, Any]:
    return {
        "batch_id": receipt.batch_id,
        "shard_id": receipt.shard_id,
        "outcome": receipt.outcome,
        "rewritten": receipt.rewritten,
        "record_count": receipt.record_count,
        "dropped_future_count": receipt.dropped_future_count,
        "empty_slot_count": receipt.empty_slot_count,
        "duplicate_collapsed_count": receipt.duplicate_collapsed_count,
        "conflicting_key_count": receipt.conflicting_key_count,
        "new_unique_count": receipt.new_unique_count,
        "total_unique_count": receipt.total_unique_count,
        "effective_digest": receipt.effective_digest,
        "submission_digest": receipt.submission_digest,
        "state": receipt.state,
        "confirmation": confirmation_to_dict(receipt.confirmation),
        "prediction": confirmed_prediction_to_dict(receipt.prediction) if receipt.prediction else None,
        "late_new_keys": [list(k) for k in receipt.late_new_keys],
        "preview": prediction_view_to_dict(receipt.preview) if receipt.preview else None,
        "event_ids": list(receipt.event_ids),
    }


def audit_to_dict(report: DeliveryAuditReport) -> dict[str, Any]:
    return {
        "batch_id": report.batch_id,
        "state": report.state,
        "effective_digest": report.effective_digest,
        "confirmed": report.confirmed,
        "confirmed_prediction_digest": report.confirmed_prediction_digest,
        "recomputed_digest_match": report.recomputed_digest_match,
        "recomputed_weight_max_diff": report.recomputed_weight_max_diff,
        "recomputed_parity_tol": report.recomputed_parity_tol,
        "unique_sample_count": report.unique_sample_count,
        "duplicate_collapsed_total": report.duplicate_collapsed_total,
        "empty_ignored_total": report.empty_ignored_total,
        "conflicting_key_total": report.conflicting_key_total,
        "dropped_future_total": report.dropped_future_total,
        "expected_shard_ids": list(report.expected_shard_ids),
        "received_shard_ids": list(report.received_shard_ids),
        "missing_shard_ids": list(report.missing_shard_ids),
        "audit_digest": report.audit_digest,
        "shards": [asdict(shard) for shard in report.shards],
        "events": [
            {
                "event_id": e.event_id,
                "ts": e.ts,
                "batch_id": e.batch_id,
                "shard_id": e.shard_id,
                "event_type": e.event_type,
                "message": e.message,
                "detail": dict(e.detail),
            }
            for e in report.events
        ],
    }


def event_counts(report: DeliveryAuditReport) -> Mapping[str, int]:
    counts: dict[str, int] = {}
    for event in report.events:
        counts[event.event_type] = counts.get(event.event_type, 0) + 1
    return counts
