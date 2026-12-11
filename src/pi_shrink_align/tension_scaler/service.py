"""Shift-invariant feature scaler with sentinel isolation and zero-variance guard."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import List, Sequence, Tuple

from pi_shrink_align.film_intake.contracts import FEATURE_NAMES, FilmZoneObservation
from pi_shrink_align.recipe_vault.contracts import FilmRecipeVersion
from pi_shrink_align.recipe_vault.service import RecipeVaultService

from .contracts import (
    FeatureMomentStats,
    ScaledBatchBundle,
    ScaledFilmRecord,
    ScalerFitSummary,
)

DEFAULT_SCALER_SENTINELS: Tuple[float, ...] = (-999.0, -9999.0, 99999.0)
_DECIMAL_PRECISION = 34


def _dec(value: float) -> Decimal:
    return Decimal.from_float(float(value))


def _canonical_key(obs: FilmZoneObservation) -> Tuple[str, str, int, float]:
    ts_val = round(obs.event_ts, 6) if math.isfinite(obs.event_ts) else -1.0
    return (obs.roll_id, obs.zone_id, obs.sample_seq, ts_val)


class TensionScalerService:
    """Fits and applies version-pinned shift-invariant scaling for PI film sensors."""

    def __init__(
        self,
        vault: RecipeVaultService | None = None,
        default_sentinels: Sequence[float] = DEFAULT_SCALER_SENTINELS,
        min_std_floor: float = 1e-9,
    ) -> None:
        self._vault = vault
        self._default_sentinels = tuple(float(v) for v in default_sentinels)
        self._min_std_floor = float(min_std_floor)
        if self._min_std_floor <= 0.0:
            raise ValueError("min_std_floor must be strictly positive")

    def is_sentinel_value(self, value: float, sentinels: Sequence[float]) -> bool:
        """Return True if value is non-finite or matches a configured fault sentinel."""
        if not math.isfinite(value):
            return True
        return any(abs(value - marker) <= 1e-9 for marker in sentinels)

    def classify_observation(
        self, obs: FilmZoneObservation, sentinels: Sequence[float]
    ) -> Tuple[bool, str]:
        """Classify an observation as valid or excluded with a concrete reason."""
        if obs.is_padded:
            return False, "padded_slot"
        if not math.isfinite(obs.sample_weight) or obs.sample_weight <= 0.0:
            return False, "non_positive_weight"
        if self.is_sentinel_value(obs.observed_shrink_pct, sentinels):
            return False, "sentinel_target"
        for name, val in zip(FEATURE_NAMES, obs.feature_tuple()):
            if self.is_sentinel_value(val, sentinels):
                return False, f"sentinel_{name}"
        return True, ""

    def estimate_shifted_moments(
        self,
        observations: Sequence[FilmZoneObservation],
        sentinels: Sequence[float] | None = None,
        min_std_floor: float | None = None,
    ) -> Tuple[Tuple[FeatureMomentStats, ...], int, int, int]:
        """Compute anchor-shifted weighted mean and std invariant to large offsets."""
        active_sentinels = self._default_sentinels if sentinels is None else tuple(sentinels)
        std_floor = self._min_std_floor if min_std_floor is None else float(min_std_floor)

        valid_rows: List[FilmZoneObservation] = []
        padded_count, sentinel_count = 0, 0
        for obs in observations:
            ok, reason = self.classify_observation(obs, active_sentinels)
            if ok:
                valid_rows.append(obs)
            elif reason in {"padded_slot", "non_positive_weight"}:
                padded_count += 1
            else:
                sentinel_count += 1

        valid_rows.sort(key=_canonical_key)
        if not valid_rows:
            empty_moments = tuple(
                FeatureMomentStats(name, 0.0, 1.0, 0.0, 0, 0.0, True) for name in FEATURE_NAMES
            )
            return empty_moments, 0, padded_count, sentinel_count

        moments: List[FeatureMomentStats] = []
        with localcontext() as ctx:
            ctx.prec = _DECIMAL_PRECISION
            weights_d = [_dec(obs.sample_weight) for obs in valid_rows]
            total_w_d = sum(weights_d, Decimal(0))
            total_w_f = float(total_w_d)

            for feat_idx, feat_name in enumerate(FEATURE_NAMES):
                vals_d = [_dec(obs.feature_tuple()[feat_idx]) for obs in valid_rows]
                anchor_d = vals_d[0]
                shifted_sum_d = sum((w_d * (x_d - anchor_d) for w_d, x_d in zip(weights_d, vals_d)), Decimal(0))
                shifted_mean_d = shifted_sum_d / total_w_d
                exact_mean_d = anchor_d + shifted_mean_d

                sq_dev_d = sum(
                    (w_d * ((x_d - anchor_d) - shifted_mean_d) ** 2 for w_d, x_d in zip(weights_d, vals_d)),
                    Decimal(0),
                )
                var_d = sq_dev_d / total_w_d
                std_f = float(var_d.sqrt()) if var_d > 0 else 0.0
                is_const = (not math.isfinite(std_f)) or std_f < std_floor
                moments.append(
                    FeatureMomentStats(
                        feat_name, float(exact_mean_d), 1.0 if is_const else std_f,
                        float(anchor_d), len(valid_rows), total_w_f, is_const,
                    )
                )

        return tuple(moments), len(valid_rows), padded_count, sentinel_count

    def fit_and_register_recipe(
        self,
        observations: Sequence[FilmZoneObservation],
        recipe_name: str,
        sentinels: Sequence[float] | None = None,
        min_std_floor: float | None = None,
        activate: bool = True,
        notes: str = "",
    ) -> Tuple[FilmRecipeVersion, ScalerFitSummary]:
        """Fit shift-invariant scaling moments and persist a pinned recipe version."""
        active_sentinels = self._default_sentinels if sentinels is None else tuple(sentinels)
        std_floor = self._min_std_floor if min_std_floor is None else float(min_std_floor)
        moments, valid_n, padded_n, sentinel_n = self.estimate_shifted_moments(
            observations, sentinels=active_sentinels, min_std_floor=std_floor,
        )
        means = tuple(m.mean for m in moments)
        stds = tuple(0.0 if m.is_constant else m.std for m in moments)
        constant_names = tuple(m.feature_name for m in moments if m.is_constant)

        if self._vault is not None:
            recipe = self._vault.register_recipe_version(
                recipe_name, means, stds, active_sentinels, std_floor, activate, notes,
            )
            version_id: int | None = recipe.version_id
        else:
            recipe = FilmRecipeVersion(0, recipe_name, means, stds, active_sentinels, std_floor, activate, 0.0, notes)
            version_id = 0

        summary = ScalerFitSummary(version_id, recipe_name, moments, valid_n, padded_n, sentinel_n, constant_names)
        return recipe, summary

    def resolve_recipe(
        self, recipe: FilmRecipeVersion | None = None, recipe_version_id: int | None = None
    ) -> FilmRecipeVersion:
        """Resolve an explicit recipe or load the pinned version from recipe_vault."""
        if recipe is not None:
            return recipe
        if self._vault is None:
            raise ValueError("either an explicit recipe or a configured recipe_vault is required")
        return self._vault.get_recipe_version(version_id=recipe_version_id)

    def transform_batch(
        self,
        observations: Sequence[FilmZoneObservation],
        recipe: FilmRecipeVersion | None = None,
        recipe_version_id: int | None = None,
    ) -> ScaledBatchBundle:
        """Scale observations with exact zeroing of padded slots and sentinel records."""
        active_recipe = self.resolve_recipe(recipe=recipe, recipe_version_id=recipe_version_id)
        num_features = len(FEATURE_NAMES)
        if len(active_recipe.feature_means) != num_features or len(active_recipe.feature_stds) != num_features:
            raise ValueError("recipe feature dimensions do not match six polyimide sensor features")

        const_flags = tuple((not math.isfinite(s)) or s < active_recipe.min_std_floor for s in active_recipe.feature_stds)
        zero_vec = (0.0,) * num_features
        scaled_records: List[ScaledFilmRecord] = []
        valid_count, padded_count, sentinel_count = 0, 0, 0

        with localcontext() as ctx:
            ctx.prec = _DECIMAL_PRECISION
            means_d = [_dec(m) for m in active_recipe.feature_means]
            stds_d = [Decimal(1) if c else _dec(s) for s, c in zip(active_recipe.feature_stds, const_flags)]
            total_w_d = Decimal(0)

            for obs in observations:
                key = _canonical_key(obs)
                ok, reason = self.classify_observation(obs, active_recipe.sentinels)
                if not ok:
                    if reason in {"padded_slot", "non_positive_weight"}:
                        padded_count += 1
                    else:
                        sentinel_count += 1
                    scaled_records.append(
                        ScaledFilmRecord(
                            obs.roll_id, obs.zone_id, obs.sample_seq, obs.event_ts,
                            key, zero_vec, 0.0, 0.0, False, reason, active_recipe.version_id,
                        )
                    )
                    continue

                raw_feats = obs.feature_tuple()
                z_vals = tuple(
                    0.0 if const_flags[i] else float((_dec(raw_feats[i]) - means_d[i]) / stds_d[i])
                    for i in range(num_features)
                )
                total_w_d += _dec(obs.sample_weight)
                valid_count += 1
                scaled_records.append(
                    ScaledFilmRecord(
                        obs.roll_id, obs.zone_id, obs.sample_seq, obs.event_ts, key, z_vals,
                        float(obs.observed_shrink_pct), float(obs.sample_weight), True, "", active_recipe.version_id,
                    )
                )
            total_w_f = float(total_w_d)

        return ScaledBatchBundle(
            active_recipe.version_id, active_recipe.recipe_name, tuple(scaled_records),
            valid_count, padded_count, sentinel_count, total_w_f, const_flags,
        )
