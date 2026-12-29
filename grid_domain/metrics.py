"""Unified grid stress scoring, distance rounding, and tier classification."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from grid_domain.iso import BASELINE_REGION_LOAD_PCT
from grid_domain.legends import (
    ARC_CRITICAL_RGBA,
    ARC_MODERATE_RGBA,
    ARC_PRIME_RGBA,
    PILLAR_CRITICAL_RGBA,
    PILLAR_MODERATE_RGBA,
    PILLAR_PRIME_RGBA,
)

STRESS_MIN = 0.0
STRESS_MAX = 100.0
STRESS_MODERATE_THRESHOLD = 65.0
STRESS_CRITICAL_THRESHOLD = 80.0

DISTANCE_MODERATE_THRESHOLD = 1.0
DISTANCE_DESERT_THRESHOLD = 2.0


@dataclass(frozen=True)
class SiteTier:
    status: str
    insight: str
    pillar_color: list[int]
    arc_color: list[int]


def round_distance(value: Any) -> float:
    """Round a distance value in miles to 2 decimal places."""
    if value is None:
        return 0.0
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(numeric) or math.isinf(numeric):
        return 0.0
    return round(numeric, 2)


def format_distance(value: Any) -> str:
    """Format a distance value in miles to exactly 2 decimal places."""
    if value is None:
        return "N/A"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if math.isnan(numeric) or math.isinf(numeric):
        return "N/A"
    return f"{round(numeric, 2):.2f}"


def round_distance_columns(
    df: pd.DataFrame,
    columns: Iterable[str] = ("dist_miles", "trans_dist_miles"),
) -> pd.DataFrame:
    """Round distance columns to 2 decimal places and populate string display columns."""
    if df is None or df.empty:
        return df
    out = df.copy()
    for col in columns:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").round(2)
            out[f"{col}_str"] = out[col].apply(format_distance)
    return out


def compute_grid_stress(
    trans_dist_miles: float,
    region_load_pct: float | None = None,
) -> float:
    """Compute the unified 0-100 Grid Stress Index.

    Accepts live EIA-930 regional load percentage when available and uses the
    documented baseline load (70.0%) when offline or operating in regional mode.
    """
    effective_load = BASELINE_REGION_LOAD_PCT if region_load_pct is None else float(region_load_pct)
    dist = max(0.0, round_distance(trans_dist_miles))
    raw_score = (effective_load * 0.65) + (dist * 12.0)
    clamped = max(STRESS_MIN, min(STRESS_MAX, raw_score))
    return round(clamped, 1)


def format_stress_index(score: float | None) -> str:
    """Format a stress score consistently as an Index (0-100)."""
    if score is None:
        return "N/A"
    try:
        numeric = float(score)
    except (TypeError, ValueError):
        return "N/A"
    if math.isnan(numeric) or math.isinf(numeric):
        return "N/A"
    return f"{numeric:.1f} / 100"


def classify_stress_tier(score: float, trans_dist_miles: float) -> SiteTier:
    """Classify a site on the unified 0-100 Grid Stress Index scale.

    Thresholds:
      - < 65: Prime Interconnection
      - 65 to < 80: Moderate Upgrade Needed
      - >= 80: Critical Transmission Constraint
    """
    rounded_dist = format_distance(trans_dist_miles)
    score_val = round(float(score), 1)
    if score_val >= STRESS_CRITICAL_THRESHOLD:
        return SiteTier(
            status="Critical Transmission Constraint",
            insight=(
                f"High upgrade cost: Stress Index {score_val:.1f} / 100 with "
                f"{rounded_dist} mi to nearest transmission line."
            ),
            pillar_color=list(PILLAR_CRITICAL_RGBA),
            arc_color=list(ARC_CRITICAL_RGBA),
        )
    if score_val >= STRESS_MODERATE_THRESHOLD:
        return SiteTier(
            status="Moderate Upgrade Needed",
            insight=(
                f"Moderate upgrade cost: Stress Index {score_val:.1f} / 100; "
                f"nearest transmission line is {rounded_dist} mi away."
            ),
            pillar_color=list(PILLAR_MODERATE_RGBA),
            arc_color=list(ARC_MODERATE_RGBA),
        )
    return SiteTier(
        status="Prime Interconnection",
        insight=(
            f"Ready to build: Stress Index {score_val:.1f} / 100; "
            f"high-voltage corridor is {rounded_dist} mi away."
        ),
        pillar_color=list(PILLAR_PRIME_RGBA),
        arc_color=list(ARC_PRIME_RGBA),
    )


def classify_distance_tier(dist_miles: float) -> SiteTier:
    """Classify a site by distance to the nearest active fast-charging hub."""
    dist_val = round_distance(dist_miles)
    dist_str = format_distance(dist_val)
    if dist_val >= DISTANCE_DESERT_THRESHOLD:
        return SiteTier(
            status="EV Charging Desert (>= 2.00 mi)",
            insight=f"High impact: Site is {dist_str} mi from the nearest active fast charger.",
            pillar_color=list(PILLAR_CRITICAL_RGBA),
            arc_color=list(ARC_CRITICAL_RGBA),
        )
    if dist_val >= DISTANCE_MODERATE_THRESHOLD:
        return SiteTier(
            status="Moderate Distance Gap (1.00-1.99 mi)",
            insight=f"Moderate impact: Site is {dist_str} mi from the nearest active fast charger.",
            pillar_color=list(PILLAR_MODERATE_RGBA),
            arc_color=list(ARC_MODERATE_RGBA),
        )
    return SiteTier(
        status="Well-Served (< 1.00 mi)",
        insight=f"Low priority: Nearest active fast charger is {dist_str} mi away.",
        pillar_color=list(PILLAR_PRIME_RGBA),
        arc_color=list(ARC_PRIME_RGBA),
    )


def _to_float_or_nan(value: Any) -> float:
    """Convert a single value to float, returning NaN on missing or non-numeric inputs."""
    if value is None:
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _coerce_float_array(values: Iterable[Any]) -> np.ndarray:
    """Convert an iterable of values into a 1D float64 array without raising on bad entries."""
    seq = (
        values
        if isinstance(values, (np.ndarray, list, tuple)) or hasattr(values, "__array__")
        else list(values)
    )
    try:
        arr = np.asarray(seq, dtype=np.float64)
    except (TypeError, ValueError):
        arr = np.fromiter((_to_float_or_nan(v) for v in seq), dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("Input sequences must be one-dimensional.")
    return arr


def compute_grid_stresses(
    trans_dist_miles: Iterable[Any],
    region_load_pct: Iterable[Any] | float | None = None,
) -> np.ndarray:
    """Vectorized batch computation of the unified 0-100 Grid Stress Index.

    Matches scalar ``compute_grid_stress`` across finite, non-finite, missing,
    and negative transmission distances, clipped to ``[STRESS_MIN, STRESS_MAX]``
    and rounded to 1 decimal place.
    """
    raw_dist = _coerce_float_array(trans_dist_miles)
    count = len(raw_dist)
    if count == 0:
        return np.empty(0, dtype=np.float64)

    if region_load_pct is None:
        load_arr = np.full(count, BASELINE_REGION_LOAD_PCT, dtype=np.float64)
    elif isinstance(region_load_pct, (int, float, np.number)):
        load_val = float(region_load_pct)
        if math.isnan(load_val):
            load_val = BASELINE_REGION_LOAD_PCT
        load_arr = np.full(count, load_val, dtype=np.float64)
    else:
        load_arr = _coerce_float_array(region_load_pct)
        if len(load_arr) != count:
            raise ValueError(
                "trans_dist_miles and region_load_pct must have the same length "
                f"(got {count} and {len(load_arr)})"
            )
        if np.isnan(load_arr).any():
            load_arr = np.where(np.isnan(load_arr), BASELINE_REGION_LOAD_PCT, load_arr)

    finite_dist = np.isfinite(raw_dist)
    dist_arr = np.zeros(count, dtype=np.float64)
    if finite_dist.all():
        dist_arr = np.maximum(0.0, np.round(raw_dist, 2))
    elif finite_dist.any():
        dist_arr[finite_dist] = np.maximum(0.0, np.round(raw_dist[finite_dist], 2))

    raw_score = (load_arr * 0.65) + (dist_arr * 12.0)
    clamped = np.clip(raw_score, STRESS_MIN, STRESS_MAX)
    return np.round(clamped, 1)


def classify_stress_tiers(
    scores: Iterable[Any],
    trans_dist_miles: Iterable[Any],
) -> pd.DataFrame:
    """Vectorized batch stress tier classification matching ``classify_stress_tier``.

    Returns a DataFrame with columns ``status``, ``insight``, ``pillar_color``,
    and ``arc_color``.
    """
    index = scores.index if isinstance(scores, pd.Series) else None
    score_arr = _coerce_float_array(scores)
    dist_arr = _coerce_float_array(trans_dist_miles)
    count = len(score_arr)
    if len(dist_arr) != count:
        raise ValueError(
            "scores and trans_dist_miles must have the same length "
            f"(got {count} and {len(dist_arr)})"
        )

    if count == 0:
        return pd.DataFrame(
            {
                "status": pd.Series(dtype="object"),
                "insight": pd.Series(dtype="object"),
                "pillar_color": pd.Series(dtype="object"),
                "arc_color": pd.Series(dtype="object"),
            },
            index=index,
        )

    score_val = np.round(score_arr, 1)
    is_critical = score_val >= STRESS_CRITICAL_THRESHOLD
    is_moderate = (~is_critical) & (score_val >= STRESS_MODERATE_THRESHOLD)

    statuses = np.select(
        [is_critical, is_moderate],
        ["Critical Transmission Constraint", "Moderate Upgrade Needed"],
        default="Prime Interconnection",
    )
    tier_codes = np.select([is_critical, is_moderate], [2, 1], default=0)

    finite_dist = np.isfinite(dist_arr)
    rounded_dist = np.where(finite_dist, np.round(dist_arr, 2), 0.0)
    dist_strs = [
        f"{val:.2f}" if is_fin else "N/A"
        for val, is_fin in zip(rounded_dist.tolist(), finite_dist.tolist(), strict=True)
    ]

    insights = [
        (f"High upgrade cost: Stress Index {s:.1f} / 100 with {d} mi to nearest transmission line.")
        if code == 2
        else (
            f"Moderate upgrade cost: Stress Index {s:.1f} / 100; "
            f"nearest transmission line is {d} mi away."
        )
        if code == 1
        else (f"Ready to build: Stress Index {s:.1f} / 100; high-voltage corridor is {d} mi away.")
        for code, s, d in zip(tier_codes.tolist(), score_val.tolist(), dist_strs, strict=True)
    ]

    pillar_palette = (
        list(PILLAR_PRIME_RGBA),
        list(PILLAR_MODERATE_RGBA),
        list(PILLAR_CRITICAL_RGBA),
    )
    arc_palette = (
        list(ARC_PRIME_RGBA),
        list(ARC_MODERATE_RGBA),
        list(ARC_CRITICAL_RGBA),
    )
    codes_list = tier_codes.tolist()
    pillar_colors = [pillar_palette[code] for code in codes_list]
    arc_colors = [arc_palette[code] for code in codes_list]

    return pd.DataFrame(
        {
            "status": statuses,
            "insight": insights,
            "pillar_color": pillar_colors,
            "arc_color": arc_colors,
        },
        index=index,
    )


def classify_distance_tiers(dist_miles: Iterable[Any]) -> pd.DataFrame:
    """Vectorized batch distance tier classification matching ``classify_distance_tier``.

    Returns a DataFrame with columns ``status``, ``insight``, ``pillar_color``,
    and ``arc_color``. Non-finite or missing distances normalize to ``0.00`` in
    ``insight`` to match scalar ``classify_distance_tier``.
    """
    index = dist_miles.index if isinstance(dist_miles, pd.Series) else None
    raw_dist = _coerce_float_array(dist_miles)
    count = len(raw_dist)

    if count == 0:
        return pd.DataFrame(
            {
                "status": pd.Series(dtype="object"),
                "insight": pd.Series(dtype="object"),
                "pillar_color": pd.Series(dtype="object"),
                "arc_color": pd.Series(dtype="object"),
            },
            index=index,
        )

    finite_dist = np.isfinite(raw_dist)
    dist_val = np.zeros(count, dtype=np.float64)
    if finite_dist.all():
        dist_val = np.round(raw_dist, 2)
    elif finite_dist.any():
        dist_val[finite_dist] = np.round(raw_dist[finite_dist], 2)

    is_desert = dist_val >= DISTANCE_DESERT_THRESHOLD
    is_moderate = (~is_desert) & (dist_val >= DISTANCE_MODERATE_THRESHOLD)

    statuses = np.select(
        [is_desert, is_moderate],
        ["EV Charging Desert (>= 2.00 mi)", "Moderate Distance Gap (1.00-1.99 mi)"],
        default="Well-Served (< 1.00 mi)",
    )
    tier_codes = np.select([is_desert, is_moderate], [2, 1], default=0)

    insights = [
        f"High impact: Site is {d:.2f} mi from the nearest active fast charger."
        if code == 2
        else f"Moderate impact: Site is {d:.2f} mi from the nearest active fast charger."
        if code == 1
        else f"Low priority: Nearest active fast charger is {d:.2f} mi away."
        for code, d in zip(tier_codes.tolist(), dist_val.tolist(), strict=True)
    ]

    pillar_palette = (
        list(PILLAR_PRIME_RGBA),
        list(PILLAR_MODERATE_RGBA),
        list(PILLAR_CRITICAL_RGBA),
    )
    arc_palette = (
        list(ARC_PRIME_RGBA),
        list(ARC_MODERATE_RGBA),
        list(ARC_CRITICAL_RGBA),
    )
    codes_list = tier_codes.tolist()
    pillar_colors = [pillar_palette[code] for code in codes_list]
    arc_colors = [arc_palette[code] for code in codes_list]

    return pd.DataFrame(
        {
            "status": statuses,
            "insight": insights,
            "pillar_color": pillar_colors,
            "arc_color": arc_colors,
        },
        index=index,
    )
