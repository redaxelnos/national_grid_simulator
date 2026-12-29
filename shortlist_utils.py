"""Deterministic suitability scoring and CSV/GeoJSON export helpers for National EV Grid Simulator."""

from __future__ import annotations

import json
import math
import re
from typing import Any

import numpy as np
import pandas as pd

INTERNAL_RENDER_COLUMNS = frozenset(
    {"pillar_color", "arc_color", "arc_target_color", "elevation"}
)

DEFAULT_WEIGHTS: dict[str, float] = {
    "ev_desert": 45.0,
    "grid_proximity": 35.0,
    "justice40": 20.0,
}

SHORTLIST_DISPLAY_COLUMNS: list[str] = [
    "rank",
    "site_title",
    "suitability_score",
    "status",
    "dist_miles",
    "trans_dist_miles",
    "real_grid_stress",
    "j40_status",
    "source_lat",
    "source_lon",
    "nearest_charger",
]

EXPORT_COLUMN_LABELS: dict[str, str] = {
    "rank": "Rank",
    "site_title": "Site Name",
    "site_name": "Raw Site Name",
    "suitability_score": "Suitability Score (0-100)",
    "status": "Classification",
    "dist_miles": "Nearest DCFC (mi)",
    "trans_dist_miles": "Transmission Gap (mi)",
    "real_grid_stress": "Grid Stress Index",
    "stress_score_str": "Grid Stress Display",
    "j40_status": "Justice40 DAC Status",
    "is_j40_dac": "Justice40 DAC Eligible",
    "source_lat": "Latitude",
    "source_lon": "Longitude",
    "nearest_charger": "Nearest Active DCFC Hub",
    "target_lat": "Nearest DCFC Latitude",
    "target_lon": "Nearest DCFC Longitude",
    "insight": "Executive Insight",
}


def min_max_normalize(series: pd.Series, invert: bool = False) -> pd.Series:
    """Normalize a numeric series to [0.0, 1.0], safely handling constant/single-row inputs."""
    if series.empty:
        return pd.Series(dtype=float, index=series.index)

    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().all():
        return pd.Series(0.5, index=series.index, dtype=float)

    median_val = float(numeric.median())
    filled = numeric.fillna(median_val).astype(float)

    min_val = float(filled.min())
    max_val = float(filled.max())
    span = max_val - min_val

    if not math.isfinite(span) or span <= 0.0:
        return pd.Series(0.5, index=series.index, dtype=float)

    scaled = (filled - min_val) / span
    if invert:
        scaled = 1.0 - scaled
    return scaled.clip(0.0, 1.0).astype(float)


def compute_suitability_scores(
    df: pd.DataFrame | None,
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Compute deterministic 0-100 composite suitability scores and 1-based rank."""
    if df is None or df.empty:
        cols = ["rank", "suitability_score"]
        if df is not None:
            cols.extend(c for c in df.columns if c not in cols)
        return pd.DataFrame(columns=cols)

    active_weights = DEFAULT_WEIGHTS if weights is None else weights
    work = df.copy()

    factor_scores: dict[str, pd.Series] = {}

    if "dist_miles" in work.columns:
        factor_scores["ev_desert"] = min_max_normalize(work["dist_miles"], invert=False)

    grid_parts: list[pd.Series] = []
    if "trans_dist_miles" in work.columns:
        grid_parts.append(min_max_normalize(work["trans_dist_miles"], invert=True))
    if "real_grid_stress" in work.columns:
        grid_parts.append(min_max_normalize(work["real_grid_stress"], invert=True))
    if grid_parts:
        factor_scores["grid_proximity"] = sum(grid_parts) / float(len(grid_parts))

    if "is_j40_dac" in work.columns:
        factor_scores["justice40"] = (
            work["is_j40_dac"].fillna(False).astype(bool).astype(float)
        )

    weighted_sum = pd.Series(0.0, index=work.index, dtype=float)
    total_weight = 0.0
    for key, factor_series in factor_scores.items():
        weight = max(0.0, float(active_weights.get(key, 0.0)))
        if weight > 0.0:
            weighted_sum = weighted_sum + (factor_series * weight)
            total_weight += weight

    if total_weight > 0.0:
        composite = ((weighted_sum / total_weight) * 100.0).clip(0.0, 100.0).round(1)
    else:
        composite = pd.Series(0.0, index=work.index, dtype=float)

    work["suitability_score"] = composite

    sort_cols: list[str] = ["suitability_score"]
    sort_asc: list[bool] = [False]
    for tie_col in ("site_title", "source_lat", "source_lon"):
        if tie_col in work.columns:
            sort_cols.append(tie_col)
            sort_asc.append(True)

    work = work.sort_values(by=sort_cols, ascending=sort_asc, kind="mergesort").reset_index(
        drop=True
    )
    if "rank" in work.columns:
        work = work.drop(columns=["rank"])
    work.insert(0, "rank", np.arange(1, len(work) + 1, dtype=int))
    return work


def _sanitize_json_value(value: Any) -> Any:
    """Convert pandas/numpy scalars into RFC 7946 JSON-safe Python primitives."""
    if value is None:
        return None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        fval = float(value)
        return None if (math.isnan(fval) or math.isinf(fval)) else fval
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if pd.isna(value):
        return None
    return value


def prepare_export_dataframe(ranked_df: pd.DataFrame | None) -> pd.DataFrame:
    """Return export-ready DataFrame excluding internal rendering columns."""
    if ranked_df is None or ranked_df.empty:
        return pd.DataFrame()

    kept_cols = [c for c in ranked_df.columns if c not in INTERNAL_RENDER_COLUMNS]
    ordered_priority = [c for c in SHORTLIST_DISPLAY_COLUMNS if c in kept_cols]
    remaining = [c for c in kept_cols if c not in ordered_priority]
    return ranked_df[ordered_priority + remaining].copy()


CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_PLAIN_NEGATIVE_NUMBER_RE = re.compile(r"-\d+(?:\.\d+)?")
_EMBEDDED_NEWLINE_FORMULA_RE = re.compile(r"(\r\n|\r|\n)(?=[ ]*[=+\-@\t\r])")


def sanitize_csv_cell(value: Any) -> Any:
    """Neutralize spreadsheet formula triggers in CSV string cells.

    Non-string values (such as ``int``, ``float``, ``None``, and ``NaN``) and
    plain negative numeric strings (such as ``"-79.9959"``) are preserved
    unchanged so numeric columns and coordinates remain numeric in exported CSV
    files.
    """
    if not isinstance(value, str) or not value:
        return value

    sanitized = _EMBEDDED_NEWLINE_FORMULA_RE.sub(r"\1'", value)

    if _PLAIN_NEGATIVE_NUMBER_RE.fullmatch(sanitized):
        return sanitized

    stripped_spaces = sanitized.lstrip(" ")
    stripped_ws = sanitized.lstrip()
    if (
        sanitized.startswith(CSV_FORMULA_PREFIXES)
        or (stripped_spaces and stripped_spaces.startswith(CSV_FORMULA_PREFIXES))
        or (stripped_ws and stripped_ws.startswith(CSV_FORMULA_PREFIXES))
    ):
        return f"'{sanitized}"

    return sanitized


def sanitize_dataframe_for_csv(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with string cells and headers neutralized for CSV export."""
    sanitized = df.copy()
    sanitized.columns = [sanitize_csv_cell(col) for col in sanitized.columns]
    for col in sanitized.columns:
        dtype = sanitized[col].dtype
        if pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype):
            sanitized[col] = sanitized[col].map(sanitize_csv_cell)
    return sanitized


def export_shortlist_csv(ranked_df: pd.DataFrame | None) -> bytes:
    """Export ranked shortlist as UTF-8 CSV bytes with human-readable headers."""
    export_df = prepare_export_dataframe(ranked_df)
    if export_df.empty:
        return b""

    renamed = export_df.rename(
        columns={
            col: EXPORT_COLUMN_LABELS.get(col, col.replace("_", " ").title())
            for col in export_df.columns
        }
    )
    sanitized = sanitize_dataframe_for_csv(renamed)
    return sanitized.to_csv(index=False).encode("utf-8")


def export_shortlist_geojson(ranked_df: pd.DataFrame | None) -> bytes:
    """Export ranked shortlist as RFC 7946 GeoJSON FeatureCollection bytes."""
    export_df = prepare_export_dataframe(ranked_df)
    if export_df.empty:
        return json.dumps({"type": "FeatureCollection", "features": []}).encode("utf-8")

    features: list[dict[str, Any]] = []
    for record in export_df.to_dict(orient="records"):
        raw_lon = record.get("source_lon")
        raw_lat = record.get("source_lat")
        try:
            lon = float(raw_lon)
            lat = float(raw_lat)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(lon) and math.isfinite(lat)):
            continue

        props = {str(k): _sanitize_json_value(v) for k, v in record.items()}
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [lon, lat],
                },
                "properties": props,
            }
        )

    collection = {
        "type": "FeatureCollection",
        "features": features,
    }
    return json.dumps(collection, ensure_ascii=False).encode("utf-8")
