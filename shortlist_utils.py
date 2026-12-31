"""Compatibility shim binding National defaults to ``ev_grid_shared.shortlist``
with CSV formula-injection neutralization and comparison basket helpers.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from ev_grid_shared import shortlist as _impl

INTERNAL_RENDER_COLUMNS = _impl.INTERNAL_RENDER_COLUMNS
MAX_COMPARISON_SITES = 5
COMPARISON_BASKET_STATE_KEY = "comparison_basket"
COMPARISON_WARNING_STATE_KEY = "comparison_basket_warning"

DEFAULT_WEIGHTS = _impl.NATIONAL_DEFAULT_WEIGHTS
SHORTLIST_DISPLAY_COLUMNS = _impl.NATIONAL_SHORTLIST_DISPLAY_COLUMNS
EXPORT_COLUMN_LABELS = _impl.NATIONAL_EXPORT_COLUMN_LABELS
min_max_normalize = _impl.min_max_normalize
_sanitize_json_value = _impl._sanitize_json_value

CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_PLAIN_NEGATIVE_NUMBER_RE = re.compile(r"-\d+(?:\.\d+)?")
_EMBEDDED_NEWLINE_FORMULA_RE = re.compile(r"(\r\n|\r|\n)(?=[ ]*[=+\-@\t\r])")


def compute_suitability_scores(df: Any, weights: Any = None) -> Any:
    return _impl.compute_suitability_scores(df, DEFAULT_WEIGHTS if weights is None else weights)


def prepare_export_dataframe(ranked_df: Any, display_columns: Any = None) -> Any:
    cols = SHORTLIST_DISPLAY_COLUMNS if display_columns is None else display_columns
    return _impl.prepare_export_dataframe(ranked_df, display_columns=cols)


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


def export_shortlist_csv(
    ranked_df: Any, display_columns: Any = None, export_labels: Any = None
) -> bytes:
    """Export ranked shortlist as UTF-8 CSV bytes with human-readable sanitized headers."""
    export_df = prepare_export_dataframe(ranked_df, display_columns=display_columns)
    if export_df.empty:
        return b""

    labels = EXPORT_COLUMN_LABELS if export_labels is None else export_labels
    renamed = export_df.rename(
        columns={col: labels.get(col, col.replace("_", " ").title()) for col in export_df.columns}
    )
    sanitized = sanitize_dataframe_for_csv(renamed)
    return sanitized.to_csv(index=False).encode("utf-8")


def export_shortlist_geojson(ranked_df: Any, display_columns: Any = None) -> bytes:
    cols = SHORTLIST_DISPLAY_COLUMNS if display_columns is None else display_columns
    return _impl.export_shortlist_geojson(ranked_df, display_columns=cols)


def _safe_float(value: Any) -> float | None:
    """Convert value to a finite float, or return None if missing/non-numeric."""
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _normalized_site_title(site: Mapping[str, Any]) -> str:
    """Extract a clean site title from a candidate record."""
    for key in ("site_title", "site_name"):
        raw = site.get(key)
        if raw is not None and not (isinstance(raw, float) and math.isnan(raw)):
            text = str(raw).strip()
            if text:
                return text
    return "Unknown Site"


def make_site_key(site: Mapping[str, Any]) -> str:
    """Build a deterministic composite key from site title and rounded coordinates.

    Independent of dynamic rank or suitability score so pins survive weight and
    filter recalculations.
    """
    existing = site.get("site_key")
    if isinstance(existing, str) and existing.strip():
        return existing.strip()

    title = _normalized_site_title(site).lower()
    lat = _safe_float(site.get("source_lat"))
    if lat is None:
        lat = _safe_float(site.get("lat"))
    lon = _safe_float(site.get("source_lon"))
    if lon is None:
        lon = _safe_float(site.get("lon"))

    lat_str = f"{round(lat, 5):.5f}" if lat is not None else "0.00000"
    lon_str = f"{round(lon, 5):.5f}" if lon is not None else "0.00000"
    return f"{title}|{lat_str}|{lon_str}"


def sanitize_pinned_site(site: Mapping[str, Any]) -> dict[str, Any]:
    """Return a JSON/session-safe copy of a candidate site without render columns."""
    clean: dict[str, Any] = {}
    for key, val in site.items():
        key_str = str(key)
        if key_str in INTERNAL_RENDER_COLUMNS:
            continue
        clean[key_str] = _sanitize_json_value(val)

    clean["site_title"] = _normalized_site_title(clean)
    if "source_lat" not in clean and "lat" in clean:
        clean["source_lat"] = clean["lat"]
    if "source_lon" not in clean and "lon" in clean:
        clean["source_lon"] = clean["lon"]
    clean["site_key"] = make_site_key(clean)
    return clean


def is_site_pinned(basket: Sequence[Mapping[str, Any]], site: Mapping[str, Any]) -> bool:
    """Return True if the site (by deterministic composite key) is in the basket."""
    target_key = make_site_key(site)
    return any(make_site_key(item) == target_key for item in basket)


def pin_site_to_basket(
    basket: Sequence[Mapping[str, Any]],
    site: Mapping[str, Any],
    max_sites: int = MAX_COMPARISON_SITES,
) -> tuple[list[dict[str, Any]], str, str | None]:
    """Add a candidate site to the comparison basket up to ``max_sites``.

    Never silently drops an existing finalist when the basket is full.
    Returns ``(updated_basket, status, warning_message)`` where ``status`` is
    one of ``"pinned"``, ``"already_pinned"``, or ``"limit_reached"``.
    """
    updated = [dict(item) for item in basket]
    sanitized = sanitize_pinned_site(site)
    target_key = sanitized["site_key"]

    for idx, existing in enumerate(updated):
        if make_site_key(existing) == target_key:
            merged = dict(existing)
            merged.update(sanitized)
            updated[idx] = merged
            return updated, "already_pinned", None

    if len(updated) >= max_sites:
        warning = (
            f"Comparison basket is full ({max_sites}/{max_sites} finalists). "
            "Remove a pinned site before adding another."
        )
        return updated, "limit_reached", warning

    updated.append(sanitized)
    return updated, "pinned", None


def pin_sites_to_basket(
    basket: Sequence[Mapping[str, Any]],
    sites: Sequence[Mapping[str, Any]],
    max_sites: int = MAX_COMPARISON_SITES,
) -> tuple[list[dict[str, Any]], dict[str, int], str | None]:
    """Batch-pin selected candidate sites up to ``max_sites`` without dropping existing pins."""
    updated = [dict(item) for item in basket]
    counts = {"added": 0, "already_pinned": 0, "skipped_limit": 0}

    for site in sites:
        updated, status, _ = pin_site_to_basket(updated, site, max_sites=max_sites)
        if status == "pinned":
            counts["added"] += 1
        elif status == "already_pinned":
            counts["already_pinned"] += 1
        else:
            counts["skipped_limit"] += 1

    warning: str | None = None
    if counts["skipped_limit"] > 0:
        warning = (
            f"Comparison basket reached the {max_sites}-site limit "
            f"({counts['added']} added, {counts['skipped_limit']} skipped). "
            "Remove a pinned finalist to add more."
        )
    return updated, counts, warning


def unpin_site_from_basket(
    basket: Sequence[Mapping[str, Any]],
    site_key: str,
) -> list[dict[str, Any]]:
    """Remove the site matching ``site_key`` from the comparison basket."""
    return [dict(item) for item in basket if make_site_key(item) != site_key]


_COORDINATE_MATCH_TOLERANCE = 1.5e-5
_KEY_PROBE_COLUMNS: tuple[str, ...] = (
    "site_key",
    "site_title",
    "site_name",
    "source_lat",
    "lat",
    "source_lon",
    "lon",
)


def _extract_clean_string_series(series: pd.Series) -> pd.Series:
    """Return lowercase stripped non-empty strings, with missing/blank values as ``pd.NA``."""
    if pd.api.types.is_string_dtype(series.dtype):
        stripped = series.str.strip().str.lower()
    else:
        non_null = series.notna()
        stripped = series.where(non_null).astype("string").str.strip().str.lower()
    return stripped.where(stripped.notna() & (stripped != ""), pd.NA)


def _extract_finite_coord_array(
    df: pd.DataFrame,
    positions: np.ndarray,
    primary: str,
    fallback: str,
) -> np.ndarray:
    """Extract finite float64 coordinates for positional rows with primary->fallback precedence."""
    vals = np.full(len(positions), np.nan, dtype=np.float64)
    if primary in df.columns:
        primary_vals = pd.to_numeric(df[primary].iloc[positions], errors="coerce").to_numpy(
            dtype=np.float64, copy=False
        )
        vals = np.where(np.isfinite(primary_vals), primary_vals, np.nan)
    if fallback in df.columns:
        missing = np.isnan(vals)
        if missing.any():
            fallback_vals = pd.to_numeric(df[fallback].iloc[positions], errors="coerce").to_numpy(
                dtype=np.float64, copy=False
            )
            fallback_vals = np.where(np.isfinite(fallback_vals), fallback_vals, np.nan)
            vals = np.where(missing, fallback_vals, vals)
    return vals


def _parse_composite_target_keys(
    target_keys: set[str],
) -> tuple[set[str], list[float], list[float], bool, bool]:
    """Parse composite ``title|lat|lon`` target keys into pre-filter criteria."""
    target_titles: set[str] = set()
    target_lats: set[float] = set()
    target_lons: set[float] = set()
    allow_missing_lat = False
    allow_missing_lon = False

    for key in target_keys:
        parts = key.rsplit("|", 2)
        if len(parts) != 3:
            continue
        title_part, lat_part, lon_part = parts
        lat_val = _safe_float(lat_part)
        lon_val = _safe_float(lon_part)
        if lat_val is None or lon_val is None:
            continue
        target_titles.add(title_part)
        target_lats.add(lat_val)
        target_lons.add(lon_val)
        if lat_part == "0.00000":
            allow_missing_lat = True
        if lon_part == "0.00000":
            allow_missing_lon = True

    return (
        target_titles,
        sorted(target_lats),
        sorted(target_lons),
        allow_missing_lat,
        allow_missing_lon,
    )


def _prefilter_candidate_positions(
    ranked_df: pd.DataFrame,
    target_keys: set[str],
) -> np.ndarray:
    """Return sorted positional indices in ``ranked_df`` that may match ``target_keys``."""
    explicit_positions = np.empty(0, dtype=np.intp)
    has_explicit_key: np.ndarray | None = None

    if "site_key" in ranked_df.columns:
        raw_site_key = ranked_df["site_key"]
        if pd.api.types.is_string_dtype(raw_site_key.dtype):
            stripped_key = raw_site_key.str.strip()
        else:
            is_str = raw_site_key.map(lambda v: isinstance(v, str))
            stripped_key = raw_site_key.where(is_str).astype("string").str.strip()
        has_explicit_key = (stripped_key.notna() & (stripped_key != "")).to_numpy(
            dtype=bool, na_value=False
        )
        explicit_match = (
            stripped_key.isin(target_keys).to_numpy(dtype=bool, na_value=False) & has_explicit_key
        )
        explicit_positions = np.flatnonzero(explicit_match)
        if has_explicit_key.all():
            return explicit_positions

    (
        target_titles,
        target_lats,
        target_lons,
        allow_missing_lat,
        allow_missing_lon,
    ) = _parse_composite_target_keys(target_keys)
    if not target_titles:
        return explicit_positions

    has_title_col = "site_title" in ranked_df.columns
    has_name_col = "site_name" in ranked_df.columns
    if has_title_col:
        title_s = _extract_clean_string_series(ranked_df["site_title"])
        if has_name_col and title_s.isna().any():
            name_s = _extract_clean_string_series(ranked_df["site_name"])
            effective_title = title_s.fillna(name_s).fillna("unknown site")
        else:
            effective_title = title_s.fillna("unknown site")
        title_match = effective_title.isin(target_titles).to_numpy(dtype=bool, na_value=False)
    elif has_name_col:
        effective_title = _extract_clean_string_series(ranked_df["site_name"]).fillna(
            "unknown site"
        )
        title_match = effective_title.isin(target_titles).to_numpy(dtype=bool, na_value=False)
    elif "unknown site" in target_titles:
        title_match = np.ones(len(ranked_df), dtype=bool)
    else:
        return explicit_positions

    if has_explicit_key is not None:
        title_match = title_match & ~has_explicit_key

    composite_positions = np.flatnonzero(title_match)
    if len(composite_positions) > 0:
        lat_vals = _extract_finite_coord_array(ranked_df, composite_positions, "source_lat", "lat")
        lat_mask = (
            np.isnan(lat_vals)
            if allow_missing_lat
            else np.zeros(len(composite_positions), dtype=bool)
        )
        for t_lat in target_lats:
            lat_mask |= np.abs(lat_vals - t_lat) <= _COORDINATE_MATCH_TOLERANCE
        composite_positions = composite_positions[lat_mask]

    if len(composite_positions) > 0:
        lon_vals = _extract_finite_coord_array(ranked_df, composite_positions, "source_lon", "lon")
        lon_mask = (
            np.isnan(lon_vals)
            if allow_missing_lon
            else np.zeros(len(composite_positions), dtype=bool)
        )
        for t_lon in target_lons:
            lon_mask |= np.abs(lon_vals - t_lon) <= _COORDINATE_MATCH_TOLERANCE
        composite_positions = composite_positions[lon_mask]

    if len(explicit_positions) == 0:
        return composite_positions
    if len(composite_positions) == 0:
        return explicit_positions
    return np.union1d(explicit_positions, composite_positions)


def lookup_ranked_rows_by_keys(
    ranked_df: pd.DataFrame | None,
    target_keys: Iterable[str],
    *,
    keep: Literal["first", "last"] = "last",
) -> dict[str, dict[str, Any]]:
    """Locate rows in ``ranked_df`` matching ``target_keys`` via vectorized column pre-filtering.

    Filters only key columns before verifying surviving candidates with ``make_site_key``
    and converting only the matched rows to Python dictionaries via positional indexing.
    """
    target_key_set = {k.strip() for k in target_keys if isinstance(k, str) and k.strip()}
    if not target_key_set or ranked_df is None or ranked_df.empty:
        return {}

    candidate_positions = _prefilter_candidate_positions(ranked_df, target_key_set)
    if len(candidate_positions) == 0:
        return {}

    present_key_cols = [col for col in _KEY_PROBE_COLUMNS if col in ranked_df.columns]
    probe_lists = {
        col: ranked_df[col].iloc[candidate_positions].tolist() for col in present_key_cols
    }

    matched_pos_by_key: dict[str, int] = {}
    order = (
        range(len(candidate_positions))
        if keep == "first"
        else range(len(candidate_positions) - 1, -1, -1)
    )
    for idx in order:
        probe = {col: probe_lists[col][idx] for col in present_key_cols}
        key = make_site_key(probe)
        if key in target_key_set and key not in matched_pos_by_key:
            matched_pos_by_key[key] = int(candidate_positions[idx])
            if len(matched_pos_by_key) == len(target_key_set):
                break

    if not matched_pos_by_key:
        return {}

    matched_items = list(matched_pos_by_key.items())
    matched_positions = [pos for _, pos in matched_items]
    col_names = list(ranked_df.columns)
    col_values = [
        ranked_df.iloc[matched_positions, col_idx].tolist() for col_idx in range(len(col_names))
    ]
    result: dict[str, dict[str, Any]] = {}
    for row_i, (key, _) in enumerate(matched_items):
        result[key] = {col_names[c]: col_values[c][row_i] for c in range(len(col_names))}
    return result


def sync_basket_with_ranked_df(
    basket: Sequence[Mapping[str, Any]],
    ranked_df: pd.DataFrame | None,
) -> list[dict[str, Any]]:
    """Refresh live metrics for pinned sites present in ``ranked_df`` while preserving all pins."""
    if not basket:
        return []
    sanitized_basket = [sanitize_pinned_site(item) for item in basket]
    if ranked_df is None or ranked_df.empty:
        return sanitized_basket

    target_keys = [item["site_key"] for item in sanitized_basket]
    matched_records = lookup_ranked_rows_by_keys(ranked_df, target_keys, keep="last")
    lookup = {key: sanitize_pinned_site(record) for key, record in matched_records.items()}

    synced: list[dict[str, Any]] = []
    for clean_item in sanitized_basket:
        key = clean_item["site_key"]
        if key in lookup:
            merged = dict(clean_item)
            merged.update(lookup[key])
            synced.append(merged)
        else:
            synced.append(clean_item)
    return synced


def basket_to_dataframe(basket: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Convert pinned comparison finalists into a clean export-ready DataFrame."""
    if not basket:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for item in basket:
        clean = sanitize_pinned_site(item)
        clean.pop("site_key", None)
        rows.append(clean)
    return pd.DataFrame(rows)


def compute_comparison_best_flags(
    basket: Sequence[Mapping[str, Any]],
) -> dict[str, set[str]]:
    """Identify the best-performing ``site_key``(s) for each comparison metric row.

    Rules:
    - ``suitability_score``: highest value is best.
    - ``dist_miles`` (EV Desert distance): highest value is best.
    - ``trans_dist_miles`` (Transmission Gap): lowest value is best.
    - ``real_grid_stress`` (Grid Stress Index): lowest value is best.
    - ``is_j40_dac`` (Justice40 DAC): ``True`` is best.
    """
    best: dict[str, set[str]] = {
        "suitability_score": set(),
        "dist_miles": set(),
        "trans_dist_miles": set(),
        "real_grid_stress": set(),
        "is_j40_dac": set(),
    }
    if len(basket) < 2:
        return best

    numeric_rules: tuple[tuple[str, bool], ...] = (
        ("suitability_score", True),
        ("dist_miles", True),
        ("trans_dist_miles", False),
        ("real_grid_stress", False),
    )
    for field, higher_is_better in numeric_rules:
        scored: list[tuple[str, float]] = []
        for item in basket:
            val = _safe_float(item.get(field))
            if val is not None:
                scored.append((make_site_key(item), val))
        if not scored:
            continue
        target = (
            max(val for _, val in scored) if higher_is_better else min(val for _, val in scored)
        )
        best[field] = {
            key for key, val in scored if math.isclose(val, target, rel_tol=1e-9, abs_tol=1e-9)
        }

    for item in basket:
        if bool(item.get("is_j40_dac")):
            best["is_j40_dac"].add(make_site_key(item))

    return best


def format_coordinates(lat: Any, lon: Any) -> str:
    """Format latitude and longitude into readable N/S, E/W coordinates."""
    lat_num = _safe_float(lat)
    lon_num = _safe_float(lon)
    if lat_num is None or lon_num is None:
        return "N/A"
    lat_dir = "N" if lat_num >= 0 else "S"
    lon_dir = "E" if lon_num >= 0 else "W"
    return f"{abs(lat_num):.4f}° {lat_dir}, {abs(lon_num):.4f}° {lon_dir}"
