"""Compatibility shim binding National defaults to ``ev_grid_shared.shortlist``
with CSV formula-injection neutralization and comparison basket helpers.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from ev_grid_shared import shortlist as _impl

from grid_domain.metrics import STRESS_CRITICAL_THRESHOLD, STRESS_MODERATE_THRESHOLD
from grid_domain.payback import (
    DEFAULT_NATIONAL_UTILITY_RATE_KWH,
    DEFAULT_RETAIL_PRICE_KWH,
    HOURS_PER_YEAR,
    ISO_COMMERCIAL_RATE_PRESETS,
    MAX_UTILIZATION_PCT,
    MIN_UTILIZATION_PCT,
    FinancialAssumptions,
)

INTERNAL_RENDER_COLUMNS = _impl.INTERNAL_RENDER_COLUMNS
MAX_COMPARISON_SITES = 5
COMPARISON_BASKET_STATE_KEY = "comparison_basket"
COMPARISON_WARNING_STATE_KEY = "comparison_basket_warning"

FINANCIAL_EXPORT_COLUMNS: tuple[str, ...] = (
    "gross_capex",
    "section_30c_credit",
    "net_capex",
    "annual_noi",
    "simple_payback_years",
    "five_year_roi_pct",
)
FINANCIAL_EXPORT_COLUMN_LABELS: dict[str, str] = {
    "gross_capex": "Gross CAPEX ($)",
    "section_30c_credit": "Section 30C Credit ($)",
    "net_capex": "Net CAPEX ($)",
    "annual_noi": "Annual NOI ($/yr)",
    "simple_payback_years": "Simple Payback (yrs)",
    "five_year_roi_pct": "5-Year ROI (%)",
}

DEFAULT_WEIGHTS = _impl.NATIONAL_DEFAULT_WEIGHTS
SHORTLIST_DISPLAY_COLUMNS = _impl.NATIONAL_SHORTLIST_DISPLAY_COLUMNS
EXPORT_COLUMN_LABELS = {**_impl.NATIONAL_EXPORT_COLUMN_LABELS, **FINANCIAL_EXPORT_COLUMN_LABELS}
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


def _numeric_series_or_default(df: pd.DataFrame, col: str, default: float) -> np.ndarray:
    """Return a finite float64 NumPy array for ``col``, replacing missing/non-finite with default."""
    if col not in df.columns:
        return np.full(len(df), float(default), dtype=np.float64)
    vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64, copy=True)
    vals[~np.isfinite(vals)] = float(default)
    return vals


def _bool_series_or_false(df: pd.DataFrame, col: str) -> np.ndarray:
    """Return a boolean NumPy array for ``col``, defaulting to False when absent."""
    if col not in df.columns:
        return np.zeros(len(df), dtype=bool)
    return df[col].fillna(False).astype(bool).to_numpy(dtype=bool, copy=False)


def enrich_dataframe_with_financials(
    df: pd.DataFrame | None,
    assumptions: FinancialAssumptions | Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Return a copy of ``df`` with CAPEX, Section 30C, NOI, payback, and 5-year ROI columns."""
    if df is None or df.empty:
        return pd.DataFrame() if df is None else df.copy()

    cfg = FinancialAssumptions.from_mapping(assumptions)
    n = len(df)

    ports = cfg.ports
    power_kw = cfg.power_kw
    total_mw = (ports * power_kw) / 1000.0
    is_prefab = "Prefabricated" in cfg.architecture

    hw_unit = (55000.0 if power_kw == 150 else 115000.0) * (0.65 if is_prefab else 1.0)
    hardware_cost = ports * hw_unit
    civil_cost = (25000.0 + (ports * 10500.0)) * (0.40 if is_prefab else 1.0)
    mr_base = 35000.0 + (total_mw * 1000.0 * 110.0)

    stress_arr = _numeric_series_or_default(df, "real_grid_stress", 50.0)
    mr_mult = np.where(
        stress_arr >= STRESS_CRITICAL_THRESHOLD,
        1.85,
        np.where(stress_arr >= STRESS_MODERATE_THRESHOLD, 1.35, 1.0),
    )
    gross_capex = np.round(hardware_cost + (mr_base * mr_mult) + civil_cost, 2)

    is_j40 = _bool_series_or_false(df, "is_j40_dac")
    is_30c = (
        _bool_series_or_false(df, "is_30c_eligible") if "is_30c_eligible" in df.columns else is_j40
    )
    eligible_30c = is_j40 | is_30c

    credit_rate = 0.30 if cfg.pwa_met else 0.06
    max_credit = ports * 100000.0
    if cfg.apply_30c:
        section_30c_credit = np.round(
            np.where(
                eligible_30c,
                np.minimum(np.maximum(0.0, gross_capex) * credit_rate, max_credit),
                0.0,
            ),
            2,
        )
    else:
        section_30c_credit = np.zeros(n, dtype=np.float64)

    net_capex = np.round(np.maximum(0.0, gross_capex - section_30c_credit), 2)

    dist_arr = np.maximum(0.0, _numeric_series_or_default(df, "dist_miles", 2.0))
    if cfg.utilization_pct is not None:
        util_pct = np.full(n, max(0.0, float(cfg.utilization_pct)), dtype=np.float64)
    else:
        raw_util = 9.0 + np.minimum(dist_arr / 5.0, 1.0) * 14.0
        util_pct = np.round(np.clip(raw_util, MIN_UTILIZATION_PCT, MAX_UTILIZATION_PCT), 1)

    if cfg.utility_cost_kwh is not None:
        utility_rate = np.full(n, max(0.0, float(cfg.utility_cost_kwh)), dtype=np.float64)
    elif "site_iso_code" in df.columns:
        iso_series = df["site_iso_code"].fillna("").astype(str).str.strip().str.upper()
        utility_rate = (
            iso_series.map(ISO_COMMERCIAL_RATE_PRESETS)
            .fillna(DEFAULT_NATIONAL_UTILITY_RATE_KWH)
            .to_numpy(dtype=np.float64)
        )
    else:
        utility_rate = np.full(n, DEFAULT_NATIONAL_UTILITY_RATE_KWH, dtype=np.float64)

    if cfg.retail_price_kwh is not None:
        retail_price = np.full(n, max(0.0, float(cfg.retail_price_kwh)), dtype=np.float64)
    else:
        retail_price = np.round(np.maximum(DEFAULT_RETAIL_PRICE_KWH, utility_rate + 0.25), 2)

    annual_kwh = ports * float(power_kw) * HOURS_PER_YEAR * (util_pct / 100.0)
    annual_om_cost = ports * cfg.monthly_om_per_port * 12.0
    annual_noi = np.round((annual_kwh * (retail_price - utility_rate)) - annual_om_cost, 2)

    with np.errstate(divide="ignore", invalid="ignore"):
        payback_years = np.where(
            annual_noi > 0.0,
            np.where(net_capex <= 0.0, 0.0, np.round(net_capex / annual_noi, 2)),
            np.nan,
        )
        five_year_roi = np.where(
            net_capex > 0.0,
            np.round((((5.0 * annual_noi) - net_capex) / net_capex) * 100.0, 1),
            np.nan,
        )

    enriched = df.copy()
    enriched["gross_capex"] = gross_capex
    enriched["section_30c_credit"] = section_30c_credit
    enriched["net_capex"] = net_capex
    enriched["annual_noi"] = annual_noi
    enriched["simple_payback_years"] = payback_years
    enriched["five_year_roi_pct"] = five_year_roi
    return enriched


def _ensure_financial_columns(
    ranked_df: pd.DataFrame | None,
    financial_assumptions: FinancialAssumptions | Mapping[str, Any] | None = None,
) -> pd.DataFrame | None:
    """Attach financial summary columns when missing or when explicit assumptions are supplied."""
    if ranked_df is None or ranked_df.empty:
        return ranked_df
    has_all = all(col in ranked_df.columns for col in FINANCIAL_EXPORT_COLUMNS)
    if financial_assumptions is not None or not has_all:
        return enrich_dataframe_with_financials(ranked_df, assumptions=financial_assumptions)
    return ranked_df


def export_shortlist_csv(
    ranked_df: Any,
    display_columns: Any = None,
    export_labels: Any = None,
    financial_assumptions: FinancialAssumptions | Mapping[str, Any] | None = None,
) -> bytes:
    """Export ranked shortlist as UTF-8 CSV bytes with human-readable sanitized headers."""
    enriched_df = _ensure_financial_columns(ranked_df, financial_assumptions=financial_assumptions)
    cols = list(SHORTLIST_DISPLAY_COLUMNS if display_columns is None else display_columns)
    for fin_col in FINANCIAL_EXPORT_COLUMNS:
        if fin_col not in cols:
            cols.append(fin_col)

    export_df = prepare_export_dataframe(enriched_df, display_columns=cols)
    if export_df.empty:
        return b""

    labels = EXPORT_COLUMN_LABELS if export_labels is None else export_labels
    renamed = export_df.rename(
        columns={col: labels.get(col, col.replace("_", " ").title()) for col in export_df.columns}
    )
    sanitized = sanitize_dataframe_for_csv(renamed)
    return sanitized.to_csv(index=False).encode("utf-8")


def export_shortlist_geojson(
    ranked_df: Any,
    display_columns: Any = None,
    financial_assumptions: FinancialAssumptions | Mapping[str, Any] | None = None,
) -> bytes:
    enriched_df = _ensure_financial_columns(ranked_df, financial_assumptions=financial_assumptions)
    cols = list(SHORTLIST_DISPLAY_COLUMNS if display_columns is None else display_columns)
    for fin_col in FINANCIAL_EXPORT_COLUMNS:
        if fin_col not in cols:
            cols.append(fin_col)
    return _impl.export_shortlist_geojson(enriched_df, display_columns=cols)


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


def sync_basket_with_ranked_df(
    basket: Sequence[Mapping[str, Any]],
    ranked_df: pd.DataFrame | None,
) -> list[dict[str, Any]]:
    """Refresh live metrics for pinned sites present in ``ranked_df`` while preserving all pins."""
    if not basket:
        return []
    if ranked_df is None or ranked_df.empty:
        return [sanitize_pinned_site(item) for item in basket]

    lookup: dict[str, dict[str, Any]] = {}
    for record in ranked_df.to_dict(orient="records"):
        clean = sanitize_pinned_site(record)
        lookup[clean["site_key"]] = clean

    synced: list[dict[str, Any]] = []
    for item in basket:
        clean_item = sanitize_pinned_site(item)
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
