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

from grid_domain.metrics import STRESS_CRITICAL_THRESHOLD, STRESS_MODERATE_THRESHOLD
from grid_domain.payback import (
    DEFAULT_NATIONAL_DEMAND_CHARGE_KW,
    DEFAULT_NATIONAL_UTILITY_RATE_KWH,
    DEFAULT_RETAIL_PRICE_KWH,
    HOURS_PER_YEAR,
    ISO_COMMERCIAL_RATE_PRESETS,
    ISO_DEMAND_CHARGE_PRESETS,
    MAX_PEAK_COINCIDENCE_PCT,
    MAX_UTILIZATION_PCT,
    MIN_PEAK_COINCIDENCE_PCT,
    MIN_UTILIZATION_PCT,
    FinancialAssumptions,
    calculate_dcf_metrics,
)

try:
    from grid_domain import federal_benchmarks as _federal_benchmarks
except ImportError:
    _federal_benchmarks = None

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
    "npv",
    "irr_pct",
    "discounted_payback_years",
)
FINANCIAL_EXPORT_COLUMN_LABELS: dict[str, str] = {
    "gross_capex": "Gross CAPEX ($)",
    "section_30c_credit": "Section 30C Credit ($)",
    "net_capex": "Net CAPEX ($)",
    "annual_noi": "Annual NOI ($/yr)",
    "simple_payback_years": "Simple Payback (yrs)",
    "five_year_roi_pct": "5-Year ROI (%)",
    "npv": "NPV ($)",
    "irr_pct": "IRR (%)",
    "discounted_payback_years": "Discounted Payback (yrs)",
}
BENCHMARK_PROVENANCE_EXPORT_COLUMNS: tuple[str, ...] = (
    "utility_cost_kwh",
    "utility_rate_source",
    "cost_index_status",
)
BENCHMARK_PROVENANCE_COLUMN_LABELS: dict[str, str] = {
    "utility_cost_kwh": "Utility Rate ($/kWh)",
    "utility_rate_source": "Utility Rate Source",
    "cost_index_status": "Cost Index Status",
}
CATCHMENT_EXPORT_COLUMNS: tuple[str, ...] = (
    "nearest_charger_network",
    "nearest_charger_ports",
    "hubs_5mi",
    "ports_5mi",
    "top_network_5mi",
    "hubs_10mi",
    "ports_10mi",
    "top_network_10mi",
)
CATCHMENT_EXPORT_COLUMN_LABELS: dict[str, str] = {
    "nearest_charger_network": "Nearest Charger Network",
    "nearest_charger_ports": "Nearest Charger Ports",
    "hubs_5mi": "5-mi Competing Hubs",
    "ports_5mi": "5-mi Competing Ports",
    "top_network_5mi": "5-mi Top Network",
    "hubs_10mi": "10-mi Competing Hubs",
    "ports_10mi": "10-mi Competing Ports",
    "top_network_10mi": "10-mi Top Network",
}

DEFAULT_WEIGHTS = _impl.NATIONAL_DEFAULT_WEIGHTS
SHORTLIST_DISPLAY_COLUMNS = _impl.NATIONAL_SHORTLIST_DISPLAY_COLUMNS
EXPORT_COLUMN_LABELS = {
    **_impl.NATIONAL_EXPORT_COLUMN_LABELS,
    **CATCHMENT_EXPORT_COLUMN_LABELS,
    **FINANCIAL_EXPORT_COLUMN_LABELS,
    **BENCHMARK_PROVENANCE_COLUMN_LABELS,
}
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
    hw_arr = np.full(n, hardware_cost, dtype=np.float64)
    civ_arr = np.full(n, civil_cost, dtype=np.float64)
    mr_arr = mr_base * mr_mult

    county_map: dict[str, dict[str, Any]] = {}
    state_rates: dict[str, dict[str, Any]] = {}
    meta: dict[str, Any] = {}
    needs_county_cost = bool(
        cfg.apply_county_cost_index
        and _federal_benchmarks is not None
        and "tract_geoid" in df.columns
    )
    needs_state_rates = bool(
        cfg.utility_cost_kwh is None
        and _federal_benchmarks is not None
        and ("state_abbr" in df.columns or "tract_geoid" in df.columns)
    )
    if needs_county_cost or needs_state_rates:
        county_map, state_rates, meta = _federal_benchmarks.load_local_federal_artifacts()

    cost_index_status = np.full(n, "UNAVAILABLE", dtype=object)

    if needs_county_cost and county_map:
        ppi_meta = meta.get("bls_ppi", {}) if isinstance(meta, dict) else {}

        def _parse_positive_ratio(raw_val: Any) -> float | None:
            try:
                parsed = float(raw_val)
                return parsed if math.isfinite(parsed) and parsed > 0 else None
            except (TypeError, ValueError):
                return None

        sw_ratio = _parse_positive_ratio(
            (ppi_meta.get(_federal_benchmarks.BLS_PPI_SWITCHGEAR_SERIES) or {}).get("ratio")
        )
        civ_ratio = _parse_positive_ratio(
            (ppi_meta.get(_federal_benchmarks.BLS_PPI_CONSTRUCTION_INPUTS_SERIES) or {}).get(
                "ratio"
            )
        )
        ppi_complete = sw_ratio is not None and civ_ratio is not None
        sw_r = sw_ratio if sw_ratio is not None else 1.0
        civ_r = civ_ratio if civ_ratio is not None else 1.0

        direct_levels = getattr(
            _federal_benchmarks,
            "_DIRECT_COUNTY_QCEW_LEVELS",
            frozenset({"county_23821", "county_238212"}),
        )
        fips_series = (
            df["tract_geoid"].fillna("").astype(str).str.replace(r"\D+", "", regex=True).str[:5]
        )
        wage_lookup: dict[str, float] = {}
        area_lookup: dict[str, float] = {}
        status_lookup: dict[str, str] = {}
        for fips_k, rec in county_map.items():
            wr_parsed = _parse_positive_ratio(rec.get("electrical_wage_ratio"))
            wr = wr_parsed if wr_parsed is not None else 1.0
            wage_lookup[fips_k] = wr

            acf_parsed = (
                _parse_positive_ratio(rec.get("dod_acf"))
                if rec.get("dod_acf") not in (None, "")
                else None
            )
            acf = acf_parsed if acf_parsed is not None else wr
            area_lookup[fips_k] = acf

            res_level = str(rec.get("resolution_level") or "")
            is_verified = bool(
                res_level in direct_levels
                and wr_parsed is not None
                and acf_parsed is not None
                and ppi_complete
            )
            status_lookup[fips_k] = "VERIFIED" if is_verified else "FALLBACK"

        matched_mask = fips_series.isin(wage_lookup).to_numpy(dtype=bool)
        if matched_mask.any():
            wage_vec = fips_series.map(wage_lookup).fillna(1.0).to_numpy(dtype=np.float64)
            area_vec = fips_series.map(area_lookup).fillna(1.0).to_numpy(dtype=np.float64)
            hw_arr = np.where(matched_mask, hw_arr * sw_r, hw_arr)
            civ_arr = np.where(matched_mask, civ_arr * area_vec * civ_r, civ_arr)
            mr_arr = np.where(matched_mask, mr_arr * ((0.55 * wage_vec) + (0.45 * sw_r)), mr_arr)
            cost_index_status = fips_series.map(status_lookup).fillna("UNAVAILABLE").to_numpy()

    gross_capex = np.round(hw_arr + mr_arr + civ_arr, 2)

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
    default_raw_util = 9.0 + np.minimum(dist_arr / 5.0, 1.0) * 14.0
    default_util_pct = np.round(
        np.clip(default_raw_util, MIN_UTILIZATION_PCT, MAX_UTILIZATION_PCT), 1
    )
    if cfg.utilization_pct is not None:
        util_pct = np.full(n, max(0.0, float(cfg.utilization_pct)), dtype=np.float64)
    else:
        util_pct = default_util_pct

    iso_series = (
        df["site_iso_code"].fillna("").astype(str).str.strip().str.upper()
        if "site_iso_code" in df.columns
        else None
    )

    if cfg.utility_cost_kwh is not None:
        utility_rate = np.full(n, max(0.0, float(cfg.utility_cost_kwh)), dtype=np.float64)
        utility_rate_source = np.full(n, "User Override", dtype=object)
    else:
        if iso_series is not None:
            iso_mapped = iso_series.map(ISO_COMMERCIAL_RATE_PRESETS)
            utility_rate = iso_mapped.fillna(DEFAULT_NATIONAL_UTILITY_RATE_KWH).to_numpy(
                dtype=np.float64
            )
            utility_rate_source = np.where(
                iso_mapped.notna().to_numpy(dtype=bool),
                "ISO Commercial Preset",
                "National Default",
            ).astype(object)
        else:
            utility_rate = np.full(n, DEFAULT_NATIONAL_UTILITY_RATE_KWH, dtype=np.float64)
            utility_rate_source = np.full(n, "National Default", dtype=object)

        if needs_state_rates and state_rates and _federal_benchmarks is not None:
            if "state_abbr" in df.columns:
                state_series = df["state_abbr"].fillna("").astype(str).str.strip().str.upper()
            else:
                state_series = pd.Series("", index=df.index, dtype="object")
            if "tract_geoid" in df.columns:
                fips_state = (
                    df["tract_geoid"]
                    .fillna("")
                    .astype(str)
                    .str.replace(r"\D+", "", regex=True)
                    .str[:2]
                    .map(_federal_benchmarks.STATE_FIPS_TO_ABBR)
                    .fillna("")
                )
                state_series = state_series.where(state_series != "", fips_state)

            eia_rate_lookup: dict[str, float] = {}
            for st_key, rec in state_rates.items():
                if not isinstance(rec, Mapping):
                    continue
                try:
                    p_usd = float(rec.get("price_usd_kwh"))
                    if math.isfinite(p_usd) and p_usd > 0:
                        eia_rate_lookup[str(st_key).strip().upper()] = round(p_usd, 4)
                except (TypeError, ValueError):
                    continue

            if eia_rate_lookup:
                eia_mapped = state_series.map(eia_rate_lookup)
                eia_mask = eia_mapped.notna().to_numpy(dtype=bool)
                if eia_mask.any():
                    eia_vals = eia_mapped.fillna(0.0).to_numpy(dtype=np.float64)
                    utility_rate = np.where(eia_mask, eia_vals, utility_rate)
                    utility_rate_source = np.where(
                        eia_mask, "EIA API v2 Retail Sales", utility_rate_source
                    )

    if cfg.retail_price_kwh is not None:
        retail_price = np.full(n, max(0.0, float(cfg.retail_price_kwh)), dtype=np.float64)
    else:
        retail_price = np.round(np.maximum(DEFAULT_RETAIL_PRICE_KWH, utility_rate + 0.25), 2)

    nameplate_kw = ports * float(power_kw)
    annual_kwh = nameplate_kw * HOURS_PER_YEAR * (util_pct / 100.0)
    if cfg.demand_charge_kw_mo is not None:
        demand_rate = np.full(n, max(0.0, float(cfg.demand_charge_kw_mo)), dtype=np.float64)
    elif iso_series is not None:
        demand_rate = (
            iso_series.map(ISO_DEMAND_CHARGE_PRESETS)
            .fillna(DEFAULT_NATIONAL_DEMAND_CHARGE_KW)
            .to_numpy(dtype=np.float64)
        )
    else:
        demand_rate = np.full(n, DEFAULT_NATIONAL_DEMAND_CHARGE_KW, dtype=np.float64)

    if cfg.peak_coincidence_pct is not None:
        coincidence_pct = np.full(
            n, max(0.0, min(100.0, float(cfg.peak_coincidence_pct))), dtype=np.float64
        )
    else:
        raw_coincidence = np.maximum(default_util_pct, 50.0 + default_util_pct)
        coincidence_pct = np.round(
            np.clip(raw_coincidence, MIN_PEAK_COINCIDENCE_PCT, MAX_PEAK_COINCIDENCE_PCT),
            1,
        )
    billed_peak_kw = np.where(util_pct > 0.0, nameplate_kw * (coincidence_pct / 100.0), 0.0)
    annual_demand_cost = billed_peak_kw * demand_rate * 12.0
    annual_fixed_utility = max(0.0, float(cfg.monthly_fixed_utility_charge)) * 12.0
    annual_om_cost = ports * cfg.monthly_om_per_port * 12.0
    annual_noi = np.round(
        (annual_kwh * (retail_price - utility_rate))
        - annual_demand_cost
        - annual_fixed_utility
        - annual_om_cost,
        2,
    )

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

    npv_arr = np.empty(n, dtype=np.float64)
    irr_arr = np.full(n, np.nan, dtype=np.float64)
    disc_payback_arr = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        dcf = calculate_dcf_metrics(
            ports=ports,
            power_kw=float(power_kw),
            net_capex=float(net_capex[i]),
            utilization_pct=float(util_pct[i]),
            retail_price_kwh=float(retail_price[i]),
            utility_cost_kwh=float(utility_rate[i]),
            monthly_om_per_port=cfg.monthly_om_per_port,
            demand_charge_kw_mo=float(demand_rate[i]),
            peak_coincidence_pct=float(coincidence_pct[i]),
            monthly_fixed_utility_charge=max(0.0, float(cfg.monthly_fixed_utility_charge)),
            discount_rate_pct=cfg.discount_rate_pct,
            analysis_horizon_years=cfg.analysis_horizon_years,
            year1_ramp_pct=cfg.year1_ramp_pct,
        )
        npv_arr[i] = round(float(dcf["npv"]), 2)
        if dcf["irr_pct"] is not None:
            irr_arr[i] = round(float(dcf["irr_pct"]), 1)
        if dcf["discounted_payback_years"] is not None:
            disc_payback_arr[i] = round(float(dcf["discounted_payback_years"]), 2)

    enriched = df.copy()
    enriched["gross_capex"] = gross_capex
    enriched["section_30c_credit"] = section_30c_credit
    enriched["net_capex"] = net_capex
    enriched["annual_noi"] = annual_noi
    enriched["simple_payback_years"] = payback_years
    enriched["five_year_roi_pct"] = five_year_roi
    enriched["npv"] = npv_arr
    enriched["irr_pct"] = irr_arr
    enriched["discounted_payback_years"] = disc_payback_arr
    enriched["utility_cost_kwh"] = np.round(utility_rate, 4)
    enriched["utility_rate_source"] = utility_rate_source
    enriched["cost_index_status"] = cost_index_status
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
    for catch_col in CATCHMENT_EXPORT_COLUMNS:
        if catch_col not in cols:
            cols.append(catch_col)
    for fin_col in FINANCIAL_EXPORT_COLUMNS:
        if fin_col not in cols:
            cols.append(fin_col)
    for prov_col in BENCHMARK_PROVENANCE_EXPORT_COLUMNS:
        if prov_col not in cols:
            cols.append(prov_col)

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
    for catch_col in CATCHMENT_EXPORT_COLUMNS:
        if catch_col not in cols:
            cols.append(catch_col)
    for fin_col in FINANCIAL_EXPORT_COLUMNS:
        if fin_col not in cols:
            cols.append(fin_col)
    for prov_col in BENCHMARK_PROVENANCE_EXPORT_COLUMNS:
        if prov_col not in cols:
            cols.append(prov_col)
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


def lookup_row_with_index_by_key(
    df: pd.DataFrame | None,
    target_key: str,
) -> tuple[Any, dict[str, Any]] | None:
    """Locate the first row in ``df`` matching ``target_key`` via vectorized pre-filtering.

    Returns ``(index_label, row_dict)`` for the first matching row, or ``None`` if no row
    matches. Only key columns are probed before converting the single matched row to a dict.
    """
    if df is None or df.empty or not isinstance(target_key, str):
        return None
    normalized_key = target_key.strip()
    if not normalized_key:
        return None

    candidate_positions = _prefilter_candidate_positions(df, {normalized_key})
    if len(candidate_positions) == 0:
        return None

    present_key_cols = [col for col in _KEY_PROBE_COLUMNS if col in df.columns]
    probe_lists = {col: df[col].iloc[candidate_positions].tolist() for col in present_key_cols}

    for idx in range(len(candidate_positions)):
        probe = {col: probe_lists[col][idx] for col in present_key_cols}
        if make_site_key(probe) == target_key:
            pos = int(candidate_positions[idx])
            col_names = list(df.columns)
            row_dict = {col_names[c]: df.iloc[[pos], c].tolist()[0] for c in range(len(col_names))}
            return df.index[pos], row_dict

    return None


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
