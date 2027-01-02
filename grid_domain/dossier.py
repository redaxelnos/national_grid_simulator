"""Modular Site Due Diligence Dossier renderer for candidate sites, active hubs, and hex bins."""

from __future__ import annotations

import html
import math
from collections.abc import Callable
from typing import Any

import pandas as pd
import streamlit as st

from a11y_helpers import (
    CAPEX_STATUS_CHANNEL,
    announce_live_channel,
    decorative_icon,
    render_accessible_table,
    render_heading,
)
from grid_domain.capex import ARCHITECTURES, POWER_OPTIONS, calculate_capex
from grid_domain.html_briefs import render_site_brief_html
from grid_domain.iso import (
    TELEMETRY_FRESHNESS_LIVE,
    TELEMETRY_FRESHNESS_REFRESHING,
    TELEMETRY_FRESHNESS_STALE,
    TelemetryFreshness,
    get_or_fetch_iso_load,
    infer_telemetry_freshness,
    is_unmapped_iso,
    resolve_site_iso,
)
from grid_domain.metrics import (
    STRESS_CRITICAL_THRESHOLD,
    STRESS_MODERATE_THRESHOLD,
    format_distance,
    format_stress_index,
)
from grid_domain.payback import (
    ACTIVE_DOSSIER_ASSUMPTIONS_STATE_KEY,
    DEFAULT_ANALYSIS_HORIZON_YEARS,
    DEFAULT_DISCOUNT_RATE_PCT,
    DEFAULT_MONTHLY_OM_PER_PORT,
    DEFAULT_YEAR1_RAMP_PCT,
    MAX_ANALYSIS_HORIZON_YEARS,
    MAX_DISCOUNT_RATE_PCT,
    MAX_PEAK_COINCIDENCE_PCT,
    MAX_YEAR1_RAMP_PCT,
    MIN_ANALYSIS_HORIZON_YEARS,
    MIN_DISCOUNT_RATE_PCT,
    MIN_PEAK_COINCIDENCE_PCT,
    MIN_YEAR1_RAMP_PCT,
    calculate_dcf_metrics,
    calculate_national_section_30c_credit,
    calculate_npv_sensitivity_matrix,
    calculate_payback_metrics,
    estimate_national_site_defaults,
)

try:
    from grid_domain import federal_benchmarks as _federal_benchmarks
except ImportError:
    _federal_benchmarks = None


@st.cache_resource(show_spinner=False)
def _get_federal_http_session() -> Any:
    if _federal_benchmarks is None:
        return None
    return _federal_benchmarks.create_federal_http_session(
        pool_size=_federal_benchmarks.DEFAULT_FEDERAL_BATCH_MAX_WORKERS
    )


def _safe_float(value: Any, default: float) -> float:
    if value is None or isinstance(value, bool):
        return float(default)
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(parsed):
        return float(default)
    return parsed


def _clean_text(value: Any, default: str) -> str:
    if value is None:
        return default
    if isinstance(value, float) and math.isnan(value):
        return default
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return default
    return text


def _format_ports_display(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return "Port count not reported"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        text = _clean_text(value, "")
        return text or "Port count not reported"
    if not math.isfinite(numeric) or numeric <= 0:
        return "Port count not reported"
    count = round(numeric)
    return f"{count} DCFC port" if count == 1 else f"{count} DCFC ports"


def _format_candidate_ports_display(value: Any, ports_display: Any = None) -> str:
    """Format nearest-charger port count for the candidate Site Dossier."""
    raw_disp = _clean_text(ports_display, "")
    if raw_disp and raw_disp.lower() not in {
        "unknown",
        "port count not reported",
        "ports unreported",
    }:
        try:
            disp_num = float(raw_disp)
        except ValueError:
            return raw_disp
        if math.isfinite(disp_num) and disp_num > 0:
            count = round(disp_num)
            return "1 port" if count == 1 else f"{count:,} ports"

    if value is None or isinstance(value, bool):
        return "Ports Unreported"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "Ports Unreported"
    if not math.isfinite(numeric) or numeric <= 0:
        return "Ports Unreported"
    count = round(numeric)
    return "1 port" if count == 1 else f"{count:,} ports"


def _safe_nonneg_int(value: Any) -> int | None:
    """Convert value to a non-negative integer, or None when missing/non-finite."""
    if value is None or isinstance(value, bool):
        return None
    try:
        if pd.isna(value):
            return None
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric) or numeric < 0:
        return None
    return round(numeric)


def _render_catchment_card_html(
    radius_label: str,
    hubs_count: int | None,
    ports_count: int | None,
    top_network: str | None,
    *,
    is_offline: bool = False,
) -> str:
    """Build accessible dark-theme HTML for a 5-mi or 10-mi Local Competitive Catchment card."""
    safe_radius = html.escape(radius_label)
    if is_offline or hubs_count is None:
        kpi_text = "Unavailable offline" if is_offline else "Not computed"
        top_text = "PostGIS required" if is_offline else "No catchment data"
    else:
        hub_word = "hub" if hubs_count == 1 else "hubs"
        if ports_count is None:
            ports_part = "Ports Unreported"
        else:
            port_word = "port" if ports_count == 1 else "ports"
            ports_part = f"{ports_count:,} {port_word}"
        kpi_text = f"{hubs_count:,} {hub_word} · {ports_part}"
        if hubs_count == 0:
            top_text = "Top: None"
        else:
            resolved_net = _clean_text(top_network, "Unspecified Network")
            top_text = f"Top: {resolved_net}"

    return (
        "<div class='catchment-card'>"
        f"<div class='catchment-radius'>{safe_radius}</div>"
        f"<div class='catchment-kpi'>{html.escape(kpi_text)}</div>"
        f"<div class='catchment-top'>{html.escape(top_text)}</div>"
        "</div>"
    )


def _format_load_display(
    load_pct: float,
    is_live: bool,
    iso_code: str,
    source: str = "",
    freshness: TelemetryFreshness | None = None,
) -> str:
    if is_unmapped_iso(iso_code):
        return f"{load_pct:.1f}% (Baseline — Unmapped BA)"
    resolved = infer_telemetry_freshness(is_live, source, freshness)
    if resolved == TELEMETRY_FRESHNESS_LIVE:
        return f"{load_pct:.1f}% (Live EIA-930)"
    if resolved == TELEMETRY_FRESHNESS_STALE:
        return f"{load_pct:.1f}% (Stale EIA-930)"
    if resolved == TELEMETRY_FRESHNESS_REFRESHING:
        return f"{load_pct:.1f}% (Refreshing EIA-930)"
    return f"{load_pct:.1f}% (Baseline Fallback)"


def _enrich_from_ranked_df(
    selected_site: dict[str, Any],
    ranked_df: pd.DataFrame | None,
) -> dict[str, Any]:
    """Merge shortlist rank/suitability and metadata from ranked_df without overwriting payload."""
    merged = dict(selected_site)
    if ranked_df is None or ranked_df.empty:
        return merged

    s_lat = _safe_float(merged.get("source_lat", merged.get("lat")), math.nan)
    s_lon = _safe_float(merged.get("source_lon", merged.get("lon")), math.nan)
    title = _clean_text(merged.get("site_title") or merged.get("site_name"), "")

    match_row: pd.Series | None = None
    if title:
        for name_col in ("site_name", "site_title"):
            if name_col not in ranked_df.columns:
                continue
            by_name = ranked_df[ranked_df[name_col] == title]
            if len(by_name) == 1:
                match_row = by_name.iloc[0]
                break
            if (
                len(by_name) > 1
                and math.isfinite(s_lat)
                and math.isfinite(s_lon)
                and {"source_lat", "source_lon"}.issubset(by_name.columns)
            ):
                deltas = (by_name["source_lat"] - s_lat).abs() + (
                    by_name["source_lon"] - s_lon
                ).abs()
                match_row = by_name.loc[deltas.idxmin()]
                break

    if (
        match_row is None
        and math.isfinite(s_lat)
        and math.isfinite(s_lon)
        and {"source_lat", "source_lon"}.issubset(ranked_df.columns)
    ):
        deltas = (ranked_df["source_lat"] - s_lat).abs() + (ranked_df["source_lon"] - s_lon).abs()
        best_idx = deltas.idxmin()
        if float(deltas.loc[best_idx]) < 1e-3:
            match_row = ranked_df.loc[best_idx]

    if match_row is not None:
        for col, val in match_row.to_dict().items():
            if col not in merged or merged[col] is None:
                merged[col] = val
            elif isinstance(merged[col], float) and math.isnan(merged[col]):
                merged[col] = val
    return merged


def _enrich_from_chargers_df(
    selected_site: dict[str, Any],
    chargers_df: pd.DataFrame | None,
) -> dict[str, Any]:
    """Merge active hub metadata from chargers_df without overwriting non-empty payload fields."""
    merged = dict(selected_site)
    if chargers_df is None or chargers_df.empty:
        return merged

    s_lat = _safe_float(merged.get("lat", merged.get("source_lat")), math.nan)
    s_lon = _safe_float(merged.get("lon", merged.get("source_lon")), math.nan)
    title = _clean_text(merged.get("site_title") or merged.get("station_name"), "")

    match_row: pd.Series | None = None
    if title:
        for name_col in ("site_title", "station_name"):
            if name_col not in chargers_df.columns:
                continue
            by_name = chargers_df[chargers_df[name_col] == title]
            if len(by_name) == 1:
                match_row = by_name.iloc[0]
                break
            if (
                len(by_name) > 1
                and math.isfinite(s_lat)
                and math.isfinite(s_lon)
                and {"lat", "lon"}.issubset(by_name.columns)
            ):
                deltas = (by_name["lat"] - s_lat).abs() + (by_name["lon"] - s_lon).abs()
                match_row = by_name.loc[deltas.idxmin()]
                break

    if (
        match_row is None
        and math.isfinite(s_lat)
        and math.isfinite(s_lon)
        and {"lat", "lon"}.issubset(chargers_df.columns)
    ):
        deltas = (chargers_df["lat"] - s_lat).abs() + (chargers_df["lon"] - s_lon).abs()
        best_idx = deltas.idxmin()
        if float(deltas.loc[best_idx]) < 1e-3:
            match_row = chargers_df.loc[best_idx]

    if match_row is not None:
        raw_ports = merged.get("ports")
        has_explicit_ports = raw_ports is not None and not (
            isinstance(raw_ports, float) and math.isnan(raw_ports)
        )
        for col, val in match_row.to_dict().items():
            if (
                col == "ports_display"
                and has_explicit_ports
                and not _clean_text(merged.get("ports_display"), "")
            ):
                continue
            existing = merged.get(col)
            if (
                col not in merged
                or existing is None
                or (isinstance(existing, float) and math.isnan(existing))
                or (isinstance(existing, str) and not existing.strip())
            ):
                merged[col] = val
    return merged


def _resolve_site_telemetry(
    site: dict[str, Any],
    lat: float,
    lon: float,
    iso_loads: dict[str, tuple[float, bool, str]] | None,
    load_fetcher: Callable[[str], tuple[float, bool, str]] | None,
) -> tuple[str, str, str]:
    iso_code = _clean_text(site.get("site_iso_code"), "")
    iso_name = _clean_text(site.get("site_iso_name"), "")
    if not iso_code or not iso_name:
        resolved_code, resolved_name = resolve_site_iso(lon, lat)
        iso_code = iso_code or resolved_code
        iso_name = iso_name or resolved_name

    load_display = _clean_text(site.get("site_load_display"), "")
    if not load_display:
        loads_map = iso_loads if iso_loads is not None else {}
        if iso_code in loads_map:
            load_val, is_live, load_source = loads_map[iso_code]
            load_display = _format_load_display(load_val, is_live, iso_code, load_source)
        elif callable(load_fetcher):
            load_val, is_live, load_source = get_or_fetch_iso_load(
                loads_map, iso_code, load_fetcher
            )
            load_display = _format_load_display(load_val, is_live, iso_code, load_source)
        else:
            load_val = _safe_float(site.get("site_region_load"), 70.0)
            is_live = bool(site.get("site_load_is_live", False))
            load_source = _clean_text(site.get("site_load_source"), "")
            raw_freshness = _clean_text(site.get("site_load_freshness"), "")
            freshness_arg: TelemetryFreshness | None = (
                raw_freshness  # type: ignore[assignment]
                if raw_freshness in {"live", "stale", "refreshing", "fallback"}
                else None
            )
            load_display = _format_load_display(
                load_val, is_live, iso_code, load_source, freshness=freshness_arg
            )

    return iso_code, iso_name, load_display


def _badge_html(text: str, variant: str = "iso") -> str:
    safe_text = html.escape(text)
    if variant == "live":
        cls = "live-badge"
    elif variant == "stale":
        cls = "stale-badge"
    elif variant == "refreshing":
        cls = "refreshing-badge"
    elif variant == "fallback":
        cls = "fallback-badge"
    else:
        cls = "iso-badge"
    return f"<span class='{cls}'>{safe_text}</span>"


def _render_header_actions(
    *,
    site_type: str | None,
    target_lat: float | None,
    target_lon: float | None,
    focus_point: tuple[float, float] | None,
    on_zoom_to_point: Callable[[float, float], None] | None,
    on_reset_view: Callable[[], None] | None,
) -> None:
    """Render the LOD zoom action bar (Zoom to Bin / Zoom to Detail / Reset ISO View)."""
    if site_type is None or target_lat is None or target_lon is None:
        return

    z_col1, z_col2, _ = st.columns([1.4, 1.4, 3.2])
    with z_col1:
        if site_type == "hexagon":
            if st.button(
                "Zoom to Bin",
                key="dossier_zoom_to_bin_btn",
                width="stretch",
                type="primary",
            ):
                st.session_state["lod_focus_point"] = (target_lat, target_lon)
                st.session_state["lod_focus_render_mode"] = "Bucketed LOD Columns (Fastest)"
                if callable(on_zoom_to_point):
                    on_zoom_to_point(target_lat, target_lon)
                st.rerun()
        else:
            if st.button(
                "Zoom to Detail",
                key="dossier_zoom_to_detail_btn",
                width="stretch",
                type="primary",
            ):
                st.session_state["lod_focus_point"] = (target_lat, target_lon)
                st.session_state.pop("lod_focus_render_mode", None)
                if callable(on_zoom_to_point):
                    on_zoom_to_point(target_lat, target_lon)
                st.rerun()
    with z_col2:
        if focus_point and st.button(
            "Reset ISO View",
            key="dossier_reset_iso_view_btn",
            width="stretch",
        ):
            st.session_state.pop("lod_focus_point", None)
            st.session_state.pop("lod_focus_render_mode", None)
            if callable(on_reset_view):
                on_reset_view()
            st.rerun()


def _render_hexagon_dossier(
    selected_site: dict[str, Any],
    *,
    focus_point: tuple[float, float] | None,
    on_zoom_to_point: Callable[[float, float], None] | None,
    on_reset_view: Callable[[], None] | None,
) -> None:
    pos = selected_site.get("position") or [0.0, 0.0]
    h_lon = _safe_float(pos[0] if len(pos) > 0 else 0.0, 0.0)
    h_lat = _safe_float(pos[1] if len(pos) > 1 else 0.0, 0.0)
    h_count = len(selected_site.get("points") or [])

    _render_header_actions(
        site_type="hexagon",
        target_lat=h_lat,
        target_lon=h_lon,
        focus_point=focus_point,
        on_zoom_to_point=on_zoom_to_point,
        on_reset_view=on_reset_view,
    )
    render_heading(f"Aggregated Hexagon Bin ({h_count:,} points)", level=3)
    st.markdown(
        f"**Center:** `{h_lat:.5f}, {h_lon:.5f}` · Click **Zoom to Bin** to switch to individual "
        "clickable stations and local corridors."
    )


def _render_active_hub_dossier(
    selected_site: dict[str, Any],
    *,
    focus_point: tuple[float, float] | None,
    iso_loads: dict[str, tuple[float, bool, str]] | None,
    load_fetcher: Callable[[str], tuple[float, bool, str]] | None,
    chargers_df: pd.DataFrame | None = None,
    on_zoom_to_point: Callable[[float, float], None] | None,
    on_reset_view: Callable[[], None] | None,
) -> None:
    site = _enrich_from_chargers_df(selected_site, chargers_df)
    s_lat = _safe_float(site.get("lat", site.get("source_lat")), 0.0)
    s_lon = _safe_float(site.get("lon", site.get("source_lon")), 0.0)
    hub_title = _clean_text(
        site.get("site_title") or site.get("station_name"),
        "Active DC Fast-Charging Hub",
    )
    ev_network = _clean_text(site.get("ev_network"), "Unspecified Network")
    ports_display = _clean_text(
        site.get("ports_display"),
        _format_ports_display(site.get("ports")),
    )
    iso_code, iso_name, load_display = _resolve_site_telemetry(
        site, s_lat, s_lon, iso_loads, load_fetcher
    )
    hub_insight = _clean_text(site.get("insight"), "")

    _render_header_actions(
        site_type="charger",
        target_lat=s_lat,
        target_lon=s_lon,
        focus_point=focus_point,
        on_zoom_to_point=on_zoom_to_point,
        on_reset_view=on_reset_view,
    )

    left_col, right_col = st.columns([1, 1], gap="large")
    with left_col:
        st.caption("ACTIVE DC FAST-CHARGING HUB")
        render_heading(hub_title, level=3)
        st.markdown(
            f"{_badge_html('Active DC Fast-Charging Hub', 'live')} "
            f"{_badge_html(ev_network, 'iso')} "
            f"{_badge_html(ports_display, 'iso')}",
            unsafe_allow_html=True,
        )
        st.markdown("---")
        render_heading("Hub Telemetry & Local Grid Oversight", level=4)
        st.markdown(f"**Operating Network:** `{ev_network}`")
        st.markdown(f"**Active Fast-Charging Ports:** `{ports_display}`")
        st.markdown(f"**Coordinates:** `{s_lat:.5f}, {s_lon:.5f}`")
        st.markdown(f"**Balancing Authority:** `{iso_name} ({iso_code})`")
        st.markdown(f"**Regional Grid Load ({iso_code}):** `{load_display}`")
        if hub_insight:
            st.markdown(f"**Executive Insight:** {hub_insight}")

    with right_col:
        render_heading("Operational Status", level=4)
        st.markdown(
            f"{decorative_icon('✅')} **Grid Capacity:** Verified active load profile.",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"{decorative_icon('✅')} **Site Permitting:** Complete and Operational.",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"{decorative_icon('✅')} **Utility Interconnection:** Fully Energized.",
            unsafe_allow_html=True,
        )
        st.caption(
            "Existing active DC fast-charging hub serving as a regional anchor station. "
            "Candidate CAPEX and payback modeling applies only to retrofit candidate sites."
        )


def _format_signed_currency(value: float) -> str:
    """Format currency with explicit +/- sign and thousands separators."""
    rounded = round(float(value))
    if rounded > 0:
        return f"+${rounded:,}"
    if rounded < 0:
        return f"-${abs(rounded):,}"
    return "$0"


def _format_compact_npv(value: float) -> str:
    """Format NPV compactly for 5x5 matrix cells (e.g., +$148k, -$28k, +$1.2M)."""
    num = float(value)
    sign = "+" if num > 0 else ("-" if num < 0 else "")
    abs_val = abs(num)
    if abs_val >= 1_000_000.0:
        return f"{sign}${abs_val / 1_000_000.0:.2f}M"
    if abs_val >= 1_000.0:
        return f"{sign}${round(abs_val / 1_000.0):,}k"
    return f"{sign}${round(abs_val):,}"


def _render_dcf_kpi_strip_html(dcf: dict[str, Any]) -> str:
    """Render 4 tabular DCF KPI readouts with WCAG 2.2 AA dark-surface contrast."""
    npv_val = float(dcf["npv"])
    npv_str = _format_signed_currency(npv_val)
    npv_color = "#4edea3" if npv_val > 0.0 else "#ffb4ab"
    npv_status = "Viable" if npv_val > 0.0 else "Negative NPV"

    irr_val = dcf.get("irr_pct")
    irr_str = f"{float(irr_val):.1f}%" if irr_val is not None else "Not viable"
    irr_color = "#4edea3" if irr_val is not None else "#ffb4ab"

    disc_pb = dcf.get("discounted_payback_years")
    disc_pb_str = f"{float(disc_pb):.2f} yrs" if disc_pb is not None else "Not recovered"

    be_util = dcf.get("breakeven_utilization_pct")
    be_util_str = f"{float(be_util):.1f}%" if be_util is not None else "N/A (>100%)"

    return (
        "<div style='display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:0.625rem;"
        "background:#161b22;border:1px solid #6e7681;border-radius:0.5rem;padding:0.75rem;"
        "margin:0.5rem 0 0.75rem 0;'>"
        "<div>"
        "<div style='font-size:0.75rem;color:#8b949e;line-height:1.25;'>Net Present Value (NPV)</div>"
        f"<div style='font-size:1.05rem;font-weight:700;color:{npv_color};"
        f"font-variant-numeric:tabular-nums;margin-top:0.2rem;'>{html.escape(npv_str)}"
        f"<span style='position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0,0,0,0);'>"
        f" ({npv_status})</span></div>"
        "</div>"
        "<div>"
        "<div style='font-size:0.75rem;color:#8b949e;line-height:1.25;'>IRR</div>"
        f"<div style='font-size:1.05rem;font-weight:700;color:{irr_color};"
        f"font-variant-numeric:tabular-nums;margin-top:0.2rem;'>{html.escape(irr_str)}</div>"
        "</div>"
        "<div>"
        "<div style='font-size:0.75rem;color:#8b949e;line-height:1.25;'>Discounted Payback</div>"
        f"<div style='font-size:1.05rem;font-weight:700;color:#ffffff;"
        f"font-variant-numeric:tabular-nums;margin-top:0.2rem;'>{html.escape(disc_pb_str)}</div>"
        "</div>"
        "<div>"
        "<div style='font-size:0.75rem;color:#8b949e;line-height:1.25;'>Breakeven Utilization</div>"
        f"<div style='font-size:1.05rem;font-weight:700;color:#ffffff;"
        f"font-variant-numeric:tabular-nums;margin-top:0.2rem;'>{html.escape(be_util_str)}</div>"
        "</div>"
        "</div>"
    )


def _render_dcf_schedule_table_html(dcf: dict[str, Any]) -> str:
    """Render the multi-year DCF cash-flow schedule as an accessible dark-theme HTML table."""
    horizon = int(dcf["horizon_years"])
    rows_html: list[str] = []
    for idx, row in enumerate(dcf["schedule"]):
        yr = int(row["year"])
        row_bg = "#0d1117" if yr == 0 else ("#161b22" if idx % 2 == 0 else "#11161f")
        util_disp = "-" if yr == 0 else f"{float(row['utilization_pct']):.1f}%"
        rev_disp = f"${round(float(row['revenue'])):,}"
        opex_disp = f"${round(float(row['operating_cost'])):,}"
        ncf_val = float(row["net_cash_flow"])
        dcf_val = float(row["discounted_cf"])
        ncf_color = "#4edea3" if ncf_val > 0.0 else "#ffb4ab"
        dcf_color = "#4edea3" if dcf_val > 0.0 else "#ffb4ab"
        rows_html.append(
            f"<tr style='background:{row_bg};border-top:1px solid #6e7681;'>"
            f"<td style='padding:0.45rem 0.5rem;color:#ffffff;font-weight:600;'>{html.escape(str(row['label']))}</td>"
            f"<td style='padding:0.45rem 0.5rem;text-align:right;color:#c9d1d9;'>{util_disp}</td>"
            f"<td style='padding:0.45rem 0.5rem;text-align:right;color:#c9d1d9;'>{rev_disp}</td>"
            f"<td style='padding:0.45rem 0.5rem;text-align:right;color:#8b949e;'>{opex_disp}</td>"
            f"<td style='padding:0.45rem 0.5rem;text-align:right;color:{ncf_color};font-weight:600;'>"
            f"{html.escape(_format_signed_currency(ncf_val))}</td>"
            f"<td style='padding:0.45rem 0.5rem;text-align:right;color:{dcf_color};font-weight:600;'>"
            f"{html.escape(_format_signed_currency(dcf_val))}</td>"
            "</tr>"
        )

    return (
        "<div style='overflow-x:auto;border:1px solid #6e7681;border-radius:0.5rem;margin-bottom:0.75rem;'>"
        "<table style='width:100%;border-collapse:collapse;font-size:0.8rem;"
        "font-variant-numeric:tabular-nums;background:#0d1117;'>"
        f"<caption style='position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0,0,0,0);'>"
        f"{horizon}-Year DCF Cash-Flow Schedule</caption>"
        "<thead style='background:#161b22;'>"
        "<tr>"
        "<th scope='col' style='padding:0.45rem 0.5rem;text-align:left;color:#c9d1d9;font-size:0.72rem;text-transform:uppercase;'>Year</th>"
        "<th scope='col' style='padding:0.45rem 0.5rem;text-align:right;color:#c9d1d9;font-size:0.72rem;text-transform:uppercase;'>Utilization %</th>"
        "<th scope='col' style='padding:0.45rem 0.5rem;text-align:right;color:#c9d1d9;font-size:0.72rem;text-transform:uppercase;'>Revenue</th>"
        "<th scope='col' style='padding:0.45rem 0.5rem;text-align:right;color:#c9d1d9;font-size:0.72rem;text-transform:uppercase;'>Operating Cost</th>"
        "<th scope='col' style='padding:0.45rem 0.5rem;text-align:right;color:#c9d1d9;font-size:0.72rem;text-transform:uppercase;'>Net Cash Flow</th>"
        "<th scope='col' style='padding:0.45rem 0.5rem;text-align:right;color:#c9d1d9;font-size:0.72rem;text-transform:uppercase;'>Discounted CF</th>"
        "</tr>"
        "</thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table>"
        "</div>"
    )


def _render_sensitivity_matrix_html(matrix: dict[str, Any]) -> str:
    """Render the 5x5 NPV sensitivity matrix with WCAG 2.2 AA contrast and non-color indicators."""
    base_col = int(matrix["base_col_index"])
    base_row = int(matrix["base_row_index"])

    header_cells = [
        "<th scope='col' style='padding:0.45rem 0.5rem;text-align:left;color:#c9d1d9;"
        "font-size:0.75rem;background:#161b22;'>Util \\ Price</th>"
    ]
    for c_idx, price in enumerate(matrix["retail_price_values"]):
        col_color = "#58a6ff" if c_idx == base_col else "#c9d1d9"
        weight = "700" if c_idx == base_col else "600"
        header_cells.append(
            f"<th scope='col' style='padding:0.45rem 0.4rem;text-align:center;color:{col_color};"
            f"font-weight:{weight};font-size:0.75rem;background:#161b22;'>${float(price):.2f}</th>"
        )

    body_rows: list[str] = []
    for r_idx, (util_val, row_cells) in enumerate(
        zip(matrix["utilization_values"], matrix["cells"], strict=True)
    ):
        row_color = "#58a6ff" if r_idx == base_row else "#c9d1d9"
        row_weight = "700" if r_idx == base_row else "600"
        tds = [
            f"<th scope='row' style='padding:0.45rem 0.5rem;text-align:left;color:{row_color};"
            f"font-weight:{row_weight};background:#161b22;border-top:1px solid #6e7681;'>"
            f"{float(util_val):.1f}%</th>"
        ]
        for cell in row_cells:
            compact = _format_compact_npv(float(cell["npv"]))
            is_viable = bool(cell["is_viable"])
            is_base = bool(cell["is_base_case"])
            if is_base:
                bg = "#1f2937"
                fg = "#a5d6ff"
                border_css = "border:2px solid #58a6ff;font-weight:700;"
                marker = "★"
                sr_label = f"Base Case, {cell['status_label']}"
            elif is_viable:
                bg = "#133124"
                fg = "#4edea3"
                border_css = "border-top:1px solid #6e7681;font-weight:600;"
                marker = "✓"
                sr_label = "Viable"
            else:
                bg = "#4a151b"
                fg = "#ffb4ab"
                border_css = "border-top:1px solid #6e7681;font-weight:600;"
                marker = "✗"
                sr_label = "Negative NPV"

            tds.append(
                f"<td style='padding:0.45rem 0.35rem;text-align:center;background:{bg};"
                f"color:{fg};{border_css}'>"
                f"<span aria-hidden='true'>{marker} </span>{html.escape(compact)}"
                f"<span style='position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0,0,0,0);'>"
                f" ({sr_label})</span></td>"
            )
        body_rows.append(f"<tr>{''.join(tds)}</tr>")

    return (
        "<div style='overflow-x:auto;border:1px solid #6e7681;border-radius:0.5rem;margin-bottom:0.4rem;'>"
        "<table style='width:100%;border-collapse:collapse;font-size:0.78rem;"
        "font-variant-numeric:tabular-nums;background:#0d1117;'>"
        "<caption style='position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0,0,0,0);'>"
        "NPV Sensitivity Matrix: Steady-State Utilization versus Retail Charging Price</caption>"
        f"<thead><tr>{''.join(header_cells)}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table>"
        "</div>"
    )


def _render_candidate_dossier(
    selected_site: dict[str, Any],
    *,
    focus_point: tuple[float, float] | None,
    tract_table_available: bool,
    live_lookup_enabled: bool,
    verify_tract_fn: Callable[[float, float, bool], Any] | None,
    format_j40_fn: Callable[[Any], str] | None,
    format_30c_fn: Callable[[Any], str] | None,
    iso_loads: dict[str, tuple[float, bool, str]] | None,
    load_fetcher: Callable[[str], tuple[float, bool, str]] | None,
    ranked_df: pd.DataFrame | None,
    on_zoom_to_point: Callable[[float, float], None] | None,
    on_reset_view: Callable[[], None] | None,
    capex_live: Any = None,
    live_channels: Any = None,
) -> None:
    site = _enrich_from_ranked_df(selected_site, ranked_df)
    s_lat = _safe_float(site.get("source_lat", site.get("lat")), 0.0)
    s_lon = _safe_float(site.get("source_lon", site.get("lon")), 0.0)
    site_title = _clean_text(site.get("site_title") or site.get("site_name"), "Candidate Site")
    status_label = _clean_text(site.get("status"), "Candidate Retrofit Site")
    nearest_name = _clean_text(site.get("nearest_charger"), "Nearest Active DCFC")
    dist_miles = _safe_float(site.get("dist_miles"), 2.0)
    trans_dist_miles = _safe_float(site.get("trans_dist_miles"), 0.0)
    stress_score = _safe_float(site.get("real_grid_stress"), 50.0)

    iso_code, iso_name, load_display = _resolve_site_telemetry(
        site, s_lat, s_lon, iso_loads, load_fetcher
    )

    # Census tract & federal eligibility resolution (DB table or on-demand live lookup)
    tract_geoid = _clean_text(site.get("tract_geoid"), "Unverified")
    j40_status = _clean_text(site.get("j40_status"), "Unverified")
    section_30c_status = _clean_text(site.get("section_30c_status"), "Unverified")
    is_j40_dac = bool(site.get("is_j40_dac", False))
    raw_30c = site.get("is_30c_eligible", False)
    is_30c_eligible = (
        False
        if raw_30c is None or (isinstance(raw_30c, float) and math.isnan(raw_30c))
        else bool(raw_30c)
    )
    tract_source_note = ""
    tract_error_note = ""

    needs_live_lookup = (
        not tract_table_available
        and live_lookup_enabled
        and callable(verify_tract_fn)
        and tract_geoid.lower().startswith("unverified")
    )
    if needs_live_lookup:
        lookup_result = verify_tract_fn(s_lat, s_lon, live_lookup_enabled)
        if lookup_result is not None:
            if getattr(lookup_result, "verified", False) and not getattr(
                lookup_result, "unverified_mode", False
            ):
                tract_geoid = _clean_text(getattr(lookup_result, "geoid", None), "Unverified")
                is_j40_dac = bool(getattr(lookup_result, "is_j40_dac", False))
                is_30c_eligible = bool(getattr(lookup_result, "is_30c_eligible", False))
                if callable(format_j40_fn):
                    j40_status = format_j40_fn(lookup_result)
                else:
                    j40_status = "Yes (CEJST v1.0 DAC)" if is_j40_dac else "No (Not CEJST v1.0 DAC)"
                if callable(format_30c_fn):
                    section_30c_status = format_30c_fn(lookup_result)
                else:
                    section_30c_status = (
                        "Yes (Eligible 30C Tract)" if is_30c_eligible else "No (Ineligible Tract)"
                    )
                source = _clean_text(getattr(lookup_result, "source", None), "")
                vintage = _clean_text(getattr(lookup_result, "dataset_vintage", None), "")
                if source or vintage:
                    tract_source_note = " · ".join(part for part in (source, vintage) if part)
            else:
                tract_error_note = _clean_text(getattr(lookup_result, "error", None), "")

    _render_header_actions(
        site_type="candidate",
        target_lat=s_lat,
        target_lon=s_lon,
        focus_point=focus_point,
        on_zoom_to_point=on_zoom_to_point,
        on_reset_view=on_reset_view,
    )

    left_col, right_col = st.columns([1, 1], gap="large")

    # ---------------------------------------------------------
    # Left Column: Site & Grid Intelligence
    # ---------------------------------------------------------
    with left_col:
        st.caption("SELECTED CANDIDATE SITE")
        render_heading(site_title, level=3)

        header_badges: list[str] = []
        suitability_score = site.get("suitability_score")
        shortlist_rank: int | None = None
        for rank_key in ("rank", "shortlist_rank"):
            raw_rank = site.get(rank_key)
            if raw_rank is None or isinstance(raw_rank, bool):
                continue
            try:
                if pd.isna(raw_rank):
                    continue
                numeric_rank = float(raw_rank)
            except (TypeError, ValueError):
                continue
            if math.isfinite(numeric_rank):
                shortlist_rank = int(numeric_rank)
                break
        if suitability_score is not None and pd.notna(suitability_score):
            rank_suffix = f" (#{shortlist_rank})" if shortlist_rank is not None else ""
            header_badges.append(
                _badge_html(
                    f"Suitability Score: {float(suitability_score):.1f} / 100{rank_suffix}",
                    "iso",
                )
            )
        header_badges.append(_badge_html(status_label, "iso"))
        st.markdown(" ".join(header_badges), unsafe_allow_html=True)

        st.markdown("---")
        render_heading("Verified Census Tract & Spatial Telemetry", level=4)
        st.markdown(f"**Census Tract GEOID:** `{tract_geoid}`")

        j40_variant = (
            "live" if is_j40_dac else ("fallback" if "unverified" in j40_status.lower() else "iso")
        )
        c30_variant = (
            "live"
            if is_30c_eligible
            else ("fallback" if "unverified" in section_30c_status.lower() else "iso")
        )
        st.markdown(
            f"{_badge_html(f'Justice40 DAC Status: {j40_status}', j40_variant)}<br/>"
            f"{_badge_html(f'IRS Section 30C Status: {section_30c_status}', c30_variant)}",
            unsafe_allow_html=True,
        )
        if tract_source_note:
            st.caption(f"Verified via {tract_source_note}")
        elif tract_error_note:
            st.caption(f"Tract lookup notice: {tract_error_note}")

        is_offline_site = (
            str(site.get("data_mode") or "").strip().lower() == "offline"
            or nearest_name.strip().lower() == "unavailable offline"
        )
        nearest_network = _clean_text(
            site.get("nearest_charger_network") or site.get("ev_network"),
            "Unspecified Network",
        )
        nearest_ports_str = _format_candidate_ports_display(
            site.get("nearest_charger_ports"),
            site.get("nearest_charger_ports_display") or site.get("ports_display"),
        )
        has_nearest_charger = (
            not is_offline_site
            and math.isfinite(dist_miles)
            and site.get("nearest_charger") is not None
            and not (
                isinstance(site.get("nearest_charger"), float)
                and math.isnan(site.get("nearest_charger"))
            )
            and str(site.get("nearest_charger")).strip() != ""
        )

        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(f"**Coordinates**\n\n`{s_lat:.5f}, {s_lon:.5f}`")
        with m2:
            if is_offline_site:
                st.markdown("**Nearest Fast Charger**\n\n`Unavailable offline` (PostGIS required)")
            elif not has_nearest_charger:
                st.markdown(
                    "**Nearest Fast Charger**\n\n`No matching hub` (adjust Competition Filters)"
                )
            else:
                st.markdown(
                    f"**Nearest Fast Charger**\n\n"
                    f"`{format_distance(dist_miles)} mi` ({nearest_name})  \n"
                    f"{nearest_network} · {nearest_ports_str}"
                )
        with m3:
            if is_offline_site or not math.isfinite(trans_dist_miles):
                st.markdown(
                    "**Nearest Transmission Line**\n\n`Unavailable offline` (PostGIS required)"
                )
            else:
                st.markdown(
                    f"**Nearest Transmission Line**\n\n`{format_distance(trans_dist_miles)} mi`"
                )

        st.markdown("---")
        render_heading("Local Competitive Catchment", level=4)
        hubs_5mi = _safe_nonneg_int(site.get("hubs_5mi"))
        ports_5mi = _safe_nonneg_int(site.get("ports_5mi"))
        top_net_5mi = site.get("top_network_5mi")
        hubs_10mi = _safe_nonneg_int(site.get("hubs_10mi"))
        ports_10mi = _safe_nonneg_int(site.get("ports_10mi"))
        top_net_10mi = site.get("top_network_10mi")

        c5, c10 = st.columns(2)
        with c5:
            st.markdown(
                _render_catchment_card_html(
                    "5-mi Radius",
                    hubs_5mi,
                    ports_5mi,
                    top_net_5mi,
                    is_offline=is_offline_site,
                ),
                unsafe_allow_html=True,
            )
        with c10:
            st.markdown(
                _render_catchment_card_html(
                    "10-mi Radius",
                    hubs_10mi,
                    ports_10mi,
                    top_net_10mi,
                    is_offline=is_offline_site,
                ),
                unsafe_allow_html=True,
            )
        if is_offline_site:
            st.info(
                "📡 **Offline Mode Disclosure:** PostGIS transmission line distances and nearby EV "
                "charger proximity layers are unavailable offline. Local federal datasets (tract "
                "eligibility, BLS QCEW/PPI county cost indices, and EIA state commercial electricity "
                "rates) remain active."
            )

        st.markdown("---")
        render_heading("Local Grid Oversight", level=4)
        g1, g2, g3 = st.columns(3)
        with g1:
            st.markdown(f"**Balancing Authority**\n\n{iso_name} (`{iso_code}`)")
        with g2:
            st.markdown(f"**Regional Grid Load ({iso_code})**\n\n`{load_display}`")
        with g3:
            st.markdown(f"**Grid Stress Index**\n\n`{format_stress_index(stress_score)}`")

        if stress_score >= STRESS_CRITICAL_THRESHOLD:
            st.error(
                "**Critical Transmission Constraint:** High combined load and transmission "
                "distance. Utility Make-Ready upgrade (1.85x multiplier) required."
            )
        elif stress_score >= STRESS_MODERATE_THRESHOLD:
            st.warning(
                "**Moderate Upgrade Needed:** Elevated regional load or transmission distance. "
                "Moderate Make-Ready upgrade (1.35x multiplier) modeled."
            )
        else:
            st.success(
                "**Prime Interconnection:** Favorable grid headroom and transmission proximity "
                "(1.0x baseline Make-Ready)."
            )
        if site.get("insight"):
            st.markdown(f"**Executive Insight:** {site['insight']}")

    # ---------------------------------------------------------
    # Right Column: Tabbed Dynamic CAPEX, 5-Year Payback & Federal RFP Engine
    # ---------------------------------------------------------
    with right_col:
        render_heading("Dynamic CAPEX, Payback & Federal RFP Model", level=4, emoji="⚙️")
        site_widget_key = f"{site_title}_{s_lat:.4f}_{s_lon:.4f}"
        eligible_for_30c = bool(is_30c_eligible)

        # Resolve cached (offline/zero-latency) or previously fetched live federal intelligence
        site_rfp_cache: dict[str, Any] = st.session_state.setdefault("site_rfp_intel_cache", {})
        rfp_lookup_site = {
            **site,
            "site_title": site_title,
            "source_lat": s_lat,
            "source_lon": s_lon,
            "tract_geoid": tract_geoid,
            "is_j40_dac": is_j40_dac,
            "is_30c_eligible": is_30c_eligible,
            "dist_miles": dist_miles,
        }
        active_rfp_intel = site_rfp_cache.get(site_widget_key)
        if active_rfp_intel is None and _federal_benchmarks is not None:
            active_rfp_intel = _federal_benchmarks.evaluate_site_federal_intelligence(
                rfp_lookup_site, allow_live_api=False
            )

        # Apply any pending verified-tariff button override BEFORE widgets instantiate
        pending_tariff = st.session_state.pop(f"pending_tariff_apply_{site_widget_key}", None)
        if isinstance(pending_tariff, dict):
            if pending_tariff.get("energy_rate_kwh") is not None:
                st.session_state[f"nat_utility_cost_{site_widget_key}"] = round(
                    max(0.01, min(1.50, float(pending_tariff["energy_rate_kwh"]))), 4
                )
            if pending_tariff.get("demand_charge_kw") is not None:
                st.session_state[f"nat_demand_charge_{site_widget_key}"] = round(
                    max(0.0, min(100.0, float(pending_tariff["demand_charge_kw"]))), 2
                )

        cost_idx = (
            getattr(active_rfp_intel, "cost_index", None) if active_rfp_intel is not None else None
        )
        has_verified_cost_idx = bool(
            cost_idx is not None
            and (
                cost_idx.hardware_multiplier is not None
                or cost_idx.civil_multiplier is not None
                or cost_idx.make_ready_multiplier is not None
            )
        )
        tariff_obj = (
            getattr(active_rfp_intel, "tariff", None) if active_rfp_intel is not None else None
        )
        has_verified_tariff = bool(
            tariff_obj is not None
            and tariff_obj.status != "UNAVAILABLE"
            and tariff_obj.energy_rate_kwh is not None
        )

        tab_capex, tab_payback, tab_rfp = st.tabs(
            ["CAPEX & Section 30C", "DCF & Payback", "🏛️ Federal Cost & RFP"]
        )

        with tab_capex:
            c_ports, c_power, c_arch = st.columns([1, 1, 1.5])
            with c_ports:
                ports = st.number_input(
                    "Active Ports",
                    min_value=2,
                    max_value=20,
                    value=4,
                    step=2,
                    key=f"dossier_ports_{site_widget_key}",
                )
            with c_power:
                power = st.selectbox(
                    "Power per Port",
                    POWER_OPTIONS,
                    key=f"dossier_power_{site_widget_key}",
                )
            with c_arch:
                arch = st.selectbox(
                    "Infrastructure Architecture",
                    ARCHITECTURES,
                    key=f"dossier_arch_{site_widget_key}",
                )

            t_col1, t_col2 = st.columns(2)
            with t_col1:
                apply_30c = st.checkbox(
                    "Apply Section 30C Tax Credit (Verified 30C Tract)",
                    value=eligible_for_30c,
                    key=f"dossier_apply_30c_{site_widget_key}",
                    help=(
                        "Applies IRS Section 30C planning credit when the site is in a verified "
                        "eligible Section 30C Census tract."
                    ),
                )
            with t_col2:
                pwa_met = st.checkbox(
                    "Prevailing Wage & Apprenticeship (PWA) Met?",
                    value=True,
                    disabled=not apply_30c,
                    key=f"dossier_pwa_{site_widget_key}",
                    help="Unlocks 30% tax credit rate vs 6% base rate (capped at $100,000 per port).",
                )

            apply_county_cost = st.checkbox(
                "Apply County Construction Cost Index (BLS QCEW + Switchgear/Civil PPI)",
                value=has_verified_cost_idx,
                disabled=not has_verified_cost_idx,
                key=f"dossier_apply_county_cost_{site_widget_key}",
                help=(
                    "Scales Hardware, Civil, and Make-Ready using county BLS QCEW NAICS 238210 wages "
                    "and BLS Producer Price Index series. Open the 'Federal Cost & RFP' tab to fetch live county data."
                ),
            )

            kw_val = int(str(power).replace("kW", "").strip())
            capex = calculate_capex(
                ports=int(ports),
                power_kw=kw_val,
                stress_score=stress_score,
                architecture=str(arch),
                pwa_met=bool(pwa_met),
                is_30c_eligible=bool(apply_30c and eligible_for_30c),
                tract_verified=True,
            )

            base_gross_capex = float(capex.gross_capex)
            eff_hardware_cost = float(capex.hardware_cost)
            eff_civil_cost = float(capex.civil_cost)
            eff_make_ready_cost = float(capex.make_ready_cost)
            eff_gross_capex = base_gross_capex
            county_delta_note = ""

            if apply_county_cost and has_verified_cost_idx and cost_idx is not None:
                hw_m = (
                    float(cost_idx.hardware_multiplier)
                    if cost_idx.hardware_multiplier is not None
                    else 1.0
                )
                civ_m = (
                    float(cost_idx.civil_multiplier)
                    if cost_idx.civil_multiplier is not None
                    else 1.0
                )
                mr_m = (
                    float(cost_idx.make_ready_multiplier)
                    if cost_idx.make_ready_multiplier is not None
                    else 1.0
                )
                eff_hardware_cost = round(eff_hardware_cost * hw_m, 2)
                eff_civil_cost = round(eff_civil_cost * civ_m, 2)
                eff_make_ready_cost = round(eff_make_ready_cost * mr_m, 2)
                eff_gross_capex = round(eff_hardware_cost + eff_civil_cost + eff_make_ready_cost, 2)
                delta_usd = eff_gross_capex - base_gross_capex
                delta_pct = (delta_usd / base_gross_capex * 100.0) if base_gross_capex > 0 else 0.0
                county_delta_note = (
                    f"County Cost Index applied ({cost_idx.county_name}, FIPS `{cost_idx.county_fips}`, "
                    f"{cost_idx.resolution_level} · {cost_idx.qcew_period}): "
                    f"**{delta_pct:+.1f}%** (`${round(delta_usd):+,}` vs. flat national baseline). "
                    f"HW `x{hw_m:.3f}` · Civil `x{civ_m:.3f}` · Make-Ready `x{mr_m:.3f}`."
                )

            tax_credit = calculate_national_section_30c_credit(
                gross_capex=eff_gross_capex,
                ports=int(ports),
                pwa_met=bool(pwa_met),
                is_j40_dac=eligible_for_30c,
                apply_credit=bool(apply_30c),
            )
            net_capex = max(0.0, eff_gross_capex - tax_credit)

            capex_announcement = (
                f"{site_title}: Gross CAPEX ${round(eff_gross_capex):,}, "
                f"Section 30C credit -${round(tax_credit):,}, "
                f"Net Project CAPEX ${round(net_capex):,} "
                f"({int(ports)} x {kw_val}kW ports)."
            )
            announce_live_channel(
                CAPEX_STATUS_CHANNEL,
                capex_announcement,
                registry=live_channels,
                region=capex_live,
                deduplicate=True,
            )

            st.markdown("---")
            st.markdown(f"**Site Peak Load:** `{capex.total_mw:.2f} MW`")
            st.markdown(
                f"{decorative_icon('🚧')} **Civil & Trenching:** `${round(eff_civil_cost):,}`",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"{decorative_icon('🔌')} **Make-Ready (Grid Mult: {capex.make_ready_multiplier}x):** "
                f"`${round(eff_make_ready_cost):,}`",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"{decorative_icon('🔋')} **DC Fast-Charging Hardware:** `${round(eff_hardware_cost):,}`",
                unsafe_allow_html=True,
            )
            st.markdown(f"**Gross CAPEX:** `${round(eff_gross_capex):,}`")
            st.markdown(
                f"{decorative_icon('🏛️')} **Section 30C Credit (Planning Estimate):** `- ${round(tax_credit):,}`",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"{decorative_icon('💰')} **Net Project CAPEX (Est.):** **`${round(net_capex):,}`**",
                unsafe_allow_html=True,
            )

            if county_delta_note:
                st.caption(f"📍 {county_delta_note}")
            if apply_30c and pwa_met and eligible_for_30c:
                st.caption(
                    "📋 Verify official county Davis-Bacon prevailing wage schedule at "
                    "[SAM.gov Wage Determinations](https://sam.gov/wage-determinations) for IRS 30C 30% PWA compliance."
                )
            elif apply_30c and not eligible_for_30c:
                st.info(
                    "Site is not verified as an eligible Section 30C tract "
                    "(Section 30C planning credit = $0)."
                )

            preview_placeholder = st.empty()

        with tab_payback:
            render_heading(
                "Multi-Year DCF & Payback Estimator (Editable Heuristic)",
                level=5,
                visual_level="compact",
                emoji="📈",
            )
            site_defaults = estimate_national_site_defaults(
                dist_miles=dist_miles,
                iso_code=iso_code,
            )

            default_util_rate = float(site_defaults["utility_rate_kwh"])
            default_demand_rate = float(site_defaults["demand_charge_kw_mo"])
            tariff_badge_note = f"ISO preset ({iso_code})"

            if has_verified_tariff and tariff_obj is not None:
                v_e = float(tariff_obj.energy_rate_kwh)
                v_d = tariff_obj.demand_charge_kw
                dem_txt = f" + `${v_d:.2f}/kW-mo`" if v_d is not None else ""
                tariff_badge_note = f"{tariff_obj.source} ({tariff_obj.vintage})"
                t_info_col, t_btn_col = st.columns([2.6, 1.4])
                with t_info_col:
                    st.caption(
                        f"⚡ **Verified Commercial Tariff ({tariff_obj.source}):** "
                        f"{tariff_obj.utility_name} - {tariff_obj.rate_schedule_name} · "
                        f"`${v_e:.4f}/kWh`{dem_txt} ({tariff_obj.vintage})"
                    )
                with t_btn_col:
                    if st.button(
                        "Apply Tariff",
                        key=f"apply_verified_tariff_btn_{site_widget_key}",
                        width="stretch",
                        help="Populate Utility Cost and Demand Charge inputs with the verified federal/OpenEI rate.",
                    ):
                        st.session_state[f"pending_tariff_apply_{site_widget_key}"] = {
                            "energy_rate_kwh": v_e,
                            "demand_charge_kw": v_d,
                        }
                        st.rerun()
                if f"nat_utility_cost_{site_widget_key}" not in st.session_state:
                    default_util_rate = round(max(0.01, min(1.50, v_e)), 4)
                if (
                    v_d is not None
                    and f"nat_demand_charge_{site_widget_key}" not in st.session_state
                ):
                    default_demand_rate = round(max(0.0, min(100.0, float(v_d))), 2)

            dcf_in1, dcf_in2 = st.columns(2)
            with dcf_in1:
                util_pct = st.number_input(
                    "Steady-State Utilization (%)",
                    min_value=1.0,
                    max_value=100.0,
                    value=float(site_defaults["utilization_pct"]),
                    step=0.5,
                    key=f"nat_util_pct_{site_widget_key}",
                    help=(
                        f"Pre-filled baseline ({site_defaults['utilization_pct']:.1f}%) "
                        "derived from nearest-charger gap. Reached by Year 3 after ramp."
                    ),
                )
            with dcf_in2:
                year1_ramp_pct = st.number_input(
                    "Year-1 Ramp (% of Steady State)",
                    min_value=float(MIN_YEAR1_RAMP_PCT),
                    max_value=float(MAX_YEAR1_RAMP_PCT),
                    value=float(DEFAULT_YEAR1_RAMP_PCT),
                    step=5.0,
                    format="%.0f",
                    key=f"nat_year1_ramp_{site_widget_key}",
                    help=(
                        "Share of steady-state utilization achieved in Year 1. Ramps linearly "
                        "in Year 2 to 100% steady-state utilization by Year 3."
                    ),
                )

            dcf_in3, dcf_in4 = st.columns(2)
            with dcf_in3:
                horizon_years = st.number_input(
                    "Analysis Horizon (Years)",
                    min_value=MIN_ANALYSIS_HORIZON_YEARS,
                    max_value=MAX_ANALYSIS_HORIZON_YEARS,
                    value=DEFAULT_ANALYSIS_HORIZON_YEARS,
                    step=1,
                    key=f"nat_horizon_years_{site_widget_key}",
                    help="Discounted cash-flow projection window (5 to 10 years).",
                )
            with dcf_in4:
                discount_rate_pct = st.number_input(
                    "Discount Rate / WACC (%)",
                    min_value=float(MIN_DISCOUNT_RATE_PCT),
                    max_value=float(MAX_DISCOUNT_RATE_PCT),
                    value=float(DEFAULT_DISCOUNT_RATE_PCT),
                    step=0.5,
                    format="%.1f",
                    key=f"nat_discount_rate_{site_widget_key}",
                    help="Weighted average cost of capital (WACC) used to discount annual cash flows.",
                )

            in_col1, in_col2 = st.columns(2)
            with in_col1:
                retail_price = st.number_input(
                    "Retail Price ($/kWh)",
                    min_value=0.05,
                    max_value=2.00,
                    value=float(site_defaults["retail_price_kwh"]),
                    step=0.01,
                    format="%.2f",
                    key=f"nat_retail_price_{site_widget_key}",
                )
            with in_col2:
                utility_cost = st.number_input(
                    f"Utility Cost ($/kWh · {iso_code})",
                    min_value=0.01,
                    max_value=1.50,
                    value=default_util_rate,
                    step=0.01,
                    format="%.3f",
                    key=f"nat_utility_cost_{site_widget_key}",
                    help=f"Source baseline: {tariff_badge_note}.",
                )
            dem_col1, dem_col2 = st.columns(2)
            with dem_col1:
                demand_charge = st.number_input(
                    f"Demand Charge ($/kW-mo · {iso_code})",
                    min_value=0.0,
                    max_value=100.0,
                    value=default_demand_rate,
                    step=0.5,
                    format="%.2f",
                    key=f"nat_demand_charge_{site_widget_key}",
                    help=(
                        f"Commercial demand-charge baseline (${default_demand_rate:.2f}/kW-mo). "
                        "Set to $0.00 to evaluate energy-only tariffs."
                    ),
                )
            with dem_col2:
                peak_coincidence = st.number_input(
                    "Peak Coincidence Factor (%)",
                    min_value=float(MIN_PEAK_COINCIDENCE_PCT),
                    max_value=float(MAX_PEAK_COINCIDENCE_PCT),
                    value=float(site_defaults["peak_coincidence_pct"]),
                    step=1.0,
                    format="%.1f",
                    key=f"nat_peak_coincidence_{site_widget_key}",
                    help=(
                        f"Share of site nameplate capacity ({int(ports) * kw_val:,} kW) drawn "
                        "simultaneously during the monthly utility billing peak. Lower to model "
                        "load management or battery peak shaving."
                    ),
                )
            monthly_om = st.number_input(
                "Monthly O&M per Port ($/mo)",
                min_value=0.0,
                max_value=5000.0,
                value=float(DEFAULT_MONTHLY_OM_PER_PORT),
                step=25.0,
                key=f"nat_monthly_om_{site_widget_key}",
            )

            fixed_utility_mo = (
                float(tariff_obj.fixed_monthly_charge)
                if (
                    has_verified_tariff
                    and tariff_obj is not None
                    and tariff_obj.fixed_monthly_charge is not None
                )
                else 0.0
            )
            payback = calculate_payback_metrics(
                ports=int(ports),
                power_kw=float(kw_val),
                net_capex=float(net_capex),
                utilization_pct=float(util_pct),
                retail_price_kwh=float(retail_price),
                utility_cost_kwh=float(utility_cost),
                monthly_om_per_port=float(monthly_om),
                demand_charge_kw_mo=float(demand_charge),
                peak_coincidence_pct=float(peak_coincidence),
                monthly_fixed_utility_charge=fixed_utility_mo,
            )
            dcf = calculate_dcf_metrics(
                ports=int(ports),
                power_kw=float(kw_val),
                net_capex=float(net_capex),
                utilization_pct=float(util_pct),
                retail_price_kwh=float(retail_price),
                utility_cost_kwh=float(utility_cost),
                monthly_om_per_port=float(monthly_om),
                demand_charge_kw_mo=float(demand_charge),
                peak_coincidence_pct=float(peak_coincidence),
                monthly_fixed_utility_charge=fixed_utility_mo,
                discount_rate_pct=float(discount_rate_pct),
                analysis_horizon_years=int(horizon_years),
                year1_ramp_pct=float(year1_ramp_pct),
            )
            sensitivity_matrix = calculate_npv_sensitivity_matrix(
                ports=int(ports),
                power_kw=float(kw_val),
                net_capex=float(net_capex),
                base_utilization_pct=float(util_pct),
                base_retail_price_kwh=float(retail_price),
                utility_cost_kwh=float(utility_cost),
                monthly_om_per_port=float(monthly_om),
                demand_charge_kw_mo=float(demand_charge),
                peak_coincidence_pct=float(peak_coincidence),
                monthly_fixed_utility_charge=fixed_utility_mo,
                discount_rate_pct=float(discount_rate_pct),
                analysis_horizon_years=int(horizon_years),
                year1_ramp_pct=float(year1_ramp_pct),
            )

            payback_str = (
                f"{payback['simple_payback_years']:.2f} yrs"
                if payback["is_viable"] and payback["simple_payback_years"] is not None
                else "Not viable"
            )
            roi_5yr_str = (
                f"{payback['five_year_roi_pct']:+.1f}%"
                if payback["five_year_roi_pct"] is not None
                else "N/A"
            )
            effective_utility_str = (
                f"${payback['effective_utility_cost_kwh']:.2f}/kWh"
                if payback["effective_utility_cost_kwh"] is not None
                else "N/A"
            )
            npv_str = _format_signed_currency(float(dcf["npv"]))
            irr_str = (
                f"{float(dcf['irr_pct']):.1f}%" if dcf["irr_pct"] is not None else "Not viable"
            )

            st.markdown(_render_dcf_kpi_strip_html(dcf), unsafe_allow_html=True)

            render_heading(
                f"{int(horizon_years)}-Year DCF Cash-Flow Schedule",
                level=5,
                visual_level="compact",
            )
            st.markdown(_render_dcf_schedule_table_html(dcf), unsafe_allow_html=True)

            render_heading(
                "NPV Sensitivity Matrix (Utilization vs Retail Price)",
                level=5,
                visual_level="compact",
            )
            st.markdown(_render_sensitivity_matrix_html(sensitivity_matrix), unsafe_allow_html=True)
            st.caption(
                f"Viability: {sensitivity_matrix['viable_cell_count']}/"
                f"{sensitivity_matrix['total_cell_count']} scenarios positive NPV "
                "(✓ Positive NPV · ✗ Negative NPV · ★ Base Case)."
            )

            st.markdown("---")
            st.markdown(f"**Annual Energy Dispensed:** `{round(payback['annual_kwh']):,} kWh/yr`")
            st.markdown(
                f"**Billed Monthly Peak Demand:** `{payback['billed_peak_kw']:.1f} kW` "
                f"(Load Factor: `{payback['load_factor_pct']:.1f}%`)"
            )
            st.markdown(f"**Gross Annual Revenue:** `${round(payback['annual_revenue']):,}/yr`")
            st.markdown(
                f"**Annual Utility & O&M Costs:** "
                f"`${round(payback['annual_operating_cost']):,}/yr` "
                f"(`Energy ${round(payback['annual_energy_cost']):,}` + "
                f"`Demand ${round(payback['annual_demand_cost']):,}` + "
                f"`O&M ${round(payback['annual_om_cost']):,}`)"
            )
            st.markdown(f"**Effective Blended Utility Cost:** `{effective_utility_str}`")
            st.markdown(
                f"**Annual Net Operating Income (NOI):** **`${round(payback['annual_noi']):,}/yr`**"
            )
            st.markdown(f"**Simple Payback Period:** **`{payback_str}`**")
            st.markdown(f"**5-Year Cumulative ROI:** **`{roi_5yr_str}`**")

            if not payback["is_viable"]:
                eff_utility = payback["effective_utility_cost_kwh"]
                if retail_price <= utility_cost:
                    st.warning(
                        f"⚠️ **Not viable:** Retail charging price (`${retail_price:.2f}/kWh`) is "
                        f"at or below volumetric utility energy cost (`${utility_cost:.3f}/kWh`), "
                        f"producing an annual NOI of `${round(payback['annual_noi']):,}/yr`."
                    )
                elif eff_utility is not None and retail_price <= eff_utility:
                    st.warning(
                        f"⚠️ **Not viable:** Demand charges (`${demand_charge:.2f}/kW-mo` on "
                        f"`{payback['billed_peak_kw']:.1f} kW` billed peak) lift the effective "
                        f"blended utility cost to `{effective_utility_str}`, at or above retail "
                        f"price (`${retail_price:.2f}/kWh`), producing an annual NOI of "
                        f"`${round(payback['annual_noi']):,}/yr`."
                    )
                else:
                    st.warning(
                        f"⚠️ **Not viable:** Annual NOI is "
                        f"`${round(payback['annual_noi']):,}/yr` "
                        "(gross charging margin after energy and demand charges does not cover "
                        "annual O&M expenses)."
                    )

            st.caption(
                f"Assumptions: {int(ports)} x {kw_val}kW ports ({arch}) at {util_pct:.1f}% "
                f"steady-state utilization ({year1_ramp_pct:.0f}% Year-1 ramp to Y3), "
                f"{int(horizon_years)}-year DCF at {discount_rate_pct:.1f}% WACC, and "
                f"{peak_coincidence:.1f}% peak coincidence · Tariff basis: {tariff_badge_note}. "
                "Excludes time-of-use interval simulation and mid-life hardware replacement CAPEX."
            )

        with tab_rfp:
            if _federal_benchmarks is None:
                st.info(
                    "Upload `grid_domain/federal_benchmarks.py` to enable live county BLS QCEW/PPI "
                    "cost indices, OpenEI/EIA commercial tariffs, NLR AFDC competition, and Census ACS context."
                )
            else:
                rfp_btn_col, rfp_note_col = st.columns([1.8, 2.2])
                with rfp_btn_col:
                    if st.button(
                        "Fetch Live Federal & Competitive Data",
                        key=f"dossier_fetch_live_rfp_{site_widget_key}",
                        width="stretch",
                        help="Queries Census Geocoder, BLS QCEW/PPI, OpenEI URDB v8 / EIA v2, NLR AFDC v1 (Active + Planned DCFC), and Census ACS 5-Year.",
                    ):
                        with st.spinner(
                            "Querying federal cost, tariff, AFDC pipeline, and Census ACS APIs..."
                        ):
                            baseline_fin_for_intel = {
                                "hardware_cost": float(capex.hardware_cost),
                                "civil_cost": float(capex.civil_cost),
                                "make_ready_cost": float(capex.make_ready_cost),
                                "gross_capex": float(capex.gross_capex),
                                "section_30c_credit": calculate_national_section_30c_credit(
                                    gross_capex=capex.gross_capex,
                                    ports=int(ports),
                                    pwa_met=bool(pwa_met),
                                    is_j40_dac=eligible_for_30c,
                                    apply_credit=bool(apply_30c),
                                ),
                                "net_capex": float(capex.gross_capex),
                                "ports": int(ports),
                                "pwa_met": bool(pwa_met),
                            }
                            live_intel = _federal_benchmarks.evaluate_site_federal_intelligence(
                                rfp_lookup_site,
                                financials=baseline_fin_for_intel,
                                allow_live_api=True,
                                session=_get_federal_http_session(),
                            )
                            site_rfp_cache[site_widget_key] = live_intel
                        st.rerun()
                with rfp_note_col:
                    st.caption(
                        "Zero synthetic data: every value below traces directly to an official "
                        "BLS, DOE/OpenEI, EIA, NLR AFDC, or U.S. Census endpoint."
                    )

                if active_rfp_intel is not None:
                    base_fin_for_delta = {
                        "hardware_cost": float(capex.hardware_cost),
                        "civil_cost": float(capex.civil_cost),
                        "make_ready_cost": float(capex.make_ready_cost),
                        "gross_capex": float(capex.gross_capex),
                        "section_30c_credit": calculate_national_section_30c_credit(
                            gross_capex=capex.gross_capex,
                            ports=int(ports),
                            pwa_met=bool(pwa_met),
                            is_j40_dac=eligible_for_30c,
                            apply_credit=bool(apply_30c),
                        ),
                        "net_capex": float(capex.gross_capex),
                        "ports": int(ports),
                        "pwa_met": bool(pwa_met),
                    }
                    adj_summary = _federal_benchmarks.compute_adjusted_capex_breakdown(
                        base_fin_for_delta, active_rfp_intel.cost_index
                    )
                    ci = active_rfp_intel.cost_index
                    tf = active_rfp_intel.tariff
                    cp = active_rfp_intel.competition
                    dm = active_rfp_intel.demographics

                    r1, r2, r3 = st.columns(3)
                    r1.metric(
                        "QCEW Elec. Wage Ratio",
                        f"{ci.electrical_wage_ratio:.2f}x"
                        if ci.electrical_wage_ratio is not None
                        else "Unverified",
                        delta=f"{ci.resolution_level} ({ci.qcew_period})"
                        if ci.qcew_period
                        else "Fetch live",
                        delta_color="off",
                    )
                    r2.metric(
                        "PPI-Adj. Gross CAPEX",
                        f"${round(adj_summary.adjusted_gross_capex):,}"
                        if (adj_summary and adj_summary.applied)
                        else "Unadjusted",
                        delta=f"{adj_summary.capex_delta_pct:+.1f}% vs base"
                        if (adj_summary and adj_summary.applied)
                        else "Baseline",
                        delta_color="off",
                    )
                    r3.metric(
                        "Verified Energy Rate",
                        f"${tf.energy_rate_kwh:.4f}/kWh"
                        if tf.energy_rate_kwh is not None
                        else "ISO Preset",
                        delta=f"+${tf.demand_charge_kw:.2f}/kW"
                        if tf.demand_charge_kw is not None
                        else tf.source,
                        delta_color="off",
                    )

                    if cp.status == "VERIFIED":
                        c1, c2, c3 = st.columns(3)
                        c1.metric(
                            "Active DCFC (5/15/25 mi)",
                            f"{cp.active_dcfc_ports_5mi} / {cp.active_dcfc_ports_15mi} / {cp.active_dcfc_ports_25mi}",
                            delta="Public DCFC ports",
                            delta_color="off",
                        )
                        c2.metric(
                            "Planned Pipeline (15/25 mi)",
                            f"{cp.planned_stations_15mi} / {cp.planned_stations_25mi} stn",
                            delta=f"{cp.temp_unavailable_stations_25mi} offline (25 mi)",
                            delta_color="off",
                        )
                        c3.metric(
                            "Market HHI / Open-Net",
                            f"{cp.network_hhi:.0f}" if cp.network_hhi is not None else "0",
                            delta=(
                                f"{cp.open_network_port_share_pct:.0f}% open · Top: {cp.top_network_name}"
                                if cp.open_network_port_share_pct is not None
                                else "No active hubs"
                            ),
                            delta_color="off",
                        )

                    if dm.status == "VERIFIED":
                        d_parts = []
                        if dm.population is not None:
                            d_parts.append(f"Population `{dm.population:,}`")
                        if dm.median_household_income is not None:
                            d_parts.append(f"Median Income `${dm.median_household_income:,.0f}`")
                        if dm.multi_unit_10plus_share_pct is not None:
                            d_parts.append(
                                f"10+ Unit Multi-Family `{dm.multi_unit_10plus_share_pct:.1f}%`"
                            )
                        if dm.drove_alone_commute_share_pct is not None:
                            d_parts.append(
                                f"Drove-Alone Commute `{dm.drove_alone_commute_share_pct:.1f}%`"
                            )
                        st.markdown(
                            f"**County Demand Profile ({dm.county_name}, ACS {dm.acs_year} 5-Yr):** "
                            + " · ".join(d_parts)
                        )

                    if active_rfp_intel.justification_bullets:
                        st.markdown("**Traceable RFP Justification Points**")
                        for bullet in active_rfp_intel.justification_bullets:
                            st.markdown(f"- {bullet}")

                    prov_rows = [
                        {
                            "Domain": p.domain,
                            "Agency": p.agency,
                            "Dataset / Series": p.dataset,
                            "Identifier": p.identifier,
                            "Vintage": p.vintage,
                            "Status": p.status,
                        }
                        for p in active_rfp_intel.provenance
                    ]
                    prov_df = pd.DataFrame(prov_rows)
                    with st.expander("Data Provenance & Audit Trail", expanded=False):
                        st.dataframe(prov_df, width="stretch", hide_index=True)
                        render_accessible_table(
                            prov_df,
                            caption="Site Dossier Data Provenance and Audit Trail",
                            region_label="Site Dossier Data Provenance and Audit Trail Table",
                            key_prefix="dossier_prov_a11y_table",
                        )

        # Populate compact preview strip in Tab 1 with live payback & DCF metrics
        preview_placeholder.markdown(
            f"**NPV ({int(horizon_years)}Y):** `{npv_str}` · **IRR:** `{irr_str}` · "
            f"**Simple Payback:** `{payback_str}` · **5-Year ROI:** `{roi_5yr_str}` "
            f"· **Blended Utility:** `{effective_utility_str}`"
        )

        # Persist portfolio-level dossier assumptions for shortlist/comparison exports;
        # leave site-specific tariff and utilization fields unset so each site retains
        # its own regional ISO defaults in multi-site exports and comparisons.
        st.session_state[ACTIVE_DOSSIER_ASSUMPTIONS_STATE_KEY] = {
            "ports": int(ports),
            "power_kw": int(kw_val),
            "architecture": str(arch),
            "apply_30c": bool(apply_30c),
            "pwa_met": bool(pwa_met),
            "monthly_om_per_port": float(monthly_om),
            "utilization_pct": None,
            "retail_price_kwh": None,
            "utility_cost_kwh": None,
            "demand_charge_kw_mo": None,
            "peak_coincidence_pct": None,
            "apply_county_cost_index": bool(apply_county_cost),
            "discount_rate_pct": float(discount_rate_pct),
            "analysis_horizon_years": int(horizon_years),
            "year1_ramp_pct": float(year1_ramp_pct),
        }

        brief_site_payload = {
            **site,
            "site_title": site_title,
            "status": status_label,
            "nearest_charger": nearest_name,
            "dist_miles": dist_miles,
            "trans_dist_miles": trans_dist_miles,
            "real_grid_stress": stress_score,
            "source_lat": s_lat,
            "source_lon": s_lon,
            "site_iso_code": iso_code,
            "site_iso_name": iso_name,
            "site_load_display": load_display,
            "tract_geoid": tract_geoid,
            "j40_status": j40_status,
            "section_30c_status": section_30c_status,
            "is_j40_dac": is_j40_dac,
            "is_30c_eligible": is_30c_eligible,
        }
        brief_financials_payload = {
            "gross_capex": round(eff_gross_capex, 2),
            "section_30c_credit": round(float(tax_credit), 2),
            "net_capex": round(float(net_capex), 2),
            "annual_noi": round(float(payback["annual_noi"]), 2),
            "simple_payback_years": (
                round(float(payback["simple_payback_years"]), 2)
                if payback["is_viable"] and payback["simple_payback_years"] is not None
                else None
            ),
            "five_year_roi_pct": (
                round(float(payback["five_year_roi_pct"]), 1)
                if payback["five_year_roi_pct"] is not None
                else None
            ),
            "npv": round(float(dcf["npv"]), 2),
            "irr_pct": round(float(dcf["irr_pct"]), 1) if dcf["irr_pct"] is not None else None,
            "discounted_payback_years": (
                round(float(dcf["discounted_payback_years"]), 2)
                if dcf["discounted_payback_years"] is not None
                else None
            ),
            "breakeven_utilization_pct": (
                round(float(dcf["breakeven_utilization_pct"]), 1)
                if dcf["breakeven_utilization_pct"] is not None
                else None
            ),
            "is_dcf_viable": bool(dcf["is_dcf_viable"]),
            "discount_rate_pct": float(discount_rate_pct),
            "analysis_horizon_years": int(horizon_years),
            "year1_ramp_pct": float(year1_ramp_pct),
            "dcf_schedule": dcf["schedule"],
            "sensitivity_matrix": sensitivity_matrix,
            "total_mw": capex.total_mw,
            "civil_cost": round(eff_civil_cost, 2),
            "make_ready_cost": round(eff_make_ready_cost, 2),
            "make_ready_multiplier": capex.make_ready_multiplier,
            "hardware_cost": round(eff_hardware_cost, 2),
            "annual_kwh": round(float(payback["annual_kwh"]), 2),
            "annual_revenue": round(float(payback["annual_revenue"]), 2),
            "annual_energy_cost": round(float(payback["annual_energy_cost"]), 2),
            "annual_demand_cost": round(float(payback["annual_demand_cost"]), 2),
            "annual_om_cost": round(float(payback["annual_om_cost"]), 2),
            "annual_operating_cost": round(float(payback["annual_operating_cost"]), 2),
            "five_year_net_profit": round(float(payback["five_year_net_profit"]), 2),
            "is_viable": bool(payback["is_viable"]),
            "ports": int(ports),
            "power_kw": int(kw_val),
            "architecture": str(arch),
            "utilization_pct": float(util_pct),
            "retail_price_kwh": float(retail_price),
            "utility_cost_kwh": float(utility_cost),
            "demand_charge_kw_mo": float(demand_charge),
            "peak_coincidence_pct": float(peak_coincidence),
            "monthly_om_per_port": float(monthly_om),
            "pwa_met": bool(pwa_met),
            "apply_30c": bool(apply_30c),
            "eligible_for_30c": eligible_for_30c,
            "iso_code": iso_code,
        }

        safe_slug = "".join(ch.lower() if ch.isalnum() else "_" for ch in site_title).strip("_")
        safe_slug = "_".join(part for part in safe_slug.split("_") if part)[:48] or "candidate_site"

        def _build_site_brief_html_bytes() -> bytes:
            try:
                html_str = render_site_brief_html(
                    brief_site_payload,
                    brief_financials_payload,
                    rfp_intel=active_rfp_intel,
                )
            except TypeError:
                html_str = render_site_brief_html(
                    brief_site_payload,
                    brief_financials_payload,
                )
            return html_str.encode("utf-8")

        st.markdown("---")
        st.download_button(
            "Export Site Brief (HTML)",
            data=_build_site_brief_html_bytes,
            file_name=f"site_brief_{safe_slug}.html",
            mime="text/html",
            on_click="ignore",
            width="stretch",
            key=f"dossier_export_site_brief_html_{site_widget_key}",
            help="Download a self-contained, print-ready HTML financial, telemetry & federal RFP brief (Print to PDF in any browser).",
        )


def _render_eia_rates_cache_tool() -> None:
    """Render 1-click 51-state EIA commercial electricity rate exporter for data/ artifacts."""
    if _federal_benchmarks is None:
        return
    fetch_all_fn = getattr(_federal_benchmarks, "fetch_all_state_commercial_rates", None)
    if not callable(fetch_all_fn):
        return

    import json as _json

    _, cached_rates, _meta = _federal_benchmarks.load_local_federal_artifacts()
    session_payload = st.session_state.get("eia_51_state_export_payload")
    if isinstance(session_payload, dict) and session_payload.get("states"):
        active_states = session_payload["states"]
    else:
        active_states = cached_rates

    state_count = len(active_states) if isinstance(active_states, dict) else 0
    badge_txt = f"{state_count}/51 states cached"

    with st.expander(
        f"Federal Benchmark Cache Tools — 51-State EIA Commercial Rates ({badge_txt})",
        expanded=False,
    ):
        st.caption(
            "Pulls latest monthly commercial electricity prices for all 50 U.S. states + DC "
            "directly from EIA (Form EIA-826/861M), activates them immediately in this session, "
            "and generates upload-ready JSON files for `data/` on GitHub."
        )
        btn_col, status_col = st.columns([1.8, 2.2])
        with btn_col:
            if st.button(
                "Fetch 51-State EIA Rates Now",
                key="dossier_fetch_all_51_eia_btn",
                width="stretch",
                type="primary",
            ):
                with st.spinner(
                    "Fetching latest monthly EIA commercial electricity prices for 51 states..."
                ):
                    payload, err_msg = fetch_all_fn()
                if payload.get("states"):
                    st.session_state["eia_51_state_export_payload"] = payload
                    st.session_state["eia_51_state_export_error"] = ""
                    inject_fn = getattr(_federal_benchmarks, "inject_runtime_state_rates", None)
                    if callable(inject_fn):
                        inject_fn(payload)
                    st.rerun()
                else:
                    st.session_state["eia_51_state_export_error"] = (
                        err_msg or "Unable to fetch 51-state EIA commercial rates from this server."
                    )

        err_notice = st.session_state.get("eia_51_state_export_error")
        with status_col:
            if err_notice:
                st.warning(f"⚠️ {err_notice}")
            elif state_count >= 45:
                sample_period = next(
                    (
                        str(v.get("period", ""))
                        for v in active_states.values()
                        if isinstance(v, dict) and v.get("period")
                    ),
                    "Latest",
                )
                st.success(f"✅ {state_count} states loaded (period: `{sample_period}`).")
            else:
                st.info(
                    "Click **Fetch 51-State EIA Rates Now** to build `data/state_commercial_rates.json`."
                )

        if isinstance(session_payload, dict) and session_payload.get("states"):
            rates_bytes = (_json.dumps(session_payload, indent=2) + "\n").encode("utf-8")
            build_meta_fn = getattr(_federal_benchmarks, "build_updated_metadata_payload", None)
            meta_obj = (
                build_meta_fn(session_payload)
                if callable(build_meta_fn)
                else {"eia_state_count": len(session_payload["states"])}
            )
            meta_bytes = (_json.dumps(meta_obj, indent=2) + "\n").encode("utf-8")

            dl1, dl2 = st.columns(2)
            with dl1:
                st.download_button(
                    f"Download state_commercial_rates.json ({len(session_payload['states'])} states)",
                    data=rates_bytes,
                    file_name="state_commercial_rates.json",
                    mime="application/json",
                    on_click="ignore",
                    width="stretch",
                    key="dossier_download_51_eia_rates_json",
                )
            with dl2:
                st.download_button(
                    "Download federal_cost_metadata.json",
                    data=meta_bytes,
                    file_name="federal_cost_metadata.json",
                    mime="application/json",
                    on_click="ignore",
                    width="stretch",
                    key="dossier_download_updated_meta_json",
                )

            preview_rows = [
                {
                    "State": v.get("state_abbr", k),
                    "Name": v.get("state_name", k),
                    "Period": v.get("period", ""),
                    "Cents/kWh": v.get("price_cents_kwh"),
                    "$/kWh": v.get("price_usd_kwh"),
                }
                for k, v in sorted(session_payload["states"].items())
                if isinstance(v, dict)
            ]
            if preview_rows:
                preview_df = pd.DataFrame(preview_rows)
                st.dataframe(preview_df, width="stretch", hide_index=True, height=220)
                render_accessible_table(
                    preview_df,
                    caption="EIA 51-State Commercial Electricity Rates Preview",
                    region_label="EIA 51-State Commercial Electricity Rates Table",
                    key_prefix="dossier_eia_rates_a11y_table",
                )


def render_site_dossier(
    selected_site: dict[str, Any] | None,
    site_type: str | None,
    *,
    focus_point: tuple[float, float] | None = None,
    tract_table_available: bool = False,
    live_lookup_enabled: bool = False,
    verify_tract_fn: Callable[[float, float, bool], Any] | None = None,
    format_j40_fn: Callable[[Any], str] | None = None,
    format_30c_fn: Callable[[Any], str] | None = None,
    iso_loads: dict[str, tuple[float, bool, str]] | None = None,
    load_fetcher: Callable[[str], tuple[float, bool, str]] | None = None,
    ranked_df: pd.DataFrame | None = None,
    chargers_df: pd.DataFrame | None = None,
    on_zoom_to_point: Callable[[float, float], None] | None = None,
    on_reset_view: Callable[[], None] | None = None,
    capex_live: Any = None,
    live_channels: Any = None,
) -> None:
    """Render the Site Due Diligence Dossier for candidates, active hubs, or hexagon bins."""
    if selected_site is None or site_type is None:
        st.info(
            "👆 Click a map marker, hexagon bin, shortlist row, or choose a site from the "
            "keyboard selector above to load the full Site Due Diligence Dossier."
        )
        _render_eia_rates_cache_tool()
        return

    if site_type == "hexagon":
        _render_hexagon_dossier(
            selected_site,
            focus_point=focus_point,
            on_zoom_to_point=on_zoom_to_point,
            on_reset_view=on_reset_view,
        )
    elif site_type == "charger":
        _render_active_hub_dossier(
            selected_site,
            focus_point=focus_point,
            iso_loads=iso_loads,
            load_fetcher=load_fetcher,
            chargers_df=chargers_df,
            on_zoom_to_point=on_zoom_to_point,
            on_reset_view=on_reset_view,
        )
    else:
        _render_candidate_dossier(
            selected_site,
            focus_point=focus_point,
            tract_table_available=tract_table_available,
            live_lookup_enabled=live_lookup_enabled,
            verify_tract_fn=verify_tract_fn,
            format_j40_fn=format_j40_fn,
            format_30c_fn=format_30c_fn,
            iso_loads=iso_loads,
            load_fetcher=load_fetcher,
            ranked_df=ranked_df,
            on_zoom_to_point=on_zoom_to_point,
            on_reset_view=on_reset_view,
            capex_live=capex_live,
            live_channels=live_channels,
        )

    _render_eia_rates_cache_tool()
