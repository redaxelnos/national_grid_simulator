"""Site dossier, CAPEX & payback estimator, and ranked shortlist export views."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd
import streamlit as st

from a11y_helpers import render_heading
from grid_domain import (
    ARCHITECTURES,
    POWER_OPTIONS,
    calculate_capex,
    get_or_fetch_iso_load,
)
from shortlist_utils import (
    DEFAULT_WEIGHTS,
    compute_suitability_scores,
    export_shortlist_csv,
    export_shortlist_geojson,
)
from simulator.data_access import (
    DEFAULT_MONTHLY_OM_PER_PORT,
    calculate_national_section_30c_credit,
    calculate_payback_metrics,
    estimate_national_site_defaults,
    format_load_display,
    format_miles,
    format_ports_display,
    get_iso_for_point,
    normalize_text_field,
    verify_site_tract,
)
from tract_lookup import format_30c_status, format_j40_status


def parse_map_selection(selection_event: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Extract a clicked candidate site or active charger hub from a PyDeck selection event."""
    if selection_event is None:
        return None, None
    selection = (
        selection_event.get("selection")
        if isinstance(selection_event, dict)
        else getattr(selection_event, "selection", None)
    )
    if not isinstance(selection, dict):
        return None, None

    objects = selection.get("objects")
    if not isinstance(objects, dict):
        return None, None

    candidate_hits = objects.get("candidate_sites") or []
    if candidate_hits:
        return candidate_hits[0], "candidate"

    charger_hits = objects.get("charger_core") or []
    if charger_hits:
        return charger_hits[0], "charger"

    hexagon_hits = objects.get("all_points_hexagon") or []
    if hexagon_hits:
        return hexagon_hits[0], "hexagon"

    return None, None


def render_site_dossier(
    clicked_site: dict[str, Any] | None,
    clicked_type: str | None,
    iso_loads: dict[str, tuple[float, bool, str]],
    live_lookup_enabled: bool,
    load_fetcher: Callable[[str], tuple[float, bool, str]],
    capex_live_region=None,
) -> None:
    """Render the interactive site dossier and Dynamic CAPEX & Payback Calculator."""
    render_heading("Site Dossier & Economics", level=2, emoji="📋")

    if not clicked_site or not clicked_type:
        st.info(
            "Select any candidate pillar, hexagon bin, or active EV hub on the 3D map (or use the "
            "**Keyboard Site Inspector** above) to open its site dossier and CAPEX estimator."
        )
        return

    focus_point = st.session_state.get("lod_focus_point")
    if clicked_type == "hexagon":
        pos = clicked_site.get("position") or [0.0, 0.0]
        h_lon, h_lat = float(pos[0]), float(pos[1])
        h_count = len(clicked_site.get("points") or [])
        z_col1, z_col2 = st.columns([1, 4])
        with z_col1:
            if st.button("🔎 Zoom to Bin", key="dossier_zoom_bin_btn", use_container_width=True):
                st.session_state["lod_focus_point"] = (h_lat, h_lon)
                st.rerun()
        with z_col2:
            if focus_point and st.button("🌐 Reset ISO View", key="dossier_reset_iso_bin_btn"):
                st.session_state.pop("lod_focus_point", None)
                st.rerun()
        render_heading(f"Aggregated Hexagon Bin ({h_count:,} points)", level=3, emoji="⬡")
        st.markdown(
            f"**Center:** `{h_lat:.5f}, {h_lon:.5f}` · Click **Zoom to Bin** to switch to "
            "individual clickable stations and local arcs."
        )
        return

    focus_lat = float(clicked_site.get("source_lat", clicked_site.get("lat", 0.0)))
    focus_lon = float(clicked_site.get("source_lon", clicked_site.get("lon", 0.0)))
    z_col1, z_col2 = st.columns([1, 4])
    with z_col1:
        if st.button("🔎 Zoom to Detail", key="dossier_zoom_detail_btn", use_container_width=True):
            st.session_state["lod_focus_point"] = (focus_lat, focus_lon)
            st.rerun()
    with z_col2:
        if focus_point and st.button("🌐 Reset ISO View", key="dossier_reset_iso_btn"):
            st.session_state.pop("lod_focus_point", None)
            st.rerun()

    if clicked_type == "charger":
        station_name = normalize_text_field(
            clicked_site.get("site_title") or clicked_site.get("station_name"),
            default="Active EV Hub",
        )
        ev_network = normalize_text_field(clicked_site.get("ev_network"), default="Unknown")
        ports_str = format_ports_display(clicked_site.get("ports"))
        lon = float(clicked_site.get("lon", 0.0))
        lat = float(clicked_site.get("lat", 0.0))
        iso_code, iso_name = get_iso_for_point(lon, lat)[0]
        load_pct, is_live, _ = get_or_fetch_iso_load(iso_loads, iso_code, load_fetcher)

        render_heading(f"Active EV Hub: {station_name}", level=3, emoji="⚡")
        st.markdown(
            f"- **Operational Status:** Verified active load profile\n"
            f"- **Charging Network:** `{ev_network}`\n"
            f"- **Fast-Charging Ports:** `{ports_str}`\n"
            f"- **Governing Balancing Authority:** {iso_name} (`{iso_code}`)\n"
            f"- **Regional Grid Load:** {format_load_display(load_pct, is_live, iso_code)}"
        )
        return

    site_title = normalize_text_field(
        clicked_site.get("site_title") or clicked_site.get("site_name"),
        default="Candidate Retrofit Site",
    )
    source_lon = float(clicked_site.get("source_lon", 0.0))
    source_lat = float(clicked_site.get("source_lat", 0.0))
    iso_code = clicked_site.get("site_iso_code")
    iso_name = clicked_site.get("site_iso_name")
    if not iso_code or not iso_name:
        iso_code, iso_name = get_iso_for_point(source_lon, source_lat)[0]

    load_pct, is_live, _ = get_or_fetch_iso_load(iso_loads, iso_code, load_fetcher)
    dist_miles = clicked_site.get("dist_miles", 2.0)
    trans_dist_miles = clicked_site.get("trans_dist_miles", 1.0)
    stress_score = float(clicked_site.get("real_grid_stress", 50.0))
    is_j40_dac = bool(clicked_site.get("is_j40_dac", False))
    j40_status = clicked_site.get("j40_status", "Unverified")
    section_30c_status = clicked_site.get("section_30c_status", "Unverified")

    if live_lookup_enabled and not is_j40_dac and "Unverified" in str(j40_status):
        tract_res = verify_site_tract(source_lat, source_lon, enabled=True)
        if tract_res.verified:
            is_j40_dac = bool(tract_res.is_j40_dac)
            j40_status = format_j40_status(tract_res)
            section_30c_status = format_30c_status(tract_res)

    nearest_name = normalize_text_field(
        clicked_site.get("nearest_charger"), default="Unknown Charger"
    )
    t_lat = clicked_site.get("target_lat")
    t_lon = clicked_site.get("target_lon")

    render_heading(f"Candidate Retrofit Site: {site_title}", level=3, emoji="⛽")
    st.markdown(
        f"- **Classification:** {clicked_site.get('status', 'Candidate Site')}\n"
        f"- **Governing Balancing Authority:** {iso_name} (`{iso_code}`)\n"
        f"- **Regional Grid Load:** {format_load_display(load_pct, is_live, iso_code)}\n"
        f"- **Nearest Fast Charger:** `{nearest_name}` ({format_miles(dist_miles)} miles)\n"
        f"- **Distance to Transmission Corridor:** {format_miles(trans_dist_miles)} miles\n"
        f"- **Justice40 DAC Status:** {j40_status}\n"
        f"- **Section 30C Eligibility:** {section_30c_status}"
    )
    if t_lat is not None and t_lon is not None and pd.notna(t_lat) and pd.notna(t_lon):
        st.caption(f"Arc target sanity check: `{float(t_lat):.5f}, {float(t_lon):.5f}`")

    st.markdown("#### 💰 Dynamic CAPEX & Payback Calculator")
    defaults = estimate_national_site_defaults(dist_miles=dist_miles, iso_code=iso_code)
    site_key_slug = f"{iso_code}_{round(source_lat, 4)}_{round(source_lon, 4)}"

    col1, col2, col3 = st.columns(3)
    with col1:
        ports = int(
            st.number_input(
                "DC Fast-Charging Ports",
                min_value=2,
                max_value=24,
                value=4,
                step=2,
                key=f"capex_ports_{site_key_slug}",
            )
        )
        power_choice = st.selectbox(
            "Charger Power Tier (kW)",
            POWER_OPTIONS,
            index=0,
            key=f"capex_power_{site_key_slug}",
        )
        power_kw = int(str(power_choice).lower().replace("kw", "").strip())
    with col2:
        architecture = st.selectbox(
            "Infrastructure Architecture",
            list(ARCHITECTURES),
            index=0,
            key=f"capex_arch_{site_key_slug}",
        )
        pwa_met = st.checkbox(
            "Prevailing Wage & Apprenticeship (30% 30C)",
            value=True,
            key=f"capex_pwa_{site_key_slug}",
        )
        apply_30c = st.checkbox(
            "Apply Section 30C Tax Credit Estimate",
            value=is_j40_dac,
            key=f"capex_apply_30c_{site_key_slug}",
        )
    with col3:
        utilization_pct = float(
            st.number_input(
                "Expected Utilization (%)",
                min_value=1.0,
                max_value=80.0,
                value=float(defaults["utilization_pct"]),
                step=1.0,
                key=f"capex_util_{site_key_slug}",
            )
        )
        utility_cost_kwh = float(
            st.number_input(
                f"Blended Utility Cost ({iso_code}, $/kWh)",
                min_value=0.05,
                max_value=1.00,
                value=float(defaults["utility_rate_kwh"]),
                step=0.01,
                format="%.2f",
                key=f"capex_util_rate_{site_key_slug}",
            )
        )
        retail_price_kwh = float(
            st.number_input(
                "Retail Price ($/kWh)",
                min_value=0.05,
                max_value=1.50,
                value=float(defaults["retail_price_kwh"]),
                step=0.01,
                format="%.2f",
                key=f"capex_retail_{site_key_slug}",
            )
        )

    capex_res = calculate_capex(
        ports=ports,
        power_kw=power_kw,
        stress_score=stress_score,
        architecture=architecture,
        pwa_met=pwa_met,
        is_30c_eligible=is_j40_dac and apply_30c,
    )
    credit_est = calculate_national_section_30c_credit(
        gross_capex=capex_res.gross_capex,
        ports=ports,
        pwa_met=pwa_met,
        is_j40_dac=is_j40_dac,
        apply_credit=apply_30c,
    )
    net_capex = max(0.0, capex_res.gross_capex - credit_est)

    payback = calculate_payback_metrics(
        ports=ports,
        power_kw=float(power_kw),
        net_capex=net_capex,
        utilization_pct=utilization_pct,
        retail_price_kwh=retail_price_kwh,
        utility_cost_kwh=utility_cost_kwh,
        monthly_om_per_port=DEFAULT_MONTHLY_OM_PER_PORT,
    )

    payback_text = (
        f"{payback['simple_payback_years']:.1f} years"
        if payback["is_viable"] and payback["simple_payback_years"] is not None
        else "Not viable (negative or zero annual NOI)"
    )
    roi_text = (
        f"{payback['five_year_roi_pct']:.1f}%"
        if payback["five_year_roi_pct"] is not None
        else "N/A"
    )

    st.markdown(
        f"- **Gross Project CAPEX (Est.):** `${capex_res.gross_capex:,.0f}`\n"
        f"- **Section 30C Credit (Planning Estimate):** `${credit_est:,.0f}`\n"
        f"- **Net Project CAPEX (Est.):** `${net_capex:,.0f}`\n"
        f"- **Annual Energy Dispensed:** `{payback['annual_kwh']:,.0f} kWh`\n"
        f"- **Gross Annual Revenue:** `${payback['annual_revenue']:,.0f}`\n"
        f"- **Annual Utility & O&M Costs:** `${payback['annual_operating_cost']:,.0f}`\n"
        f"- **Annual Net Operating Income (NOI):** `${payback['annual_noi']:,.0f}`\n"
        f"- **Simple Payback Period:** {payback_text}\n"
        f"- **5-Year Cumulative ROI:** {roi_text}"
    )

    if not payback["is_viable"]:
        st.warning(
            "Not viable at current retail/utility tariff assumptions: annual operating costs "
            "meet or exceed gross revenue."
        )

    if capex_live_region is not None:
        capex_live_region.announce(
            f"Updated CAPEX estimate for {site_title}: net CAPEX ${net_capex:,.0f}, "
            f"simple payback {payback_text}."
        )


def render_shortlist_panel(candidates_df: pd.DataFrame) -> dict[str, Any] | None:
    """Render ranked shortlist dataframe with row selection and CSV/GeoJSON downloads."""
    if candidates_df is None or candidates_df.empty:
        return None

    render_heading("Ranked Candidate Shortlist & Export", level=2, emoji="📥")
    ranked_df = compute_suitability_scores(candidates_df, DEFAULT_WEIGHTS)

    display_cols = [
        c
        for c in (
            "site_title",
            "suitability_score",
            "status",
            "site_iso_code",
            "dist_miles",
            "trans_dist_miles",
            "real_grid_stress",
        )
        if c in ranked_df.columns
    ]

    table_event = st.dataframe(
        ranked_df[display_cols],
        use_container_width=True,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key="shortlist_dataframe",
    )

    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        st.download_button(
            "Download Ranked Shortlist (CSV)",
            data=export_shortlist_csv(ranked_df),
            file_name="national_grid_shortlist.csv",
            mime="text/csv",
            use_container_width=True,
            key="download_shortlist_csv",
        )
    with dl_col2:
        st.download_button(
            "Download Ranked Shortlist (GeoJSON)",
            data=export_shortlist_geojson(ranked_df),
            file_name="national_grid_shortlist.geojson",
            mime="application/geo+json",
            use_container_width=True,
            key="download_shortlist_geojson",
        )

    selection = (
        table_event.get("selection")
        if isinstance(table_event, dict)
        else getattr(table_event, "selection", None)
    )
    if isinstance(selection, dict):
        selected_rows = selection.get("rows") or []
        if selected_rows:
            row_idx = int(selected_rows[0])
            if 0 <= row_idx < len(ranked_df):
                return ranked_df.iloc[row_idx].to_dict()
    return None
