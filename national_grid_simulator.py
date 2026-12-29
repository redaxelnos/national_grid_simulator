"""Nationwide EV Grid Command & Corridor Reach Simulator entrypoint."""

from __future__ import annotations

import streamlit as st

from a11y_helpers import (
    inject_a11y_styles,
    mount_live_region,
    render_heading,
    render_semantic_list,
)
from grid_domain import (
    CONTROL_SELECT_REGION,
    ISO_FOOTPRINTS,
    KPI_AVG_CHARGER_DISTANCE,
    KPI_AVG_STRESS_INDEX,
    SHARED_METHODOLOGY_SECTIONS,
    get_or_fetch_iso_load,
)
from simulator.data_access import (
    CANDIDATES_QUERY,
    CHARGERS_QUERY,
    CONUS_BOUNDS,
    DB_STATEMENT_TIMEOUT_MS,
    DEFAULT_MONTHLY_OM_PER_PORT,
    DEFAULT_NATIONAL_UTILITY_RATE_KWH,
    DEFAULT_RETAIL_PRICE_KWH,
    DEFAULT_TOP_N_ARCS,
    FULL_ISO_CANDIDATE_CAP,
    FULL_ISO_CHARGER_CAP,
    FULL_ISO_TRANSMISSION_CAP,
    GENERIC_DB_ERROR_MESSAGE,
    HOURS_PER_YEAR,
    ISO_COMMERCIAL_RATE_PRESETS,
    LOD_CANDIDATE_RENDER_CAP,
    LOD_CHARGER_RENDER_CAP,
    LOD_TRANSMISSION_RENDER_CAP,
    MAX_ARC_SPAN_MILES,
    MAX_CANDIDATE_ROWS,
    MAX_CHARGER_ROWS,
    MAX_CUSTOM_POLYGON_AREA_DEG2,
    MAX_CUSTOM_POLYGON_VERTICES,
    MAX_FORCED_ARCS,
    MAX_HALO_CHARGERS,
    MAX_SAFE_ARCS,
    MAX_TRANSMISSION_ROWS,
    MAX_UTILIZATION_PCT,
    MIN_UTILIZATION_PCT,
    NOMINATIM_HEADERS,
    NOMINATIM_SEARCH_URL,
    SPATIAL_CACHE_MAX_ENTRIES,
    SPATIAL_CACHE_TTL,
    TRANSMISSION_QUERY,
    DataEnvelope,
    DataStatus,
    _get_eia_http_session,
    _get_secret,
    _get_secret_with_source,
    _redact_api_error,
    _validate_geojson_coordinates,
    cached_fetch_tract_geoid,
    calculate_national_section_30c_credit,
    calculate_payback_metrics,
    canonicalize_polygon_geojson,
    enrich_active_chargers,
    enrich_candidate_sites,
    estimate_national_site_defaults,
    execute_postgis_queries,
    fetch_iso_full_dataset,
    fetch_real_time_grid_load,
    fetch_regional_sites,
    fetch_transmission_lines,
    format_load_display,
    format_miles,
    format_ports_display,
    geocode_location,
    get_db_connection,
    get_db_pool,
    get_iso_for_point,
    get_sqlalchemy_engine,
    get_tract_eligibility_table,
    normalize_ports_field,
    normalize_text_field,
    probe_eia_endpoint,
    reset_db_connection,
    validate_custom_polygon,
    verify_site_tract,
)
from simulator.map_rendering import (
    PDK_STYLE_MAP,
    RENDER_MODES,
    STYLE_MAP,
    build_pydeck_layers,
    build_viewport_deck_layers,
    compute_zoom_for_bounds,
    create_folium_map,
    get_tile_proxy_url,
    render_3d_telemetry_map,
    render_custom_boundary_selector,
)
from simulator.sidebar import (
    SidebarState,
    render_sidebar,
    render_sidebar_telemetry_status,
    reset_drawn_boundary,
    reset_drawn_boundary_state,
)
from simulator.site_dossier import (
    parse_map_selection,
    render_shortlist_panel,
    render_site_dossier,
)
from ui_theme import inject_accessible_theme

__all__ = [
    "CANDIDATES_QUERY",
    "CHARGERS_QUERY",
    "CONUS_BOUNDS",
    "DB_STATEMENT_TIMEOUT_MS",
    "DEFAULT_MONTHLY_OM_PER_PORT",
    "DEFAULT_NATIONAL_UTILITY_RATE_KWH",
    "DEFAULT_RETAIL_PRICE_KWH",
    "DEFAULT_TOP_N_ARCS",
    "FULL_ISO_CANDIDATE_CAP",
    "FULL_ISO_CHARGER_CAP",
    "FULL_ISO_TRANSMISSION_CAP",
    "GENERIC_DB_ERROR_MESSAGE",
    "HOURS_PER_YEAR",
    "ISO_COMMERCIAL_RATE_PRESETS",
    "ISO_FOOTPRINTS",
    "LOD_CANDIDATE_RENDER_CAP",
    "LOD_CHARGER_RENDER_CAP",
    "LOD_TRANSMISSION_RENDER_CAP",
    "MAX_ARC_SPAN_MILES",
    "MAX_CANDIDATE_ROWS",
    "MAX_CHARGER_ROWS",
    "MAX_CUSTOM_POLYGON_AREA_DEG2",
    "MAX_CUSTOM_POLYGON_VERTICES",
    "MAX_FORCED_ARCS",
    "MAX_HALO_CHARGERS",
    "MAX_SAFE_ARCS",
    "MAX_TRANSMISSION_ROWS",
    "MAX_UTILIZATION_PCT",
    "MIN_UTILIZATION_PCT",
    "NOMINATIM_HEADERS",
    "NOMINATIM_SEARCH_URL",
    "PDK_STYLE_MAP",
    "RENDER_MODES",
    "SPATIAL_CACHE_MAX_ENTRIES",
    "SPATIAL_CACHE_TTL",
    "STYLE_MAP",
    "TRANSMISSION_QUERY",
    "DataEnvelope",
    "DataStatus",
    "SidebarState",
    "_get_eia_http_session",
    "_get_secret",
    "_get_secret_with_source",
    "_redact_api_error",
    "_validate_geojson_coordinates",
    "build_pydeck_layers",
    "build_viewport_deck_layers",
    "cached_fetch_tract_geoid",
    "calculate_national_section_30c_credit",
    "calculate_payback_metrics",
    "canonicalize_polygon_geojson",
    "compute_zoom_for_bounds",
    "create_folium_map",
    "enrich_active_chargers",
    "enrich_candidate_sites",
    "estimate_national_site_defaults",
    "execute_postgis_queries",
    "fetch_iso_full_dataset",
    "fetch_real_time_grid_load",
    "fetch_regional_sites",
    "fetch_transmission_lines",
    "format_load_display",
    "format_miles",
    "format_ports_display",
    "geocode_location",
    "get_db_connection",
    "get_db_pool",
    "get_iso_for_point",
    "get_sqlalchemy_engine",
    "get_tile_proxy_url",
    "get_tract_eligibility_table",
    "normalize_ports_field",
    "normalize_text_field",
    "parse_map_selection",
    "probe_eia_endpoint",
    "render_app",
    "reset_db_connection",
    "reset_drawn_boundary",
    "reset_drawn_boundary_state",
    "validate_custom_polygon",
    "verify_site_tract",
]


def _clear_j40_filter() -> None:
    st.session_state["j40_filter"] = False


def render_app() -> None:
    """Render the Nationwide EV Grid Command & Corridor Reach Simulator."""
    st.set_page_config(layout="wide", page_title="National EV Grid Pro Terminal")

    inject_accessible_theme(include_iso_badge=True)
    inject_a11y_styles(theme="dark")

    render_heading(
        "Nationwide EV Grid Command & Corridor Reach Simulator",
        level=1,
        emoji="⚡",
    )

    alert_live_region = mount_live_region("national-alert-status", politeness="assertive")
    kpi_live_region = mount_live_region("national-kpi-status", politeness="polite")
    briefing_live_region = mount_live_region("national-briefing-status", politeness="polite")
    capex_live_region = mount_live_region("national-capex-status", politeness="polite")

    sidebar = render_sidebar()
    active_polygon = sidebar.active_polygon

    if sidebar.input_mode != CONTROL_SELECT_REGION:
        active_polygon, validation_error = render_custom_boundary_selector(
            basemap_style=sidebar.basemap_style,
            map_center=sidebar.map_center,
            map_zoom=sidebar.map_zoom,
        )
        if validation_error:
            msg = f"Invalid custom boundary: {validation_error}"
            alert_live_region.announce(msg)
            st.warning(msg)
            return
        if active_polygon is None:
            st.info(
                "Draw a closed polygon or rectangle on the map above—or apply coordinates in "
                "the Keyboard & Coordinate Boundary Input form—to query regional grid data."
            )
            return

    if sidebar.input_mode == CONTROL_SELECT_REGION and sidebar.selected_iso_info:
        region_governing_isos = [
            (sidebar.selected_iso_info["code"], sidebar.selected_iso_info["name"])
        ]
    else:
        centroid = active_polygon.centroid
        region_governing_isos = get_iso_for_point(centroid.x, centroid.y)

    primary_iso_code = region_governing_isos[0][0] if region_governing_isos else "MISO"
    iso_names_str = ", ".join(name for _, name in region_governing_isos)
    iso_loads: dict[str, tuple[float, bool, str]] = {}

    live_region_load, is_live_grid_load, load_source = render_sidebar_telemetry_status(
        region_governing_isos=region_governing_isos,
        iso_loads=iso_loads,
        load_fetcher=fetch_real_time_grid_load,
    )

    if not is_live_grid_load:
        st.warning(
            f"**EIA-930 Live Fetch Failed ({load_source}):** "
            f"using {live_region_load:.1f}% planning fallback for **{primary_iso_code}**. "
            'Set `EIA_DEBUG = "true"` in Secrets to inspect diagnostics.'
        )

    polygon_geojson = canonicalize_polygon_geojson(active_polygon)
    with st.spinner("Querying regional spatial grid data..."):
        envelope = execute_postgis_queries(
            polygon_geojson=polygon_geojson,
            include_transmission=sidebar.show_transmission,
            full_iso_mode=sidebar.full_iso_mode,
        )

    if envelope.status != DataStatus.LIVE:
        if envelope.message == "MISSING_DATABASE_URL":
            alert_live_region.announce(
                "Spatial database configuration required. Set DATABASE_URL in secrets or environment."
            )
            st.warning(
                "**Spatial Database Not Configured (Degraded Mode)**\n\n"
                "No `DATABASE_URL` secret was found in `.streamlit/secrets.toml` or environment "
                "variables. Sidebar controls remain active; configure `DATABASE_URL` to load "
                "live fuel stations, EV chargers, and transmission corridors."
            )
        else:
            alert_live_region.announce(envelope.message)
            st.error(envelope.message)

        if st.button("Retry Database Query", key="retry_postgis_query"):
            reset_db_connection()
            fetch_regional_sites.clear()
            fetch_transmission_lines.clear()
            st.rerun()
        return

    raw_df, raw_chargers_df, trans_df, truncated_layers = envelope.data
    if truncated_layers:
        st.warning(
            "Query results were truncated for responsiveness: " + ", ".join(truncated_layers) + "."
        )

    candidates_df, site_iso_loads, critical_kpi_label, critical_count = enrich_candidate_sites(
        raw_df,
        is_stress_mode=sidebar.is_stress_mode,
        load_fetcher=fetch_real_time_grid_load,
    )
    iso_loads.update(site_iso_loads)
    chargers_df = enrich_active_chargers(raw_chargers_df)

    if sidebar.j40_filter and not candidates_df.empty:
        candidates_df = candidates_df[candidates_df["is_j40_dac"]].copy()
        if candidates_df.empty:
            alert_live_region.announce("No candidate sites match the Justice40 DAC filter.")
            st.warning(
                "**No Candidate Sites Match the Justice40 DAC Filter**\n\n"
                "Clear the Justice40 filter to view all candidate retrofit sites in this region."
            )
            st.button(
                "Clear Justice40 Filter",
                key="clear_j40_filter_btn",
                on_click=_clear_j40_filter,
            )

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Selected Candidate Sites", f"{len(candidates_df):,}")
    with kpi2, st.container(key="critical_kpi_alert"):
        st.metric(critical_kpi_label, f"{critical_count:,}")
    kpi3.metric("Existing Active EV Hubs", f"{len(chargers_df):,}")

    if candidates_df.empty:
        kpi4.metric(
            KPI_AVG_STRESS_INDEX if sidebar.is_stress_mode else KPI_AVG_CHARGER_DISTANCE,
            "N/A",
        )
    elif sidebar.is_stress_mode:
        kpi4.metric(
            KPI_AVG_STRESS_INDEX,
            f"{candidates_df['real_grid_stress'].mean():.1f} / 100",
        )
    else:
        kpi4.metric(
            KPI_AVG_CHARGER_DISTANCE,
            f"{candidates_df['dist_miles'].mean():.2f} mi",
        )

    kpi_live_region.announce(
        f"{len(candidates_df)} candidate sites, {critical_count} priority sites, "
        f"and {len(chargers_df)} active EV hubs in {iso_names_str}."
    )
    briefing_live_region.announce(f"Viewing {sidebar.layer_focus} in {sidebar.visual_mode} mode.")

    context_key = (
        f"iso:{sidebar.selected_iso_key}"
        if sidebar.input_mode == CONTROL_SELECT_REGION and sidebar.selected_iso_key
        else f"custom:{hash(polygon_geojson)}"
    )

    selection_event, keyboard_selection = render_3d_telemetry_map(
        active_polygon=active_polygon,
        basemap_style=sidebar.basemap_style,
        is_stress_mode=sidebar.is_stress_mode,
        layer_focus=sidebar.layer_focus,
        show_transmission=sidebar.show_transmission,
        show_arcs=sidebar.show_arcs,
        trans_df=trans_df,
        candidates_df=candidates_df,
        chargers_df=chargers_df,
        iso_names_str=iso_names_str,
        context_key=context_key,
        render_mode=sidebar.render_mode,
        hex_radius_m=sidebar.hex_radius_m,
        hex_elevation_scale=sidebar.hex_elevation_scale,
        top_n_arcs=sidebar.top_n_arcs,
        uncapped_all_points=sidebar.uncapped_all_points,
        force_arcs=sidebar.force_arcs,
        camera_pitch=sidebar.camera_pitch,
        camera_bearing=sidebar.camera_bearing,
        focus_point=st.session_state.get("lod_focus_point"),
    )

    shortlist_selection = render_shortlist_panel(candidates_df)

    clicked_site, clicked_type = parse_map_selection(selection_event)
    if clicked_site is None and keyboard_selection is not None:
        clicked_type, clicked_site = keyboard_selection
    elif clicked_site is None and shortlist_selection is not None:
        clicked_site, clicked_type = shortlist_selection, "candidate"

    get_or_fetch_iso_load(iso_loads, primary_iso_code, fetch_real_time_grid_load)

    render_site_dossier(
        clicked_site=clicked_site,
        clicked_type=clicked_type,
        iso_loads=iso_loads,
        live_lookup_enabled=sidebar.live_lookup_enabled,
        load_fetcher=fetch_real_time_grid_load,
        capex_live_region=capex_live_region,
    )

    with st.expander("Methodology & Scoring Reference", expanded=False):
        for section_title, bullets in SHARED_METHODOLOGY_SECTIONS:
            render_heading(section_title, level=4)
            render_semantic_list(bullets)
        render_heading("EV Desert Pillars, Hubs & Impact Arcs", level=4)
        render_semantic_list(
            [
                "Default Bucketed LOD Columns keeps candidate pillars, active DCFC hubs, and "
                "top-N impact arcs distinct while preserving 100% of fetched ISO rows in the "
                "shortlist table and exports.",
                f"Arcs are filtered for finite non-zero endpoints within "
                f"{MAX_ARC_SPAN_MILES:.0f} mi and kept non-pickable so mobile taps hit pillars "
                "and hubs cleanly.",
            ]
        )


if __name__ == "__main__":
    render_app()
