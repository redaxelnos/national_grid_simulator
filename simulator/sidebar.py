"""Unconditional sidebar controls and telemetry status display for National Grid Simulator."""

from __future__ import annotations

import html
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import streamlit as st
from shapely.geometry import box

from a11y_helpers import render_heading
from grid_domain import (
    CONTROL_CUSTOM_BOUNDARY,
    CONTROL_SELECT_REGION,
    CONTROL_SHOW_ARCS,
    CONTROL_SHOW_TRANSMISSION,
    ISO_FOOTPRINTS,
    MODE_STRESS_INDEX,
    VISUAL_MODES,
    get_or_fetch_iso_load,
)
from simulator.data_access import (
    DEFAULT_TOP_N_ARCS,
    MAX_FORCED_ARCS,
    MAX_SAFE_ARCS,
    _fetch_eia_cached,
    _get_secret,
    geocode_location,
    probe_eia_endpoint,
)
from simulator.map_rendering import RENDER_MODES
from tract_lookup import is_lookup_disabled_by_env

LAYER_FOCUS_OPTIONS = [
    "Comparative (Both Layers)",
    "Candidate Gas Station Retrofits Only",
    "Existing EV Charging Hubs Only",
]
BASEMAP_STYLES = ["Positron", "Voyager", "Dark Matter"]


@dataclass
class SidebarState:
    input_mode: str
    selected_iso_key: str | None
    selected_iso_info: dict[str, Any] | None
    active_polygon: Any
    map_center: list[float]
    map_zoom: int
    layer_focus: str
    show_transmission: bool
    show_arcs: bool
    basemap_style: str
    visual_mode: str
    is_stress_mode: bool
    j40_filter: bool
    live_lookup_enabled: bool
    camera_pitch: int = 45
    camera_bearing: int = 0
    full_iso_mode: bool = False
    render_mode: str = "Bucketed LOD Columns (Fastest)"
    hex_radius_m: int = 1800
    hex_elevation_scale: float = 8.0
    top_n_arcs: int = DEFAULT_TOP_N_ARCS
    uncapped_all_points: bool = False
    force_arcs: bool = False


def reset_drawn_boundary(session_state) -> None:
    """Clear only drawn interactive map state while preserving filters and map view."""
    for key in list(session_state.keys()):
        if str(key).startswith("interactive_map_"):
            del session_state[key]
    session_state["draw_map_reset_counter"] = (
        int(session_state.get("draw_map_reset_counter", 0)) + 1
    )


def reset_drawn_boundary_state(session_state) -> None:
    """Clear drawing-related session keys while preserving basemap and filter selections."""
    drawing_exact_keys = {
        "drawn_boundary",
        "last_active_drawing",
        "active_drawn_polygon",
        "drawn_polygon_geojson",
        "custom_boundary_geojson",
        "custom_boundary_source",
    }
    for key in list(session_state.keys()):
        if str(key).startswith("interactive_map_") or key in drawing_exact_keys:
            del session_state[key]
    session_state["draw_reset_nonce"] = int(session_state.get("draw_reset_nonce", 0)) + 1
    session_state["draw_map_reset_counter"] = (
        int(session_state.get("draw_map_reset_counter", 0)) + 1
    )


def render_sidebar() -> SidebarState:
    """Render all sidebar controls unconditionally regardless of telemetry availability."""
    render_heading("Spatial Boundary Tool", level=2, emoji="🎯", sidebar=True)
    input_mode = st.sidebar.radio(
        "Selection Mode",
        [CONTROL_SELECT_REGION, CONTROL_CUSTOM_BOUNDARY],
        key="selection_mode_radio",
    )

    active_polygon = None
    selected_iso_key: str | None = None
    selected_iso_info: dict[str, Any] | None = None
    map_center = list(st.session_state.get("draw_map_center", [39.8283, -98.5795]))
    map_zoom = int(st.session_state.get("draw_map_zoom", 4))

    if input_mode == CONTROL_SELECT_REGION:
        selected_iso_key = st.sidebar.selectbox(
            "Select Regional Grid / ISO",
            list(ISO_FOOTPRINTS.keys()),
            format_func=lambda key: ISO_FOOTPRINTS[key]["name"],
            key="iso_region_selector",
        )
        selected_iso_info = ISO_FOOTPRINTS[selected_iso_key]
        active_polygon = box(*selected_iso_info["bounds"])
        map_center = list(selected_iso_info["center"])
        map_zoom = 6
        st.sidebar.success(f"Scope locked to **{selected_iso_info['name']}**.")
    else:
        st.sidebar.markdown(
            "Draw a polygon or rectangle on the map below, or use the "
            "**Keyboard & Coordinate Boundary Input** form."
        )
        search_query = st.sidebar.text_input(
            "Jump to U.S. City, ZIP, or Address",
            key="draw_location_search",
            placeholder="e.g. Austin, TX or 78701",
        )
        if st.sidebar.button("Locate on Map", key="draw_locate_btn", use_container_width=True):
            geocoded = geocode_location(search_query)
            if geocoded:
                st.session_state["draw_map_center"] = [geocoded["lat"], geocoded["lon"]]
                st.session_state["draw_map_zoom"] = geocoded["zoom"]
                st.session_state["draw_search_label"] = geocoded["label"]
                map_center = [geocoded["lat"], geocoded["lon"]]
                map_zoom = geocoded["zoom"]
            else:
                st.sidebar.warning("Location not found. Try a U.S. city, ZIP code, or address.")

        if st.sidebar.button(
            "Reset / Clear Drawn Boundary",
            key="reset_drawn_boundary_btn",
            use_container_width=True,
        ):
            reset_drawn_boundary_state(st.session_state)
            st.rerun()

    st.sidebar.markdown("---")
    render_heading("Infrastructure Layer Focus", level=2, emoji="📊", sidebar=True)
    layer_focus = st.sidebar.radio(
        "Comparative View Mode",
        LAYER_FOCUS_OPTIONS,
        key="comparative_view_mode",
        help="Compare candidate gas station retrofits against existing active EV fast-charging hubs.",
    )

    st.sidebar.markdown("---")
    render_heading("Map Overlays", level=2, emoji="🗺️", sidebar=True)
    show_transmission = st.sidebar.checkbox(
        CONTROL_SHOW_TRANSMISSION,
        value=True,
        key="show_transmission",
        help="Display high-voltage transmission corridors within the active boundary.",
    )
    basemap_style = st.sidebar.selectbox(
        "Basemap Style",
        BASEMAP_STYLES,
        index=0,
        key="basemap_style_selector",
    )

    st.sidebar.markdown("---")
    render_heading("Visual Engine Modes", level=2, emoji="🕹️", sidebar=True)
    visual_mode = st.sidebar.radio(
        "3D Map Visualization Mode",
        VISUAL_MODES,
        key="visual_engine_mode",
        help="Switch between distance to the nearest fast charger and the unified 0 to 100 Grid Stress Index.",
    )
    is_stress_mode = visual_mode == MODE_STRESS_INDEX

    st.sidebar.markdown("---")
    render_heading("Equity & Policy Filters", level=2, emoji="⚖️", sidebar=True)
    j40_filter = st.sidebar.checkbox(
        "Isolate Justice40 Disadvantaged Community Sites",
        value=False,
        key="j40_filter",
        help="Filter candidate sites to verified Justice40 Disadvantaged Communities.",
    )
    show_arcs = st.sidebar.checkbox(
        CONTROL_SHOW_ARCS,
        value=True,
        key="show_arcs",
        help="Display connector arcs between candidate sites and their nearest fast-charging hub.",
    )
    camera_pitch = st.sidebar.slider(
        "3D Camera Pitch",
        min_value=0,
        max_value=60,
        value=45,
        step=5,
        key="camera_pitch",
    )
    camera_bearing = st.sidebar.slider(
        "3D Camera Bearing",
        min_value=-180,
        max_value=180,
        value=0,
        step=10,
        key="camera_bearing",
    )
    env_lookup_disabled = is_lookup_disabled_by_env()
    live_lookup_enabled = st.sidebar.checkbox(
        "Enable Live Census/ArcGIS Tract Lookup",
        value=not env_lookup_disabled,
        disabled=env_lookup_disabled,
        key="live_tract_lookup_enabled",
        help=(
            "Resolve selected site coordinates on-demand via U.S. Census Geocoder / federal "
            "TIGERweb ArcGIS REST against bundled CEJST v1.0 & IRS 30C tract tables."
        ),
    )

    st.sidebar.markdown("---")
    render_heading("Map Rendering Mode", level=2, emoji="🌐", sidebar=True)
    full_iso_mode = st.sidebar.checkbox(
        "Full ISO / Power-Pool Dataset (Ranking & Export)",
        value=False,
        key="full_iso_mode",
        help="Fetch expanded regional ISO records (up to 50,000 rows) for ranking, filtering, and export.",
    )
    render_mode = st.sidebar.radio(
        "Layer Mode",
        RENDER_MODES,
        index=0,
        key="render_mode",
        help="Bucketed LOD Columns preserves 3D gas station pillars, active hub markers, and impact arcs on load.",
    )
    hex_radius_m = st.sidebar.slider(
        "Hexagon Bin Radius (m)",
        min_value=350,
        max_value=5000,
        value=1800,
        step=150,
        key="hex_radius_m",
    )
    hex_elevation_scale = st.sidebar.slider(
        "Hexagon Elevation Scale",
        min_value=1.0,
        max_value=25.0,
        value=8.0,
        step=1.0,
        key="hex_elevation_scale",
    )
    top_n_arcs = st.sidebar.slider(
        "Top-N Impact Arcs",
        min_value=50,
        max_value=MAX_FORCED_ARCS,
        value=DEFAULT_TOP_N_ARCS,
        step=100,
        key="top_n_arcs",
        help="Draws the highest-priority corridors first (up to feasible WebGL cap of 5,000).",
    )
    uncapped_all_points = st.sidebar.checkbox(
        "Uncapped All-Points Map Toggle (Bypass LOD Bucketing)",
        value=False,
        key="uncapped_all_points",
        help="Pass every candidate site and hub directly to WebGL without bucketing.",
    )
    force_arcs = st.sidebar.checkbox(
        f"Force Arcs Above {MAX_SAFE_ARCS:,} Candidates",
        value=False,
        key="force_arcs",
        help=f"Overrides the safe ArcLayer guard up to {MAX_FORCED_ARCS:,} top-impact arcs.",
    )

    return SidebarState(
        input_mode=input_mode,
        selected_iso_key=selected_iso_key,
        selected_iso_info=selected_iso_info,
        active_polygon=active_polygon,
        map_center=map_center,
        map_zoom=map_zoom,
        layer_focus=layer_focus,
        show_transmission=show_transmission,
        show_arcs=show_arcs,
        basemap_style=basemap_style,
        visual_mode=visual_mode,
        is_stress_mode=is_stress_mode,
        j40_filter=j40_filter,
        live_lookup_enabled=live_lookup_enabled,
        camera_pitch=camera_pitch,
        camera_bearing=camera_bearing,
        full_iso_mode=full_iso_mode,
        render_mode=render_mode,
        hex_radius_m=hex_radius_m,
        hex_elevation_scale=hex_elevation_scale,
        top_n_arcs=top_n_arcs,
        uncapped_all_points=uncapped_all_points,
        force_arcs=force_arcs,
    )


def render_sidebar_telemetry_status(
    region_governing_isos: list[tuple[str, str]],
    iso_loads: dict[str, tuple[float, bool, str]],
    load_fetcher: Callable[[str], tuple[float, bool, str]],
) -> tuple[float, bool, str]:
    """Render sidebar balancing authority badges and return primary ISO load status."""
    st.sidebar.markdown("---")
    render_heading("Grid Telemetry Status", level=2, emoji="📡", sidebar=True)

    primary_code = region_governing_isos[0][0] if region_governing_isos else "MISO"

    show_eia_debug = str(_get_secret("EIA_DEBUG", "false")).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if show_eia_debug:
        with st.sidebar.expander("🧪 EIA-930 Diagnostics", expanded=False):
            if st.button(
                "🔄 Refresh EIA-930 Cache",
                key="refresh_eia_cache_btn",
                use_container_width=True,
            ):
                if hasattr(_fetch_eia_cached, "clear"):
                    _fetch_eia_cached.clear()
                st.rerun()
            probe_res = probe_eia_endpoint(primary_code)
            st.json(
                {
                    "respondent": probe_res["respondent"],
                    "key_source": probe_res["key_source"],
                    "key_present": probe_res["key_present"],
                    "key_len": probe_res["key_len"],
                    "http_status": probe_res["http_status"],
                    "attempts": probe_res.get("attempts", 0),
                    "row_count": probe_res["row_count"],
                    "paired_periods": probe_res["paired_periods"],
                    "latest_period": probe_res["latest_period"],
                    "computed_load_pct": probe_res["computed_load_pct"],
                    "error": probe_res["error"],
                }
            )

    primary_load, primary_is_live, primary_source = get_or_fetch_iso_load(
        iso_loads, primary_code, load_fetcher
    )

    badges = []
    for code, name in region_governing_isos:
        safe_name = html.escape(name)
        safe_code = html.escape(code)
        badges.append(f'<span class="iso-badge">{safe_name} (<code>{safe_code}</code>)</span>')
    st.sidebar.markdown(" ".join(badges), unsafe_allow_html=True)

    if primary_is_live:
        st.sidebar.markdown(
            f'<span class="live-badge">LIVE EIA-930 LOAD ({html.escape(primary_code)}): '
            f"{primary_load:.1f}%</span>",
            unsafe_allow_html=True,
        )
        st.sidebar.caption(primary_source)
    else:
        st.sidebar.markdown(
            f'<span class="fallback-badge">FALLBACK LOAD ({html.escape(primary_code)}): '
            f"{primary_load:.1f}%</span>",
            unsafe_allow_html=True,
        )
        st.sidebar.caption(primary_source)

    return primary_load, primary_is_live, primary_source
