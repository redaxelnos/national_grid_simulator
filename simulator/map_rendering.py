"""Map rendering, custom boundary selection, and 3D PyDeck visualization."""

from __future__ import annotations

import math
from typing import Any

import folium
import pandas as pd
import pydeck as pdk
import streamlit as st
import streamlit_folium
from folium.plugins import Draw

from a11y_controls import (
    render_coordinate_boundary_form,
    render_map_navigation_controls,
    render_synced_selectbox,
    sync_selection_from_map,
)
from a11y_helpers import render_accessible_table, render_heading, render_viz_summary
from grid_domain import build_map_legend_html, build_tooltip_html
from simulator.data_access import _get_secret, validate_custom_polygon
from ui_theme import get_pydeck_tooltip_style

ISOLATION_MODES: list[str] = [
    "All Layers",
    "Basemap Only (No Layers)",
    "Candidate Columns Only",
    "Chargers Only",
    "Arcs Only",
    "Transmission Only",
]

STYLE_MAP: dict[str, str] = {
    "Positron": "positron",
    "Voyager": "voyager",
    "Dark Matter": "darkmatter",
}

PDK_STYLE_MAP: dict[str, str] = {
    "Positron": "light",
    "Voyager": "road",
    "Dark Matter": "dark",
}


def get_tile_proxy_url() -> str | None:
    """Return optional TILE_PROXY_URL from secrets/env without ever reading CARTO_API_KEY."""
    proxy_url = _get_secret("TILE_PROXY_URL")
    return proxy_url or None


def create_folium_map(
    style_key: str,
    center: list[float],
    zoom: int,
    tile_proxy_url: str | None = None,
    boundary_geojson: dict | None = None,
) -> folium.Map:
    """Build a fresh Folium map using keyless CARTO tiles or an explicit tile proxy URL."""
    style_slug = STYLE_MAP.get(style_key, "positron")
    if tile_proxy_url:
        tile_url = tile_proxy_url.replace("{style}", style_slug)
    else:
        tile_url = f"https://basemaps.cartocdn.com/rastertiles/{style_slug}/{{z}}/{{x}}/{{y}}.png"

    try:
        if "://" in tile_url:
            fmap = folium.Map(
                location=center,
                zoom_start=zoom,
                tiles=tile_url,
                attr="&copy; CARTO",
            )
        else:
            fmap = folium.Map(
                location=center,
                zoom_start=zoom,
                tiles=tile_url,
            )
    except (ValueError, TypeError, KeyError):
        fmap = folium.Map(
            location=center,
            zoom_start=zoom,
            tiles="OpenStreetMap",
        )

    Draw(
        export=True,
        draw_options={
            "polyline": False,
            "circle": False,
            "marker": False,
            "circlemarker": False,
            "polygon": True,
            "rectangle": True,
        },
    ).add_to(fmap)

    if boundary_geojson:
        folium.GeoJson(
            boundary_geojson,
            name="Active Custom Boundary",
            style_function=lambda _: {
                "color": "#58a6ff",
                "weight": 2,
                "fillColor": "#58a6ff",
                "fillOpacity": 0.15,
            },
        ).add_to(fmap)

    return fmap


def compute_zoom_for_bounds(
    bounds: tuple[float, float, float, float],
    map_width_px: int = 900,
    map_height_px: int = 600,
    min_zoom: float = 3.0,
    max_zoom: float = 14.0,
) -> float:
    """Compute a PyDeck Web Mercator zoom level that frames (minx, miny, maxx, maxy)."""
    minx, miny, maxx, maxy = bounds
    lon_span = max(float(maxx) - float(minx), 1e-4)

    def _mercator_y(lat_deg: float) -> float:
        clamped = max(min(float(lat_deg), 85.0), -85.0)
        lat_rad = math.radians(clamped)
        return math.log(math.tan(math.pi / 4.0 + lat_rad / 2.0))

    lat_merc_span = max(abs(_mercator_y(maxy) - _mercator_y(miny)), 1e-4)

    zoom_lon = math.log2((360.0 / lon_span) * (map_width_px / 512.0))
    zoom_lat = math.log2((2.0 * math.pi / lat_merc_span) * (map_height_px / 512.0))
    computed = min(zoom_lon, zoom_lat) - 0.35
    return round(max(min_zoom, min(max_zoom, computed)), 2)


def render_custom_boundary_selector(
    basemap_style: str,
    map_center: list[float],
    map_zoom: int,
) -> tuple[Any, str | None]:
    """Render the single custom-boundary Folium drawing map and keyboard coordinate form."""
    render_heading("Draw Custom Regional Boundary", level=2, emoji="✏️")

    form_polygon = render_coordinate_boundary_form(
        state_key="custom_boundary_geojson",
        source_key="custom_boundary_source",
        map_key_prefix="draw_map",
    )

    saved_geojson = st.session_state.get("drawn_polygon_geojson")
    if saved_geojson is None and form_polygon is not None:
        saved_geojson = form_polygon.__geo_interface__

    reset_nonce = int(st.session_state.get("draw_reset_nonce", 0))
    fmap = create_folium_map(
        style_key=basemap_style,
        center=map_center,
        zoom=map_zoom,
        tile_proxy_url=get_tile_proxy_url(),
        boundary_geojson=saved_geojson,
    )

    map_output = streamlit_folium.st_folium(
        fmap,
        height=420,
        use_container_width=True,
        key=f"interactive_map_{reset_nonce}",
        returned_objects=["last_active_drawing"],
    )

    raw_geojson = None
    if isinstance(map_output, dict):
        drawing = map_output.get("last_active_drawing")
        if isinstance(drawing, dict) and isinstance(drawing.get("geometry"), dict):
            raw_geojson = drawing["geometry"]
            st.session_state["drawn_polygon_geojson"] = raw_geojson

    if raw_geojson is None:
        raw_geojson = st.session_state.get("drawn_polygon_geojson")

    if raw_geojson is not None:
        validated_geom, err = validate_custom_polygon(raw_geojson)
        if err:
            return None, err
        return validated_geom, None

    if form_polygon is not None:
        validated_geom, err = validate_custom_polygon(form_polygon.__geo_interface__)
        if err:
            return None, err
        return validated_geom, None

    return None, None


def build_pydeck_layers(
    trans_df: pd.DataFrame,
    candidates_df: pd.DataFrame,
    chargers_df: pd.DataFrame,
    layer_focus: str,
    show_transmission: bool,
    show_arcs: bool,
) -> list[pdk.Layer]:
    """Build PyDeck layers with canonical IDs (including charger_core and candidate_sites)."""
    layers: list[pdk.Layer] = []

    if show_transmission and trans_df is not None and not trans_df.empty:
        layers.append(
            pdk.Layer(
                "PathLayer",
                id="transmission_lines",
                data=trans_df,
                get_path="path",
                get_color="color",
                width_units="pixels",
                width_scale=1,
                width_min_pixels=1.5,
                width_max_pixels=5,
                get_width="width" if "width" in trans_df.columns else 4,
                pickable=False,
            )
        )

    show_candidates = layer_focus != "Existing EV Charging Hubs Only"
    show_chargers = layer_focus != "Candidate Gas Station Retrofits Only"

    if show_candidates and candidates_df is not None and not candidates_df.empty:
        if show_arcs:
            arc_df = candidates_df.copy()
            if "arc_color" in arc_df.columns:
                arc_df["arc_color"] = arc_df["arc_color"].apply(
                    lambda c: (
                        [c[0], c[1], c[2], 140]
                        if isinstance(c, (list, tuple)) and len(c) >= 3
                        else c
                    )
                )
            layers.append(
                pdk.Layer(
                    "ArcLayer",
                    id="deficit_arcs",
                    data=arc_df,
                    get_source_position="[source_lon, source_lat]",
                    get_target_position="[target_lon, target_lat]",
                    get_source_color="arc_color",
                    get_target_color="arc_target_color",
                    get_width=1.5,
                    get_tilt=10,
                    pickable=False,
                )
            )
        layers.append(
            pdk.Layer(
                "ColumnLayer",
                id="candidate_sites",
                data=candidates_df,
                get_position="[source_lon, source_lat]",
                get_elevation="elevation",
                elevation_scale=1,
                radius=450,
                radius_units="meters",
                disk_resolution=12,
                get_fill_color="pillar_color",
                extruded=True,
                pickable=True,
                auto_highlight=True,
            )
        )

    if show_chargers and chargers_df is not None and not chargers_df.empty:
        halo_df = chargers_df.copy()
        if "color_halo" in halo_df.columns:
            halo_df["color_halo"] = halo_df["color_halo"].apply(
                lambda c: (
                    [c[0], c[1], c[2], 170] if isinstance(c, (list, tuple)) and len(c) >= 3 else c
                )
            )
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                id="charger_halo",
                data=halo_df,
                get_position="[lon, lat]",
                filled=False,
                stroked=True,
                get_line_color="color_halo",
                get_line_width=1.5,
                line_width_units="pixels",
                get_radius=1200,
                radius_units="meters",
                pickable=False,
            )
        )
        layers.append(
            pdk.Layer(
                "ColumnLayer",
                id="charger_core",
                data=chargers_df,
                get_position="[lon, lat]",
                get_elevation=20,
                elevation_scale=1,
                radius=600,
                radius_units="meters",
                disk_resolution=12,
                get_fill_color="color_core",
                extruded=True,
                pickable=True,
                auto_highlight=True,
            )
        )

    return layers


def filter_layers_for_isolation(
    layers: list[pdk.Layer],
    isolation_mode: str,
) -> list[pdk.Layer]:
    """Filter PyDeck layers according to the selected layer-isolation diagnostic mode."""
    if isolation_mode == "Basemap Only (No Layers)":
        return []
    if isolation_mode == "Candidate Columns Only":
        return [lyr for lyr in layers if getattr(lyr, "id", "") == "candidate_sites"]
    if isolation_mode == "Chargers Only":
        return [lyr for lyr in layers if getattr(lyr, "id", "") in {"charger_halo", "charger_core"}]
    if isolation_mode == "Arcs Only":
        return [
            lyr
            for lyr in layers
            if getattr(lyr, "id", "") in {"deficit_arcs", "charger_distance_arcs"}
        ]
    if isolation_mode == "Transmission Only":
        return [
            lyr
            for lyr in layers
            if getattr(lyr, "id", "") in {"transmission_lines", "transmission_lines_layer"}
        ]
    return layers


def _build_selectable_site_options(
    candidates_df: pd.DataFrame,
    chargers_df: pd.DataFrame,
) -> tuple[
    list[str], dict[str, str], dict[str, tuple[str, dict[str, Any]]], dict[str, tuple[float, float]]
]:
    """Build synchronized keyboard-selection lookups for candidate sites and active hubs."""
    option_ids: list[str] = []
    labels: dict[str, str] = {}
    records: dict[str, tuple[str, dict[str, Any]]] = {}
    centers: dict[str, tuple[float, float]] = {}

    if candidates_df is not None and not candidates_df.empty:
        for idx, row in candidates_df.iterrows():
            rec = row.to_dict()
            opt_id = f"candidate:{idx}"
            option_ids.append(opt_id)
            labels[opt_id] = (
                f"[Candidate] {rec.get('site_title', 'Site')} — {rec.get('status', '')}"
            )
            records[opt_id] = ("candidate", rec)
            centers[opt_id] = (float(rec["source_lat"]), float(rec["source_lon"]))

    if chargers_df is not None and not chargers_df.empty:
        for idx, row in chargers_df.iterrows():
            rec = row.to_dict()
            opt_id = f"charger:{idx}"
            option_ids.append(opt_id)
            labels[opt_id] = (
                f"[Active Hub] {rec.get('site_title', 'Hub')} "
                f"({rec.get('ev_network', 'Unknown')}, {rec.get('ports_display', 'Unknown')} ports)"
            )
            records[opt_id] = ("charger", rec)
            centers[opt_id] = (float(rec["lat"]), float(rec["lon"]))

    return option_ids, labels, records, centers


def render_3d_telemetry_map(
    active_polygon,
    basemap_style: str,
    is_stress_mode: bool,
    layer_focus: str,
    show_transmission: bool,
    show_arcs: bool,
    trans_df: pd.DataFrame,
    candidates_df: pd.DataFrame,
    chargers_df: pd.DataFrame,
    iso_names_str: str,
    context_key: str,
    isolation_mode: str = "All Layers",
) -> tuple[Any, tuple[str, dict[str, Any]] | None]:
    """Render 3D PyDeck telemetry map, keyboard navigation, legend, summary, and accessible table."""
    render_heading("3D National Grid Telemetry Map", level=2, emoji="🌐")

    bounds = active_polygon.bounds
    default_zoom = compute_zoom_for_bounds(bounds)
    centroid = active_polygon.centroid
    default_lat = float(centroid.y)
    default_lon = float(centroid.x)

    view_lat, view_lon, view_zoom = render_map_navigation_controls(
        key_prefix="nat_map_view",
        default_lat=default_lat,
        default_lon=default_lon,
        default_zoom=default_zoom,
        context_key=context_key,
    )

    all_layers = build_pydeck_layers(
        trans_df=trans_df,
        candidates_df=candidates_df,
        chargers_df=chargers_df,
        layer_focus=layer_focus,
        show_transmission=show_transmission,
        show_arcs=show_arcs,
    )
    active_layers = filter_layers_for_isolation(all_layers, isolation_mode)

    view_state = pdk.ViewState(
        latitude=view_lat,
        longitude=view_lon,
        zoom=view_zoom,
        pitch=45,
        bearing=0,
    )
    tooltip = {
        "html": build_tooltip_html(include_iso_telemetry=True),
        "style": get_pydeck_tooltip_style(),
    }

    if isolation_mode == "All Layers":
        deck_kwargs: dict[str, Any] = {
            "map_style": PDK_STYLE_MAP.get(basemap_style, "dark"),
            "initial_view_state": view_state,
            "layers": active_layers,
            "tooltip": tooltip,
        }
        try:
            deck = pdk.Deck(map_provider="carto", **deck_kwargs)
        except TypeError:
            deck = pdk.Deck(**deck_kwargs)
    else:
        deck = pdk.Deck(
            map_style=None,
            initial_view_state=view_state,
            layers=active_layers,
            tooltip=tooltip,
        )

    selection_event = st.pydeck_chart(
        deck,
        use_container_width=True,
        on_select="rerun",
        selection_mode="single-object",
        key="national_map",
    )

    st.markdown(
        build_map_legend_html(is_stress_mode=is_stress_mode, show_arcs=show_arcs),
        unsafe_allow_html=True,
    )

    cand_count = 0 if candidates_df is None else len(candidates_df)
    charger_count = 0 if chargers_df is None else len(chargers_df)
    summary_text = (
        f"Governing jurisdiction: {iso_names_str}. "
        f"Isolation: {isolation_mode}. "
        f"Displaying {cand_count:,} candidate retrofit sites and {charger_count:,} active EV hubs "
        f"in {'Grid Stress Index' if is_stress_mode else 'Distance to Nearest Fast Charger'} mode."
    )
    render_viz_summary(
        "3D National Grid Telemetry Map Summary",
        summary_text,
        region_label="3D National Grid Telemetry Map Summary",
    )

    option_ids, labels, records, centers = _build_selectable_site_options(
        candidates_df, chargers_df
    )
    keyboard_selected_record: tuple[str, dict[str, Any]] | None = None
    if option_ids:
        sync_selection_from_map(
            state_prefix="nat_site",
            selector_key="nat_keyboard_site_selector",
            map_selected_id=None,
            valid_ids=option_ids,
        )
        chosen_id = render_synced_selectbox(
            label="Keyboard Site Inspector (Select a Candidate Site or Active Hub)",
            options=option_ids,
            format_func=lambda oid: labels.get(oid, str(oid)),
            state_prefix="nat_site",
            selector_key="nat_keyboard_site_selector",
            placeholder="Search or choose a site to inspect...",
            center_lookup=centers,
            map_key_prefix="nat_map_view",
            focus_min_zoom=10.0,
        )
        if chosen_id and chosen_id in records:
            keyboard_selected_record = records[chosen_id]

    if candidates_df is not None and not candidates_df.empty:
        with st.expander("Accessible Candidate Sites Data Table", expanded=False):
            render_accessible_table(
                candidates_df,
                caption="National Candidate Sites",
                columns=[
                    "site_title",
                    "status",
                    "site_iso_code",
                    "dist_miles_str",
                    "trans_dist_miles_str",
                    "stress_display",
                    "insight",
                ],
                column_labels={
                    "site_title": "Site Name",
                    "status": "Classification",
                    "site_iso_code": "ISO",
                    "dist_miles_str": "Nearest Charger (mi)",
                    "trans_dist_miles_str": "Transmission (mi)",
                    "stress_display": "Grid Stress Index",
                    "insight": "Executive Insight",
                },
                key_prefix="nat_a11y_candidates",
            )

    return selection_event, keyboard_selected_record
