"""Map rendering, custom boundary selection, and 3D PyDeck visualization."""

from __future__ import annotations

import math
from typing import Any

import folium
import numpy as np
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
from simulator.data_access import (
    DEFAULT_TOP_N_ARCS,
    LOD_CANDIDATE_RENDER_CAP,
    LOD_CHARGER_RENDER_CAP,
    LOD_TRANSMISSION_RENDER_CAP,
    MAX_ARC_SPAN_MILES,
    MAX_FORCED_ARCS,
    MAX_HALO_CHARGERS,
    MAX_SAFE_ARCS,
    _get_secret,
    validate_custom_polygon,
)
from ui_theme import get_pydeck_tooltip_style

RENDER_MODES: list[str] = [
    "Bucketed LOD Columns (Fastest)",
    "Uncapped Scatter / Columns (All Points)",
    "HexagonLayer (All Points)",
    "HeatmapLayer (All Points)",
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


def _bucket_points_for_lod(
    df: pd.DataFrame,
    lat_col: str,
    lon_col: str,
    max_rows: int,
    priority_col: str | None = None,
    focus_point: tuple[float, float] | None = None,
) -> tuple[pd.DataFrame, bool]:
    """Spatially bucket large point tables for responsive LOD WebGL rendering."""
    if df is None or df.empty or len(df) <= max_rows:
        return df, False

    work = df.copy()
    if focus_point is not None:
        f_lat, f_lon = focus_point
        local_mask = ((work[lat_col] - f_lat).abs() <= 0.65) & (
            (work[lon_col] - f_lon).abs() <= 0.65
        )
        local_df = work[local_mask]
        if len(local_df) >= 25:
            return local_df.iloc[:max_rows].copy(), True

    grid_deg = 0.08 if len(work) > 15000 else 0.04
    work["_b_lat"] = (work[lat_col] / grid_deg).round()
    work["_b_lon"] = (work[lon_col] / grid_deg).round()

    if priority_col and priority_col in work.columns:
        work = work.sort_values(priority_col, ascending=False)
    bucketed = work.drop_duplicates(subset=["_b_lat", "_b_lon"], keep="first").drop(
        columns=["_b_lat", "_b_lon"]
    )
    if len(bucketed) > max_rows:
        bucketed = bucketed.iloc[:max_rows].copy()
    return bucketed, True


def _build_all_points_density_df(
    candidates_df: pd.DataFrame,
    chargers_df: pd.DataFrame,
    show_candidates: bool,
    show_chargers: bool,
    is_stress_mode: bool,
) -> pd.DataFrame:
    """Build combined coordinate + weight DataFrame for HexagonLayer / HeatmapLayer views."""
    frames: list[pd.DataFrame] = []
    if show_candidates and candidates_df is not None and not candidates_df.empty:
        weight_col = (
            "real_grid_stress"
            if (is_stress_mode and "real_grid_stress" in candidates_df.columns)
            else "dist_miles"
        )
        c_df = pd.DataFrame(
            {
                "lon": candidates_df["source_lon"].astype(float),
                "lat": candidates_df["source_lat"].astype(float),
                "weight": candidates_df[weight_col].fillna(1.0).astype(float).clip(lower=0.5),
                "kind": "candidate",
            }
        )
        frames.append(c_df)
    if show_chargers and chargers_df is not None and not chargers_df.empty:
        h_df = pd.DataFrame(
            {
                "lon": chargers_df["lon"].astype(float),
                "lat": chargers_df["lat"].astype(float),
                "weight": 1.0,
                "kind": "charger",
            }
        )
        frames.append(h_df)
    if not frames:
        return pd.DataFrame(columns=["lon", "lat", "weight", "kind"])
    return pd.concat(frames, ignore_index=True)


def _filter_valid_arc_endpoints(
    df: pd.DataFrame, max_span_miles: float = MAX_ARC_SPAN_MILES
) -> pd.DataFrame:
    """Filter candidate rows to finite, non-zero arc endpoints within max_span_miles."""
    required = {"source_lon", "source_lat", "target_lon", "target_lat"}
    if df is None or df.empty or not required.issubset(df.columns):
        return pd.DataFrame()

    s_lon = pd.to_numeric(df["source_lon"], errors="coerce")
    s_lat = pd.to_numeric(df["source_lat"], errors="coerce")
    t_lon = pd.to_numeric(df["target_lon"], errors="coerce")
    t_lat = pd.to_numeric(df["target_lat"], errors="coerce")

    valid_mask = (
        np.isfinite(s_lon)
        & np.isfinite(s_lat)
        & np.isfinite(t_lon)
        & np.isfinite(t_lat)
        & ((s_lon != 0.0) | (s_lat != 0.0))
        & ((t_lon != 0.0) | (t_lat != 0.0))
        & ((s_lon - t_lon).abs() + (s_lat - t_lat).abs() > 1e-4)
    )
    if "dist_miles" in df.columns:
        dist = pd.to_numeric(df["dist_miles"], errors="coerce")
        valid_mask = valid_mask & dist.notna() & (dist <= max_span_miles)

    return df.loc[valid_mask].copy()


def _append_guarded_arc_layer(
    layers: list[pdk.Layer],
    candidates_df: pd.DataFrame,
    show_arcs: bool,
    show_candidates: bool,
    force_arcs: bool,
    lod_notes: dict[str, Any],
    top_n_arcs: int = DEFAULT_TOP_N_ARCS,
    is_stress_mode: bool = True,
) -> None:
    """Append a guarded, top-N prioritized ArcLayer for valid candidate-to-charger corridors."""
    if not (
        show_arcs and show_candidates and candidates_df is not None and not candidates_df.empty
    ):
        return
    required = {
        "source_lon",
        "source_lat",
        "target_lon",
        "target_lat",
        "arc_color",
        "arc_target_color",
    }
    if not required.issubset(candidates_df.columns):
        return

    if len(candidates_df) > MAX_SAFE_ARCS and not force_arcs:
        lod_notes["arcs_guarded"] = True
        return

    arc_df = _filter_valid_arc_endpoints(candidates_df)
    if arc_df.empty:
        return

    sort_col = (
        "suitability_score"
        if "suitability_score" in arc_df.columns
        else ("real_grid_stress" if is_stress_mode else "dist_miles")
    )

    arc_df = arc_df.sort_values(sort_col, ascending=False).copy()
    cap = min(max(1, int(top_n_arcs)), MAX_FORCED_ARCS) if force_arcs else max(1, int(top_n_arcs))
    if len(arc_df) > cap:
        arc_df = arc_df.iloc[:cap].copy()
        lod_notes["arcs_sampled"] = len(arc_df)

    scores = pd.to_numeric(arc_df[sort_col], errors="coerce").fillna(0.0)
    s_min, s_max = float(scores.min()), float(scores.max())
    norm = (
        (scores - s_min) / (s_max - s_min) if s_max > s_min else pd.Series(0.6, index=arc_df.index)
    )

    arc_df["arc_width"] = (1.1 + norm * 3.9).round(2)
    arc_df["arc_height"] = (0.35 + norm * 0.90).round(2)
    arc_df["arc_color"] = [
        [c[0], c[1], c[2], int(70 + n * 145)]
        if isinstance(c, (list, tuple)) and len(c) >= 3
        else [255, 107, 158, 180]
        for c, n in zip(arc_df["arc_color"], norm, strict=True)
    ]

    layers.append(
        pdk.Layer(
            "ArcLayer",
            id="charger_distance_arcs",
            data=arc_df,
            get_source_position=["source_lon", "source_lat"],
            get_target_position=["target_lon", "target_lat"],
            get_source_color="arc_color",
            get_target_color="arc_target_color",
            get_width="arc_width",
            width_min_pixels=1,
            width_max_pixels=5,
            get_height="arc_height",
            get_tilt=12,
            pickable=False,
            auto_highlight=False,
        )
    )
    lod_notes["arcs_rendered"] = len(arc_df)


def build_viewport_deck_layers(
    trans_df: pd.DataFrame,
    candidates_df: pd.DataFrame,
    chargers_df: pd.DataFrame,
    show_transmission: bool,
    show_arcs: bool,
    show_candidates: bool,
    show_chargers: bool,
    zoom: float,
    render_mode: str,
    is_stress_mode: bool,
    hex_radius_m: int = 1800,
    hex_elevation_scale: float = 8.0,
    top_n_arcs: int = DEFAULT_TOP_N_ARCS,
    uncapped_all_points: bool = False,
    force_arcs: bool = False,
    focus_point: tuple[float, float] | None = None,
) -> tuple[list[pdk.Layer], dict[str, Any]]:
    """Build viewport-aware PyDeck layers with full-dataset density modes and safe WebGL guards."""
    layers: list[pdk.Layer] = []
    lod_notes: dict[str, Any] = {
        "candidates_rendered": 0,
        "chargers_rendered": 0,
        "transmission_rendered": 0,
        "arcs_rendered": 0,
        "arcs_sampled": 0,
        "bucketed": False,
        "arcs_guarded": False,
        "halos_guarded": False,
        "mode": render_mode,
    }

    if show_transmission and trans_df is not None and not trans_df.empty:
        trans_render = trans_df.copy()
        if zoom < 6.5 and not uncapped_all_points and "voltage" in trans_render.columns:
            backbone = trans_render[trans_render["voltage"] >= 230]
            if not backbone.empty:
                trans_render = backbone
        if not uncapped_all_points and len(trans_render) > LOD_TRANSMISSION_RENDER_CAP:
            trans_render = trans_render.iloc[:LOD_TRANSMISSION_RENDER_CAP].copy()
        lod_notes["transmission_rendered"] = len(trans_render)
        layers.append(
            pdk.Layer(
                "PathLayer",
                id="transmission_lines_layer",
                data=trans_render,
                get_path="path",
                get_color="color",
                width_units="pixels",
                width_scale=1,
                width_min_pixels=1.5,
                width_max_pixels=5,
                get_width="width" if "width" in trans_render.columns else 4,
                pickable=False,
            )
        )

    if render_mode in ("HexagonLayer (All Points)", "HeatmapLayer (All Points)"):
        density_df = _build_all_points_density_df(
            candidates_df=candidates_df,
            chargers_df=chargers_df,
            show_candidates=show_candidates,
            show_chargers=show_chargers,
            is_stress_mode=is_stress_mode,
        )
        lod_notes["candidates_rendered"] = (
            len(candidates_df) if show_candidates and candidates_df is not None else 0
        )
        lod_notes["chargers_rendered"] = (
            len(chargers_df) if show_chargers and chargers_df is not None else 0
        )

        if not density_df.empty:
            if render_mode == "HexagonLayer (All Points)":
                zoom_radius = hex_radius_m if zoom < 7 else max(350, int(hex_radius_m * 0.45))
                layers.append(
                    pdk.Layer(
                        "HexagonLayer",
                        id="all_points_hexagon",
                        data=density_df,
                        get_position=["lon", "lat"],
                        get_elevation_weight="weight",
                        get_color_weight="weight",
                        elevation_scale=hex_elevation_scale,
                        elevation_range=[0, 1200],
                        extruded=True,
                        radius=zoom_radius,
                        coverage=0.78,
                        pickable=True,
                        auto_highlight=True,
                    )
                )
            else:
                layers.append(
                    pdk.Layer(
                        "HeatmapLayer",
                        id="all_points_heatmap",
                        data=density_df,
                        get_position=["lon", "lat"],
                        get_weight="weight",
                        radius_pixels=22,
                        intensity=1.1,
                        threshold=0.05,
                        opacity=0.82,
                    )
                )

        _append_guarded_arc_layer(
            layers=layers,
            candidates_df=candidates_df,
            show_arcs=show_arcs,
            show_candidates=show_candidates,
            force_arcs=force_arcs,
            lod_notes=lod_notes,
            top_n_arcs=top_n_arcs,
            is_stress_mode=is_stress_mode,
        )
        return layers, lod_notes

    if uncapped_all_points or render_mode == "Uncapped Scatter / Columns (All Points)":
        cand_render = candidates_df
        charger_render = chargers_df
        lod_notes["bucketed"] = False
    else:
        cand_render, cand_bucketed = _bucket_points_for_lod(
            candidates_df,
            lat_col="source_lat",
            lon_col="source_lon",
            max_rows=LOD_CANDIDATE_RENDER_CAP,
            priority_col=(
                "real_grid_stress"
                if candidates_df is not None and "real_grid_stress" in candidates_df.columns
                else None
            ),
            focus_point=focus_point,
        )
        charger_render, chg_bucketed = _bucket_points_for_lod(
            chargers_df,
            lat_col="lat",
            lon_col="lon",
            max_rows=LOD_CHARGER_RENDER_CAP,
            focus_point=focus_point,
        )
        lod_notes["bucketed"] = bool(cand_bucketed or chg_bucketed)

    _append_guarded_arc_layer(
        layers=layers,
        candidates_df=cand_render,
        show_arcs=show_arcs,
        show_candidates=show_candidates,
        force_arcs=force_arcs,
        lod_notes=lod_notes,
        top_n_arcs=top_n_arcs,
        is_stress_mode=is_stress_mode,
    )

    if show_candidates and cand_render is not None and not cand_render.empty:
        lod_notes["candidates_rendered"] = len(cand_render)
        if len(cand_render) > MAX_SAFE_ARCS:
            layers.append(
                pdk.Layer(
                    "ScatterplotLayer",
                    id="candidate_sites",
                    data=cand_render,
                    get_position=["source_lon", "source_lat"],
                    filled=True,
                    get_fill_color="pillar_color",
                    radius_units="meters",
                    get_radius=180,
                    radius_min_pixels=4,
                    radius_max_pixels=9,
                    pickable=True,
                    auto_highlight=False,
                )
            )
        else:
            layers.append(
                pdk.Layer(
                    "ColumnLayer",
                    id="candidate_sites",
                    data=cand_render,
                    get_position=["source_lon", "source_lat"],
                    get_elevation="elevation",
                    elevation_scale=1,
                    radius=45,
                    radius_scale=1,
                    radius_min_pixels=4,
                    radius_max_pixels=12,
                    disk_resolution=12,
                    get_fill_color="pillar_color",
                    extruded=True,
                    pickable=True,
                    auto_highlight=False,
                )
            )

    if show_chargers and charger_render is not None and not charger_render.empty:
        lod_notes["chargers_rendered"] = len(charger_render)
        core_df = charger_render.copy()
        if "color_core" in core_df.columns:
            core_df["color_core"] = [
                [c[0], c[1], c[2], 220] if isinstance(c, (list, tuple)) and len(c) >= 3 else c
                for c in core_df["color_core"]
            ]

        if len(core_df) <= MAX_HALO_CHARGERS:
            halo_df = charger_render.copy()
            if "color_halo" in halo_df.columns:
                halo_df["color_halo"] = [
                    [c[0], c[1], c[2], 140] if isinstance(c, (list, tuple)) and len(c) >= 3 else c
                    for c in halo_df["color_halo"]
                ]
            layers.append(
                pdk.Layer(
                    "ScatterplotLayer",
                    id="charger_halo",
                    data=halo_df,
                    get_position=["lon", "lat"],
                    filled=False,
                    stroked=True,
                    get_line_color="color_halo",
                    get_line_width=1.5,
                    line_width_units="pixels",
                    radius_units="meters",
                    get_radius=350,
                    radius_min_pixels=5,
                    radius_max_pixels=11,
                    pickable=False,
                )
            )
        else:
            lod_notes["halos_guarded"] = True

        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                id="charger_core",
                data=core_df,
                get_position=["lon", "lat"],
                filled=True,
                get_fill_color="color_core",
                radius_units="meters",
                get_radius=140,
                radius_min_pixels=5,
                radius_max_pixels=10,
                pickable=True,
                auto_highlight=False,
            )
        )

    return layers, lod_notes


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
    render_mode: str = "Bucketed LOD Columns (Fastest)",
    hex_radius_m: int = 1800,
    hex_elevation_scale: float = 8.0,
    top_n_arcs: int = DEFAULT_TOP_N_ARCS,
    uncapped_all_points: bool = False,
    force_arcs: bool = False,
    camera_pitch: int = 45,
    camera_bearing: int = 0,
    focus_point: tuple[float, float] | None = None,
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
        default_lat=focus_point[0] if focus_point else default_lat,
        default_lon=focus_point[1] if focus_point else default_lon,
        default_zoom=10.5 if focus_point else default_zoom,
        context_key=context_key,
    )

    show_candidates = layer_focus != "Existing EV Charging Hubs Only"
    show_chargers = layer_focus != "Candidate Gas Station Retrofits Only"
    effective_zoom = 10.5 if focus_point else view_zoom

    active_layers, lod_notes = build_viewport_deck_layers(
        trans_df=trans_df,
        candidates_df=candidates_df,
        chargers_df=chargers_df,
        show_transmission=show_transmission,
        show_arcs=show_arcs,
        show_candidates=show_candidates,
        show_chargers=show_chargers,
        zoom=effective_zoom,
        render_mode=render_mode,
        is_stress_mode=is_stress_mode,
        hex_radius_m=hex_radius_m,
        hex_elevation_scale=hex_elevation_scale,
        top_n_arcs=top_n_arcs,
        uncapped_all_points=uncapped_all_points,
        force_arcs=force_arcs,
        focus_point=focus_point,
    )

    guard_bits: list[str] = []
    if lod_notes["arcs_guarded"]:
        guard_bits.append(f"ArcLayer auto-guarded above {MAX_SAFE_ARCS:,} candidates")
    elif lod_notes["arcs_sampled"]:
        guard_bits.append(f"ArcLayer showing top {lod_notes['arcs_sampled']:,} impact arcs")
    if lod_notes["halos_guarded"]:
        guard_bits.append(f"halos auto-guarded above {MAX_HALO_CHARGERS:,} hubs")
    guard_suffix = f" ({'; '.join(guard_bits)})" if guard_bits else ""

    cand_count = 0 if candidates_df is None else len(candidates_df)
    charger_count = 0 if chargers_df is None else len(chargers_df)

    if render_mode in ("HexagonLayer (All Points)", "HeatmapLayer (All Points)"):
        st.caption(
            f"{render_mode}: aggregating all "
            f"{lod_notes['candidates_rendered'] + lod_notes['chargers_rendered']:,} points "
            f"({lod_notes['candidates_rendered']:,} candidates + "
            f"{lod_notes['chargers_rendered']:,} hubs) with zero rows dropped{guard_suffix}."
        )
    elif lod_notes["bucketed"]:
        st.caption(
            f"LOD view active: rendering {lod_notes['candidates_rendered']:,} of {cand_count:,} "
            f"candidates and {lod_notes['chargers_rendered']:,} of {charger_count:,} "
            f"hubs{guard_suffix}."
        )
    else:
        st.caption(
            f"Uncapped view active: rendering {lod_notes['candidates_rendered']:,} candidates and "
            f"{lod_notes['chargers_rendered']:,} hubs{guard_suffix}."
        )

    view_state = pdk.ViewState(
        latitude=focus_point[0] if focus_point else view_lat,
        longitude=focus_point[1] if focus_point else view_lon,
        zoom=effective_zoom,
        pitch=camera_pitch,
        bearing=camera_bearing,
    )
    if render_mode == "HexagonLayer (All Points)" and not lod_notes["arcs_rendered"]:
        tooltip = {
            "html": (
                "<b>Aggregated Density Bin</b><br/>"
                "Elevation Value: {elevationValue}<br/>"
                "Color Value: {colorValue}"
            ),
            "style": get_pydeck_tooltip_style(),
        }
    else:
        tooltip = {
            "html": build_tooltip_html(include_iso_telemetry=True),
            "style": get_pydeck_tooltip_style(),
        }

    deck_kwargs: dict[str, Any] = {
        "map_style": PDK_STYLE_MAP.get(basemap_style, "light"),
        "initial_view_state": view_state,
        "layers": active_layers,
        "tooltip": tooltip,
    }
    try:
        deck = pdk.Deck(map_provider="carto", **deck_kwargs)
    except TypeError:
        deck = pdk.Deck(**deck_kwargs)

    selection_event = st.pydeck_chart(
        deck,
        use_container_width=True,
        on_select="rerun",
        selection_mode="single-object",
        key="national_map",
    )

    st.markdown(
        build_map_legend_html(
            is_stress_mode=is_stress_mode,
            show_arcs=show_arcs and not lod_notes["arcs_guarded"],
        ),
        unsafe_allow_html=True,
    )

    summary_text = (
        f"Governing jurisdiction: {iso_names_str}. "
        f"Render mode: {render_mode}. "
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
