"""2D Folium boundary map and 3D PyDeck telemetry layer construction & rendering."""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import urlparse

import folium
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
import streamlit_folium
from folium.plugins import Draw

from a11y_helpers import (
    RENDER_ALERT_CHANNEL,
    announce_live_channel,
)
from grid_domain import build_tooltip_html
from simulator.data_access import (
    _get_secret,
    validate_custom_polygon,
)
from ui_theme import DEFAULT_BASEMAP_STYLE, get_basemap_palette

try:
    import a11y_controls as _a11y_controls
except ImportError:
    _a11y_controls = None


MAX_HALO_CHARGERS = 1500
MAX_SAFE_ARCS = 12000
MAX_FORCED_ARCS = 5000
DEFAULT_TOP_N_ARCS = 1000
MAX_ARC_SPAN_MILES = 150.0
LOD_CANDIDATE_RENDER_CAP = 4500
LOD_CHARGER_RENDER_CAP = 4500
LOD_TRANSMISSION_RENDER_CAP = 2500

CANDIDATE_LAYER_COLUMNS: tuple[str, ...] = (
    "source_lon",
    "source_lat",
    "pillar_color",
    "elevation",
    "site_title",
    "status",
    "dist_miles_str",
    "trans_dist_miles_str",
    "stress_display",
    "site_iso_name",
    "site_iso_code",
    "site_load_display",
    "target_lat",
    "target_lon",
    "nearest_charger",
    "dist_miles",
)
CANDIDATE_SCATTER_REQUIRED_COLUMNS: tuple[str, ...] = (
    "source_lon",
    "source_lat",
    "pillar_color",
)
CANDIDATE_COLUMN_REQUIRED_COLUMNS: tuple[str, ...] = (
    "source_lon",
    "source_lat",
    "pillar_color",
    "elevation",
)
CHARGER_CORE_LAYER_COLUMNS: tuple[str, ...] = (
    "lon",
    "lat",
    "color_core",
    "site_title",
    "status",
    "dist_miles_str",
    "trans_dist_miles_str",
    "stress_display",
    "site_iso_name",
    "site_iso_code",
    "site_load_display",
    "dist_miles",
)
CHARGER_CORE_REQUIRED_COLUMNS: tuple[str, ...] = (
    "lon",
    "lat",
    "color_core",
)
CHARGER_HALO_LAYER_COLUMNS: tuple[str, ...] = (
    "lon",
    "lat",
    "color_halo",
)
ARC_LAYER_COLUMNS: tuple[str, ...] = (
    "source_lon",
    "source_lat",
    "target_lon",
    "target_lat",
    "arc_color",
    "arc_target_color",
    "arc_width",
    "arc_height",
)
TRANSMISSION_LAYER_COLUMNS: tuple[str, ...] = (
    "path",
    "color",
    "width",
)

RENDER_MODES = [
    "Bucketed LOD Columns (Fastest)",
    "Uncapped Scatter / Columns (All Points)",
    "HexagonLayer (All Points)",
    "HeatmapLayer (All Points)",
]

DEFAULT_MAP_CENTER = [39.8283, -98.5795]
DEFAULT_MAP_ZOOM = 4

STYLE_MAP = {
    "Positron": "light_all",
    "Voyager": "voyager",
    "Dark Matter": "dark_all",
}

PDK_STYLE_MAP: dict[str, str] = {
    "Positron": "light",
    "Voyager": "road",
    "Dark Matter": "dark",
}


def clear_focus_state(session_state) -> None:
    """Clear local zoom focus coordinates and any temporary Zoom-to-Bin mode override."""
    session_state.pop("lod_focus_point", None)
    session_state.pop("lod_focus_render_mode", None)


def sync_focus_state_for_scope(session_state, scope_signature: str) -> bool:
    """Reset local focus and active selection state whenever the region or boundary changes."""
    previous_scope = session_state.get("active_scope_signature")
    changed = previous_scope is not None and previous_scope != scope_signature
    if changed:
        clear_focus_state(session_state)
        session_state.pop("active_selected_site_record", None)
        session_state.pop("active_selected_site_type", None)
        session_state.pop("last_toasted_site_key", None)
    session_state["active_scope_signature"] = scope_signature
    return changed


def resolve_effective_render_mode(
    render_mode: str,
    focus_point: tuple[float, float] | None,
    focus_render_mode: str | None = None,
) -> str:
    """Switch from HexagonLayer to individual clickable columns after clicking Zoom to Bin."""
    if focus_point and focus_render_mode and render_mode == "HexagonLayer (All Points)":
        return focus_render_mode
    return render_mode


def build_deck_tooltip(effective_render_mode: str) -> dict[str, Any] | bool:
    """Build the PyDeck hover tooltip for the active render mode."""
    if effective_render_mode == "HeatmapLayer (All Points)":
        return False
    style = {
        "backgroundColor": "rgba(13, 17, 23, 0.96)",
        "color": "#f0f6fc",
        "border": "1px solid #3d444d",
        "borderRadius": "6px",
        "fontSize": "0.8125rem",
    }
    if effective_render_mode == "HexagonLayer (All Points)":
        return {
            "html": (
                "<b>Aggregated Density Bin</b><br/>"
                "Elevation Value: {elevationValue}<br/>"
                "Color Value: {colorValue}"
            ),
            "style": style,
        }
    return {
        "html": build_tooltip_html(include_iso_telemetry=True),
        "style": style,
    }


def compute_zoom_for_bounds(
    bounds: tuple[float, float, float, float],
    map_width_px: int = 900,
    map_height_px: int = 600,
    min_zoom: float = 3.0,
    max_zoom: float = 14.0,
) -> float:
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


ALLOWED_TILE_PROXY_SCHEMES = {"http", "https"}


def _sanitize_tile_proxy_url(raw_url: str | None) -> str | None:
    """Validate an optional TILE_PROXY_URL against allowed schemes or built-in tile names."""
    if not raw_url:
        return None
    candidate = str(raw_url).strip()
    if not candidate:
        return None
    if "://" in candidate:
        parsed = urlparse(candidate)
        if parsed.scheme.lower() not in ALLOWED_TILE_PROXY_SCHEMES or not parsed.netloc:
            return None
        return candidate
    if ":" in candidate:
        return None
    return candidate


def create_folium_map(
    style_key: str,
    center: list[float],
    zoom: float,
    tile_proxy_url: str | None = None,
    boundary_geojson: dict[str, Any] | None = None,
    saved_geojson: dict[str, Any] | None = None,
) -> folium.Map:
    raw_proxy_url = tile_proxy_url if tile_proxy_url is not None else _get_secret("TILE_PROXY_URL")
    validated_proxy_url = _sanitize_tile_proxy_url(raw_proxy_url)
    style_slug = STYLE_MAP.get(style_key, "voyager")

    if validated_proxy_url:
        tile_url = validated_proxy_url.replace("{style}", style_slug)
    else:
        tile_url = f"https://basemaps.cartocdn.com/rastertiles/{style_slug}/{{z}}/{{x}}/{{y}}.png"

    zoom_start = round(zoom)
    try:
        if "://" in tile_url:
            m = folium.Map(
                location=center,
                zoom_start=zoom_start,
                tiles=tile_url,
                attr="&copy; CARTO",
            )
        else:
            m = folium.Map(
                location=center,
                zoom_start=zoom_start,
                tiles=tile_url,
            )
    except (ValueError, KeyError, TypeError):
        m = folium.Map(
            location=center,
            zoom_start=zoom_start,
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
    ).add_to(m)
    active_geojson = saved_geojson if saved_geojson is not None else boundary_geojson
    if active_geojson:
        palette = get_basemap_palette(style_key)
        boundary_stroke = str(palette["boundary_stroke_hex"])
        boundary_fill = str(palette["boundary_fill_hex"])
        folium.GeoJson(
            active_geojson,
            name="Active Custom Boundary",
            style_function=lambda _, stroke=boundary_stroke, fill=boundary_fill: {
                "color": stroke,
                "weight": 2,
                "fillColor": fill,
                "fillOpacity": 0.15,
            },
        ).add_to(m)
    return m


def _bucket_points_for_lod(
    df: pd.DataFrame,
    lat_col: str,
    lon_col: str,
    max_rows: int,
    priority_col: str | None = None,
    focus_point: tuple[float, float] | None = None,
) -> tuple[pd.DataFrame, bool]:
    if df is None or df.empty or len(df) <= max_rows:
        return df, False

    work = df.copy()
    local_df = pd.DataFrame(columns=work.columns)
    if focus_point is not None:
        f_lat, f_lon = focus_point
        local_mask = ((work[lat_col] - f_lat).abs() <= 0.65) & (
            (work[lon_col] - f_lon).abs() <= 0.65
        )
        local_df = work[local_mask]
        if priority_col and priority_col in local_df.columns and len(local_df) > max_rows:
            local_df = local_df.sort_values(priority_col, ascending=False)
        if len(local_df) >= max_rows:
            return local_df.iloc[:max_rows].copy(), True

    remaining_budget = max_rows - len(local_df)
    regional_work = work.drop(index=local_df.index) if not local_df.empty else work
    grid_deg = 0.08 if len(regional_work) > 15000 else 0.04
    regional_work = regional_work.copy()
    regional_work["_b_lat"] = (regional_work[lat_col] / grid_deg).round()
    regional_work["_b_lon"] = (regional_work[lon_col] / grid_deg).round()

    if priority_col and priority_col in regional_work.columns:
        regional_work = regional_work.sort_values(priority_col, ascending=False)
    bucketed = regional_work.drop_duplicates(subset=["_b_lat", "_b_lon"], keep="first").drop(
        columns=["_b_lat", "_b_lon"]
    )
    if len(bucketed) > remaining_budget:
        bucketed = bucketed.iloc[:remaining_budget].copy()

    if not local_df.empty:
        return pd.concat([local_df, bucketed], ignore_index=True).iloc[:max_rows].copy(), True
    return bucketed, True


def _build_all_points_density_df(
    candidates_df: pd.DataFrame,
    chargers_df: pd.DataFrame,
    show_candidates: bool,
    show_chargers: bool,
    is_stress_mode: bool,
) -> pd.DataFrame:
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


def _project_layer_df(
    df: pd.DataFrame,
    allowlist: tuple[str, ...],
    required_visual_columns: tuple[str, ...] = (),
    layer_id: str = "",
) -> pd.DataFrame:
    missing_required = [col for col in required_visual_columns if col not in df.columns]
    if missing_required:
        layer_label = f" for layer '{layer_id}'" if layer_id else ""
        raise ValueError(
            f"Missing required visual columns{layer_label}: {', '.join(missing_required)}"
        )
    selected = [col for col in allowlist if col in df.columns]
    return df[selected].copy()


def _ensure_arc_target_chargers_included(
    charger_render: pd.DataFrame | None,
    chargers_df: pd.DataFrame | None,
    layers: Sequence[pdk.Layer],
) -> pd.DataFrame | None:
    """Restore any arc target EV hubs dropped during LOD bucketing so arcs land on clickable hubs."""
    if chargers_df is None or chargers_df.empty or not {"lon", "lat"}.issubset(chargers_df.columns):
        return charger_render

    arc_layer = next(
        (
            layer
            for layer in reversed(layers)
            if getattr(layer, "id", None) == "charger_distance_arcs"
        ),
        None,
    )
    if arc_layer is None:
        return charger_render

    arc_data = getattr(arc_layer, "data", None)
    if not isinstance(arc_data, pd.DataFrame) or arc_data.empty:
        return charger_render
    if not {"target_lon", "target_lat"}.issubset(arc_data.columns):
        return charger_render

    target_coords = set(
        zip(
            pd.to_numeric(arc_data["target_lon"], errors="coerce").round(5),
            pd.to_numeric(arc_data["target_lat"], errors="coerce").round(5),
            strict=True,
        )
    )
    if not target_coords:
        return charger_render

    existing_coords: set[tuple[float, float]] = set()
    if charger_render is not None and not charger_render.empty:
        existing_coords = set(
            zip(
                pd.to_numeric(charger_render["lon"], errors="coerce").round(5),
                pd.to_numeric(charger_render["lat"], errors="coerce").round(5),
                strict=True,
            )
        )

    missing_coords = target_coords - existing_coords
    if not missing_coords:
        return charger_render

    all_coords = list(
        zip(
            pd.to_numeric(chargers_df["lon"], errors="coerce").round(5),
            pd.to_numeric(chargers_df["lat"], errors="coerce").round(5),
            strict=True,
        )
    )
    match_mask = [coord in missing_coords for coord in all_coords]
    if not any(match_mask):
        return charger_render

    restored = chargers_df.loc[match_mask]
    if charger_render is None or charger_render.empty:
        return restored.drop_duplicates(subset=["lon", "lat"], keep="first").copy()
    return (
        pd.concat([charger_render, restored], ignore_index=True)
        .drop_duplicates(subset=["lon", "lat"], keep="first")
        .copy()
    )


def _extract_coord_set(
    selected_site: Mapping[str, Any] | None,
    pinned_sites: Sequence[Mapping[str, Any]] | None,
    decimals: int = 5,
) -> set[tuple[float, float]]:
    """Extract normalized (lat, lon) coordinate keys for selected and pinned sites."""
    coords: set[tuple[float, float]] = set()
    items: list[Any] = [*(pinned_sites or ())]
    if selected_site is not None:
        items.append(selected_site)
    for item in items:
        if not isinstance(item, Mapping):
            continue
        raw_lat = item.get("source_lat", item.get("lat"))
        raw_lon = item.get("source_lon", item.get("lon"))
        try:
            lat = float(raw_lat)
            lon = float(raw_lon)
        except (TypeError, ValueError):
            continue
        if math.isfinite(lat) and math.isfinite(lon):
            coords.add((round(lat, decimals), round(lon, decimals)))
    return coords


def _ensure_priority_candidates_included(
    cand_render: pd.DataFrame | None,
    candidates_df: pd.DataFrame | None,
    selected_site: Mapping[str, Any] | None,
    pinned_sites: Sequence[Mapping[str, Any]] | None,
) -> pd.DataFrame | None:
    """Ensure active selected and pinned candidate sites stay in cand_render and remain clickable."""
    if candidates_df is None or candidates_df.empty:
        return cand_render
    if not {"source_lat", "source_lon"}.issubset(candidates_df.columns):
        return cand_render

    priority_coords = _extract_coord_set(selected_site, pinned_sites)
    if not priority_coords:
        return cand_render

    all_coords = list(
        zip(
            pd.to_numeric(candidates_df["source_lat"], errors="coerce").round(5),
            pd.to_numeric(candidates_df["source_lon"], errors="coerce").round(5),
            strict=True,
        )
    )
    match_mask = [coord in priority_coords for coord in all_coords]
    if not any(match_mask):
        return cand_render

    priority_rows = candidates_df.loc[match_mask]
    if cand_render is None or cand_render.empty:
        return priority_rows.drop_duplicates(
            subset=["source_lat", "source_lon"], keep="first"
        ).copy()
    return (
        pd.concat([priority_rows, cand_render], ignore_index=True)
        .drop_duplicates(subset=["source_lat", "source_lon"], keep="first")
        .copy()
    )


def _append_guarded_arc_layer(
    layers: list[pdk.Layer],
    candidates_df: pd.DataFrame,
    show_arcs: bool,
    show_candidates: bool,
    force_arcs: bool,
    lod_notes: dict[str, Any],
    top_n_arcs: int = DEFAULT_TOP_N_ARCS,
    is_stress_mode: bool = True,
    basemap_style: str = DEFAULT_BASEMAP_STYLE,
    selected_site: Mapping[str, Any] | None = None,
    pinned_sites: Sequence[Mapping[str, Any]] | None = None,
) -> None:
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
    priority_coords = _extract_coord_set(selected_site, pinned_sites)
    if priority_coords:
        arc_coords = list(
            zip(
                pd.to_numeric(arc_df["source_lat"], errors="coerce").round(5),
                pd.to_numeric(arc_df["source_lon"], errors="coerce").round(5),
                strict=True,
            )
        )
        is_priority = pd.Series([c in priority_coords for c in arc_coords], index=arc_df.index)
        if is_priority.any():
            arc_df = pd.concat(
                [arc_df.loc[is_priority], arc_df.loc[~is_priority]], ignore_index=True
            )
    cap = min(max(1, int(top_n_arcs)), MAX_FORCED_ARCS) if force_arcs else max(1, int(top_n_arcs))
    if len(arc_df) > cap:
        arc_df = arc_df.iloc[:cap].copy()
        lod_notes["arcs_sampled"] = len(arc_df)

    scores = pd.to_numeric(arc_df[sort_col], errors="coerce").fillna(0.0)
    s_min, s_max = float(scores.min()), float(scores.max())
    norm = (
        (scores - s_min) / (s_max - s_min) if s_max > s_min else pd.Series(0.6, index=arc_df.index)
    )

    palette = get_basemap_palette(basemap_style)
    arc_min_alpha = int(palette["arc_min_alpha"])
    arc_max_alpha = max(arc_min_alpha, 240)
    fallback_arc = list(palette["arc_critical_rgba"])

    arc_df["arc_width"] = (1.1 + norm * 3.9).round(2)
    arc_df["arc_height"] = (0.35 + norm * 0.90).round(2)
    arc_df["arc_color"] = [
        [c[0], c[1], c[2], int(arc_min_alpha + n * (arc_max_alpha - arc_min_alpha))]
        if isinstance(c, (list, tuple)) and len(c) >= 3
        else list(fallback_arc)
        for c, n in zip(arc_df["arc_color"], norm, strict=True)
    ]

    arc_layer_df = _project_layer_df(
        arc_df,
        ARC_LAYER_COLUMNS,
        required_visual_columns=ARC_LAYER_COLUMNS,
        layer_id="charger_distance_arcs",
    )

    layers.append(
        pdk.Layer(
            "ArcLayer",
            id="charger_distance_arcs",
            data=arc_layer_df,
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
    lod_notes["arcs_rendered"] = len(arc_layer_df)


def _append_pinned_sites_highlight_layer(
    layers: list[pdk.Layer],
    pinned_sites: Sequence[Mapping[str, Any]] | None,
    lod_notes: dict[str, Any],
    basemap_style: str = DEFAULT_BASEMAP_STYLE,
) -> None:
    """Append a pixel-clamped, translucent halo ring overlay for all pinned comparison finalists."""
    if not pinned_sites:
        return

    base_rgba = list(get_basemap_palette(basemap_style)["pinned_ring_rgba"])
    r_ch, g_ch, b_ch = int(base_rgba[0]), int(base_rgba[1]), int(base_rgba[2])
    fill_rgba = [r_ch, g_ch, b_ch, 34]
    line_rgba = [r_ch, g_ch, b_ch, 225]

    rows: list[dict[str, Any]] = []
    for idx, site in enumerate(pinned_sites, start=1):
        raw_lat = site.get("source_lat", site.get("lat"))
        raw_lon = site.get("source_lon", site.get("lon"))
        try:
            lat = float(raw_lat)
            lon = float(raw_lon)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(lat) and math.isfinite(lon)):
            continue
        rows.append(
            {
                "source_lon": lon,
                "source_lat": lat,
                "site_title": str(site.get("site_title", f"Finalist #{idx}")),
                "pin_order": idx,
                "ring_fill_color": fill_rgba,
                "ring_line_color": line_rgba,
            }
        )

    if not rows:
        return

    pinned_df = pd.DataFrame(rows)
    layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            id="pinned_comparison_sites",
            data=pinned_df,
            get_position=["source_lon", "source_lat"],
            filled=True,
            stroked=True,
            get_fill_color="ring_fill_color",
            get_line_color="ring_line_color",
            get_line_width=2.5,
            line_width_units="pixels",
            line_width_min_pixels=2,
            line_width_max_pixels=3,
            radius_units="pixels",
            get_radius=14,
            radius_min_pixels=10,
            radius_max_pixels=18,
            pickable=False,
            auto_highlight=False,
        )
    )
    lod_notes["pinned_rendered"] = len(pinned_df)


def _append_selected_site_beacon_layer(
    layers: list[pdk.Layer],
    selected_site: Mapping[str, Any] | None,
    lod_notes: dict[str, Any],
    basemap_style: str = DEFAULT_BASEMAP_STYLE,
) -> None:
    """Append a translucent selection beacon around the currently clicked/active site."""
    if not selected_site:
        return

    raw_lat = selected_site.get("source_lat", selected_site.get("lat"))
    raw_lon = selected_site.get("source_lon", selected_site.get("lon"))
    if raw_lat is None or raw_lon is None:
        pos = selected_site.get("position")
        if isinstance(pos, (list, tuple)) and len(pos) >= 2:
            raw_lon, raw_lat = pos[0], pos[1]
    try:
        lat = float(raw_lat)
        lon = float(raw_lon)
    except (TypeError, ValueError):
        return
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return

    is_light = str(basemap_style).strip().lower() in {"positron", "voyager", "light", "road"}
    fill_rgba = [0, 100, 120, 44] if is_light else [0, 229, 255, 44]
    line_rgba = [0, 100, 120, 245] if is_light else [0, 229, 255, 245]

    selected_df = pd.DataFrame(
        [
            {
                "source_lon": lon,
                "source_lat": lat,
                "site_title": str(selected_site.get("site_title", "Selected Site")),
                "beacon_fill_color": fill_rgba,
                "beacon_line_color": line_rgba,
            }
        ]
    )
    layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            id="active_selected_site",
            data=selected_df,
            get_position=["source_lon", "source_lat"],
            filled=True,
            stroked=True,
            get_fill_color="beacon_fill_color",
            get_line_color="beacon_line_color",
            get_line_width=3.0,
            line_width_units="pixels",
            line_width_min_pixels=2,
            line_width_max_pixels=3,
            radius_units="pixels",
            get_radius=19,
            radius_min_pixels=15,
            radius_max_pixels=24,
            pickable=False,
            auto_highlight=False,
        )
    )
    lod_notes["selected_rendered"] = 1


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
    pinned_sites: Sequence[Mapping[str, Any]] | None = None,
    basemap_style: str = DEFAULT_BASEMAP_STYLE,
    selected_site: Mapping[str, Any] | None = None,
) -> tuple[list[pdk.Layer], dict[str, Any]]:
    layers: list[pdk.Layer] = []
    lod_notes: dict[str, Any] = {
        "candidates_rendered": 0,
        "chargers_rendered": 0,
        "transmission_rendered": 0,
        "arcs_rendered": 0,
        "arcs_sampled": 0,
        "pinned_rendered": 0,
        "selected_rendered": 0,
        "bucketed": False,
        "arcs_guarded": False,
        "halos_guarded": False,
        "mode": render_mode,
    }

    is_uncapped_point_mode = bool(
        uncapped_all_points or render_mode == "Uncapped Scatter / Columns (All Points)"
    )

    if show_transmission and not trans_df.empty:
        trans_render = trans_df
        if zoom < 6.5 and not is_uncapped_point_mode and "voltage" in trans_render.columns:
            backbone = trans_render[trans_render["voltage"] >= 230]
            if not backbone.empty:
                trans_render = backbone
        if len(trans_render) > LOD_TRANSMISSION_RENDER_CAP:
            trans_render = trans_render.iloc[:LOD_TRANSMISSION_RENDER_CAP]
        trans_layer_df = _project_layer_df(
            trans_render,
            TRANSMISSION_LAYER_COLUMNS,
            required_visual_columns=TRANSMISSION_LAYER_COLUMNS,
            layer_id="transmission_lines_layer",
        )
        lod_notes["transmission_rendered"] = len(trans_layer_df)
        layers.append(
            pdk.Layer(
                "PathLayer",
                id="transmission_lines_layer",
                data=trans_layer_df,
                get_path="path",
                get_color="color",
                width_units="pixels",
                width_scale=1,
                width_min_pixels=1.5,
                width_max_pixels=5,
                get_width="width",
                pickable=False,
            )
        )

    # Full-dataset aggregated density views (ZERO rows dropped)
    if render_mode in ("HexagonLayer (All Points)", "HeatmapLayer (All Points)"):
        density_df = _build_all_points_density_df(
            candidates_df=candidates_df,
            chargers_df=chargers_df,
            show_candidates=show_candidates,
            show_chargers=show_chargers,
            is_stress_mode=is_stress_mode,
        )
        lod_notes["candidates_rendered"] = len(candidates_df) if show_candidates else 0
        lod_notes["chargers_rendered"] = len(chargers_df) if show_chargers else 0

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
            basemap_style=basemap_style,
            selected_site=selected_site,
            pinned_sites=pinned_sites,
        )
        _append_pinned_sites_highlight_layer(
            layers, pinned_sites, lod_notes, basemap_style=basemap_style
        )
        _append_selected_site_beacon_layer(
            layers, selected_site, lod_notes, basemap_style=basemap_style
        )
        return layers, lod_notes

    # Point/Column views (bucketed LOD default or uncapped all points)
    if is_uncapped_point_mode:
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
                "suitability_score"
                if "suitability_score" in candidates_df.columns
                else ("real_grid_stress" if "real_grid_stress" in candidates_df.columns else None)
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

    cand_render = _ensure_priority_candidates_included(
        cand_render=cand_render,
        candidates_df=candidates_df,
        selected_site=selected_site,
        pinned_sites=pinned_sites,
    )

    effective_top_n_arcs = (
        min(int(top_n_arcs), 350)
        if (is_uncapped_point_mode and cand_render is not None and len(cand_render) > 5000)
        else int(top_n_arcs)
    )

    _append_guarded_arc_layer(
        layers=layers,
        candidates_df=cand_render,
        show_arcs=show_arcs,
        show_candidates=show_candidates,
        force_arcs=force_arcs,
        lod_notes=lod_notes,
        top_n_arcs=effective_top_n_arcs,
        is_stress_mode=is_stress_mode,
        basemap_style=basemap_style,
        selected_site=selected_site,
        pinned_sites=pinned_sites,
    )

    if show_chargers and lod_notes["bucketed"]:
        charger_render = _ensure_arc_target_chargers_included(
            charger_render=charger_render,
            chargers_df=chargers_df,
            layers=layers,
        )

    if show_candidates and cand_render is not None and not cand_render.empty:
        lod_notes["candidates_rendered"] = len(cand_render)
        ngs_mod = sys.modules.get("national_grid_simulator")
        effective_max_safe_arcs = (
            getattr(ngs_mod, "MAX_SAFE_ARCS", MAX_SAFE_ARCS)
            if ngs_mod is not None
            else MAX_SAFE_ARCS
        )
        if len(cand_render) > effective_max_safe_arcs:
            cand_layer_df = _project_layer_df(
                cand_render,
                CANDIDATE_LAYER_COLUMNS,
                required_visual_columns=CANDIDATE_SCATTER_REQUIRED_COLUMNS,
                layer_id="candidate_sites",
            )
            layers.append(
                pdk.Layer(
                    "ScatterplotLayer",
                    id="candidate_sites",
                    data=cand_layer_df,
                    get_position=["source_lon", "source_lat"],
                    filled=True,
                    get_fill_color="pillar_color",
                    radius_units="meters",
                    get_radius=180,
                    radius_min_pixels=4,
                    radius_max_pixels=9,
                    pickable=True,
                    auto_highlight=True,
                )
            )
        else:
            cand_layer_df = _project_layer_df(
                cand_render,
                CANDIDATE_LAYER_COLUMNS,
                required_visual_columns=CANDIDATE_COLUMN_REQUIRED_COLUMNS,
                layer_id="candidate_sites",
            )
            layers.append(
                pdk.Layer(
                    "ColumnLayer",
                    id="candidate_sites",
                    data=cand_layer_df,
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
                    auto_highlight=True,
                )
            )

    if show_chargers and charger_render is not None and not charger_render.empty:
        lod_notes["chargers_rendered"] = len(charger_render)
        palette = get_basemap_palette(basemap_style)
        default_core_rgba = [int(v) for v in palette["hub_rgba"]]
        default_halo_rgba = [int(v) for v in palette["hub_halo_rgba"]]

        def _resolve_rgba(color: Any, fallback_rgba: list[int]) -> list[int]:
            if isinstance(color, (list, tuple, np.ndarray)) and len(color) >= 4:
                return [int(color[0]), int(color[1]), int(color[2]), int(color[3])]
            if isinstance(color, (list, tuple, np.ndarray)) and len(color) == 3:
                return [int(color[0]), int(color[1]), int(color[2]), fallback_rgba[3]]
            return list(fallback_rgba)

        core_df = _project_layer_df(
            charger_render,
            CHARGER_CORE_LAYER_COLUMNS,
            required_visual_columns=CHARGER_CORE_REQUIRED_COLUMNS,
            layer_id="charger_core",
        )
        core_df["color_core"] = [_resolve_rgba(c, default_core_rgba) for c in core_df["color_core"]]

        if len(core_df) <= MAX_HALO_CHARGERS:
            halo_df = _project_layer_df(
                charger_render,
                CHARGER_HALO_LAYER_COLUMNS,
                required_visual_columns=CHARGER_HALO_LAYER_COLUMNS,
                layer_id="charger_halo",
            )
            halo_df["color_halo"] = [
                _resolve_rgba(c, default_halo_rgba) for c in halo_df["color_halo"]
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
                    line_width_min_pixels=1,
                    line_width_max_pixels=2,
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
                auto_highlight=True,
            )
        )

    _append_pinned_sites_highlight_layer(
        layers, pinned_sites, lod_notes, basemap_style=basemap_style
    )
    _append_selected_site_beacon_layer(
        layers, selected_site, lod_notes, basemap_style=basemap_style
    )
    return layers, lod_notes


def parse_map_selection(map_selection: Any) -> tuple[dict[str, Any] | None, str | None]:
    if not map_selection:
        return None, None
    selection_obj = (
        map_selection.get("selection")
        if isinstance(map_selection, Mapping)
        else getattr(map_selection, "selection", None)
    )
    if not isinstance(selection_obj, Mapping):
        return None, None
    sel_objects = selection_obj.get("objects", {})
    if not isinstance(sel_objects, Mapping):
        return None, None
    if sel_objects.get("candidate_sites"):
        return sel_objects["candidate_sites"][0], "candidate"
    if sel_objects.get("charger_core"):
        return sel_objects["charger_core"][0], "charger"
    if sel_objects.get("all_points_hexagon"):
        return sel_objects["all_points_hexagon"][0], "hexagon"
    return None, None


def render_custom_boundary_selector(
    basemap_style: str,
    map_center: list[float],
    map_zoom: float,
    active_polygon: Any = None,
    live_channels: Any = None,
) -> Any:
    """Render the single custom-boundary coordinate form + Folium draw map path."""
    coord_form_fn = getattr(_a11y_controls, "render_coordinate_boundary_form", None)
    if callable(coord_form_fn):
        try:
            form_polygon = coord_form_fn(
                state_key="drawn_polygon_geojson",
                source_key="custom_boundary_source",
                map_key_prefix="boundary_map_view",
                live_channels=live_channels,
            )
        except TypeError:
            form_polygon = coord_form_fn(
                state_key="drawn_polygon_geojson",
                source_key="custom_boundary_source",
                map_key_prefix="boundary_map_view",
            )
        if form_polygon is not None:
            form_geojson = (
                form_polygon
                if isinstance(form_polygon, dict)
                else getattr(form_polygon, "__geo_interface__", None)
            )
            validated_form_polygon, form_validation_error = validate_custom_polygon(form_geojson)
            if form_validation_error or validated_form_polygon is None:
                err_msg = f"Invalid custom boundary: {form_validation_error or 'Boundary validation failed.'}"
                st.warning(err_msg)
                announce_live_channel(
                    RENDER_ALERT_CHANNEL,
                    err_msg,
                    registry=live_channels,
                    deduplicate=False,
                )
                st.session_state.pop("drawn_polygon_geojson", None)
                st.stop()
            active_polygon = validated_form_polygon

    saved_geojson = st.session_state.get("drawn_polygon_geojson")
    validated_saved_polygon = None
    saved_validation_error = None
    if saved_geojson:
        validated_saved_polygon, saved_validation_error = validate_custom_polygon(saved_geojson)

    map_saved_geojson = (
        validated_saved_polygon.__geo_interface__
        if validated_saved_polygon is not None and not saved_validation_error
        else None
    )
    m = create_folium_map(basemap_style, map_center, map_zoom, saved_geojson=map_saved_geojson)
    draw_map_key = f"interactive_map_{st.session_state['draw_reset_nonce']}"

    boundary_status = (
        "An active custom boundary polygon is loaded."
        if map_saved_geojson is not None
        else "No custom boundary polygon is currently drawn."
    )
    folium_summary = (
        f"Centered at ({map_center[0]:.3f}, {map_center[1]:.3f}), zoom {map_zoom:.1f}, "
        f"basemap {basemap_style}. {boundary_status} "
        "Use the Keyboard & Coordinate Boundary Input form above as a keyboard-accessible alternative."
    )
    accessible_folium_fn = getattr(_a11y_controls, "render_accessible_folium_map", None)
    if callable(accessible_folium_fn):
        draw_output = accessible_folium_fn(
            m,
            accessible_name="Interactive 2D Custom Boundary Drawing Map",
            summary_title="2D Custom Boundary Drawing Map Summary",
            summary_text=folium_summary,
            width="100%",
            height=400,
            center=tuple(map_center),
            zoom=map_zoom,
            key=draw_map_key,
        )
    else:
        draw_output = streamlit_folium.st_folium(
            m,
            width="100%",
            height=400,
            center=tuple(map_center),
            zoom=map_zoom,
            key=draw_map_key,
        )
    if draw_output and draw_output.get("last_active_drawing"):
        geom_dict = draw_output["last_active_drawing"].get("geometry")
        if geom_dict:
            validated_polygon, validation_error = validate_custom_polygon(geom_dict)
            if validation_error or validated_polygon is None:
                err_msg = (
                    f"Invalid custom boundary: {validation_error or 'Boundary validation failed.'}"
                )
                st.warning(err_msg)
                announce_live_channel(
                    RENDER_ALERT_CHANNEL,
                    err_msg,
                    registry=live_channels,
                    deduplicate=False,
                )
                st.stop()
            import json as _json

            st.session_state["drawn_polygon_geojson"] = _json.loads(
                _json.dumps(validated_polygon.__geo_interface__)
            )
            active_polygon = validated_polygon
    elif saved_geojson and active_polygon is None:
        if saved_validation_error or validated_saved_polygon is None:
            err_msg = f"Invalid custom boundary: {saved_validation_error or 'Boundary validation failed.'}"
            st.warning(err_msg)
            announce_live_channel(
                RENDER_ALERT_CHANNEL,
                err_msg,
                registry=live_channels,
                deduplicate=False,
            )
            st.session_state.pop("drawn_polygon_geojson", None)
            st.stop()
        active_polygon = validated_saved_polygon

    return active_polygon
