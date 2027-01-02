"""2D Folium boundary map and 3D PyDeck telemetry layer construction & rendering."""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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
MAP_LAYER_CACHE_TTL = 1800
MAP_LAYER_CACHE_MAX_ENTRIES = 32
_COORD_KEY_STRIDE = 1_000_000_000
_COORD_KEY_LON_OFFSET = 500_000_000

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


def _encode_coord_keys(
    lat_values: Any,
    lon_values: Any,
    decimals: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode rounded (lat, lon) coordinate pairs into int64 keys using vectorized NumPy ops."""
    lat_arr = np.asarray(pd.to_numeric(lat_values, errors="coerce"), dtype=np.float64)
    lon_arr = np.asarray(pd.to_numeric(lon_values, errors="coerce"), dtype=np.float64)
    finite_mask = np.isfinite(lat_arr) & np.isfinite(lon_arr)
    keys = np.empty(len(lat_arr), dtype=np.int64)
    if finite_mask.any():
        scale = float(10**decimals)
        lat_int = np.rint(lat_arr[finite_mask] * scale).astype(np.int64)
        lon_int = np.rint(lon_arr[finite_mask] * scale).astype(np.int64)
        keys[finite_mask] = lat_int * _COORD_KEY_STRIDE + (lon_int + _COORD_KEY_LON_OFFSET)
    return keys, finite_mask


def _coord_tuples_to_keys(
    coords: set[tuple[float, float]],
    decimals: int = 5,
) -> np.ndarray:
    """Encode a set of (lat, lon) float tuples into a 1D int64 NumPy key array."""
    if not coords:
        return np.empty(0, dtype=np.int64)
    scale = float(10**decimals)
    arr = np.fromiter(
        (
            round(lat * scale) * _COORD_KEY_STRIDE + (round(lon * scale) + _COORD_KEY_LON_OFFSET)
            for lat, lon in coords
        ),
        dtype=np.int64,
        count=len(coords),
    )
    return arr


def _match_coord_keys(
    lat_values: Any,
    lon_values: Any,
    target_keys: np.ndarray,
    decimals: int = 5,
) -> np.ndarray:
    """Return a boolean NumPy mask where finite (lat, lon) pairs match target_keys."""
    if target_keys.size == 0:
        return np.zeros(len(lat_values), dtype=bool)
    keys, finite_mask = _encode_coord_keys(lat_values, lon_values, decimals=decimals)
    mask = np.zeros(len(keys), dtype=bool)
    if finite_mask.any():
        mask[finite_mask] = np.isin(keys[finite_mask], target_keys)
    return mask


def _normalize_rgba_series(series: pd.Series, fallback_rgba: list[int]) -> list[list[int]]:
    """Normalize a Series of RGB/RGBA values into 4-channel integer lists without per-row loops."""
    n = len(series)
    if n == 0:
        return []
    raw_values = series.tolist()
    first = raw_values[0]
    if (
        isinstance(first, list)
        and len(first) == 4
        and all(type(ch) is int for ch in first)
        and all(c is first for c in raw_values)
    ):
        return [first] * n

    arr: np.ndarray | None
    try:
        arr = np.asarray(raw_values, dtype=np.int64)
    except (TypeError, ValueError):
        arr = None

    if arr is not None and arr.ndim == 2 and arr.shape[0] == n and arr.shape[1] >= 3:
        if arr.shape[1] >= 4:
            return arr[:, :4].tolist()
        alpha = np.full((n, 1), int(fallback_rgba[3]), dtype=np.int64)
        return np.hstack((arr[:, :3], alpha)).tolist()

    fallback_copy = [int(v) for v in fallback_rgba]
    fallback_alpha = fallback_copy[3]
    result: list[list[int]] = []
    for color in raw_values:
        if isinstance(color, (list, tuple, np.ndarray)) and len(color) >= 4:
            result.append([int(color[0]), int(color[1]), int(color[2]), int(color[3])])
        elif isinstance(color, (list, tuple, np.ndarray)) and len(color) == 3:
            result.append([int(color[0]), int(color[1]), int(color[2]), fallback_alpha])
        else:
            result.append(list(fallback_copy))
    return result


def _blend_arc_colors_rgba(
    raw_colors: pd.Series,
    norm: pd.Series,
    arc_min_alpha: int,
    arc_max_alpha: int,
    fallback_arc: list[int],
) -> list[list[int]]:
    """Apply normalized alpha weights to arc source colors using vectorized NumPy ops."""
    n = len(raw_colors)
    if n == 0:
        return []
    raw_list = raw_colors.tolist()
    alpha_arr = (
        arc_min_alpha
        + norm.to_numpy(dtype=np.float64, copy=False) * (arc_max_alpha - arc_min_alpha)
    ).astype(np.int64)

    arr: np.ndarray | None
    try:
        arr = np.asarray(raw_list, dtype=np.int64)
    except (TypeError, ValueError):
        arr = None

    if arr is not None and arr.ndim == 2 and arr.shape[0] == n and arr.shape[1] >= 3:
        return np.column_stack((arr[:, :3], alpha_arr)).tolist()

    fallback_copy = [int(v) for v in fallback_arc]
    return [
        [int(c[0]), int(c[1]), int(c[2]), int(a)]
        if isinstance(c, (list, tuple, np.ndarray)) and len(c) >= 3
        else list(fallback_copy)
        for c, a in zip(raw_list, alpha_arr.tolist(), strict=True)
    ]


def _extract_arc_target_keys_from_layer(arc_layer: pdk.Layer | None) -> np.ndarray:
    """Extract unique int64 (target_lat, target_lon) keys from an ArcLayer."""
    if arc_layer is None:
        return np.empty(0, dtype=np.int64)
    arc_data = getattr(arc_layer, "data", None)
    if isinstance(arc_data, pd.DataFrame):
        if arc_data.empty or not {"target_lon", "target_lat"}.issubset(arc_data.columns):
            return np.empty(0, dtype=np.int64)
        keys, finite_mask = _encode_coord_keys(arc_data["target_lat"], arc_data["target_lon"])
        return np.unique(keys[finite_mask]) if finite_mask.any() else np.empty(0, dtype=np.int64)
    if isinstance(arc_data, list) and arc_data:
        t_lats = [row.get("target_lat") for row in arc_data if isinstance(row, Mapping)]
        t_lons = [row.get("target_lon") for row in arc_data if isinstance(row, Mapping)]
        if not t_lats:
            return np.empty(0, dtype=np.int64)
        keys, finite_mask = _encode_coord_keys(t_lats, t_lons)
        return np.unique(keys[finite_mask]) if finite_mask.any() else np.empty(0, dtype=np.int64)
    return np.empty(0, dtype=np.int64)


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
    target_keys = _extract_arc_target_keys_from_layer(arc_layer)
    if target_keys.size == 0:
        return charger_render

    if charger_render is not None and not charger_render.empty:
        existing_keys, existing_finite = _encode_coord_keys(
            charger_render["lat"], charger_render["lon"]
        )
        missing_keys = (
            np.setdiff1d(target_keys, existing_keys[existing_finite], assume_unique=False)
            if existing_finite.any()
            else target_keys
        )
    else:
        missing_keys = target_keys

    if missing_keys.size == 0:
        return charger_render

    match_mask = _match_coord_keys(chargers_df["lat"], chargers_df["lon"], missing_keys)
    if not match_mask.any():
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

    priority_keys = _coord_tuples_to_keys(priority_coords)
    match_mask = _match_coord_keys(
        candidates_df["source_lat"], candidates_df["source_lon"], priority_keys
    )
    if not match_mask.any():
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


def _build_arc_layer_from_sorted_df(
    sorted_arc_df: pd.DataFrame,
    sort_col: str,
    cap: int,
    basemap_style: str,
) -> tuple[pdk.Layer, int, int]:
    """Build a projected ArcLayer from a pre-filtered, pre-sorted arc DataFrame."""
    sampled_count = 0
    if len(sorted_arc_df) > cap:
        arc_df = sorted_arc_df.iloc[:cap].copy()
        sampled_count = len(arc_df)
    else:
        arc_df = sorted_arc_df.copy()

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
    arc_df["arc_color"] = _blend_arc_colors_rgba(
        arc_df["arc_color"],
        norm,
        arc_min_alpha=arc_min_alpha,
        arc_max_alpha=arc_max_alpha,
        fallback_arc=fallback_arc,
    )

    arc_layer_df = _project_layer_df(
        arc_df,
        ARC_LAYER_COLUMNS,
        required_visual_columns=ARC_LAYER_COLUMNS,
        layer_id="charger_distance_arcs",
    )

    layer = pdk.Layer(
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
    return layer, len(arc_layer_df), sampled_count


def _prepare_valid_sorted_arc_df(
    candidates_df: pd.DataFrame,
    is_stress_mode: bool,
) -> tuple[pd.DataFrame, str]:
    """Filter valid arc endpoints and sort descending by priority column."""
    arc_df = _filter_valid_arc_endpoints(candidates_df)
    sort_col = (
        "suitability_score"
        if "suitability_score" in arc_df.columns
        else ("real_grid_stress" if is_stress_mode else "dist_miles")
    )
    if arc_df.empty:
        return arc_df, sort_col
    keep_cols = [
        "source_lon",
        "source_lat",
        "target_lon",
        "target_lat",
        "arc_color",
        "arc_target_color",
    ]
    if sort_col not in keep_cols and sort_col in arc_df.columns:
        keep_cols.append(sort_col)
    slim_sorted = arc_df[keep_cols].sort_values(sort_col, ascending=False).reset_index(drop=True)
    return slim_sorted, sort_col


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

    arc_df, sort_col = _prepare_valid_sorted_arc_df(candidates_df, is_stress_mode=is_stress_mode)
    if arc_df.empty:
        return

    priority_coords = _extract_coord_set(selected_site, pinned_sites)
    if priority_coords:
        priority_keys = _coord_tuples_to_keys(priority_coords)
        is_priority = _match_coord_keys(arc_df["source_lat"], arc_df["source_lon"], priority_keys)
        if is_priority.any():
            arc_df = pd.concat(
                [arc_df.loc[is_priority], arc_df.loc[~is_priority]], ignore_index=True
            )

    cap = min(max(1, int(top_n_arcs)), MAX_FORCED_ARCS) if force_arcs else max(1, int(top_n_arcs))
    layer, rendered_count, sampled_count = _build_arc_layer_from_sorted_df(
        arc_df,
        sort_col=sort_col,
        cap=cap,
        basemap_style=basemap_style,
    )
    if sampled_count:
        lod_notes["arcs_sampled"] = sampled_count
    layers.append(layer)
    lod_notes["arcs_rendered"] = rendered_count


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


@dataclass(frozen=True)
class _StaticBaseLayersPayload:
    """Cached static PyDeck base layers and compact metadata for dynamic overlay merging."""

    is_density_mode: bool
    transmission_layer: pdk.Layer | None
    density_layer: pdk.Layer | None
    arc_layer: pdk.Layer | None
    candidate_layer: pdk.Layer | None
    candidate_layer_type: str | None
    charger_halo_layer: pdk.Layer | None
    charger_core_layer: pdk.Layer | None
    cand_coord_keys: np.ndarray
    charger_coord_keys: np.ndarray
    valid_sorted_arc_df: pd.DataFrame | None
    arc_sort_col: str | None
    arc_cap: int
    lod_notes: dict[str, Any]


def _frame_cache_signature(df: pd.DataFrame | None) -> tuple[Any, ...]:
    """Return a lightweight O(1) structural fingerprint for direct callers without an explicit key."""
    if df is None or df.empty:
        return ("empty",)
    cols = tuple(str(c) for c in df.columns)
    probe_cols = (
        df.columns[0],
        "suitability_score",
        "real_grid_stress",
        "dist_miles",
        "voltage",
        "source_lat",
        "lat",
        "pillar_color",
        "color_core",
        "color",
    )
    samples: list[tuple[str, Any, Any]] = []
    seen: set[str] = set()
    for col in probe_cols:
        col_name = str(col)
        if col_name in seen or col not in df.columns:
            continue
        seen.add(col_name)
        first_v = df[col].iloc[0]
        last_v = df[col].iloc[-1]
        samples.append(
            (
                col_name,
                repr(first_v) if isinstance(first_v, (list, dict, np.ndarray)) else first_v,
                repr(last_v) if isinstance(last_v, (list, dict, np.ndarray)) else last_v,
            )
        )
    return (len(df), cols, tuple(samples))


def _build_viewport_dataset_cache_key(
    trans_df: pd.DataFrame | None,
    candidates_df: pd.DataFrame | None,
    chargers_df: pd.DataFrame | None,
) -> tuple[Any, ...]:
    """Build an O(1) fallback dataset cache key when callers omit base_layer_cache_key."""
    return (
        _frame_cache_signature(trans_df),
        _frame_cache_signature(candidates_df),
        _frame_cache_signature(chargers_df),
    )


def _normalize_focus_point_key(
    focus_point: tuple[float, float] | None,
) -> tuple[float, float] | None:
    if focus_point is None:
        return None
    return (round(float(focus_point[0]), 6), round(float(focus_point[1]), 6))


def _build_candidate_pdk_layer(
    data: pd.DataFrame | list[dict[str, Any]],
    *,
    use_scatter: bool,
) -> pdk.Layer:
    if use_scatter:
        return pdk.Layer(
            "ScatterplotLayer",
            id="candidate_sites",
            data=data,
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
    return pdk.Layer(
        "ColumnLayer",
        id="candidate_sites",
        data=data,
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


def _build_charger_halo_pdk_layer(data: pd.DataFrame | list[dict[str, Any]]) -> pdk.Layer:
    return pdk.Layer(
        "ScatterplotLayer",
        id="charger_halo",
        data=data,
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


def _build_charger_core_pdk_layer(data: pd.DataFrame | list[dict[str, Any]]) -> pdk.Layer:
    return pdk.Layer(
        "ScatterplotLayer",
        id="charger_core",
        data=data,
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


@st.cache_data(
    ttl=MAP_LAYER_CACHE_TTL,
    max_entries=MAP_LAYER_CACHE_MAX_ENTRIES,
    show_spinner=False,
)
def _build_static_viewport_base_layers_cached(
    dataset_cache_key: tuple[Any, ...],
    show_transmission: bool,
    show_arcs: bool,
    show_candidates: bool,
    show_chargers: bool,
    is_transmission_backbone_zoom: bool,
    is_coarse_hex_zoom: bool,
    render_mode: str,
    is_stress_mode: bool,
    hex_radius_m: int,
    hex_elevation_scale: float,
    top_n_arcs: int,
    uncapped_all_points: bool,
    force_arcs: bool,
    focus_point: tuple[float, float] | None,
    basemap_style: str,
    effective_max_safe_arcs: int,
    _trans_df: pd.DataFrame,
    _candidates_df: pd.DataFrame,
    _chargers_df: pd.DataFrame,
) -> _StaticBaseLayersPayload:
    """Build and cache static PyDeck base layers without volatile selection/pin state."""
    del dataset_cache_key  # Used solely as a lightweight Streamlit cache key.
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

    transmission_layer: pdk.Layer | None = None
    if show_transmission and _trans_df is not None and not _trans_df.empty:
        trans_render = _trans_df
        if (
            is_transmission_backbone_zoom
            and not is_uncapped_point_mode
            and "voltage" in trans_render.columns
        ):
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
        transmission_layer = pdk.Layer(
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

    def _build_base_arcs(
        arc_source_df: pd.DataFrame | None,
        effective_top_n: int,
    ) -> tuple[pdk.Layer | None, pd.DataFrame | None, str | None, int]:
        cap = (
            min(max(1, int(effective_top_n)), MAX_FORCED_ARCS)
            if force_arcs
            else max(1, int(effective_top_n))
        )
        if not (
            show_arcs and show_candidates and arc_source_df is not None and not arc_source_df.empty
        ):
            return None, None, None, cap
        required = {
            "source_lon",
            "source_lat",
            "target_lon",
            "target_lat",
            "arc_color",
            "arc_target_color",
        }
        if not required.issubset(arc_source_df.columns):
            return None, None, None, cap
        if len(arc_source_df) > MAX_SAFE_ARCS and not force_arcs:
            lod_notes["arcs_guarded"] = True
            return None, None, None, cap

        valid_sorted, sort_col = _prepare_valid_sorted_arc_df(
            arc_source_df, is_stress_mode=is_stress_mode
        )
        if valid_sorted.empty:
            return None, valid_sorted, sort_col, cap

        layer, rendered_count, sampled_count = _build_arc_layer_from_sorted_df(
            valid_sorted,
            sort_col=sort_col,
            cap=cap,
            basemap_style=basemap_style,
        )
        if sampled_count:
            lod_notes["arcs_sampled"] = sampled_count
        lod_notes["arcs_rendered"] = rendered_count
        return layer, valid_sorted, sort_col, cap

    # Full-dataset aggregated density views (ZERO rows dropped)
    if render_mode in ("HexagonLayer (All Points)", "HeatmapLayer (All Points)"):
        density_df = _build_all_points_density_df(
            candidates_df=_candidates_df,
            chargers_df=_chargers_df,
            show_candidates=show_candidates,
            show_chargers=show_chargers,
            is_stress_mode=is_stress_mode,
        )
        lod_notes["candidates_rendered"] = (
            len(_candidates_df) if (show_candidates and _candidates_df is not None) else 0
        )
        lod_notes["chargers_rendered"] = (
            len(_chargers_df) if (show_chargers and _chargers_df is not None) else 0
        )

        density_layer: pdk.Layer | None = None
        if not density_df.empty:
            if render_mode == "HexagonLayer (All Points)":
                zoom_radius = (
                    hex_radius_m if is_coarse_hex_zoom else max(350, int(hex_radius_m * 0.45))
                )
                density_layer = pdk.Layer(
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
            else:
                density_layer = pdk.Layer(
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

        arc_layer, valid_sorted_arc_df, arc_sort_col, arc_cap = _build_base_arcs(
            _candidates_df, top_n_arcs
        )
        return _StaticBaseLayersPayload(
            is_density_mode=True,
            transmission_layer=transmission_layer,
            density_layer=density_layer,
            arc_layer=arc_layer,
            candidate_layer=None,
            candidate_layer_type=None,
            charger_halo_layer=None,
            charger_core_layer=None,
            cand_coord_keys=np.empty(0, dtype=np.int64),
            charger_coord_keys=np.empty(0, dtype=np.int64),
            valid_sorted_arc_df=valid_sorted_arc_df,
            arc_sort_col=arc_sort_col,
            arc_cap=arc_cap,
            lod_notes=lod_notes,
        )

    # Point/Column views (bucketed LOD default or uncapped all points)
    if is_uncapped_point_mode:
        cand_render = _candidates_df
        charger_render = _chargers_df
        lod_notes["bucketed"] = False
    else:
        cand_render, cand_bucketed = _bucket_points_for_lod(
            _candidates_df,
            lat_col="source_lat",
            lon_col="source_lon",
            max_rows=LOD_CANDIDATE_RENDER_CAP,
            priority_col=(
                "suitability_score"
                if _candidates_df is not None and "suitability_score" in _candidates_df.columns
                else (
                    "real_grid_stress"
                    if _candidates_df is not None and "real_grid_stress" in _candidates_df.columns
                    else None
                )
            ),
            focus_point=focus_point,
        )
        charger_render, chg_bucketed = _bucket_points_for_lod(
            _chargers_df,
            lat_col="lat",
            lon_col="lon",
            max_rows=LOD_CHARGER_RENDER_CAP,
            focus_point=focus_point,
        )
        lod_notes["bucketed"] = bool(cand_bucketed or chg_bucketed)

    effective_top_n_arcs = (
        min(int(top_n_arcs), 350)
        if (is_uncapped_point_mode and cand_render is not None and len(cand_render) > 5000)
        else int(top_n_arcs)
    )

    arc_layer, valid_sorted_arc_df, arc_sort_col, arc_cap = _build_base_arcs(
        cand_render, effective_top_n_arcs
    )

    if show_chargers and lod_notes["bucketed"] and arc_layer is not None:
        charger_render = _ensure_arc_target_chargers_included(
            charger_render=charger_render,
            chargers_df=_chargers_df,
            layers=[arc_layer],
        )

    cand_coord_keys = np.empty(0, dtype=np.int64)
    candidate_layer: pdk.Layer | None = None
    candidate_layer_type: str | None = None
    if show_candidates and cand_render is not None and not cand_render.empty:
        lod_notes["candidates_rendered"] = len(cand_render)
        if {"source_lat", "source_lon"}.issubset(cand_render.columns):
            c_keys, c_finite = _encode_coord_keys(
                cand_render["source_lat"], cand_render["source_lon"]
            )
            cand_coord_keys = c_keys[c_finite] if c_finite.any() else np.empty(0, dtype=np.int64)

        use_scatter = len(cand_render) > effective_max_safe_arcs
        cand_layer_df = _project_layer_df(
            cand_render,
            CANDIDATE_LAYER_COLUMNS,
            required_visual_columns=(
                CANDIDATE_SCATTER_REQUIRED_COLUMNS
                if use_scatter
                else CANDIDATE_COLUMN_REQUIRED_COLUMNS
            ),
            layer_id="candidate_sites",
        )
        candidate_layer_type = "ScatterplotLayer" if use_scatter else "ColumnLayer"
        candidate_layer = _build_candidate_pdk_layer(cand_layer_df, use_scatter=use_scatter)

    charger_coord_keys = np.empty(0, dtype=np.int64)
    charger_halo_layer: pdk.Layer | None = None
    charger_core_layer: pdk.Layer | None = None
    if show_chargers and charger_render is not None and not charger_render.empty:
        lod_notes["chargers_rendered"] = len(charger_render)
        if {"lat", "lon"}.issubset(charger_render.columns):
            h_keys, h_finite = _encode_coord_keys(charger_render["lat"], charger_render["lon"])
            charger_coord_keys = h_keys[h_finite] if h_finite.any() else np.empty(0, dtype=np.int64)

        palette = get_basemap_palette(basemap_style)
        default_core_rgba = [int(v) for v in palette["hub_rgba"]]
        default_halo_rgba = [int(v) for v in palette["hub_halo_rgba"]]

        core_df = _project_layer_df(
            charger_render,
            CHARGER_CORE_LAYER_COLUMNS,
            required_visual_columns=CHARGER_CORE_REQUIRED_COLUMNS,
            layer_id="charger_core",
        )
        core_df["color_core"] = _normalize_rgba_series(core_df["color_core"], default_core_rgba)

        if len(core_df) <= MAX_HALO_CHARGERS:
            halo_df = _project_layer_df(
                charger_render,
                CHARGER_HALO_LAYER_COLUMNS,
                required_visual_columns=CHARGER_HALO_LAYER_COLUMNS,
                layer_id="charger_halo",
            )
            halo_df["color_halo"] = _normalize_rgba_series(halo_df["color_halo"], default_halo_rgba)
            charger_halo_layer = _build_charger_halo_pdk_layer(halo_df)
        else:
            lod_notes["halos_guarded"] = True

        charger_core_layer = _build_charger_core_pdk_layer(core_df)

    return _StaticBaseLayersPayload(
        is_density_mode=False,
        transmission_layer=transmission_layer,
        density_layer=None,
        arc_layer=arc_layer,
        candidate_layer=candidate_layer,
        candidate_layer_type=candidate_layer_type,
        charger_halo_layer=charger_halo_layer,
        charger_core_layer=charger_core_layer,
        cand_coord_keys=cand_coord_keys,
        charger_coord_keys=charger_coord_keys,
        valid_sorted_arc_df=valid_sorted_arc_df,
        arc_sort_col=arc_sort_col,
        arc_cap=arc_cap,
        lod_notes=lod_notes,
    )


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
    *,
    base_layer_cache_key: tuple[Any, ...] | None = None,
) -> tuple[list[pdk.Layer], dict[str, Any]]:
    ngs_mod = sys.modules.get("national_grid_simulator")
    effective_max_safe_arcs = (
        int(getattr(ngs_mod, "MAX_SAFE_ARCS", MAX_SAFE_ARCS))
        if ngs_mod is not None
        else MAX_SAFE_ARCS
    )
    dataset_cache_key = (
        base_layer_cache_key
        if base_layer_cache_key is not None
        else _build_viewport_dataset_cache_key(trans_df, candidates_df, chargers_df)
    )
    normalized_focus_point = _normalize_focus_point_key(focus_point)

    base = _build_static_viewport_base_layers_cached(
        dataset_cache_key=dataset_cache_key,
        show_transmission=bool(show_transmission),
        show_arcs=bool(show_arcs),
        show_candidates=bool(show_candidates),
        show_chargers=bool(show_chargers),
        is_transmission_backbone_zoom=bool(zoom < 6.5),
        is_coarse_hex_zoom=bool(zoom < 7),
        render_mode=str(render_mode),
        is_stress_mode=bool(is_stress_mode),
        hex_radius_m=int(hex_radius_m),
        hex_elevation_scale=float(hex_elevation_scale),
        top_n_arcs=int(top_n_arcs),
        uncapped_all_points=bool(uncapped_all_points),
        force_arcs=bool(force_arcs),
        focus_point=normalized_focus_point,
        basemap_style=str(basemap_style),
        effective_max_safe_arcs=effective_max_safe_arcs,
        _trans_df=trans_df,
        _candidates_df=candidates_df,
        _chargers_df=chargers_df,
    )

    lod_notes = dict(base.lod_notes)
    arc_layer = base.arc_layer
    candidate_layer = base.candidate_layer
    charger_halo_layer = base.charger_halo_layer
    charger_core_layer = base.charger_core_layer

    priority_coords = _extract_coord_set(selected_site, pinned_sites)
    priority_keys = (
        _coord_tuples_to_keys(priority_coords) if priority_coords else np.empty(0, dtype=np.int64)
    )

    restored_cand_rows: pd.DataFrame | None = None
    if (
        not base.is_density_mode
        and priority_keys.size > 0
        and candidates_df is not None
        and not candidates_df.empty
        and {"source_lat", "source_lon"}.issubset(candidates_df.columns)
    ):
        missing_priority_keys = (
            np.setdiff1d(priority_keys, base.cand_coord_keys, assume_unique=False)
            if base.cand_coord_keys.size > 0
            else priority_keys
        )
        if missing_priority_keys.size > 0:
            missing_mask = _match_coord_keys(
                candidates_df["source_lat"],
                candidates_df["source_lon"],
                missing_priority_keys,
            )
            if missing_mask.any():
                restored_cand_rows = candidates_df.loc[missing_mask].drop_duplicates(
                    subset=["source_lat", "source_lon"], keep="first"
                )
                if show_candidates:
                    existing_records = (
                        list(candidate_layer.data)
                        if candidate_layer is not None and isinstance(candidate_layer.data, list)
                        else []
                    )
                    new_total = len(existing_records) + len(restored_cand_rows)
                    use_scatter = new_total > effective_max_safe_arcs
                    restored_proj = _project_layer_df(
                        restored_cand_rows,
                        CANDIDATE_LAYER_COLUMNS,
                        required_visual_columns=(
                            CANDIDATE_SCATTER_REQUIRED_COLUMNS
                            if use_scatter
                            else CANDIDATE_COLUMN_REQUIRED_COLUMNS
                        ),
                        layer_id="candidate_sites",
                    )
                    merged_records = [
                        *restored_proj.to_dict(orient="records"),
                        *existing_records,
                    ]
                    candidate_layer = _build_candidate_pdk_layer(
                        merged_records, use_scatter=use_scatter
                    )
                    lod_notes["candidates_rendered"] = len(merged_records)

    arc_layer_updated = False
    if (
        priority_keys.size > 0
        and show_arcs
        and show_candidates
        and not lod_notes["arcs_guarded"]
        and base.arc_sort_col is not None
    ):
        sort_col = base.arc_sort_col
        merged_arc_source = base.valid_sorted_arc_df
        has_restored_arcs = False
        if restored_cand_rows is not None and not restored_cand_rows.empty:
            required_arc_cols = {
                "source_lon",
                "source_lat",
                "target_lon",
                "target_lat",
                "arc_color",
                "arc_target_color",
            }
            if required_arc_cols.issubset(restored_cand_rows.columns):
                restored_arcs, _ = _prepare_valid_sorted_arc_df(
                    restored_cand_rows, is_stress_mode=is_stress_mode
                )
                if not restored_arcs.empty:
                    has_restored_arcs = True
                    if merged_arc_source is None or merged_arc_source.empty:
                        merged_arc_source = restored_arcs
                    else:
                        merged_arc_source = pd.concat(
                            [restored_arcs, merged_arc_source], ignore_index=True
                        )

        if merged_arc_source is not None and not merged_arc_source.empty:
            is_priority = _match_coord_keys(
                merged_arc_source["source_lat"],
                merged_arc_source["source_lon"],
                priority_keys,
            )
            needs_arc_rebuild = has_restored_arcs
            if not needs_arc_rebuild and is_priority.any():
                # Only rebuild if a priority arc falls outside the already-rendered top arc_cap rows
                # or needs promotion when the arc layer is sampled.
                if len(merged_arc_source) > base.arc_cap:
                    if is_priority[base.arc_cap :].any():
                        needs_arc_rebuild = True
            if needs_arc_rebuild:
                promoted_arc_df = (
                    pd.concat(
                        [
                            merged_arc_source.loc[is_priority],
                            merged_arc_source.loc[~is_priority],
                        ],
                        ignore_index=True,
                    )
                    if is_priority.any()
                    else merged_arc_source
                )
                arc_layer, rendered_count, sampled_count = _build_arc_layer_from_sorted_df(
                    promoted_arc_df,
                    sort_col=sort_col,
                    cap=base.arc_cap,
                    basemap_style=basemap_style,
                )
                lod_notes["arcs_rendered"] = rendered_count
                lod_notes["arcs_sampled"] = sampled_count
                arc_layer_updated = True

    if (
        not base.is_density_mode
        and arc_layer_updated
        and arc_layer is not None
        and show_chargers
        and lod_notes["bucketed"]
        and chargers_df is not None
        and not chargers_df.empty
        and {"lon", "lat"}.issubset(chargers_df.columns)
    ):
        target_keys = _extract_arc_target_keys_from_layer(arc_layer)
        missing_charger_keys = (
            np.setdiff1d(target_keys, base.charger_coord_keys, assume_unique=False)
            if base.charger_coord_keys.size > 0
            else target_keys
        )
        if missing_charger_keys.size > 0:
            missing_chg_mask = _match_coord_keys(
                chargers_df["lat"], chargers_df["lon"], missing_charger_keys
            )
            if missing_chg_mask.any():
                restored_chargers = chargers_df.loc[missing_chg_mask].drop_duplicates(
                    subset=["lon", "lat"], keep="first"
                )
                palette = get_basemap_palette(basemap_style)
                default_core_rgba = [int(v) for v in palette["hub_rgba"]]
                default_halo_rgba = [int(v) for v in palette["hub_halo_rgba"]]

                existing_core_records = (
                    list(charger_core_layer.data)
                    if charger_core_layer is not None and isinstance(charger_core_layer.data, list)
                    else []
                )
                restored_core_df = _project_layer_df(
                    restored_chargers,
                    CHARGER_CORE_LAYER_COLUMNS,
                    required_visual_columns=CHARGER_CORE_REQUIRED_COLUMNS,
                    layer_id="charger_core",
                )
                restored_core_df["color_core"] = _normalize_rgba_series(
                    restored_core_df["color_core"], default_core_rgba
                )
                merged_core_records = [
                    *existing_core_records,
                    *restored_core_df.to_dict(orient="records"),
                ]
                charger_core_layer = _build_charger_core_pdk_layer(merged_core_records)
                lod_notes["chargers_rendered"] = len(merged_core_records)

                if len(merged_core_records) <= MAX_HALO_CHARGERS:
                    existing_halo_records = (
                        list(charger_halo_layer.data)
                        if charger_halo_layer is not None
                        and isinstance(charger_halo_layer.data, list)
                        else []
                    )
                    restored_halo_df = _project_layer_df(
                        restored_chargers,
                        CHARGER_HALO_LAYER_COLUMNS,
                        required_visual_columns=CHARGER_HALO_LAYER_COLUMNS,
                        layer_id="charger_halo",
                    )
                    restored_halo_df["color_halo"] = _normalize_rgba_series(
                        restored_halo_df["color_halo"], default_halo_rgba
                    )
                    merged_halo_records = [
                        *existing_halo_records,
                        *restored_halo_df.to_dict(orient="records"),
                    ]
                    charger_halo_layer = _build_charger_halo_pdk_layer(merged_halo_records)
                    lod_notes["halos_guarded"] = False
                else:
                    charger_halo_layer = None
                    lod_notes["halos_guarded"] = True

    layers: list[pdk.Layer] = []
    if base.transmission_layer is not None:
        layers.append(base.transmission_layer)
    if base.is_density_mode:
        if base.density_layer is not None:
            layers.append(base.density_layer)
        if arc_layer is not None:
            layers.append(arc_layer)
    else:
        if arc_layer is not None:
            layers.append(arc_layer)
        if candidate_layer is not None:
            layers.append(candidate_layer)
        if charger_halo_layer is not None:
            layers.append(charger_halo_layer)
        if charger_core_layer is not None:
            layers.append(charger_core_layer)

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
