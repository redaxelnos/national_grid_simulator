"""Nationwide EV Grid Command & Corridor Reach Simulator."""

from __future__ import annotations

import html
import json
import logging
import math
import os
import sys
import warnings
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from typing import Any
from urllib.parse import urlparse

import folium
import numpy as np
import pandas as pd
import psycopg2
import pydeck as pdk
import requests
import streamlit as st
from folium.plugins import Draw
from psycopg2.pool import ThreadedConnectionPool
from shapely.geometry import box
from streamlit_folium import st_folium

from a11y_controls import (
    focus_map_on,
    render_coordinate_boundary_form,
    render_map_navigation_controls,
    render_synced_selectbox,
    sync_selection_from_map,
)
from a11y_helpers import (
    decorative_icon,
    flush_live_announcement,
    inject_a11y_styles,
    mount_live_region,
    queue_live_announcement,
    render_accessible_table,
    render_heading,
    render_semantic_list,
    render_viz_summary,
)
from custom_sites import (
    AUTO_GENERATE_SITE_NAME,
    MAX_CUSTOM_UPLOAD_BYTES,
    MAX_CUSTOM_UPLOAD_SITES,
    SAMPLE_CUSTOM_SITES_CSV,
    ParsedUpload,
    ValidationResult,
    build_buffered_bounding_polygon,
    compute_upload_fingerprint,
    detect_column_mapping,
    export_validation_issues_csv,
    format_upload_size_limit_error,
    parse_uploaded_file,
    serialize_custom_points_payload,
    validate_custom_sites,
)
from grid_domain import (
    ARC_TARGET_RGBA,
    BASELINE_REGION_LOAD_PCT,
    CONTROL_CUSTOM_BOUNDARY,
    CONTROL_SELECT_REGION,
    CONTROL_SHOW_ARCS,
    CONTROL_SHOW_TRANSMISSION,
    CONTROL_UPLOAD_CUSTOM_SITES,
    DEFAULT_EIA_MAX_WORKERS,
    DISTANCE_DESERT_THRESHOLD,
    EIA_CACHE_TTL_SECONDS,
    HUB_CORE_RGBA,
    HUB_HALO_RGBA,
    ISO_FOOTPRINTS,
    KPI_AVG_CHARGER_DISTANCE,
    KPI_AVG_STRESS_INDEX,
    KPI_CRITICAL_STRESS_SITES,
    KPI_EV_DESERT_SITES,
    MODE_STRESS_INDEX,
    SHARED_METHODOLOGY_SECTIONS,
    STRESS_CRITICAL_THRESHOLD,
    VISUAL_MODES,
    build_map_legend_html,
    build_tooltip_html,
    classify_distance_tiers,
    classify_stress_tiers,
    compute_grid_stresses,
    create_eia_http_session,
    fetch_loads_for_iso_codes,
    format_distance,
    format_stress_index,
    get_iso_for_point,
    get_or_fetch_iso_load,
    is_unmapped_iso,
    probe_eia_region_load,
    render_site_dossier,
    resolve_site_iso,
    resolve_site_isos,
    round_distance_columns,
)
from grid_domain import (
    DEFAULT_MONTHLY_OM_PER_PORT as DEFAULT_MONTHLY_OM_PER_PORT,
)
from grid_domain import (
    DEFAULT_NATIONAL_UTILITY_RATE_KWH as DEFAULT_NATIONAL_UTILITY_RATE_KWH,
)
from grid_domain import (
    DEFAULT_RETAIL_PRICE_KWH as DEFAULT_RETAIL_PRICE_KWH,
)
from grid_domain import (
    HOURS_PER_YEAR as HOURS_PER_YEAR,
)
from grid_domain import (
    ISO_COMMERCIAL_RATE_PRESETS as ISO_COMMERCIAL_RATE_PRESETS,
)
from grid_domain import (
    MAX_UTILIZATION_PCT as MAX_UTILIZATION_PCT,
)
from grid_domain import (
    MIN_UTILIZATION_PCT as MIN_UTILIZATION_PCT,
)
from grid_domain import (
    POWER_OPTIONS as POWER_OPTIONS,
)
from grid_domain import (
    STRESS_MODERATE_THRESHOLD as STRESS_MODERATE_THRESHOLD,
)
from grid_domain import (
    calculate_capex as calculate_capex,
)
from grid_domain import (
    calculate_national_section_30c_credit as calculate_national_section_30c_credit,
)
from grid_domain import (
    calculate_payback_metrics as calculate_payback_metrics,
)
from grid_domain import (
    estimate_national_site_defaults as estimate_national_site_defaults,
)
from shortlist_utils import (
    COMPARISON_BASKET_STATE_KEY,
    COMPARISON_WARNING_STATE_KEY,
    DEFAULT_WEIGHTS,
    MAX_COMPARISON_SITES,
    SHORTLIST_DISPLAY_COLUMNS,
    basket_to_dataframe,
    compute_comparison_best_flags,
    compute_suitability_scores,
    export_shortlist_csv,
    export_shortlist_geojson,
    format_coordinates,
    is_site_pinned,
    make_site_key,
    pin_site_to_basket,
    pin_sites_to_basket,
    sync_basket_with_ranked_df,
    unpin_site_from_basket,
)
from spatial_validation import (
    CONUS_BOUNDS as CONUS_BOUNDS,
)
from spatial_validation import (
    MAX_CUSTOM_POLYGON_AREA_DEG2 as MAX_CUSTOM_POLYGON_AREA_DEG2,
)
from spatial_validation import (
    MAX_CUSTOM_POLYGON_VERTICES as MAX_CUSTOM_POLYGON_VERTICES,
)
from spatial_validation import (
    MAX_GEOJSON_TEXT_BYTES as MAX_GEOJSON_TEXT_BYTES,
)
from spatial_validation import (
    _validate_geojson_coordinates as _validate_geojson_coordinates,
)
from spatial_validation import (
    validate_custom_polygon as validate_custom_polygon,
)

# Optional / sibling modules loaded defensively across PR revisions
try:
    from db_pool import (
        DB_POOL_MAXCONN,
        DB_POOL_MINCONN,
        create_connection_pool,
        execute_regional_queries,
    )
except ImportError:
    DB_POOL_MINCONN = 1
    DB_POOL_MAXCONN = 12
    create_connection_pool = None
    execute_regional_queries = None

try:
    from tract_eligibility import (
        DEFAULT_VINTAGE,
        build_candidates_query,
        build_custom_sites_query,
        load_tract_metadata,
        normalize_tract_eligibility,
    )
except ImportError:
    DEFAULT_VINTAGE = "CEJST v1.0 / IRS 30C (2020 Tracts)"
    build_candidates_query = None
    build_custom_sites_query = None
    load_tract_metadata = lambda: {"dataset_vintage": DEFAULT_VINTAGE}  # noqa: E731
    normalize_tract_eligibility = None

try:
    from tract_lookup import (
        TractLookupError,
        fetch_tract_geoid,
        format_30c_status,
        format_j40_status,
        is_lookup_disabled_by_env,
        load_eligibility_table,
        make_unverified_result,
        resolve_tract_from_geoid,
    )

    HAS_TRACT_LOOKUP = True
except ImportError:
    HAS_TRACT_LOOKUP = False
    TractLookupError = Exception
    format_30c_status = None
    format_j40_status = None

try:
    import ui_theme as _ui_theme
    from ui_theme import DEFAULT_BASEMAP_STYLE, get_basemap_palette
except ImportError:
    _ui_theme = None
    DEFAULT_BASEMAP_STYLE = "Dark Matter"

    def get_basemap_palette(_basemap_style: str = DEFAULT_BASEMAP_STYLE) -> dict[str, Any]:
        return {
            "critical_rgba": [255, 107, 158, 255],
            "moderate_rgba": [245, 166, 35, 245],
            "prime_rgba": [86, 180, 233, 235],
            "hub_rgba": list(HUB_CORE_RGBA),
            "hub_halo_rgba": list(HUB_HALO_RGBA),
            "arc_critical_rgba": [255, 107, 158, 210],
            "arc_moderate_rgba": [245, 166, 35, 205],
            "arc_prime_rgba": [86, 180, 233, 200],
            "arc_target_rgba": list(ARC_TARGET_RGBA),
            "voltage_high_rgba": [255, 107, 158, 240],
            "voltage_mid_rgba": [245, 166, 35, 235],
            "voltage_low_rgba": [86, 180, 233, 230],
        }


warnings.filterwarnings(
    "ignore",
    message="pandas only supports SQLAlchemy connectable",
    category=UserWarning,
)

# ---------------------------------------------------------
# Logging & Typed Status Envelope
# ---------------------------------------------------------
logger = logging.getLogger(__name__)
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stderr)
    _handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)


# ---------------------------------------------------------
# Constants & Planning Defaults
# ---------------------------------------------------------
TRACT_METADATA = load_tract_metadata()
DATASET_VINTAGE = TRACT_METADATA.get("dataset_vintage", DEFAULT_VINTAGE)

DB_STATEMENT_TIMEOUT_MS = 15000
MAX_CANDIDATE_ROWS = 5000
MAX_CHARGER_ROWS = 5000
MAX_TRANSMISSION_ROWS = 2500
DEFAULT_TRANSMISSION_SIMPLIFY_TOLERANCE = 0.001
DEFAULT_TRANSMISSION_COORD_PRECISION = 5
FULL_ISO_CANDIDATE_CAP = 50000
FULL_ISO_CHARGER_CAP = 50000
FULL_ISO_TRANSMISSION_CAP = 25000
MAX_HALO_CHARGERS = 1500
MAX_SAFE_ARCS = 12000
MAX_FORCED_ARCS = 5000
DEFAULT_TOP_N_ARCS = 1000
MAX_ARC_SPAN_MILES = 150.0
LOD_CANDIDATE_RENDER_CAP = 4500
LOD_CHARGER_RENDER_CAP = 4500
LOD_TRANSMISSION_RENDER_CAP = 2500
SPATIAL_CACHE_TTL = 3600
SPATIAL_CACHE_MAX_ENTRIES = 32
ENRICHMENT_CACHE_TTL = 1800
ENRICHMENT_CACHE_MAX_ENTRIES = 64
RANKING_CACHE_TTL = 1800
RANKING_CACHE_MAX_ENTRIES = 128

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
    "Positron": "positron",
    "Voyager": "voyager",
    "Dark Matter": "darkmatter",
}

PDK_STYLE_MAP: dict[str, str] = {
    "Positron": "light",
    "Voyager": "road",
    "Dark Matter": "dark",
}

NOMINATIM_SEARCH_URL = "https://nominatim.openstreetmap.org/search"
NOMINATIM_HEADERS = {"User-Agent": "NationalEVGridSimulator/1.0"}
STREET_ADDRESS_TYPES = {
    "house",
    "building",
    "road",
    "street",
    "residential",
    "apartments",
    "commercial",
    "industrial",
    "retail",
    "amenity",
    "shop",
    "office",
    "address",
    "yes",
}
STREET_ADDRESS_CLASSES = {
    "building",
    "highway",
    "amenity",
    "shop",
    "office",
    "tourism",
    "leisure",
}


# ---------------------------------------------------------
# Secret, Formatting & Accessibility Wrappers
# ---------------------------------------------------------
def _get_secret_with_source(key: str, default: str | None = None) -> tuple[str | None, str]:
    try:
        if key in st.secrets:
            val = st.secrets[key]
            if val is not None and str(val).strip():
                return str(val).strip(), "st.secrets"
    except (AttributeError, KeyError, FileNotFoundError, RuntimeError):
        logger.debug("Streamlit secrets unavailable for key %s; falling back to environment.", key)
    env_val = os.environ.get(key)
    if env_val is not None and env_val.strip():
        return env_val.strip(), "os.environ"
    return default, "missing"


def _get_secret(key: str, default: str | None = None) -> str | None:
    val, _ = _get_secret_with_source(key, default=default)
    return val


def _safe_float(value: Any, default: float) -> float:
    if value is None:
        return float(default)
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return float(default)
    return parsed if np.isfinite(parsed) else float(default)


def format_ports_display(ports_val: Any) -> str:
    if ports_val is None:
        return "Unknown"
    try:
        if pd.isna(ports_val):
            return "Unknown"
    except TypeError:
        pass
    if isinstance(ports_val, str) and not ports_val.strip():
        return "Unknown"
    try:
        num = float(ports_val)
        if not np.isfinite(num) or num <= 0:
            return "Unknown"
        return str(int(num)) if num.is_integer() else str(round(num, 1))
    except (TypeError, ValueError):
        return str(ports_val)


def normalize_text_field(value: Any, default: str = "Unknown") -> str:
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except TypeError:
        pass
    text = str(value).strip()
    return text if text else default


def _safe_inject_theme() -> None:
    fn = getattr(_ui_theme, "inject_accessible_theme", None)
    if callable(fn):
        try:
            fn(include_iso_badge=True)
        except TypeError:
            fn()
    inject_a11y_styles(theme="dark")


def _safe_render_viz_summary(title: str, text: str) -> None:
    render_viz_summary(title, text, region_label=title)


# ---------------------------------------------------------
# Database Connection Pool
# ---------------------------------------------------------
@st.cache_resource
def get_db_pool():
    db_url = _get_secret("DATABASE_URL")
    if not db_url:
        raise RuntimeError("MISSING_DATABASE_URL")
    if callable(create_connection_pool):
        try:
            return create_connection_pool(
                db_url,
                minconn=DB_POOL_MINCONN,
                maxconn=DB_POOL_MAXCONN,
                statement_timeout_ms=DB_STATEMENT_TIMEOUT_MS,
            )
        except TypeError:
            pass
    return ThreadedConnectionPool(
        minconn=DB_POOL_MINCONN,
        maxconn=DB_POOL_MAXCONN,
        dsn=db_url,
        options=f"-c statement_timeout={DB_STATEMENT_TIMEOUT_MS}",
    )


def _is_connection_error(exc: BaseException) -> bool:
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (psycopg2.OperationalError, psycopg2.InterfaceError)):
            return True
        current = current.__cause__ or current.__context__
    return False


def _is_conn_closed(conn: Any) -> bool:
    closed = getattr(conn, "closed", 0)
    if isinstance(closed, (int, bool)):
        return bool(closed)
    return False


@contextmanager
def get_db_connection():
    db_pool = get_db_pool()
    conn = None
    is_broken = False
    try:
        for _ in range(DB_POOL_MAXCONN):
            candidate = db_pool.getconn()
            if not _is_conn_closed(candidate):
                conn = candidate
                break
            db_pool.putconn(candidate, close=True)
        if conn is None:
            raise psycopg2.InterfaceError(
                "Unable to acquire an open database connection from pool."
            )
        yield conn
    except Exception as exc:
        if _is_connection_error(exc) or (conn is not None and _is_conn_closed(conn)):
            is_broken = True
        elif conn is not None:
            try:
                conn.rollback()
            except psycopg2.Error:
                is_broken = True
        raise
    finally:
        if conn is not None:
            if _is_conn_closed(conn):
                is_broken = True
            try:
                db_pool.putconn(conn, close=is_broken)
            except (psycopg2.Error, psycopg2.pool.PoolError):
                try:
                    db_pool.putconn(conn, close=True)
                except (psycopg2.Error, psycopg2.pool.PoolError) as close_exc:
                    logger.debug("Ignoring pool close error: %s", close_exc)


def reset_db_connection() -> None:
    if hasattr(get_db_pool, "clear"):
        get_db_pool.clear()
    if hasattr(get_ev_chargers_columns, "clear"):
        get_ev_chargers_columns.clear()


@st.cache_data(ttl=SPATIAL_CACHE_TTL, show_spinner=False)
def get_ev_chargers_columns(_conn=None) -> set[str]:
    query = """
        SELECT column_name
        FROM information_schema.columns
        WHERE table_name = 'ev_chargers'
          AND table_schema = ANY(current_schemas(false));
    """
    try:
        if _conn is not None:
            with _conn.cursor() as cur:
                cur.execute(query)
                return {row[0] for row in cur.fetchall()}
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(query)
                return {row[0] for row in cur.fetchall()}
    except (psycopg2.OperationalError, psycopg2.InterfaceError):
        raise
    except (psycopg2.Error, OSError, RuntimeError):
        if _conn is not None:
            try:
                _conn.rollback()
            except (psycopg2.Error, OSError) as rollback_exc:
                logger.debug(
                    "Ignoring rollback error after ev_chargers schema lookup failure: %s",
                    rollback_exc,
                )
        return set()


# ---------------------------------------------------------
# On-Demand Census Tract Verification (tract_lookup)
# ---------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_tract_eligibility_table():
    if not HAS_TRACT_LOOKUP:
        return None
    return load_eligibility_table()


@st.cache_data(ttl=86400, show_spinner=False)
def cached_fetch_tract_geoid(lat_rounded: float, lon_rounded: float):
    return fetch_tract_geoid(lat_rounded, lon_rounded)


def verify_site_tract(lat: float, lon: float, enabled: bool):
    if not HAS_TRACT_LOOKUP:
        return None
    if not enabled or is_lookup_disabled_by_env():
        return make_unverified_result("Live Census/ArcGIS tract lookup is disabled.")
    try:
        table = get_tract_eligibility_table()
        geoid, tract_name, source = cached_fetch_tract_geoid(
            round(float(lat), 5), round(float(lon), 5)
        )
        return resolve_tract_from_geoid(geoid, tract_name, source, table)
    except TractLookupError as exc:
        return make_unverified_result(str(exc))


# ---------------------------------------------------------
# Custom Polygon Validation, Geocoding & Session Helpers
# ---------------------------------------------------------
def canonicalize_polygon_geojson(polygon) -> str:
    normalized = polygon.normalize() if hasattr(polygon, "normalize") else polygon
    return json.dumps(normalized.__geo_interface__, sort_keys=True, separators=(",", ":"))


def clear_focus_state(session_state) -> None:
    """Clear local zoom focus coordinates and any temporary Zoom-to-Bin mode override."""
    session_state.pop("lod_focus_point", None)
    session_state.pop("lod_focus_render_mode", None)


def sync_focus_state_for_scope(session_state, scope_signature: str) -> bool:
    """Reset local focus state whenever the active region or custom boundary changes."""
    previous_scope = session_state.get("active_scope_signature")
    changed = previous_scope is not None and previous_scope != scope_signature
    if changed:
        clear_focus_state(session_state)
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


def build_deck_tooltip(effective_render_mode: str) -> dict[str, Any]:
    """Build the PyDeck hover tooltip for the active render mode."""
    style = {
        "backgroundColor": "rgba(13, 17, 23, 0.96)",
        "color": "#f0f6fc",
        "border": "1px solid #6e7681",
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


def reset_drawn_boundary_state(session_state) -> None:
    drawing_exact_keys = {
        "drawn_boundary",
        "drawn_polygon_geojson",
        "last_active_drawing",
        "active_drawn_polygon",
        "custom_boundary_geojson",
        "custom_boundary_source",
        "custom_boundary_last_draw_json",
        "active_scope_signature",
    }
    for key in list(session_state.keys()):
        if str(key).startswith("interactive_map_") or key in drawing_exact_keys:
            del session_state[key]
    clear_focus_state(session_state)
    session_state["draw_reset_nonce"] = int(session_state.get("draw_reset_nonce", 0)) + 1


def _determine_location_zoom(result: dict[str, Any]) -> int:
    addresstype = str(result.get("addresstype", "")).lower()
    place_type = str(result.get("type", "")).lower()
    place_class = str(result.get("class", "")).lower()
    if (
        addresstype in STREET_ADDRESS_TYPES
        or place_type in STREET_ADDRESS_TYPES
        or place_class in STREET_ADDRESS_CLASSES
    ):
        return 14
    return 12


@st.cache_data(ttl=86400)
def geocode_location(query: str) -> dict[str, Any] | None:
    if not query or not isinstance(query, str) or not query.strip():
        return None
    try:
        response = requests.get(
            NOMINATIM_SEARCH_URL,
            params={
                "q": query.strip(),
                "countrycodes": "us",
                "format": "json",
                "limit": 1,
            },
            headers=NOMINATIM_HEADERS,
            timeout=5,
        )
        response.raise_for_status()
        results = response.json()
        if not isinstance(results, list) or not results:
            return None
        top = results[0]
        return {
            "lat": float(top["lat"]),
            "lon": float(top["lon"]),
            "label": top.get("display_name") or query.strip(),
            "zoom": _determine_location_zoom(top),
        }
    except (requests.RequestException, ValueError, KeyError, TypeError, IndexError):
        return None


# ---------------------------------------------------------
# Spatial Queries & Transmission Layer Helpers
# ---------------------------------------------------------
DEFAULT_CANDIDATES_QUERY = """
WITH input_poly AS (
    SELECT ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326) AS geom
),
regional_candidates AS (
    SELECT fuel_stations.site_name, fuel_stations.geom AS geom
    FROM fuel_stations, input_poly
    WHERE ST_Intersects(fuel_stations.geom, input_poly.geom)
    LIMIT %s
)
SELECT
    c.site_name,
    ST_X(c.geom) AS source_lon,
    ST_Y(c.geom) AS source_lat,
    e.station_name AS nearest_charger,
    {sub_ports_col},
    {sub_network_col},
    ST_X(e.geom) AS target_lon,
    ST_Y(e.geom) AS target_lat,
    ROUND((ST_Distance(c.geom::geography, e.geom::geography) / 1609.34)::numeric, 2)::double precision AS dist_miles,
    ROUND((ST_Distance(c.geom::geography, t.geom::geography) / 1609.34)::numeric, 2)::double precision AS trans_dist_miles
FROM regional_candidates c
CROSS JOIN LATERAL (
    SELECT e_sub.station_name, {sub_ports_expr}, {sub_network_expr}, e_sub.geom AS geom
    FROM ev_chargers e_sub
    ORDER BY c.geom <-> e_sub.geom
    LIMIT 1
) e
CROSS JOIN LATERAL (
    SELECT t_sub.geometry AS geom
    FROM transmission_lines t_sub
    ORDER BY c.geom <-> t_sub.geometry
    LIMIT 1
) t;
"""

TRANSMISSION_QUERY = """
WITH input_poly AS (
    SELECT ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326) AS geom
)
SELECT
    COALESCE("VOLTAGE", 0) AS voltage,
    ST_AsGeoJSON(
        ST_SimplifyPreserveTopology(transmission_lines.geometry, %s),
        5
    ) AS geojson
FROM transmission_lines, input_poly
WHERE ST_Intersects(transmission_lines.geometry, input_poly.geom)
LIMIT %s;
"""


def _charger_column_flags(charger_columns: set[str] | None) -> tuple[bool, bool]:
    has_ports = (not charger_columns) or ("ports" in charger_columns)
    has_network = bool(charger_columns and "ev_network" in charger_columns)
    return has_ports, has_network


def _build_chargers_query(charger_columns: set[str]) -> str:
    has_ports, has_network = _charger_column_flags(charger_columns)
    ports_expr = "ev_chargers.ports" if has_ports else "NULL::integer AS ports"
    network_expr = "ev_chargers.ev_network" if has_network else "NULL::text AS ev_network"
    return f"""
    WITH input_poly AS (
        SELECT ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326) AS geom
    )
    SELECT
        ev_chargers.station_name,
        {ports_expr},
        {network_expr},
        ST_X(ev_chargers.geom) AS lon,
        ST_Y(ev_chargers.geom) AS lat
    FROM ev_chargers, input_poly
    WHERE ST_Intersects(ev_chargers.geom, input_poly.geom)
    LIMIT %s;
    """


def _build_fallback_candidates_query(charger_columns: set[str]) -> str:
    has_ports, has_network = _charger_column_flags(charger_columns)
    return DEFAULT_CANDIDATES_QUERY.format(
        sub_ports_col="e.nearest_charger_ports",
        sub_network_col="e.nearest_charger_network",
        sub_ports_expr="e_sub.ports AS nearest_charger_ports"
        if has_ports
        else "NULL::integer AS nearest_charger_ports",
        sub_network_expr="e_sub.ev_network AS nearest_charger_network"
        if has_network
        else "NULL::text AS nearest_charger_network",
    )


def get_voltage_color(v: float, basemap_style: str = DEFAULT_BASEMAP_STYLE) -> list[int]:
    palette = get_basemap_palette(basemap_style)
    if v >= 500:
        return list(palette["voltage_high_rgba"])
    if v >= 230:
        return list(palette["voltage_mid_rgba"])
    return list(palette["voltage_low_rgba"])


def get_voltage_width(v: float) -> float:
    if v >= 500:
        return 6.0
    if v >= 230:
        return 4.0
    return 2.0


def _normalize_line_coords(
    coords: Any,
    step: int,
    precision: int = DEFAULT_TRANSMISSION_COORD_PRECISION,
) -> list[list[float]]:
    if not isinstance(coords, list) or len(coords) < 2:
        return []
    if step > 1 and len(coords) > 6:
        sampled = list(coords[::step])
        if sampled[-1] != coords[-1]:
            sampled.append(coords[-1])
    else:
        sampled = coords
    rounded = [
        [round(float(pt[0]), precision), round(float(pt[1]), precision)]
        for pt in sampled
        if isinstance(pt, (list, tuple)) and len(pt) >= 2
    ]
    return rounded if len(rounded) >= 2 else []


def extract_transmission_paths(
    rows: list[tuple[Any, Any]],
    simplify_step: int = 1,
    coord_precision: int = DEFAULT_TRANSMISSION_COORD_PRECISION,
) -> pd.DataFrame:
    paths: list[dict[str, Any]] = []
    step = max(1, int(simplify_step))
    precision = max(0, int(coord_precision))
    for row in rows:
        voltage = row[0] or 0
        geojson_str = row[1]
        if not geojson_str:
            continue
        geom_dict = json.loads(geojson_str)
        coords = geom_dict.get("coordinates", [])
        geom_type = geom_dict.get("type")
        if geom_type == "LineString":
            trimmed = _normalize_line_coords(coords, step=step, precision=precision)
            if trimmed:
                paths.append({"path": trimmed, "voltage": voltage})
        elif geom_type == "MultiLineString":
            for line_coords in coords:
                trimmed = _normalize_line_coords(line_coords, step=step, precision=precision)
                if trimmed:
                    paths.append({"path": trimmed, "voltage": voltage})

    trans_df = pd.DataFrame(paths)
    if not trans_df.empty:
        trans_df["color"] = trans_df["voltage"].apply(get_voltage_color)
        trans_df["width"] = trans_df["voltage"].apply(get_voltage_width)
    return trans_df


def merge_simulator_target_chargers(df: pd.DataFrame, chargers_df: pd.DataFrame) -> pd.DataFrame:
    """Merge nearest target chargers from candidate sites into the active chargers DataFrame."""
    if df.empty or not {"nearest_charger", "target_lon", "target_lat"}.issubset(df.columns):
        return chargers_df
    target_cols = ["nearest_charger", "target_lon", "target_lat"]
    if "nearest_charger_ports" in df.columns:
        target_cols.append("nearest_charger_ports")
    if "nearest_charger_network" in df.columns:
        target_cols.append("nearest_charger_network")
    target_chargers = df[target_cols].drop_duplicates(subset=["target_lon", "target_lat"]).copy()
    target_chargers = target_chargers.rename(
        columns={
            "nearest_charger": "station_name",
            "nearest_charger_ports": "ports",
            "nearest_charger_network": "ev_network",
            "target_lon": "lon",
            "target_lat": "lat",
        }
    )
    if "ports" not in target_chargers.columns:
        target_chargers["ports"] = None
    if "ev_network" not in target_chargers.columns:
        target_chargers["ev_network"] = None
    return pd.concat(
        [chargers_df, target_chargers[["station_name", "ports", "ev_network", "lon", "lat"]]],
        ignore_index=True,
    ).drop_duplicates(subset=["lon", "lat"], keep="first")


@st.cache_data(ttl=SPATIAL_CACHE_TTL, max_entries=SPATIAL_CACHE_MAX_ENTRIES, show_spinner=False)
def fetch_regional_dataset(
    polygon_geojson: str,
    candidate_cap: int = MAX_CANDIDATE_ROWS,
    charger_cap: int = MAX_CHARGER_ROWS,
    transmission_cap: int = MAX_TRANSMISSION_ROWS,
    show_transmission: bool = True,
    simplify_tolerance: float = DEFAULT_TRANSMISSION_SIMPLIFY_TOLERANCE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, bool, list[str], list[str]]:
def _run_with_db_reconnect(query_label: str, operation: Callable[[], T]) -> T:
    last_exc: Exception | None = None
    tolerance = max(0.0, float(simplify_tolerance))
    for attempt in range(2):
        try:
            pool = get_db_pool()
            charger_cols = get_ev_chargers_columns()
            chargers_sql = _build_chargers_query(charger_cols)
            fallback_sql = _build_fallback_candidates_query(charger_cols)
            fallback_params = (polygon_geojson, candidate_cap + 1)

            has_tract_query = callable(build_candidates_query)
            if has_tract_query:
                tract_sql = build_candidates_query(include_tracts=True).strip().rstrip(";")
                if tract_sql.count("%s") == 1:
                    candidates_sql = f"SELECT * FROM ({tract_sql}) AS _q LIMIT %s;"
                    candidates_params: tuple[Any, ...] = (polygon_geojson, candidate_cap + 1)
                else:
                    candidates_sql = tract_sql
                    candidates_params = (polygon_geojson,)
                active_fallback_sql: str | None = fallback_sql
            else:
                candidates_sql = fallback_sql
                candidates_params = fallback_params
                active_fallback_sql = None

            charger_truncated: list[str] = []
            trans_truncated: list[str] = []
            query_metadata: dict[str, Any] = {}

            def _parse_transmission(
                rows: list[tuple[Any, Any]],
                _trans_truncated: list[str] = trans_truncated,
            ) -> pd.DataFrame:
                if len(rows) > transmission_cap:
                    _trans_truncated.append(f"transmission lines (capped at {transmission_cap:,})")
                    rows = rows[:transmission_cap]
                return extract_transmission_paths(rows)

            def _merge_chargers(
                raw_df: pd.DataFrame,
                raw_chargers_df: pd.DataFrame,
                _charger_truncated: list[str] = charger_truncated,
            ) -> pd.DataFrame:
                bounded_df = raw_df.iloc[:candidate_cap] if len(raw_df) > candidate_cap else raw_df
                if len(raw_chargers_df) > charger_cap:
                    _charger_truncated.append(f"EV chargers (capped at {charger_cap:,})")
                    bounded_chargers = raw_chargers_df.iloc[:charger_cap].copy()
                else:
                    bounded_chargers = raw_chargers_df
                return merge_simulator_target_chargers(bounded_df, bounded_chargers)

            if not callable(execute_regional_queries):
                raise RuntimeError("db_pool.execute_regional_queries is unavailable")

            df, chargers_df, trans_df = execute_regional_queries(
                pool=pool,
                candidates_query=candidates_sql,
                chargers_query=chargers_sql,
                transmission_query=TRANSMISSION_QUERY,
                polygon_str=polygon_geojson,
                show_transmission=show_transmission,
                candidates_params=candidates_params,
                chargers_params=(polygon_geojson, charger_cap + 1),
                transmission_params=(polygon_geojson, tolerance, transmission_cap + 1),
                fallback_candidates_query=active_fallback_sql,
                fallback_candidates_params=fallback_params,
                transmission_parser=_parse_transmission,
                charger_merger=_merge_chargers,
                query_metadata=query_metadata,
            )

            site_truncated: list[str] = []
            if len(df) > candidate_cap:
                site_truncated.append(f"candidate sites (capped at {candidate_cap:,})")
                df = df.iloc[:candidate_cap].copy()
            site_truncated.extend(charger_truncated)

            tract_table_available = (
                bool(query_metadata.get("tract_table_available", True))
                if has_tract_query
                else False
            )

            if (
                not df.empty
                and not {"site_iso_code", "site_iso_name"}.issubset(df.columns)
                and {"source_lon", "source_lat"}.issubset(df.columns)
            ):
                resolved_cand_isos = resolve_site_isos(df["source_lon"], df["source_lat"])
                df["site_iso_code"] = [code for code, _ in resolved_cand_isos]
                df["site_iso_name"] = [name for _, name in resolved_cand_isos]

            if (
                not chargers_df.empty
                and not {"site_iso_code", "site_iso_name"}.issubset(chargers_df.columns)
                and {"lon", "lat"}.issubset(chargers_df.columns)
            ):
                resolved_chg_isos = resolve_site_isos(chargers_df["lon"], chargers_df["lat"])
                chargers_df["site_iso_code"] = [code for code, _ in resolved_chg_isos]
                chargers_df["site_iso_name"] = [name for _, name in resolved_chg_isos]

            return df, chargers_df, trans_df, tract_table_available, site_truncated, trans_truncated
        except (psycopg2.OperationalError, psycopg2.InterfaceError) as exc:
            last_exc = exc
            logger.warning(
                "PostGIS regional query connection error on attempt %s; reconnecting.",
            return operation()
        except (psycopg2.OperationalError, psycopg2.InterfaceError) as exc:
            last_exc = exc
            logger.warning(
                "PostGIS %s query connection error on attempt %s; reconnecting.",
                query_label,
                attempt + 1,
            )
            reset_db_connection()
    assert last_exc is not None
    raise last_exc


def _read_sql_with_tract_fallback(
    sa_conn: Any,
    primary_sql: str,
    primary_params: tuple[Any, ...],
    fallback_sql_builder: Callable[[], str],
    fallback_params: tuple[Any, ...],
) -> tuple[pd.DataFrame, bool]:
    try:
        df = pd.read_sql(primary_sql, sa_conn, params=primary_params)
        return df, True
    except Exception as tract_err:
        if "census_tracts_eligibility" in str(tract_err).lower():
            sa_conn.rollback()
            fallback_sql = fallback_sql_builder()
            df = pd.read_sql(fallback_sql, sa_conn, params=fallback_params)
            return df, False
        raise


def _fetch_capped_chargers(
    sa_conn: Any,
    chargers_sql: str,
    polygon_geojson: str,
    charger_cap: int,
    truncated: list[str],
) -> pd.DataFrame:
    chargers_df = pd.read_sql(
        chargers_sql,
        sa_conn,
        params=(polygon_geojson, charger_cap + 1),
    )
    if len(chargers_df) > charger_cap:
        truncated.append(f"EV chargers (capped at {charger_cap:,})")
        chargers_df = chargers_df.iloc[:charger_cap].copy()
    return chargers_df


def _merge_target_chargers(df: pd.DataFrame, chargers_df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or not {"nearest_charger", "target_lon", "target_lat"}.issubset(df.columns):
        return chargers_df

    target_cols = ["nearest_charger", "target_lon", "target_lat"]
    if "nearest_charger_ports" in df.columns:
        target_cols.append("nearest_charger_ports")
    if "nearest_charger_network" in df.columns:
        target_cols.append("nearest_charger_network")
    target_chargers = df[target_cols].drop_duplicates(subset=["target_lon", "target_lat"]).copy()
    target_chargers = target_chargers.rename(
        columns={
            "nearest_charger": "station_name",
            "nearest_charger_ports": "ports",
            "nearest_charger_network": "ev_network",
            "target_lon": "lon",
            "target_lat": "lat",
        }
    )
    if "ports" not in target_chargers.columns:
        target_chargers["ports"] = None
    if "ev_network" not in target_chargers.columns:
        target_chargers["ev_network"] = None
    return pd.concat(
        [
            chargers_df,
            target_chargers[["station_name", "ports", "ev_network", "lon", "lat"]],
        ],
        ignore_index=True,
    ).drop_duplicates(subset=["lon", "lat"], keep="first")


def _resolve_dataset_isos(df: pd.DataFrame, chargers_df: pd.DataFrame) -> None:
    if (
        not df.empty
        and not {"site_iso_code", "site_iso_name"}.issubset(df.columns)
        and {"source_lon", "source_lat"}.issubset(df.columns)
    ):
        resolved_cand_isos = resolve_site_isos(df["source_lon"], df["source_lat"])
        df["site_iso_code"] = [code for code, _ in resolved_cand_isos]
        df["site_iso_name"] = [name for _, name in resolved_cand_isos]

    if (
        not chargers_df.empty
        and not {"site_iso_code", "site_iso_name"}.issubset(chargers_df.columns)
        and {"lon", "lat"}.issubset(chargers_df.columns)
    ):
        resolved_chg_isos = resolve_site_isos(chargers_df["lon"], chargers_df["lat"])
        chargers_df["site_iso_code"] = [code for code, _ in resolved_chg_isos]
        chargers_df["site_iso_name"] = [name for _, name in resolved_chg_isos]


def _load_spatial_dataset(
    *,
    query_label: str,
    polygon_geojson: str,
    charger_cap: int,
    load_candidates: Callable[[Any, set[str], list[str]], tuple[pd.DataFrame, bool]],
    pre_resolve_isos: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, bool, list[str]]:
    def _execute() -> tuple[pd.DataFrame, pd.DataFrame, bool, list[str]]:
        with get_db_connection() as conn:
            truncated: list[str] = []
            charger_cols = get_ev_chargers_columns(conn)
            chargers_sql = _build_chargers_query(charger_cols)

            with _get_read_sql_connectable(conn) as sa_conn:
                df, tract_table_available = load_candidates(sa_conn, charger_cols, truncated)
                chargers_df = _fetch_capped_chargers(
                    sa_conn,
                    chargers_sql,
                    polygon_geojson,
                    charger_cap,
                    truncated,
                )

            chargers_df = _merge_target_chargers(df, chargers_df)
            if pre_resolve_isos:
                _resolve_dataset_isos(df, chargers_df)

            return df, chargers_df, tract_table_available, truncated

    return _run_with_db_reconnect(query_label, _execute)


@st.cache_data(ttl=SPATIAL_CACHE_TTL, max_entries=SPATIAL_CACHE_MAX_ENTRIES, show_spinner=False)
def fetch_iso_full_dataset(
    polygon_geojson: str,
    candidate_cap: int = MAX_CANDIDATE_ROWS,
    charger_cap: int = MAX_CHARGER_ROWS,
) -> tuple[pd.DataFrame, pd.DataFrame, bool, list[str]]:
    def _load_candidates(
        sa_conn: Any,
        charger_cols: set[str],
        truncated: list[str],
    ) -> tuple[pd.DataFrame, bool]:
        if callable(build_candidates_query):
            tract_sql = build_candidates_query(include_tracts=True).strip().rstrip(";")
            if tract_sql.count("%s") == 1:
                primary_sql = f"SELECT * FROM ({tract_sql}) AS _q LIMIT %s;"
                primary_params: tuple[Any, ...] = (polygon_geojson, candidate_cap + 1)
            else:
                primary_sql = tract_sql
                primary_params = (polygon_geojson,)
            df, tract_table_available = _read_sql_with_tract_fallback(
                sa_conn,
                primary_sql,
                primary_params,
                lambda: _build_fallback_candidates_query(charger_cols),
                (polygon_geojson, candidate_cap + 1),
            )
        else:
            fallback_sql = _build_fallback_candidates_query(charger_cols)
            df = pd.read_sql(fallback_sql, sa_conn, params=(polygon_geojson, candidate_cap + 1))
            tract_table_available = False

        if len(df) > candidate_cap:
            truncated.append(f"candidate sites (capped at {candidate_cap:,})")
            df = df.iloc[:candidate_cap].copy()
        return df, tract_table_available

    return _load_spatial_dataset(
        query_label="site",
        polygon_geojson=polygon_geojson,
        charger_cap=charger_cap,
        load_candidates=_load_candidates,
        pre_resolve_isos=True,
    )


@st.cache_data(ttl=SPATIAL_CACHE_TTL, max_entries=SPATIAL_CACHE_MAX_ENTRIES, show_spinner=False)
def fetch_iso_full_dataset(
    polygon_geojson: str,
    candidate_cap: int = MAX_CANDIDATE_ROWS,
    charger_cap: int = MAX_CHARGER_ROWS,
) -> tuple[pd.DataFrame, pd.DataFrame, bool, list[str]]:
    df, chargers_df, _, tract_table_available, site_truncated, _ = fetch_regional_dataset(
        polygon_geojson,
        candidate_cap=candidate_cap,
        charger_cap=charger_cap,
        show_transmission=False,
    )
    return df, chargers_df, tract_table_available, site_truncated


@st.cache_data(ttl=SPATIAL_CACHE_TTL, max_entries=SPATIAL_CACHE_MAX_ENTRIES, show_spinner=False)
def fetch_custom_sites_dataset(
    points_json: str,
    polygon_geojson: str,
    candidate_cap: int = MAX_CUSTOM_UPLOAD_SITES,
    charger_cap: int = MAX_CHARGER_ROWS,
) -> tuple[pd.DataFrame, pd.DataFrame, bool, list[str]]:
    """Enrich uploaded custom points via read-only parameterized PostGIS CTE and load nearby hubs."""
    safe_candidate_cap = max(1, min(int(candidate_cap), MAX_CUSTOM_UPLOAD_SITES))
    for attempt in range(2):
        try:
            if not callable(build_custom_sites_query):
                raise RuntimeError("Custom sites PostGIS query builder is unavailable.")
            if not callable(execute_regional_queries):
                raise RuntimeError("db_pool.execute_regional_queries is unavailable")

            pool = get_db_pool()
            charger_cols = get_ev_chargers_columns()
            chargers_sql = _build_chargers_query(charger_cols)
            custom_sql = build_custom_sites_query(
                include_tracts=True,
                charger_columns=charger_cols,
            )
            fallback_sql = build_custom_sites_query(
                include_tracts=False,
                charger_columns=charger_cols,
            )
            custom_params = (points_json, safe_candidate_cap)
            truncated: list[str] = []
            query_metadata: dict[str, Any] = {}

            def _merge_chargers(
                raw_df: pd.DataFrame,
                raw_chargers_df: pd.DataFrame,
                _truncated: list[str] = truncated,
            ) -> pd.DataFrame:
                if len(raw_chargers_df) > charger_cap:
                    _truncated.append(f"EV chargers (capped at {charger_cap:,})")
                    bounded_chargers = raw_chargers_df.iloc[:charger_cap].copy()
                else:
                    bounded_chargers = raw_chargers_df
                return merge_simulator_target_chargers(raw_df, bounded_chargers)

            df, chargers_df, _ = execute_regional_queries(
                pool=pool,
                candidates_query=custom_sql,
                chargers_query=chargers_sql,
                transmission_query=TRANSMISSION_QUERY,
                polygon_str=polygon_geojson,
                show_transmission=False,
                candidates_params=custom_params,
                chargers_params=(polygon_geojson, charger_cap + 1),
                fallback_candidates_query=fallback_sql,
                fallback_candidates_params=custom_params,
                charger_merger=_merge_chargers,
                query_metadata=query_metadata,
            )
            tract_table_available = bool(query_metadata.get("tract_table_available", True))
            return df, chargers_df, tract_table_available, truncated
        except (psycopg2.OperationalError, psycopg2.InterfaceError) as exc:
            last_exc = exc
            logger.warning(
                "PostGIS custom-site query connection error on attempt %s; reconnecting.",
                attempt + 1,
            )
            reset_db_connection()
    assert last_exc is not None
    raise last_exc

    def _load_candidates(
        sa_conn: Any,
        charger_cols: set[str],
        _truncated: list[str],
    ) -> tuple[pd.DataFrame, bool]:
        if not callable(build_custom_sites_query):
            raise RuntimeError("Custom sites PostGIS query builder is unavailable.")
        custom_sql = build_custom_sites_query(
            include_tracts=True,
            charger_columns=charger_cols,
        )
        return _read_sql_with_tract_fallback(
            sa_conn,
            custom_sql,
            (points_json, safe_candidate_cap),
            lambda: build_custom_sites_query(
                include_tracts=False,
                charger_columns=charger_cols,
            ),
            (points_json, safe_candidate_cap),
        )

    return _load_spatial_dataset(
        query_label="custom-site",
        polygon_geojson=polygon_geojson,
        charger_cap=charger_cap,
        load_candidates=_load_candidates,
        pre_resolve_isos=False,
    )


@st.cache_data(ttl=SPATIAL_CACHE_TTL, max_entries=SPATIAL_CACHE_MAX_ENTRIES, show_spinner=False)
def fetch_transmission_lines(
    polygon_geojson: str,
    transmission_cap: int = MAX_TRANSMISSION_ROWS,
    simplify_tolerance: float = DEFAULT_TRANSMISSION_SIMPLIFY_TOLERANCE,
) -> tuple[pd.DataFrame, list[str]]:
    tolerance = max(0.0, float(simplify_tolerance))
    for attempt in range(2):
        try:
            truncated: list[str] = []

            def _parse_rows(
                rows: list[tuple[Any, Any]],
                _truncated: list[str] = truncated,
            ) -> pd.DataFrame:
                if len(rows) > transmission_cap:
                    _truncated.append(f"transmission lines (capped at {transmission_cap:,})")
                    rows = rows[:transmission_cap]
                return extract_transmission_paths(rows)

            with get_db_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        TRANSMISSION_QUERY,
                        (polygon_geojson, tolerance, transmission_cap + 1),
                    )
                    rows = cur.fetchall()
            return _parse_rows(rows), truncated
        except (psycopg2.OperationalError, psycopg2.InterfaceError) as exc:
            last_exc = exc
            logger.warning(
                "PostGIS transmission query connection error on attempt %s; reconnecting.",
                attempt + 1,
            )
            reset_db_connection()
    assert last_exc is not None
    raise last_exc

    def _execute() -> tuple[pd.DataFrame, list[str]]:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    TRANSMISSION_QUERY,
                    (polygon_geojson, tolerance, transmission_cap + 1),
                )
                rows = cur.fetchall()
        truncated: list[str] = []
        if len(rows) > transmission_cap:
            truncated.append(f"transmission lines (capped at {transmission_cap:,})")
            rows = rows[:transmission_cap]
        return extract_transmission_paths(rows), truncated

    return _run_with_db_reconnect("transmission", _execute)


# ---------------------------------------------------------
# Live EIA-930 Telemetry & Domain Enrichment
# ---------------------------------------------------------
@st.cache_resource(show_spinner=False)
def _get_eia_http_session() -> requests.Session:
    return create_eia_http_session(pool_size=DEFAULT_EIA_MAX_WORKERS)


def probe_eia_endpoint(
    respondent: str, timeout: tuple[float, float] = (5.0, 25.0)
) -> dict[str, Any]:
    eia_key, key_source = _get_secret_with_source("EIA_API_KEY")
    return probe_eia_region_load(
        respondent,
        eia_key,
        key_source=key_source,
        session=_get_eia_http_session(),
        timeout=timeout,
    )


@st.cache_data(ttl=EIA_CACHE_TTL_SECONDS, show_spinner=False)
def _fetch_eia_cached(respondent: str) -> tuple[float, bool, str]:
    probe = probe_eia_endpoint(respondent)
    if probe["computed_load_pct"] is not None and not probe["error"]:
        return (
            float(probe["computed_load_pct"]),
            True,
            f"EIA-930 {respondent} ({probe['latest_period']})",
        )
    status = probe["http_status"]
    err = probe["error"] or "EIA-930 response unavailable"
    source = f"{respondent}: EIA HTTP {status} — {err}" if status else f"{respondent}: {err}"
    logger.warning("EIA-930 fetch failed for %s: %s", respondent, source)
    return BASELINE_REGION_LOAD_PCT, False, source


def fetch_real_time_grid_load(respondent: str) -> tuple[float, bool, str]:
    load_pct, is_live, source = _fetch_eia_cached(respondent)
    try:
        last_good = st.session_state.setdefault("eia_last_good", {})
    except (AttributeError, RuntimeError, KeyError):
        return load_pct, is_live, source

    if is_live:
        last_good[respondent] = (load_pct, source)
        return load_pct, True, source

    cached_good = last_good.get(respondent)
    if cached_good:
        stale_pct, stale_source = cached_good
        return float(stale_pct), True, f"Stale cache · {stale_source} (retry failed: {source})"

    return load_pct, False, source


def format_load_display(load_pct: float, is_live: bool, iso_code: str) -> str:
    if is_unmapped_iso(iso_code):
        return f"{load_pct:.1f}% (Baseline — Unmapped Balancing Authority)"
    if is_live:
        return f"{load_pct:.1f}% (Live EIA-930)"
    return f"{load_pct:.1f}% (Baseline Fallback)"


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


def enrich_candidate_sites(
    df: pd.DataFrame,
    is_stress_mode: bool,
    j40_filter: bool = False,
    tract_table_available: bool = False,
    load_fetcher: Callable[[str], tuple[float, bool, str]] = fetch_real_time_grid_load,
    basemap_style: str = DEFAULT_BASEMAP_STYLE,
) -> tuple[pd.DataFrame, dict[str, tuple[float, bool, str]], str, int, list[str]]:
    metric_label = KPI_CRITICAL_STRESS_SITES if is_stress_mode else KPI_EV_DESERT_SITES
    tract_warnings: list[str] = []
    if df is None or df.empty:
        return pd.DataFrame(), {}, metric_label, 0, tract_warnings

    enriched = round_distance_columns(df, columns=("dist_miles", "trans_dist_miles"))

    if callable(normalize_tract_eligibility) and tract_table_available:
        enriched, tract_warnings = normalize_tract_eligibility(
            enriched,
            table_available=tract_table_available,
            metadata=TRACT_METADATA,
        )
    else:
        if "is_j40_dac" not in enriched.columns:
            enriched["is_j40_dac"] = False
        if "j40_status" not in enriched.columns:
            enriched["j40_status"] = "Unverified (Click site to verify)"
        if "is_30c_eligible" not in enriched.columns:
            enriched["is_30c_eligible"] = False
        if "section_30c_status" not in enriched.columns:
            enriched["section_30c_status"] = "Unverified (Click site to verify)"
        if "tract_geoid" not in enriched.columns:
            enriched["tract_geoid"] = "Unverified"

    if not {"site_iso_code", "site_iso_name"}.issubset(enriched.columns):
        resolved_isos = resolve_site_isos(enriched["source_lon"], enriched["source_lat"])
        enriched["site_iso_code"] = [code for code, _ in resolved_isos]
        enriched["site_iso_name"] = [name for _, name in resolved_isos]

    iso_loads = fetch_loads_for_iso_codes(enriched["site_iso_code"].tolist(), load_fetcher)

    load_pct_by_iso = {code: vals[0] for code, vals in iso_loads.items()}
    load_live_by_iso = {code: vals[1] for code, vals in iso_loads.items()}
    load_source_by_iso = {code: vals[2] for code, vals in iso_loads.items()}
    load_display_by_iso = {
        code: format_load_display(vals[0], vals[1], code) for code, vals in iso_loads.items()
    }

    enriched["site_region_load"] = enriched["site_iso_code"].map(load_pct_by_iso)
    enriched["site_load_is_live"] = enriched["site_iso_code"].map(load_live_by_iso)
    enriched["site_load_source"] = enriched["site_iso_code"].map(load_source_by_iso)
    enriched["site_load_display"] = enriched["site_iso_code"].map(load_display_by_iso)

    enriched["real_grid_stress"] = compute_grid_stresses(
        enriched["trans_dist_miles"],
        enriched["site_region_load"],
    )
    enriched["stress_display"] = enriched["real_grid_stress"].apply(format_stress_index)

    if j40_filter and tract_table_available:
        enriched = enriched[enriched["is_j40_dac"] == True].copy()  # noqa: E712

    if enriched.empty:
        return enriched, iso_loads, metric_label, 0, tract_warnings

    palette = get_basemap_palette(basemap_style)
    if is_stress_mode:
        enriched["elevation"] = (enriched["real_grid_stress"] * 12.0).clip(50.0, 1800.0)
        stress_tiers = classify_stress_tiers(
            enriched["real_grid_stress"],
            enriched["trans_dist_miles"],
        )
        enriched["status"] = stress_tiers["status"].to_numpy()
        enriched["insight"] = stress_tiers["insight"].to_numpy()
        if basemap_style == DEFAULT_BASEMAP_STYLE:
            enriched["pillar_color"] = stress_tiers["pillar_color"].to_numpy()
            enriched["arc_color"] = stress_tiers["arc_color"].to_numpy()
        else:
            stress_vals = enriched["real_grid_stress"].to_numpy()
            crit_mask = stress_vals >= STRESS_CRITICAL_THRESHOLD
            mod_mask = (stress_vals >= STRESS_MODERATE_THRESHOLD) & ~crit_mask
            enriched["pillar_color"] = [
                list(palette["critical_rgba"])
                if c
                else (list(palette["moderate_rgba"]) if m else list(palette["prime_rgba"]))
                for c, m in zip(crit_mask, mod_mask, strict=True)
            ]
            enriched["arc_color"] = [
                list(palette["arc_critical_rgba"])
                if c
                else (list(palette["arc_moderate_rgba"]) if m else list(palette["arc_prime_rgba"]))
                for c, m in zip(crit_mask, mod_mask, strict=True)
            ]
        metric_val = int((enriched["real_grid_stress"] >= STRESS_CRITICAL_THRESHOLD).sum())
    else:
        enriched["elevation"] = (enriched["dist_miles"] * 180.0).clip(50.0, 1800.0)
        distance_tiers = classify_distance_tiers(enriched["dist_miles"])
        enriched["status"] = distance_tiers["status"].to_numpy()
        enriched["insight"] = distance_tiers["insight"].to_numpy()
        if basemap_style == DEFAULT_BASEMAP_STYLE:
            enriched["pillar_color"] = distance_tiers["pillar_color"].to_numpy()
            enriched["arc_color"] = distance_tiers["arc_color"].to_numpy()
        else:
            dist_vals = enriched["dist_miles"].to_numpy()
            crit_mask = dist_vals >= DISTANCE_DESERT_THRESHOLD
            mod_mask = (dist_vals >= 1.0) & ~crit_mask
            enriched["pillar_color"] = [
                list(palette["critical_rgba"])
                if c
                else (list(palette["moderate_rgba"]) if m else list(palette["prime_rgba"]))
                for c, m in zip(crit_mask, mod_mask, strict=True)
            ]
            enriched["arc_color"] = [
                list(palette["arc_critical_rgba"])
                if c
                else (list(palette["arc_moderate_rgba"]) if m else list(palette["arc_prime_rgba"]))
                for c, m in zip(crit_mask, mod_mask, strict=True)
            ]
        metric_val = int((enriched["dist_miles"] >= DISTANCE_DESERT_THRESHOLD).sum())

    enriched["arc_target_color"] = [list(palette["arc_target_rgba"])] * len(enriched)
    enriched["site_title"] = enriched["site_name"]
    return enriched, iso_loads, metric_label, metric_val, tract_warnings


def enrich_active_chargers(
    chargers_df: pd.DataFrame,
    iso_loads: dict[str, tuple[float, bool, str]],
    load_fetcher: Callable[[str], tuple[float, bool, str]] = fetch_real_time_grid_load,
    basemap_style: str = DEFAULT_BASEMAP_STYLE,
) -> pd.DataFrame:
    if chargers_df is None or chargers_df.empty:
        return pd.DataFrame()

    out = chargers_df.copy()
    if not {"site_iso_code", "site_iso_name"}.issubset(out.columns):
        resolved_isos = resolve_site_isos(out["lon"], out["lat"])
        out["site_iso_code"] = [code for code, _ in resolved_isos]
        out["site_iso_name"] = [name for _, name in resolved_isos]

    missing_codes = [c for c in out["site_iso_code"].unique() if c not in iso_loads]
    if missing_codes:
        iso_loads.update(fetch_loads_for_iso_codes(missing_codes, load_fetcher))

    load_pct_by_iso = {code: vals[0] for code, vals in iso_loads.items()}
    load_live_by_iso = {code: vals[1] for code, vals in iso_loads.items()}
    load_source_by_iso = {code: vals[2] for code, vals in iso_loads.items()}
    load_display_by_iso = {
        code: format_load_display(vals[0], vals[1], code) for code, vals in iso_loads.items()
    }

    out["site_region_load"] = out["site_iso_code"].map(load_pct_by_iso)
    out["site_load_is_live"] = out["site_iso_code"].map(load_live_by_iso)
    out["site_load_source"] = out["site_iso_code"].map(load_source_by_iso)
    out["site_load_display"] = out["site_iso_code"].map(load_display_by_iso)

    if "ev_network" in out.columns:
        out["ev_network"] = out["ev_network"].map(
            lambda v: normalize_text_field(v, "Unspecified Network")
        )
    else:
        out["ev_network"] = "Unspecified Network"

    if "ports" not in out.columns:
        out["ports"] = None
    out["ports_display"] = out["ports"].apply(format_ports_display)

    out["site_title"] = out["station_name"]
    out["status"] = "Active DC Fast-Charging Hub"
    out["j40_status"] = "N/A (Existing Infrastructure)"
    out["dist_miles"] = 0.0
    out["trans_dist_miles"] = 0.0
    out["dist_miles_str"] = format_distance(0.0)
    out["trans_dist_miles_str"] = format_distance(0.0)
    out["stress_display"] = "Active Hub"
    out["insight"] = "Active fast-charging hub serving as a regional anchor station."
    palette = get_basemap_palette(basemap_style)
    out["color_core"] = [list(palette["hub_rgba"])] * len(out)
    out["color_halo"] = [list(palette["hub_halo_rgba"])] * len(out)
    return out


def snapshot_iso_loads_key(
    iso_loads: dict[str, tuple[float, bool, str]],
) -> tuple[tuple[str, float, bool, str], ...]:
    """Convert an ISO load map into a deterministic hashable cache key."""
    return tuple(
        sorted(
            (str(code), float(load_pct), bool(is_live), str(source_label))
            for code, (load_pct, is_live, source_label) in iso_loads.items()
        )
    )


def _iso_loads_from_key(
    iso_loads_key: tuple[tuple[str, float, bool, str], ...],
) -> dict[str, tuple[float, bool, str]]:
    return {
        code: (load_pct, is_live, source_label)
        for code, load_pct, is_live, source_label in iso_loads_key
    }


def normalize_ranking_weights_key(
    weights: dict[str, float],
) -> tuple[float, float, float]:
    """Return a canonical normalized (ev_desert, grid_proximity, justice40) weight tuple."""
    w_ev = max(0.0, float(weights.get("ev_desert", 0.0)))
    w_grid = max(0.0, float(weights.get("grid_proximity", 0.0)))
    w_j40 = max(0.0, float(weights.get("justice40", 0.0)))
    total = w_ev + w_grid + w_j40
    if total <= 0.0:
        return (0.0, 0.0, 0.0)
    return (round(w_ev / total, 12), round(w_grid / total, 12), round(w_j40 / total, 12))


def _dataset_frame_signature(df: pd.DataFrame | None) -> str:
    """Return a lightweight O(1) structural fingerprint for a fetched DataFrame."""
    if df is None or df.empty:
        return "empty"
    n = len(df)
    cols = ",".join(str(c) for c in df.columns)
    first_val = df.iloc[0, 0] if df.shape[1] > 0 else ""
    last_val = df.iloc[-1, 0] if df.shape[1] > 0 else ""
    return f"{n}:{cols}:{first_val}:{last_val}"


@st.cache_data(
    ttl=ENRICHMENT_CACHE_TTL,
    max_entries=ENRICHMENT_CACHE_MAX_ENTRIES,
    show_spinner=False,
)
def _resolve_dataset_isos_cached(
    polygon_str: str,
    cand_cap: int,
    chg_cap: int,
    _df: pd.DataFrame,
    _chargers_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cand_out = _df
    if (
        cand_out is not None
        and not cand_out.empty
        and not {"site_iso_code", "site_iso_name"}.issubset(cand_out.columns)
        and {"source_lon", "source_lat"}.issubset(cand_out.columns)
    ):
        cand_out = cand_out.copy()
        resolved_cand = resolve_site_isos(cand_out["source_lon"], cand_out["source_lat"])
        cand_out["site_iso_code"] = [code for code, _ in resolved_cand]
        cand_out["site_iso_name"] = [name for _, name in resolved_cand]

    chg_out = _chargers_df
    if (
        chg_out is not None
        and not chg_out.empty
        and not {"site_iso_code", "site_iso_name"}.issubset(chg_out.columns)
        and {"lon", "lat"}.issubset(chg_out.columns)
    ):
        chg_out = chg_out.copy()
        resolved_chg = resolve_site_isos(chg_out["lon"], chg_out["lat"])
        chg_out["site_iso_code"] = [code for code, _ in resolved_chg]
        chg_out["site_iso_name"] = [name for _, name in resolved_chg]

    return cand_out, chg_out


@st.cache_data(
    ttl=ENRICHMENT_CACHE_TTL,
    max_entries=ENRICHMENT_CACHE_MAX_ENTRIES,
    show_spinner=False,
)
def _enrich_candidate_sites_cached(
    polygon_str: str,
    cand_cap: int,
    chg_cap: int,
    is_stress_mode: bool,
    j40_filter: bool,
    tract_table_available: bool,
    iso_loads_key: tuple[tuple[str, float, bool, str], ...],
    _df: pd.DataFrame,
    basemap_style: str = DEFAULT_BASEMAP_STYLE,
) -> tuple[pd.DataFrame, dict[str, tuple[float, bool, str]], str, int, list[str]]:
    preloaded = _iso_loads_from_key(iso_loads_key)

    def _snapshot_fetcher(code: str) -> tuple[float, bool, str]:
        if code in preloaded:
            return preloaded[code]
        return fetch_real_time_grid_load(code)

    return enrich_candidate_sites(
        df=_df,
        is_stress_mode=is_stress_mode,
        j40_filter=j40_filter,
        tract_table_available=tract_table_available,
        load_fetcher=_snapshot_fetcher,
        basemap_style=basemap_style,
    )


@st.cache_data(
    ttl=ENRICHMENT_CACHE_TTL,
    max_entries=ENRICHMENT_CACHE_MAX_ENTRIES,
    show_spinner=False,
)
def _enrich_active_chargers_cached(
    polygon_str: str,
    cand_cap: int,
    chg_cap: int,
    iso_loads_key: tuple[tuple[str, float, bool, str], ...],
    _chargers_df: pd.DataFrame,
    basemap_style: str = DEFAULT_BASEMAP_STYLE,
) -> pd.DataFrame:
    preloaded = _iso_loads_from_key(iso_loads_key)

    def _snapshot_fetcher(code: str) -> tuple[float, bool, str]:
        if code in preloaded:
            return preloaded[code]
        return fetch_real_time_grid_load(code)

    return enrich_active_chargers(
        chargers_df=_chargers_df,
        iso_loads=preloaded,
        load_fetcher=_snapshot_fetcher,
        basemap_style=basemap_style,
    )


@st.cache_data(
    ttl=RANKING_CACHE_TTL,
    max_entries=RANKING_CACHE_MAX_ENTRIES,
    show_spinner=False,
)
def _compute_suitability_scores_cached(
    candidate_enrichment_key: tuple[Any, ...],
    normalized_weights: tuple[float, float, float],
    _df: pd.DataFrame,
    _weights: dict[str, float],
) -> pd.DataFrame:
    if _df is None or _df.empty:
        return pd.DataFrame()
    return compute_suitability_scores(_df, _weights)


# ---------------------------------------------------------
# Map Rendering, Density Aggregation & Selection Helpers
# ---------------------------------------------------------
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
        folium.GeoJson(
            active_geojson,
            name="Active Custom Boundary",
            style_function=lambda _: {
                "color": "#58a6ff",
                "weight": 2,
                "fillColor": "#58a6ff",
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
) -> None:
    """Append a distinct high-contrast ring overlay for all pinned comparison finalists."""
    if not pinned_sites:
        return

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
            filled=False,
            stroked=True,
            get_line_color=[0, 255, 136, 255],
            get_line_width=3.5,
            line_width_units="pixels",
            radius_units="meters",
            get_radius=450,
            radius_min_pixels=11,
            radius_max_pixels=22,
            pickable=False,
            auto_highlight=False,
        )
    )
    lod_notes["pinned_rendered"] = len(pinned_df)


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
) -> tuple[list[pdk.Layer], dict[str, Any]]:
    layers: list[pdk.Layer] = []
    lod_notes: dict[str, Any] = {
        "candidates_rendered": 0,
        "chargers_rendered": 0,
        "transmission_rendered": 0,
        "arcs_rendered": 0,
        "arcs_sampled": 0,
        "pinned_rendered": 0,
        "bucketed": False,
        "arcs_guarded": False,
        "halos_guarded": False,
        "mode": render_mode,
    }

    if show_transmission and not trans_df.empty:
        trans_render = trans_df
        if zoom < 6.5 and not uncapped_all_points and "voltage" in trans_render.columns:
            backbone = trans_render[trans_render["voltage"] >= 230]
            if not backbone.empty:
                trans_render = backbone
        if not uncapped_all_points and len(trans_render) > LOD_TRANSMISSION_RENDER_CAP:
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
        )
        _append_pinned_sites_highlight_layer(layers, pinned_sites, lod_notes)
        return layers, lod_notes

    # Point/Column views (bucketed LOD default or uncapped all points)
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
                    auto_highlight=False,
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
                    auto_highlight=False,
                )
            )

    if show_chargers and charger_render is not None and not charger_render.empty:
        lod_notes["chargers_rendered"] = len(charger_render)
        core_df = _project_layer_df(
            charger_render,
            CHARGER_CORE_LAYER_COLUMNS,
            required_visual_columns=CHARGER_CORE_REQUIRED_COLUMNS,
            layer_id="charger_core",
        )
        core_df["color_core"] = [
            [c[0], c[1], c[2], 220] if isinstance(c, (list, tuple)) and len(c) >= 3 else c
            for c in core_df["color_core"]
        ]

        if len(core_df) <= MAX_HALO_CHARGERS:
            halo_df = _project_layer_df(
                charger_render,
                CHARGER_HALO_LAYER_COLUMNS,
                required_visual_columns=CHARGER_HALO_LAYER_COLUMNS,
                layer_id="charger_halo",
            )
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

    _append_pinned_sites_highlight_layer(layers, pinned_sites, lod_notes)
    return layers, lod_notes


def parse_map_selection(map_selection: Any) -> tuple[dict[str, Any] | None, str | None]:
    if not map_selection or not getattr(map_selection, "selection", None):
        return None, None
    sel_objects = map_selection.selection.get("objects", {})
    if sel_objects.get("candidate_sites"):
        return sel_objects["candidate_sites"][0], "candidate"
    if sel_objects.get("charger_core"):
        return sel_objects["charger_core"][0], "charger"
    if sel_objects.get("all_points_hexagon"):
        return sel_objects["all_points_hexagon"][0], "hexagon"
    return None, None


def _extract_selected_table_rows(selection_obj: Any) -> list[int]:
    """Extract selected row indices from a Streamlit dataframe selection state."""
    if selection_obj is None:
        return []
    selection = (
        selection_obj.get("selection")
        if isinstance(selection_obj, Mapping)
        else getattr(selection_obj, "selection", None)
    )
    if not isinstance(selection, Mapping):
        return []
    raw_rows = selection.get("rows", [])
    rows: list[int] = []
    for item in raw_rows:
        try:
            rows.append(int(item))
        except (TypeError, ValueError):
            continue
    return rows


def _lookup_ranked_site(
    site: Mapping[str, Any],
    ranked_df: pd.DataFrame | None,
) -> dict[str, Any]:
    """Enrich a clicked map candidate site with its current ranked_df metrics if available."""
    base = dict(site)
    if ranked_df is None or ranked_df.empty:
        return base
    target_key = make_site_key(base)
    for record in ranked_df.to_dict(orient="records"):
        if make_site_key(record) == target_key:
            merged = dict(base)
            merged.update(record)
            return merged
    return base


def _format_metric_number(value: Any, decimals: int = 1, suffix: str = "") -> str:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not math.isfinite(num):
        return "N/A"
    return f"{num:.{decimals}f}{suffix}"


def _build_comparison_card_html(
    site: Mapping[str, Any],
    best_flags: Mapping[str, set[str]],
    fallback_rank: int,
) -> str:
    """Build accessible WCAG 2.2 AA HTML for a single pinned finalist comparison card."""
    site_key = make_site_key(site)
    raw_rank = site.get("rank")
    try:
        rank_label = (
            f"#{int(raw_rank)}"
            if raw_rank is not None and pd.notna(raw_rank)
            else f"#{fallback_rank}"
        )
    except (TypeError, ValueError):
        rank_label = f"#{fallback_rank}"

    site_title = html.escape(str(site.get("site_title", "Unknown Site")))
    status_text = html.escape(str(site.get("status", "N/A")))
    j40_text = html.escape(str(site.get("j40_status", "No")))
    nearest_hub = html.escape(normalize_text_field(site.get("nearest_charger"), "Unknown Charger"))
    coords_text = html.escape(
        format_coordinates(
            site.get("source_lat", site.get("lat")),
            site.get("source_lon", site.get("lon")),
        )
    )

    suitability_str = _format_metric_number(site.get("suitability_score"), decimals=1)
    dist_str = _format_metric_number(site.get("dist_miles"), decimals=2, suffix=" mi")
    trans_str = _format_metric_number(site.get("trans_dist_miles"), decimals=2, suffix=" mi")
    stress_str = _format_metric_number(site.get("real_grid_stress"), decimals=1)

    rows: list[tuple[str, str, bool]] = [
        (
            "Suitability Score",
            suitability_str,
            site_key in best_flags.get("suitability_score", set()),
        ),
        ("Classification", status_text, False),
        ("EV Desert / Nearest DCFC", dist_str, site_key in best_flags.get("dist_miles", set())),
        ("Transmission Gap", trans_str, site_key in best_flags.get("trans_dist_miles", set())),
        ("Grid Stress Index", stress_str, site_key in best_flags.get("real_grid_stress", set())),
        ("Justice40 DAC", j40_text, site_key in best_flags.get("is_j40_dac", set())),
        ("Nearest DCFC Hub", nearest_hub, False),
        ("Coordinates", coords_text, False),
    ]

    row_html_parts: list[str] = []
    for label, value, is_best in rows:
        value_cls = (
            "comparison-metric-value comparison-metric-best"
            if is_best
            else "comparison-metric-value"
        )
        best_marker = " ★" if is_best else ""
        row_html_parts.append(
            "<div class='comparison-metric-row'>"
            f"<span class='comparison-metric-label'>{html.escape(label)}</span>"
            f"<span class='{value_cls}'>{value}{best_marker}</span>"
            "</div>"
        )

    return (
        "<div class='comparison-card' role='region' "
        f"aria-label='Comparison card for {site_title}'>"
        "<div class='comparison-card-header'>"
        f"<span class='comparison-rank-badge'>{html.escape(rank_label)}</span>"
        f"<span class='comparison-site-title'>{site_title}</span>"
        "</div>" + "".join(row_html_parts) + "</div>"
    )


def _render_comparison_panel(
    basket: list[dict[str, Any]],
    primary_iso_code: str,
) -> None:
    """Render the Side-by-Side Site Comparison matrix and curated export toolbar."""
    st.markdown("---")
    count = len(basket)
    basket_df = basket_to_dataframe(basket)

    def _build_cmp_csv_payload() -> bytes:
        return export_shortlist_csv(basket_df) if not basket_df.empty else b""

    def _build_cmp_geojson_payload() -> bytes:
        return (
            export_shortlist_geojson(basket_df)
            if not basket_df.empty
            else b'{"type":"FeatureCollection","features":[]}'
        )

    title_col, csv_col, geo_col, clear_col = st.columns([3.2, 1.3, 1.4, 0.9])
    with title_col:
        st.markdown(
            f"### ⚖️ Side-by-Side Site Comparison ({count}/{MAX_COMPARISON_SITES} pinned)"
            f"<span class='comparison-count-pill'>{count} of {MAX_COMPARISON_SITES} finalists pinned</span>",
            unsafe_allow_html=True,
        )
    with csv_col:
        st.download_button(
            "⬇️ Export Comparison CSV",
            data=_build_cmp_csv_payload,
            file_name=f"site_comparison_{primary_iso_code.lower()}.csv",
            mime="text/csv",
            on_click="ignore",
            disabled=basket_df.empty,
            width="stretch",
            type="primary" if not basket_df.empty else "secondary",
            key="comparison_download_csv",
        )
    with geo_col:
        st.download_button(
            "🗺️ Export Comparison GeoJSON",
            data=_build_cmp_geojson_payload,
            file_name=f"site_comparison_{primary_iso_code.lower()}.geojson",
            mime="application/geo+json",
            on_click="ignore",
            disabled=basket_df.empty,
            width="stretch",
            key="comparison_download_geojson",
        )
    with clear_col:
        if st.button(
            "Clear All",
            disabled=count == 0,
            width="stretch",
            key="comparison_clear_all",
        ):
            st.session_state[COMPARISON_BASKET_STATE_KEY] = []
            st.session_state[COMPARISON_WARNING_STATE_KEY] = None
            st.rerun()

    warning_msg = st.session_state.get(COMPARISON_WARNING_STATE_KEY)
    if warning_msg:
        st.warning(f"⚠️ {warning_msg}")

    if count == 0:
        st.info(
            "Pin 2 to 5 candidate sites using **Pin Selected Rows** above or **Pin to Compare** "
            "in the Site Due Diligence Dossier to compare finalists side by side and export curated packets."
        )
        return

    if count == 1:
        st.caption(
            "1 finalist pinned - pin at least 1 more site (2-5 finalists) to highlight best-in-row metrics side by side."
        )
    else:
        st.caption(
            "Best-performing value in each metric row is highlighted in emerald with ★ "
            "(highest Suitability Score & EV Desert distance, lowest Transmission Gap & Grid Stress, Justice40 DAC eligible)."
        )

    best_flags = compute_comparison_best_flags(basket)
    card_cols = st.columns(count)
    for idx, (col, site) in enumerate(zip(card_cols, basket, strict=True)):
        site_key = make_site_key(site)
        s_lat = site.get("source_lat", site.get("lat"))
        s_lon = site.get("source_lon", site.get("lon"))
        with col:
            st.markdown(
                _build_comparison_card_html(site, best_flags, fallback_rank=idx + 1),
                unsafe_allow_html=True,
            )
            btn_zoom_col, btn_rm_col = st.columns(2)
            with btn_zoom_col:
                if st.button(
                    "🔎 Zoom",
                    key=f"cmp_zoom_{idx}",
                    width="stretch",
                ):
                    try:
                        st.session_state["lod_focus_point"] = (float(s_lat), float(s_lon))
                    except (TypeError, ValueError):
                        pass
                    st.rerun()
            with btn_rm_col:
                if st.button(
                    "Remove",
                    key=f"cmp_remove_{idx}",
                    width="stretch",
                ):
                    st.session_state[COMPARISON_BASKET_STATE_KEY] = unpin_site_from_basket(
                        basket, site_key
                    )
                    st.session_state[COMPARISON_WARNING_STATE_KEY] = None
                    st.rerun()


def _read_and_parse_uploaded_file(
    uploaded_file: Any,
    max_bytes: int = MAX_CUSTOM_UPLOAD_BYTES,
) -> tuple[bytes | None, ParsedUpload]:
    """Check uploaded_file.size before reading bytes into memory, then parse."""
    reported_size = getattr(uploaded_file, "size", None)
    if (
        isinstance(reported_size, (int, float))
        and not isinstance(reported_size, bool)
        and reported_size > max_bytes
    ):
        return None, ParsedUpload(
            df=pd.DataFrame(),
            file_format="unknown",
            total_rows=0,
            error=format_upload_size_limit_error(reported_size, max_bytes),
        )

    file_bytes = uploaded_file.getvalue()
    return file_bytes, parse_uploaded_file(file_bytes, uploaded_file.name, max_bytes=max_bytes)


# ---------------------------------------------------------
# Main Streamlit Application
# ---------------------------------------------------------
def render_app() -> None:
    st.set_page_config(layout="wide", page_title="National EV Grid Pro Terminal")
    _safe_inject_theme()

    st.markdown(
        """
        <style>
            [data-testid="stDeckGlJsonChart"],
            [data-testid="stDeckGlJsonChart"] iframe,
            iframe[title="streamlit_folium.st_folium"],
            .leaflet-container,
            .leaflet-tile-pane {
                color-scheme: light;
                filter: none !important;
                mix-blend-mode: normal !important;
                background-color: #ffffff !important;
            }
            .st-key-critical_kpi_alert div[data-testid="stMetricValue"],
            .st-key-critical_kpi_alert div[data-testid="stMetricValue"] > div {
                color: #ff7b72;
            }
            .st-key-critical_kpi_alert div[data-testid="stMetric"] {
                border-left: 3px solid #f5a623;
                padding-left: 0.75rem;
            }
            .iso-badge code {
                font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
                font-size: 0.8125rem;
                color: #58a6ff;
                background-color: rgba(88, 166, 255, 0.14);
                padding: 0.0625rem 0.3125rem;
                border-radius: 0.1875rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    render_heading(
        "Nationwide EV Grid Command & Corridor Reach Simulator",
        level=1,
        emoji="⚡",
    )
    alert_live_region = mount_live_region("national-alert-status", politeness="assertive")
    kpi_live_region = mount_live_region("national-kpi-status", politeness="polite")
    briefing_live_region = mount_live_region("national-briefing-status", politeness="polite")
    capex_live_region = mount_live_region("national-capex-status", politeness="polite")
    nat_alert_region = mount_live_region("national-render-alert-status", politeness="assertive")
    national_shortlist_region = mount_live_region("national-shortlist-status", politeness="polite")
    flush_live_announcement(national_shortlist_region, "national_pending_shortlist_status")
    flush_live_announcement(nat_alert_region, "national_pending_alert_status")

    # ---------------------------------------------------------
    # Sidebar Spatial & Visual Controls
    # ---------------------------------------------------------
    st.session_state.setdefault("draw_map_center", list(DEFAULT_MAP_CENTER))
    st.session_state.setdefault("draw_map_zoom", DEFAULT_MAP_ZOOM)
    st.session_state.setdefault("draw_search_label", None)
    st.session_state.setdefault("draw_reset_nonce", 0)
    st.session_state.setdefault(COMPARISON_BASKET_STATE_KEY, [])
    st.session_state.setdefault(COMPARISON_WARNING_STATE_KEY, None)

    render_heading("Spatial Boundary Tool", level=2, emoji="🎯", sidebar=True)
    input_mode = st.sidebar.radio(
        "Selection Mode",
        [CONTROL_SELECT_REGION, CONTROL_CUSTOM_BOUNDARY, CONTROL_UPLOAD_CUSTOM_SITES],
    )

    active_polygon = None
    selected_iso_key = None
    selected_iso_info = None
    custom_points_json: str | None = None
    custom_validation_result: ValidationResult | None = None
    custom_upload_filename: str | None = None
    map_center = list(DEFAULT_MAP_CENTER)
    map_zoom = DEFAULT_MAP_ZOOM

    if input_mode == CONTROL_SELECT_REGION:
        selected_iso_key = st.sidebar.selectbox(
            "Select Regional Balancing Authority",
            list(ISO_FOOTPRINTS.keys()),
            format_func=lambda x: ISO_FOOTPRINTS[x]["name"],
        )
        selected_iso_info = ISO_FOOTPRINTS[selected_iso_key]
        if "polygon" in selected_iso_info and selected_iso_info["polygon"] is not None:
            active_polygon = selected_iso_info["polygon"]
        else:
            active_polygon = box(*selected_iso_info["bounds"])
        map_center = list(selected_iso_info["center"])
        map_zoom = 6
        st.sidebar.success(f"⚡ Scope locked to **{selected_iso_info['name']}**.")
    elif input_mode == CONTROL_CUSTOM_BOUNDARY:
        st.sidebar.markdown(
            "Draw a polygon or rectangle on the map or use the **Keyboard & Coordinate Boundary Input** form below."
        )
        with st.sidebar.form("location_search_form"):
            location_query = st.text_input(
                "Search Address, City, or ZIP",
                placeholder="e.g., Pittsburgh, PA or 15206",
            )
            search_submitted = st.form_submit_button("Go to Location", width="stretch")

        if search_submitted:
            if not location_query.strip():
                st.sidebar.warning("Enter an address, city, or ZIP code to search.")
            else:
                location_result = geocode_location(location_query)
                if location_result:
                    st.session_state["draw_map_center"] = [
                        location_result["lat"],
                        location_result["lon"],
                    ]
                    st.session_state["draw_map_zoom"] = location_result["zoom"]
                    st.session_state["draw_search_label"] = location_result["label"]
                else:
                    st.sidebar.warning(
                        "No matching U.S. location found. Try another address, city, or ZIP code."
                    )

        if st.session_state.get("draw_search_label"):
            st.sidebar.caption(f"Centered on: {st.session_state['draw_search_label']}")

        map_center = list(st.session_state["draw_map_center"])
        map_zoom = st.session_state["draw_map_zoom"]

        if st.sidebar.button("Reset / Clear Drawn Boundary", width="stretch"):
            reset_drawn_boundary_state(st.session_state)
            queue_live_announcement(
                "national_pending_alert_status",
                "Drawn boundary cleared. Select a region or define a new custom boundary.",
            )
            st.rerun()
    else:
        uploaded_file = st.sidebar.file_uploader(
            "Upload Candidate Sites (CSV or GeoJSON)",
            type=["csv", "geojson", "json"],
            key="custom_sites_uploader",
            help=(
                f"Upload up to {MAX_CUSTOM_UPLOAD_SITES:,} candidate sites (max 10 MB). "
                "Points are enriched read-only in PostGIS and never persisted."
            ),
        )
        st.sidebar.download_button(
            "⬇️ Download Sample CSV",
            data=SAMPLE_CUSTOM_SITES_CSV.encode("utf-8"),
            file_name="sample_custom_sites.csv",
            mime="text/csv",
            key="download_sample_custom_sites_csv",
            width="stretch",
        )

        if uploaded_file is not None:
            custom_upload_filename = uploaded_file.name
            file_bytes, parsed_upload = _read_and_parse_uploaded_file(uploaded_file)

            if parsed_upload.error or file_bytes is None:
                st.sidebar.error(
                    parsed_upload.error
                    or format_upload_size_limit_error(MAX_CUSTOM_UPLOAD_BYTES + 1)
                )
            else:
                upload_fp = compute_upload_fingerprint(file_bytes, uploaded_file.name)
                st.sidebar.caption(
                    f"📄 **{uploaded_file.name}** ({parsed_upload.total_rows:,} rows)"
                )

                available_cols = list(parsed_upload.df.columns)
                detected = detect_column_mapping(
                    available_cols,
                    preferred_lat=parsed_upload.preferred_lat_col,
                    preferred_lon=parsed_upload.preferred_lon_col,
                )

                name_options = [AUTO_GENERATE_SITE_NAME, *available_cols]
                default_name_idx = (
                    name_options.index(detected["site_name"])
                    if detected["site_name"] in name_options
                    else 0
                )
                selected_name_col = st.sidebar.selectbox(
                    "Site Name Column",
                    name_options,
                    index=default_name_idx,
                    key=f"custom_site_name_col_{upload_fp}",
                )

                lat_idx = (
                    available_cols.index(detected["lat"])
                    if detected["lat"] in available_cols
                    else 0
                )
                lon_idx = (
                    available_cols.index(detected["lon"])
                    if detected["lon"] in available_cols
                    else (1 if len(available_cols) > 1 else 0)
                )
                lat_col_ui, lon_col_ui = st.sidebar.columns(2)
                with lat_col_ui:
                    selected_lat_col = st.selectbox(
                        "Latitude Column",
                        available_cols,
                        index=lat_idx,
                        key=f"custom_lat_col_{upload_fp}",
                    )
                with lon_col_ui:
                    selected_lon_col = st.selectbox(
                        "Longitude Column",
                        available_cols,
                        index=lon_idx,
                        key=f"custom_lon_col_{upload_fp}",
                    )

                custom_validation_result = validate_custom_sites(
                    parsed_upload,
                    name_col=selected_name_col,
                    lat_col=selected_lat_col,
                    lon_col=selected_lon_col,
                    max_sites=MAX_CUSTOM_UPLOAD_SITES,
                    conus_bounds=CONUS_BOUNDS,
                )

                for warn_msg in custom_validation_result.warnings:
                    st.sidebar.warning(warn_msg)

                if custom_validation_result.valid_count > 0:
                    if custom_validation_result.skipped_count > 0:
                        st.sidebar.success(
                            f"✅ {custom_validation_result.valid_count:,} valid sites ready · "
                            f"{custom_validation_result.skipped_count:,} row(s) skipped"
                        )
                    else:
                        st.sidebar.success(
                            f"✅ {custom_validation_result.valid_count:,} valid sites ready"
                        )
                    active_polygon = build_buffered_bounding_polygon(
                        custom_validation_result.valid_df,
                        conus_bounds=CONUS_BOUNDS,
                    )
                    custom_points_json = serialize_custom_points_payload(
                        custom_validation_result.valid_df
                    )
                    if active_polygon is not None:
                        map_center = [active_polygon.centroid.y, active_polygon.centroid.x]
                        map_zoom = compute_zoom_for_bounds(active_polygon.bounds)
                else:
                    st.sidebar.error(
                        f"0 valid continental U.S. sites found "
                        f"({custom_validation_result.skipped_count:,} row(s) skipped). "
                        "Adjust column mapping or inspect skipped rows below."
                    )

                if custom_validation_result.skipped_count > 0:
                    with st.sidebar.expander(
                        f"⚠️ View issues ({custom_validation_result.skipped_count:,} skipped)",
                        expanded=False,
                    ):
                        st.dataframe(
                            custom_validation_result.issues_df,
                            hide_index=True,
                            width="stretch",
                        )
                        st.download_button(
                            "⬇️ Download Validation Report (CSV)",
                            data=export_validation_issues_csv(custom_validation_result.issues_df),
                            file_name="custom_sites_validation_issues.csv",
                            mime="text/csv",
                            key=f"download_custom_issues_{upload_fp}",
                            width="stretch",
                        )

    full_iso_mode = st.sidebar.checkbox(
        "Full ISO / Power-Pool Dataset (Ranking & Export)",
        value=True,
        help="Fetch all regional ISO records for ranking, filtering, and export.",
    )

    st.sidebar.markdown("---")
    render_heading("Map Rendering Mode", level=2, emoji="🌐", sidebar=True)
    render_mode = st.sidebar.radio(
        "Layer Mode",
        RENDER_MODES,
        index=0,
        help="Bucketed LOD Columns preserves 3D gas station pillars, active hub markers, and impact arcs on load.",
    )
    hex_radius_m = st.sidebar.slider(
        "Hexagon Bin Radius (m)",
        min_value=350,
        max_value=5000,
        value=1800,
        step=150,
    )
    hex_elevation_scale = st.sidebar.slider(
        "Hexagon Elevation Scale",
        min_value=1.0,
        max_value=25.0,
        value=8.0,
        step=1.0,
    )
    top_n_arcs = st.sidebar.slider(
        "Top-N Impact Arcs",
        min_value=50,
        max_value=MAX_FORCED_ARCS,
        value=DEFAULT_TOP_N_ARCS,
        step=100,
        help="Draws the highest-priority corridors first (up to feasible WebGL cap of 5,000).",
    )
    uncapped_all_points = st.sidebar.checkbox(
        "Uncapped All-Points Map Toggle (Bypass LOD Bucketing)",
        value=False,
        help="Pass every candidate site and hub directly to WebGL without bucketing.",
    )
    force_arcs = st.sidebar.checkbox(
        f"Force Arcs Above {MAX_SAFE_ARCS:,} Candidates",
        value=False,
        help=f"Overrides the safe ArcLayer guard up to {MAX_FORCED_ARCS:,} top-impact arcs.",
    )

    st.sidebar.markdown("---")
    render_heading("Infrastructure Layer Focus", level=2, emoji="📊", sidebar=True)
    layer_focus = st.sidebar.radio(
        "Comparative View Mode",
        [
            "Comparative (Both Layers)",
            "Candidate Gas Station Retrofits Only",
            "Existing EV Charging Hubs Only",
        ],
        help="Compare candidate gas station retrofits against existing active EV fast-charging stations.",
    )

    st.sidebar.markdown("---")
    render_heading("Map Overlays", level=2, emoji="🗺️", sidebar=True)
    show_transmission = st.sidebar.checkbox(
        CONTROL_SHOW_TRANSMISSION,
        value=True,
        help="Display high-voltage transmission corridors within the active boundary.",
    )
    basemap_style = st.sidebar.selectbox(
        "Basemap Style",
        ["Dark Matter", "Voyager", "Positron"],
        index=0,
        key="basemap_style_selector",
    )

    st.sidebar.markdown("---")
    render_heading("Visual Engine Modes", level=2, emoji="🕹️", sidebar=True)
    visual_mode = st.sidebar.radio(
        "3D Map Visualization Mode",
        VISUAL_MODES,
        help="Switch between distance to the nearest fast charger and the unified 0 to 100 Grid Stress Index.",
    )

    st.sidebar.markdown("---")
    render_heading("Equity & Policy Filters", level=2, emoji="⚖️", sidebar=True)
    env_lookup_disabled = is_lookup_disabled_by_env() if HAS_TRACT_LOOKUP else True
    live_lookup_enabled = st.sidebar.checkbox(
        "Enable On-Demand Census/ArcGIS Tract Lookup",
        value=not env_lookup_disabled,
        disabled=env_lookup_disabled,
    )
    j40_filter = st.sidebar.checkbox(
        "Isolate Justice40 Disadvantaged Community Sites",
        value=False,
        key="j40_filter",
    )

    st.sidebar.markdown("---")
    render_heading("Suitability Ranking Weights", level=2, emoji="🏆", sidebar=True)
    w_ev_desert = st.sidebar.slider(
        "EV Desert Distance Weight", 0, 100, int(DEFAULT_WEIGHTS["ev_desert"]), step=5
    )
    w_grid_proximity = st.sidebar.slider(
        "Grid Proximity & Low Stress Weight", 0, 100, int(DEFAULT_WEIGHTS["grid_proximity"]), step=5
    )
    w_justice40 = st.sidebar.slider(
        "Justice40 DAC Equity Weight", 0, 100, int(DEFAULT_WEIGHTS["justice40"]), step=5
    )
    shortlist_weights = {
        "ev_desert": float(w_ev_desert),
        "grid_proximity": float(w_grid_proximity),
        "justice40": float(w_justice40),
    }

    st.sidebar.markdown("---")
    render_heading("Spatial Parameters", level=2, emoji="📐", sidebar=True)
    show_arcs = st.sidebar.checkbox(CONTROL_SHOW_ARCS, value=True)
    camera_pitch = st.sidebar.slider("Camera Pitch", 30, 60, 52, step=1)
    camera_bearing = st.sidebar.slider("Camera Rotation", -180, 180, -22, step=2)

    with st.sidebar.expander("🧠 Methodology & Critical Context", expanded=False):
        methodology_blocks: list[str] = []
        for heading, bullets in SHARED_METHODOLOGY_SECTIONS:
            methodology_blocks.append(f"**{heading}**")
            methodology_blocks.extend(f"* {b}" for b in bullets)
        methodology_blocks.extend(
            [
                "**EV Desert Pillars, Hubs & Impact Arcs**",
                "* Default `Bucketed LOD Columns` keeps candidate pillars, active DCFC hubs, and top-N impact arcs distinct while preserving 100% of fetched ISO rows in the shortlist table and exports.",
                f"* Arcs are filtered for finite non-zero endpoints within {MAX_ARC_SPAN_MILES:.0f} mi and kept non-pickable so mobile taps hit pillars and hubs cleanly.",
            ]
        )
        st.markdown("\n\n".join(methodology_blocks))

    # ---------------------------------------------------------
    # Interactive Folium Map (Custom Drawing Mode)
    # ---------------------------------------------------------
    if input_mode == CONTROL_CUSTOM_BOUNDARY:
        form_polygon = render_coordinate_boundary_form(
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
                err_msg = form_validation_error or "Boundary validation failed."
                st.warning(f"Invalid custom boundary: {err_msg}")
                alert_live_region.announce(f"Invalid custom boundary: {err_msg}")
                st.session_state.pop("drawn_polygon_geojson", None)
                st.stop()
            active_polygon = validated_form_polygon

        boundary_lat, boundary_lon, boundary_zoom = render_map_navigation_controls(
            key_prefix="boundary_map_view",
            default_lat=float(map_center[0]),
            default_lon=float(map_center[1]),
            default_zoom=float(map_zoom),
            context_key=f"custom:{st.session_state['draw_reset_nonce']}:{st.session_state.get('draw_search_label')}",
            label="Boundary Map Navigation Controls (Keyboard & Single-Pointer)",
        )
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
        m = create_folium_map(
            basemap_style,
            [boundary_lat, boundary_lon],
            round(boundary_zoom),
            saved_geojson=map_saved_geojson,
        )
        draw_map_key = f"interactive_map_{basemap_style}_{st.session_state['draw_reset_nonce']}"

        draw_output = st_folium(
            m,
            width="100%",
            height=400,
            center=(boundary_lat, boundary_lon),
            zoom=round(boundary_zoom),
            key=draw_map_key,
        )
        if draw_output and draw_output.get("last_active_drawing"):
            geom_dict = draw_output["last_active_drawing"].get("geometry")
            if geom_dict:
                validated_polygon, validation_error = validate_custom_polygon(geom_dict)
                if validation_error or validated_polygon is None:
                    err_msg = validation_error or "Boundary validation failed."
                    st.warning(f"Invalid custom boundary: {err_msg}")
                    alert_live_region.announce(f"Invalid custom boundary: {err_msg}")
                    st.stop()
                st.session_state["drawn_polygon_geojson"] = validated_polygon.__geo_interface__
                active_polygon = validated_polygon
        elif saved_geojson and active_polygon is None:
            if saved_validation_error or validated_saved_polygon is None:
                st.warning(
                    f"⚠️ Invalid custom boundary: {saved_validation_error or 'Boundary validation failed.'}"
                )
                st.session_state.pop("drawn_polygon_geojson", None)
                st.stop()
            active_polygon = validated_saved_polygon

    scope_polygon_str = canonicalize_polygon_geojson(active_polygon) if active_polygon else "none"
    scope_signature = f"{input_mode}:{selected_iso_key or 'custom'}:{scope_polygon_str}"
    sync_focus_state_for_scope(st.session_state, scope_signature)

    if not active_polygon:
        if input_mode == CONTROL_UPLOAD_CUSTOM_SITES:
            if custom_upload_filename is None:
                st.info(
                    "Upload a CSV or GeoJSON file of candidate sites in the sidebar "
                    "(or download the sample CSV template) to enrich and rank your portfolio."
                )
            else:
                st.warning(
                    f"No valid continental U.S. candidate sites were found in `{custom_upload_filename}`. "
                    "Adjust the column mapping or inspect the skipped rows report in the sidebar."
                )
        else:
            st.info(
                "Select a regional balancing authority from the sidebar, draw a custom boundary "
                "on the map, or enter coordinates in the **Keyboard & Coordinate Boundary Input** form above to evaluate sites."
            )
        st.stop()

    # ---------------------------------------------------------
    # Primary Balancing Authority EIA-930 Status & Diagnostics
    # ---------------------------------------------------------
    if selected_iso_info is not None:
        primary_iso_code = selected_iso_info["code"]
    else:
        centroid = active_polygon.centroid
        primary_iso_code, _ = resolve_site_iso(centroid.x, centroid.y)

    show_eia_debug = str(_get_secret("EIA_DEBUG", "false")).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if show_eia_debug:
        with st.sidebar.expander("🧪 EIA-930 Diagnostics", expanded=False):
            if st.button("🔄 Refresh EIA-930 Cache", key="refresh_eia_cache_btn", width="stretch"):
                _fetch_eia_cached.clear()
                st.rerun()
            probe_res = probe_eia_endpoint(primary_iso_code)
            st.json(probe_res)

    primary_load, primary_is_live, primary_load_source = fetch_real_time_grid_load(primary_iso_code)
    if not primary_is_live:
        st.sidebar.markdown(
            f"<span class='fallback-badge'>FALLBACK LOAD: {primary_load:.1f}%</span>",
            unsafe_allow_html=True,
        )
        st.sidebar.caption(primary_load_source)
    else:
        st.sidebar.markdown(
            f"<span class='live-badge'>LIVE EIA-930 LOAD ({primary_iso_code}): {primary_load:.1f}%</span>",
            unsafe_allow_html=True,
        )
        st.sidebar.caption(primary_load_source)

    # ---------------------------------------------------------
    # PostGIS Spatial Queries (Full ISO Store)
    # ---------------------------------------------------------
    if selected_iso_info is None and input_mode != CONTROL_UPLOAD_CUSTOM_SITES:
        active_geojson = (
            active_polygon
            if isinstance(active_polygon, dict)
            else getattr(active_polygon, "__geo_interface__", None)
        )
        validated_active, active_validation_error = validate_custom_polygon(active_geojson)
        if active_validation_error or validated_active is None:
            st.warning(
                f"⚠️ Invalid custom boundary: {active_validation_error or 'Boundary validation failed.'}"
            )
            st.stop()
        active_polygon = validated_active

    polygon_str = canonicalize_polygon_geojson(active_polygon)
    cand_cap = FULL_ISO_CANDIDATE_CAP if full_iso_mode else MAX_CANDIDATE_ROWS
    chg_cap = FULL_ISO_CHARGER_CAP if full_iso_mode else MAX_CHARGER_ROWS
    trans_cap = FULL_ISO_TRANSMISSION_CAP if full_iso_mode else MAX_TRANSMISSION_ROWS
    truncated_layers: list[str] = []

    spinner_label = (
        "Enriching uploaded custom sites against EV chargers, transmission lines, and census tracts..."
        if input_mode == CONTROL_UPLOAD_CUSTOM_SITES
        else "Loading regional charging stations, candidate sites, and transmission corridors..."
    )
    with st.spinner(spinner_label):
        try:
            if input_mode == CONTROL_UPLOAD_CUSTOM_SITES and custom_points_json is not None:
                cached_df, cached_chargers_df, tract_table_available, site_trunc = (
                    fetch_custom_sites_dataset(
                        custom_points_json,
                        polygon_str,
                        candidate_cap=MAX_CUSTOM_UPLOAD_SITES,
                        charger_cap=chg_cap,
                    )
                )
                df = cached_df
                chargers_df = cached_chargers_df
                truncated_layers.extend(site_trunc)
                if show_transmission:
                    cached_trans_df, trans_trunc = fetch_transmission_lines(
                        polygon_str, transmission_cap=trans_cap
                    )
                    trans_df = cached_trans_df
                    truncated_layers.extend(trans_trunc)
                else:
                    trans_df = pd.DataFrame()
            else:
                loaded_with_trans: set[tuple[str, int, int, int]] = st.session_state.setdefault(
                    "_loaded_regional_with_trans", set()
                )
                loaded_no_trans: set[tuple[str, int, int]] = st.session_state.setdefault(
                    "_loaded_regional_no_trans", set()
                )
                trans_cache_key = (polygon_str, cand_cap, chg_cap, trans_cap)
                site_cache_key = (polygon_str, cand_cap, chg_cap)

                if show_transmission:
                    if (
                        site_cache_key in loaded_no_trans
                        and trans_cache_key not in loaded_with_trans
                    ):
                        (
                            cached_df,
                            cached_chargers_df,
                            _,
                            tract_table_available,
                            site_trunc,
                            _,
                        ) = fetch_regional_dataset(
                            polygon_str,
                            candidate_cap=cand_cap,
                            charger_cap=chg_cap,
                            transmission_cap=trans_cap,
                            show_transmission=False,
                        )
                        cached_trans_df, trans_trunc = fetch_transmission_lines(
                            polygon_str, transmission_cap=trans_cap
                        )
                    else:
                        (
                            cached_df,
                            cached_chargers_df,
                            cached_trans_df,
                            tract_table_available,
                            site_trunc,
                            trans_trunc,
                        ) = fetch_regional_dataset(
                            polygon_str,
                            candidate_cap=cand_cap,
                            charger_cap=chg_cap,
                            transmission_cap=trans_cap,
                            show_transmission=True,
                        )
                        loaded_with_trans.add(trans_cache_key)
                    df = cached_df
                    chargers_df = cached_chargers_df
                    trans_df = cached_trans_df
                    truncated_layers.extend(site_trunc)
                    truncated_layers.extend(trans_trunc)
                else:
                    if trans_cache_key in loaded_with_trans:
                        (
                            cached_df,
                            cached_chargers_df,
                            _,
                            tract_table_available,
                            site_trunc,
                            _,
                        ) = fetch_regional_dataset(
                            polygon_str,
                            candidate_cap=cand_cap,
                            charger_cap=chg_cap,
                            transmission_cap=trans_cap,
                            show_transmission=True,
                        )
                    else:
                        (
                            cached_df,
                            cached_chargers_df,
                            _,
                            tract_table_available,
                            site_trunc,
                            _,
                        ) = fetch_regional_dataset(
                            polygon_str,
                            candidate_cap=cand_cap,
                            charger_cap=chg_cap,
                            transmission_cap=trans_cap,
                            show_transmission=False,
                        )
                        loaded_no_trans.add(site_cache_key)
                    df = cached_df
                    chargers_df = cached_chargers_df
                    trans_df = pd.DataFrame()
                    truncated_layers.extend(site_trunc)
                if (
                    not cached_trans_df.empty
                    and "voltage" in cached_trans_df.columns
                    and basemap_style != DEFAULT_BASEMAP_STYLE
                ):
                    trans_df = cached_trans_df.assign(
                        color=cached_trans_df["voltage"].apply(
                            lambda v: get_voltage_color(v, basemap_style)
                        )
                    )
                else:
                    trans_df = cached_trans_df
                truncated_layers.extend(trans_trunc)
            else:
                trans_df = pd.DataFrame()
        except Exception as exc:
            if isinstance(exc, RuntimeError) and str(exc) == "MISSING_DATABASE_URL":
                st.error(
                    "Database Configuration Required: set `DATABASE_URL` in Streamlit secrets."
                )
            else:
                logger.exception("Regional spatial database query failed")
                st.error(
                    "**Unable to Query the Regional Spatial Database**\n\n"
                    "The simulator could not connect to or retrieve spatial records from PostGIS. "
                    "Verify `DATABASE_URL` and confirm `fuel_stations`, `ev_chargers`, and `transmission_lines` are reachable."
                )
            if st.button("Retry Connection", key="retry_db_connection"):
                reset_db_connection()
                st.session_state.pop("_loaded_regional_with_trans", None)
                st.session_state.pop("_loaded_regional_no_trans", None)
                st.cache_resource.clear()
                st.cache_data.clear()
                queue_live_announcement(
                    "national_pending_alert_status",
                    "Retrying regional spatial database connection.",
                )
                st.rerun()
            st.stop()

    if custom_validation_result is not None and custom_validation_result.skipped_count > 0:
        st.warning(
            f"⚠️ **{custom_upload_filename}:** Scored {custom_validation_result.valid_count:,} valid site(s) "
            f"and skipped {custom_validation_result.skipped_count:,} invalid row(s). "
            "Open **View issues** in the sidebar to inspect row numbers or download the validation report."
        )

    if truncated_layers:
        trunc_msg = (
            "Results were truncated to protect database and browser performance: "
            + ", ".join(truncated_layers)
            + ". Draw a smaller custom boundary for full regional detail."
        )
        st.warning(trunc_msg)
        alert_live_region.announce(trunc_msg)

    if df.empty and chargers_df.empty:
        empty_sites_msg = "No sites found within the active boundary. Try selecting a different region or expanding your custom boundary."
        st.warning(empty_sites_msg)
        alert_live_region.announce(empty_sites_msg)
        st.stop()

    # ---------------------------------------------------------
    # Enrichment & Ranking (Full ISO Dataset)
    # ---------------------------------------------------------
    is_custom_upload = input_mode == CONTROL_UPLOAD_CUSTOM_SITES and custom_points_json is not None
    base_dataset_key = (
        f"custom:{custom_points_json}:{polygon_str}" if is_custom_upload else polygon_str
    )
    effective_cand_cap = MAX_CUSTOM_UPLOAD_SITES if is_custom_upload else cand_cap
    is_stress_mode = visual_mode == MODE_STRESS_INDEX
    if (not df.empty and not {"site_iso_code", "site_iso_name"}.issubset(df.columns)) or (
        not chargers_df.empty
        and not {"site_iso_code", "site_iso_name"}.issubset(chargers_df.columns)
    ):
        iso_dataset_key = (
            f"{base_dataset_key}|iso:{_dataset_frame_signature(df)}"
            f"|{_dataset_frame_signature(chargers_df)}"
        )
        df, chargers_df = _resolve_dataset_isos_cached(
            iso_dataset_key, effective_cand_cap, chg_cap, df, chargers_df
        )

    cand_dataset_key = f"{base_dataset_key}|cand:{_dataset_frame_signature(df)}"
    chg_dataset_key = f"{base_dataset_key}|chg:{_dataset_frame_signature(chargers_df)}"

    all_iso_codes: list[str] = []
    if not df.empty and "site_iso_code" in df.columns:
        all_iso_codes.extend(df["site_iso_code"].unique().tolist())
    if not chargers_df.empty and "site_iso_code" in chargers_df.columns:
        all_iso_codes.extend(chargers_df["site_iso_code"].unique().tolist())
    resolved_iso_loads = (
        fetch_loads_for_iso_codes(all_iso_codes, fetch_real_time_grid_load) if all_iso_codes else {}
    )
    iso_loads_key = snapshot_iso_loads_key(resolved_iso_loads)
    candidate_enrichment_key = (
        cand_dataset_key,
        effective_cand_cap,
        chg_cap,
        is_stress_mode,
        j40_filter,
        tract_table_available,
        iso_loads_key,
        basemap_style,
    )

    df, _iso_loads, metric_label, metric_val, tract_warnings = _enrich_candidate_sites_cached(
        cand_dataset_key,
        effective_cand_cap,
        chg_cap,
        is_stress_mode,
        j40_filter,
        tract_table_available,
        iso_loads_key,
        df,
        basemap_style=basemap_style,
    )
    for warning_msg in tract_warnings:
        st.warning(f"⚠️ **Census-Tract Verification Warning:** {warning_msg}")

    normalized_weights = normalize_ranking_weights_key(shortlist_weights)
    ranked_df = (
        _compute_suitability_scores_cached(
            candidate_enrichment_key,
            normalized_weights,
            df,
            shortlist_weights,
        )
        if not df.empty
        else pd.DataFrame()
    )
    comparison_basket = sync_basket_with_ranked_df(
        st.session_state.get(COMPARISON_BASKET_STATE_KEY, []),
        ranked_df,
    )
    st.session_state[COMPARISON_BASKET_STATE_KEY] = comparison_basket
    chargers_df = _enrich_active_chargers_cached(
        chg_dataset_key,
        effective_cand_cap,
        chg_cap,
        iso_loads_key,
        chargers_df,
        basemap_style=basemap_style,
    )

    if not df.empty:
        active_isos: dict[str, str] = dict(
            zip(df["site_iso_code"], df["site_iso_name"], strict=True)
        )
    elif not chargers_df.empty:
        active_isos = dict(
            zip(chargers_df["site_iso_code"], chargers_df["site_iso_name"], strict=True)
        )
    else:
        centroid = active_polygon.centroid
        active_isos = dict(get_iso_for_point(centroid.x, centroid.y))

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        f"{decorative_icon('⚡')} **Active Balancing Authorities:**",
        unsafe_allow_html=True,
    )
    for code, name in active_isos.items():
        load_val, is_live, _ = get_or_fetch_iso_load(
            resolved_iso_loads, code, fetch_real_time_grid_load
        )
        load_tag = format_load_display(load_val, is_live, code)
        st.sidebar.markdown(
            f"<span class='iso-badge'>{name} <code>{code}</code> · {load_tag}</span>",
            unsafe_allow_html=True,
        )
    # ---------------------------------------------------------
    # Executive KPIs
    # ---------------------------------------------------------
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Selected Candidate Sites", f"{len(df):,}")
    with col2:
        if metric_val > 0:
            with st.container(key="critical_kpi_alert"):
                st.metric(
                    metric_label, f"{metric_val:,}", delta="Action required", delta_color="inverse"
                )
        else:
            st.metric(metric_label, f"{metric_val:,}", delta="Clear", delta_color="off")
    col3.metric("Existing Active EV Hubs", f"{len(chargers_df):,}")
    avg_kpi_display = (
        format_stress_index(df["real_grid_stress"].mean())
        if (is_stress_mode and not df.empty)
        else ("N/A" if df.empty else f"{format_distance(df['dist_miles'].mean())} mi")
    )
    col4.metric(
        KPI_AVG_STRESS_INDEX if is_stress_mode else KPI_AVG_CHARGER_DISTANCE,
        avg_kpi_display,
    )
    kpi_live_region.announce(
        f"KPIs updated: {len(df):,} candidate sites, {metric_label}: {metric_val:,}, "
        f"{len(chargers_df):,} active EV hubs, average: {avg_kpi_display}."
    )

    # ---------------------------------------------------------
    # Dynamic Telemetry Briefing Panel
    # ---------------------------------------------------------
    st.markdown("---")
    render_heading(
        "Active Selection & Telemetry Summary",
        level=2,
        visual_level=3,
        emoji="📡",
    )
    iso_summary_items = []
    summary_iso_loads = dict(resolved_iso_loads)
    for code, name in active_isos.items():
        load_val, is_live, _ = get_or_fetch_iso_load(
            summary_iso_loads, code, fetch_real_time_grid_load
        )
        iso_summary_items.append(f"{name} ({code}: {format_load_display(load_val, is_live, code)})")
    iso_names_str = "; ".join(iso_summary_items)

    filter_actions = [f"**Balancing Authorities in Selection:** {iso_names_str}"]
    if layer_focus == "Comparative (Both Layers)":
        filter_actions.append(
            "**Infrastructure Layer:** Showing both candidate gas station retrofits and existing active fast-charging hubs."
        )
    elif layer_focus == "Candidate Gas Station Retrofits Only":
        filter_actions.append(
            "**Infrastructure Layer:** Showing candidate gas station conversion sites only."
        )
    else:
        filter_actions.append(
            "**Infrastructure Layer:** Showing existing active fast-charging hubs only."
        )

    if show_transmission:
        filter_actions.append("**Map Overlay:** High-Voltage Transmission Lines enabled.")

    if is_stress_mode:
        filter_actions.append(
            "**Visualization Mode:** *Grid Stress Index (0-100)* combining per-site balancing authority load with distance to the nearest transmission line."
        )
    else:
        filter_actions.append(
            "**Visualization Mode:** *Spatial Distance (Charger Gap)* showing distance in miles to the nearest active fast-charging hub."
        )

    if j40_filter and tract_table_available:
        filter_actions.append(
            f"**Equity Filter:** Filtered to Justice40 Disadvantaged Community sites ({DATASET_VINTAGE})."
        )
    else:
        filter_actions.append(
            "**Equity Filter:** Showing all candidate sites (on-demand tract lookup active on click)."
        )

    if show_arcs and layer_focus != "Existing EV Charging Hubs Only":
        filter_actions.append(
            "**Charger Distance Connections:** Enabled between each candidate site and its nearest active charging hub."
        )
    else:
        filter_actions.append("**Charger Distance Connections:** Hidden for the current view.")

    filter_actions.append(f"**Basemap:** {basemap_style} | **Render Mode:** {render_mode}")
    render_semantic_list(filter_actions, intro="**Active Evaluation Settings:**")
    briefing_live_region.announce(
        f"Active evaluation settings updated for {iso_names_str}: {layer_focus}, "
        f"{'Grid Stress Index' if is_stress_mode else 'Spatial Distance'}, "
        f"Justice40 {'enabled' if j40_filter else 'disabled'}."
    )
    st.markdown("---")
    # ---------------------------------------------------------
    # PyDeck 3D Visualization Layer (Bucketed LOD Default)
    # ---------------------------------------------------------
    show_candidates = layer_focus in [
        "Comparative (Both Layers)",
        "Candidate Gas Station Retrofits Only",
    ]
    show_chargers = layer_focus in ["Comparative (Both Layers)", "Existing EV Charging Hubs Only"]

    centroid = active_polygon.centroid
    dynamic_zoom = compute_zoom_for_bounds(active_polygon.bounds)
    focus_point = st.session_state.get("lod_focus_point")
    default_view_lat = focus_point[0] if focus_point else centroid.y
    default_view_lon = focus_point[1] if focus_point else centroid.x
    default_view_zoom = 10.5 if focus_point else dynamic_zoom
    nav_context_key = f"{primary_iso_code}:{len(polygon_str)}:{hash(polygon_str)}"

    nav_lat, nav_lon, nav_zoom = render_map_navigation_controls(
        key_prefix="national_map_view",
        default_lat=default_view_lat,
        default_lon=default_view_lon,
        default_zoom=default_view_zoom,
        context_key=nav_context_key,
        label="Map Navigation Controls (Keyboard & Single-Pointer)",
    )

    effective_zoom = nav_zoom
    effective_render_mode = resolve_effective_render_mode(
        render_mode=render_mode,
        focus_point=focus_point,
        focus_render_mode=st.session_state.get("lod_focus_render_mode"),
    )

    layers, lod_notes = build_viewport_deck_layers(
        trans_df=trans_df,
        candidates_df=ranked_df,
        chargers_df=chargers_df,
        show_transmission=show_transmission,
        show_arcs=show_arcs,
        show_candidates=show_candidates,
        show_chargers=show_chargers,
        zoom=effective_zoom,
        render_mode=effective_render_mode,
        is_stress_mode=is_stress_mode,
        hex_radius_m=hex_radius_m,
        hex_elevation_scale=hex_elevation_scale,
        top_n_arcs=top_n_arcs,
        uncapped_all_points=uncapped_all_points,
        force_arcs=force_arcs,
        focus_point=focus_point,
        pinned_sites=comparison_basket,
    )

    guard_bits: list[str] = []
    if lod_notes["arcs_guarded"]:
        guard_bits.append(f"ArcLayer auto-guarded above {MAX_SAFE_ARCS:,} candidates")
    elif lod_notes["arcs_sampled"]:
        guard_bits.append(f"ArcLayer showing top {lod_notes['arcs_sampled']:,} impact arcs")
    if lod_notes["halos_guarded"]:
        guard_bits.append(f"halos auto-guarded above {MAX_HALO_CHARGERS:,} hubs")
    guard_suffix = f" ({'; '.join(guard_bits)})" if guard_bits else ""

    if effective_render_mode in ("HexagonLayer (All Points)", "HeatmapLayer (All Points)"):
        map_status_caption = (
            f"{effective_render_mode}: aggregating all {lod_notes['candidates_rendered'] + lod_notes['chargers_rendered']:,} points "
            f"({lod_notes['candidates_rendered']:,} candidates + {lod_notes['chargers_rendered']:,} hubs) with zero rows dropped{guard_suffix}."
        )
    elif lod_notes["bucketed"]:
        map_status_caption = (
            f"LOD view active: rendering {lod_notes['candidates_rendered']:,} of {len(df):,} candidates and "
            f"{lod_notes['chargers_rendered']:,} of {len(chargers_df):,} hubs{guard_suffix}."
        )
    else:
        map_status_caption = (
            f"Uncapped view active: rendering {lod_notes['candidates_rendered']:,} candidates and "
            f"{lod_notes['chargers_rendered']:,} hubs{guard_suffix}."
        )

    if focus_point:
        caption_col, reset_col = st.columns([5, 1])
        with caption_col:
            st.caption(map_status_caption)
        with reset_col:
            if st.button("🌐 Reset ISO View", key="reset_iso_view_map_btn", width="stretch"):
                clear_focus_state(st.session_state)
                st.session_state["national_map_view_lat"] = float(centroid.y)
                st.session_state["national_map_view_lon"] = float(centroid.x)
                st.session_state["national_map_view_zoom"] = float(dynamic_zoom)
                queue_live_announcement(
                    "national_pending_alert_status",
                    "Reset map viewport to full ISO view.",
                )
                st.rerun()
    else:
        st.caption(map_status_caption)

    view_state = pdk.ViewState(
        latitude=nav_lat,
        longitude=nav_lon,
        zoom=effective_zoom,
        pitch=camera_pitch,
        bearing=camera_bearing,
    )

    r = pdk.Deck(
        map_style=PDK_STYLE_MAP.get(basemap_style, PDK_STYLE_MAP[DEFAULT_BASEMAP_STYLE]),
        layers=layers,
        initial_view_state=view_state,
        tooltip=False,
    )

    st.markdown(
        build_map_legend_html(
            is_stress_mode=is_stress_mode,
            show_arcs=show_arcs and show_candidates and not lod_notes["arcs_guarded"],
            show_candidates=show_candidates,
            show_chargers=show_chargers,
            show_transmission=show_transmission,
            render_mode=effective_render_mode,
            basemap_style=basemap_style,
            pinned_count=len(comparison_basket),
        ),
        unsafe_allow_html=True,
    )

    map_selection = st.pydeck_chart(
        r,
        width="stretch",
        height=600,
        on_select="rerun",
        selection_mode="single-object",
        key="national_map",
    )

    _safe_render_viz_summary(
        "3D National Grid Telemetry Map Summary",
        f"Balancing authorities: {iso_names_str}. Full dataset rows: {len(df):,} candidates, {len(chargers_df):,} hubs.",
    )

    # ---------------------------------------------------------
    # Ranked Candidate Shortlist Table & Exports (Full ISO Store)
    # ---------------------------------------------------------
    st.markdown("---")
    pre_selected_rows = [
        idx
        for idx in _extract_selected_table_rows(st.session_state.get("national_shortlist_table"))
        if 0 <= idx < len(ranked_df)
    ]

    header_col, pin_col, csv_col, geojson_col = st.columns([2.6, 1.2, 1.1, 1.1])
    with header_col:
        render_heading(
            f"Ranked Candidate Shortlist ({len(ranked_df):,} sites)",
            level=2,
            visual_level=3,
            emoji="🏆",
        )

    with pin_col:
        pin_label = (
            f"📌 Pin Selected Rows ({len(pre_selected_rows)})"
            if pre_selected_rows
            else "📌 Pin Selected Rows"
        )
        if st.button(
            pin_label,
            disabled=ranked_df.empty or not pre_selected_rows,
            width="stretch",
            type="primary" if pre_selected_rows else "secondary",
            key="pin_selected_rows_btn",
        ):
            selected_records = [ranked_df.iloc[idx].to_dict() for idx in pre_selected_rows]
            updated_basket, _counts, limit_warning = pin_sites_to_basket(
                comparison_basket,
                selected_records,
                max_sites=MAX_COMPARISON_SITES,
            )
            st.session_state[COMPARISON_BASKET_STATE_KEY] = updated_basket
            st.session_state[COMPARISON_WARNING_STATE_KEY] = limit_warning
            st.rerun()

    def _build_csv_payload() -> bytes:
        return export_shortlist_csv(ranked_df) if not ranked_df.empty else b""

    def _build_geojson_payload() -> bytes:
        return (
            export_shortlist_geojson(ranked_df)
            if not ranked_df.empty
            else b'{"type":"FeatureCollection","features":[]}'
        )

    with csv_col:
        st.download_button(
            "⬇️ Export Ranked CSV",
            data=_build_csv_payload,
            file_name=f"national_ev_shortlist_{primary_iso_code.lower()}.csv",
            mime="text/csv",
            on_click="ignore",
            disabled=ranked_df.empty,
            width="stretch",
            key="national_download_csv",
        )
    with geojson_col:
        st.download_button(
            "🗺️ Export GeoJSON",
            data=_build_geojson_payload,
            file_name=f"national_ev_shortlist_{primary_iso_code.lower()}.geojson",
            mime="application/geo+json",
            on_click="ignore",
            disabled=ranked_df.empty,
            width="stretch",
            key="national_download_geojson",
        )

    table_selection = None
    if ranked_df.empty:
        empty_shortlist_msg = "No candidate sites match the active filters. Adjust your boundary or filters to view and export ranked candidates."
        st.warning(empty_shortlist_msg)
        nat_alert_region.announce(empty_shortlist_msg)
        render_viz_summary(
            "Ranked Candidate Shortlist Summary",
            empty_shortlist_msg,
            region_label="Ranked Candidate Shortlist Summary",
        )
    else:
        display_cols = [c for c in SHORTLIST_DISPLAY_COLUMNS if c in ranked_df.columns]
        table_selection = st.dataframe(
            ranked_df[display_cols],
            width="stretch",
            hide_index=True,
            on_select="rerun",
            selection_mode="multi-row",
            key="national_shortlist_table",
        )
        top_site = ranked_df.iloc[0]
        shortlist_summary = (
            f"Ranked candidate shortlist contains {len(ranked_df):,} site(s) in {primary_iso_code}. "
            f"Top-ranked site: #{int(top_site['rank'])} {top_site['site_title']} "
            f"(suitability score {float(top_site['suitability_score']):.1f}, "
            f"classification: {top_site.get('status', 'Unknown')})."
        )
        render_viz_summary(
            "Ranked Candidate Shortlist Summary",
            shortlist_summary,
            region_label="Ranked Candidate Shortlist Summary",
        )
        national_shortlist_region.announce(shortlist_summary)
        with st.expander("Accessible Ranked Candidate Shortlist Table", expanded=False):
            render_accessible_table(
                ranked_df,
                caption="Ranked Candidate Shortlist",
                columns=display_cols,
                column_labels={
                    "rank": "Rank",
                    "site_title": "Site Name",
                    "suitability_score": "Suitability Score",
                    "status": "Classification",
                    "dist_miles": "Nearest DCFC (mi)",
                    "trans_dist_miles": "Transmission Gap (mi)",
                    "real_grid_stress": "Grid Stress",
                    "j40_status": "Justice40 DAC",
                    "source_lat": "Latitude",
                    "source_lon": "Longitude",
                    "nearest_charger": "Nearest Active DCFC",
                },
                formatters={
                    "rank": lambda v: f"{int(v)}" if pd.notna(v) else "N/A",
                    "suitability_score": lambda v: (
                        f"{float(v):.1f}" if pd.notna(v) else "Unavailable"
                    ),
                    "dist_miles": lambda v: f"{float(v):.2f}" if pd.notna(v) else "Unavailable",
                    "trans_dist_miles": lambda v: (
                        f"{float(v):.2f}" if pd.notna(v) else "Unavailable"
                    ),
                    "real_grid_stress": lambda v: (
                        f"{float(v):.1f}" if pd.notna(v) else "Unavailable"
                    ),
                    "source_lat": lambda v: f"{float(v):.5f}" if pd.notna(v) else "Unavailable",
                    "source_lon": lambda v: f"{float(v):.5f}" if pd.notna(v) else "Unavailable",
                },
                page_size=15,
                key_prefix="national_shortlist_a11y_table",
                empty_message="No candidate sites match the active filters.",
            )

    # ---------------------------------------------------------
    # Side-by-Side Site Comparison Basket & Curated Exports
    # ---------------------------------------------------------
    _render_comparison_panel(comparison_basket, primary_iso_code)

    # ---------------------------------------------------------
    # Site Due Diligence Dossier & Synced Keyboard Selector
    # ---------------------------------------------------------
    st.markdown("---")
    dossier_title_col, dossier_selector_col = st.columns([1.4, 2.0])
    with dossier_title_col:
        render_heading("Site Due Diligence Dossier", level=2, visual_level=3, emoji="📋")

    # Build unified catalog of candidate sites and active hubs for keyboard selection
    site_catalog: dict[str, tuple[dict[str, Any], str]] = {}
    site_labels: dict[str, str] = {}
    site_centers: dict[str, tuple[float, float]] = {}

    if not ranked_df.empty:
        for idx, row in ranked_df.iterrows():
            row_dict = row.to_dict()
            s_title = normalize_text_field(
                row_dict.get("site_title") or row_dict.get("site_name"),
                f"Candidate Site #{idx}",
            )
            s_lat = _safe_float(row_dict.get("source_lat"), 0.0)
            s_lon = _safe_float(row_dict.get("source_lon"), 0.0)
            status_txt = normalize_text_field(row_dict.get("status"), "Candidate")
            site_id = f"candidate:{s_title}:{s_lat:.5f}:{s_lon:.5f}"
            if site_id not in site_catalog:
                site_catalog[site_id] = (row_dict, "candidate")
                site_labels[site_id] = f"{s_title} — {status_txt}"
                site_centers[site_id] = (s_lat, s_lon)

    if not chargers_df.empty:
        for idx, row in chargers_df.iterrows():
            row_dict = row.to_dict()
            c_title = normalize_text_field(
                row_dict.get("site_title") or row_dict.get("station_name"),
                f"Active Hub #{idx}",
            )
            c_lat = _safe_float(row_dict.get("lat"), 0.0)
            c_lon = _safe_float(row_dict.get("lon"), 0.0)
            net_txt = normalize_text_field(row_dict.get("ev_network"), "Unspecified Network")
            ports_txt = normalize_text_field(row_dict.get("ports_display"), "Active Hub")
            site_id = f"charger:{c_title}:{c_lat:.5f}:{c_lon:.5f}"
            if site_id not in site_catalog:
                site_catalog[site_id] = (row_dict, "charger")
                site_labels[site_id] = f"{c_title} — {net_txt} ({ports_txt})"
                site_centers[site_id] = (c_lat, c_lon)

    selected_site, site_type = parse_map_selection(map_selection)
    if selected_site is None:
        rows = [
            idx
            for idx in _extract_selected_table_rows(table_selection)
            if 0 <= idx < len(ranked_df)
        ]
        if rows:
            selected_site = ranked_df.iloc[rows[-1]].to_dict()
            site_type = "candidate"

    pointer_selected_id: str | None = None
    if selected_site is not None and site_type in {"candidate", "charger"}:
        p_title = normalize_text_field(
            selected_site.get("site_title")
            or selected_site.get("site_name")
            or selected_site.get("station_name"),
            "",
        )
        p_lat = _safe_float(selected_site.get("source_lat", selected_site.get("lat")), 0.0)
        p_lon = _safe_float(selected_site.get("source_lon", selected_site.get("lon")), 0.0)
        candidate_id = f"{site_type}:{p_title}:{p_lat:.5f}:{p_lon:.5f}"
        if candidate_id in site_catalog:
            pointer_selected_id = candidate_id

    if site_catalog:
        sync_selection_from_map(
            state_prefix="national_site",
            selector_key="nat_keyboard_site_selector",
            map_selected_id=pointer_selected_id,
            valid_ids=site_catalog.keys(),
        )
    keyboard_selected_id: str | None = None
    with dossier_selector_col:
        if site_catalog:
            keyboard_selected_id = render_synced_selectbox(
                label="Site Selector (Keyboard & Screen Reader Alternative)",
                options=list(site_catalog.keys()),
                format_func=lambda sid: site_labels.get(sid, str(sid)),
                state_prefix="national_site",
                selector_key="nat_keyboard_site_selector",
                placeholder="Select a candidate site or active EV hub...",
                help_text="Keyboard-accessible alternative to clicking 3D map markers.",
                center_lookup=site_centers,
                map_key_prefix="national_map_view",
                focus_min_zoom=10.5,
            )

    if selected_site is None and keyboard_selected_id and keyboard_selected_id in site_catalog:
        selected_site, site_type = site_catalog[keyboard_selected_id]
    elif (
        st.session_state.get("national_site_source") == "selector"
        and keyboard_selected_id
        and keyboard_selected_id in site_catalog
        and pointer_selected_id != keyboard_selected_id
    ):
        selected_site, site_type = site_catalog[keyboard_selected_id]

    if selected_site is not None:
        selected_label = normalize_text_field(
            selected_site.get("site_title")
            or selected_site.get("site_name")
            or selected_site.get("station_name"),
            "Selected site",
        )
        capex_live_region.announce(f"Loaded Site Due Diligence Dossier for {selected_label}.")

    def _on_dossier_zoom(target_lat: float, target_lon: float) -> None:
        focus_map_on("national_map_view", target_lat, target_lon, min_zoom=10.5)

    def _on_dossier_reset() -> None:
        clear_focus_state(st.session_state)
        st.session_state["national_map_view_lat"] = float(centroid.y)
        st.session_state["national_map_view_lon"] = float(centroid.x)
        st.session_state["national_map_view_zoom"] = float(dynamic_zoom)

    if selected_site is not None and site_type == "candidate":
        enriched_selected = _lookup_ranked_site(selected_site, ranked_df)
        active_key = make_site_key(enriched_selected)
        currently_pinned = is_site_pinned(comparison_basket, enriched_selected)
        basket_count = len(comparison_basket)
        toggle_label = (
            f"📌 Unpin from Compare ({basket_count}/{MAX_COMPARISON_SITES})"
            if currently_pinned
            else f"📌 Pin to Compare ({basket_count}/{MAX_COMPARISON_SITES})"
        )
        pin_toggle_col, _ = st.columns([1.8, 4.2])
        with pin_toggle_col:
            if st.button(
                toggle_label,
                key="dossier_pin_toggle_btn",
                width="stretch",
                type="secondary" if currently_pinned else "primary",
            ):
                if currently_pinned:
                    st.session_state[COMPARISON_BASKET_STATE_KEY] = unpin_site_from_basket(
                        comparison_basket, active_key
                    )
                    st.session_state[COMPARISON_WARNING_STATE_KEY] = None
                else:
                    updated_basket, _status, limit_warning = pin_site_to_basket(
                        comparison_basket,
                        enriched_selected,
                        max_sites=MAX_COMPARISON_SITES,
                    )
                    st.session_state[COMPARISON_BASKET_STATE_KEY] = updated_basket
                    st.session_state[COMPARISON_WARNING_STATE_KEY] = limit_warning
                st.rerun()

    render_site_dossier(
        selected_site=selected_site,
        site_type=site_type,
        focus_point=focus_point,
        tract_table_available=tract_table_available,
        live_lookup_enabled=live_lookup_enabled,
        verify_tract_fn=verify_site_tract if HAS_TRACT_LOOKUP else None,
        format_j40_fn=format_j40_status if HAS_TRACT_LOOKUP else None,
        format_30c_fn=format_30c_status if HAS_TRACT_LOOKUP else None,
        iso_loads=summary_iso_loads,
        load_fetcher=fetch_real_time_grid_load,
        ranked_df=ranked_df,
        on_zoom_to_point=_on_dossier_zoom,
        on_reset_view=_on_dossier_reset,
    )


if __name__ == "__main__":
    render_app()
