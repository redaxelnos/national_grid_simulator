"""Nationwide EV Grid Command & Corridor Reach Simulator."""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any, Generic, TypeVar

import folium
import numpy as np
import pandas as pd
import psycopg2
import pydeck as pdk
import requests
import streamlit as st
from ev_grid_shared import (
    build_pydeck_layers as build_pydeck_layers,
)
from ev_grid_shared import (
    calculate_capex as shared_calculate_capex,
)
from ev_grid_shared import (
    extract_transmission_paths,
    parse_map_selection,
)
from folium.plugins import Draw
from shapely.geometry import MultiPolygon, Polygon, box, shape
from sqlalchemy import create_engine
from streamlit_folium import st_folium

from a11y_controls import (
    render_coordinate_boundary_form,
    render_map_navigation_controls,
    render_synced_selectbox,
    sync_selection_from_map,
)
from a11y_helpers import (
    decorative_icon,
    inject_a11y_styles,
    mount_live_region,
    render_accessible_table,
    render_heading,
    render_semantic_list,
    render_viz_summary,
)
from db_pool import (
    MAX_QUERY_WORKERS,
    create_connection_pool,
    execute_regional_queries,
)
from grid_domain import (
    ARC_TARGET_RGBA,
    ARCHITECTURES,
    BASELINE_REGION_LOAD_PCT,
    CONTROL_CUSTOM_BOUNDARY,
    CONTROL_SELECT_REGION,
    CONTROL_SHOW_ARCS,
    CONTROL_SHOW_TRANSMISSION,
    HUB_CORE_RGBA,
    HUB_HALO_RGBA,
    ISO_FOOTPRINTS,
    KPI_AVG_CHARGER_DISTANCE,
    KPI_AVG_STRESS_INDEX,
    KPI_CRITICAL_STRESS_SITES,
    KPI_EV_DESERT_SITES,
    MODE_STRESS_INDEX,
    POWER_OPTIONS,
    SHARED_METHODOLOGY_SECTIONS,
    STRESS_CRITICAL_THRESHOLD,
    VISUAL_MODES,
    build_map_legend_html,
    classify_distance_tier,
    classify_stress_tier,
    compute_grid_stress,
    create_eia_http_session,
    fetch_eia_region_load,
    fetch_loads_for_iso_codes,
    format_distance,
    format_stress_index,
    get_iso_for_point,
    is_unmapped_iso,
    resolve_site_isos,
    round_distance_columns,
)
from shortlist_utils import (
    DEFAULT_WEIGHTS,
    SHORTLIST_DISPLAY_COLUMNS,
    compute_suitability_scores,
    export_shortlist_csv,
    export_shortlist_geojson,
)
from tract_eligibility import (
    DEFAULT_VINTAGE,
    build_candidates_query,
    load_tract_metadata,
    normalize_tract_eligibility,
)
from tract_lookup import (
    TractLookupError,
    fetch_tract_geoid,
    is_lookup_disabled_by_env,
    load_eligibility_table,
    make_unverified_result,
    resolve_tract_from_geoid,
)
from ui_theme import (
    build_national_tooltip_html,
    get_pydeck_tooltip_style,
    inject_accessible_theme,
)

calculate_capex = shared_calculate_capex

warnings.filterwarnings(
    "ignore",
    message="pandas only supports SQLAlchemy connectable",
    category=UserWarning,
)

logger = logging.getLogger(__name__)
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stderr)
    _handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)

TRACT_METADATA = load_tract_metadata()
DATASET_VINTAGE = TRACT_METADATA.get("dataset_vintage", DEFAULT_VINTAGE)

MAX_CANDIDATE_ROWS = 5000
MAX_CHARGER_ROWS = 5000
MAX_TRANSMISSION_ROWS = 2500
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

RENDER_MODES = [
    "Bucketed LOD Columns (Fastest)",
    "Uncapped Scatter / Columns (All Points)",
    "HexagonLayer (All Points)",
    "HeatmapLayer (All Points)",
]

DEFAULT_MAP_CENTER = [39.8283, -98.5795]
DEFAULT_MAP_ZOOM = 4
DEFAULT_FALLBACK_LOAD = BASELINE_REGION_LOAD_PCT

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

# Regional Commercial Electricity Rate Presets ($/kWh, blended heuristic defaults)
ISO_COMMERCIAL_RATE_PRESETS = {
    "CISO": 0.26,
    "ISNE": 0.24,
    "NYIS": 0.22,
    "PJM": 0.15,
    "FPL": 0.14,
    "AZPS": 0.14,
    "MISO": 0.13,
    "SOCO": 0.13,
    "DUK": 0.12,
    "ERCO": 0.12,
    "TVA": 0.12,
    "NWMT": 0.12,
    "SWPP": 0.11,
    "BPAT": 0.10,
}

DEFAULT_NATIONAL_UTILITY_RATE_KWH = 0.15
DEFAULT_RETAIL_PRICE_KWH = 0.45
DEFAULT_MONTHLY_OM_PER_PORT = 250.0
MIN_UTILIZATION_PCT = 5.0
MAX_UTILIZATION_PCT = 35.0
HOURS_PER_YEAR = 8760.0

CONUS_BOUNDS = (-125.5, 24.0, -66.5, 49.5)  # (min_lon, min_lat, max_lon, max_lat)
MAX_CUSTOM_POLYGON_VERTICES = 500
MAX_CUSTOM_POLYGON_AREA_DEG2 = max(
    (info["bounds"][2] - info["bounds"][0]) * (info["bounds"][3] - info["bounds"][1])
    for info in ISO_FOOTPRINTS.values()
)

GENERIC_DB_ERROR_MESSAGE = (
    "Unable to retrieve spatial grid data from the database. Please try again later."
)


class DataStatus(str, Enum):
    LIVE = "LIVE"
    DEGRADED = "DEGRADED"
    UNAVAILABLE = "UNAVAILABLE"


T = TypeVar("T")


@dataclass(frozen=True)
class DataEnvelope(Generic[T]):
    status: DataStatus
    data: T
    message: str
    source: str = ""


def _get_secret_with_source(key: str, default: str | None = None) -> tuple[str | None, str]:
    """Read Streamlit secrets or environment variables and report where the value came from."""
    try:
        if key in st.secrets:
            val = st.secrets[key]
            if val is not None and str(val).strip():
                return str(val).strip(), "st.secrets"
    except (AttributeError, KeyError, FileNotFoundError, RuntimeError):
        pass
    env_val = os.environ.get(key)
    if env_val is not None and env_val.strip():
        return env_val.strip(), "os.environ"
    return default, "missing"


def _get_secret(key: str, default: str | None = None) -> str | None:
    """Safely read Streamlit secrets or environment variables without raising when secrets.toml is absent."""
    val, _ = _get_secret_with_source(key, default=default)
    return val


def _redact_api_error(text: str, secret: str) -> str:
    redacted = text or ""
    if secret:
        redacted = redacted.replace(secret, "[REDACTED]")
    return redacted[:240]


@st.cache_resource(show_spinner=False)
def get_tract_eligibility_table():
    return load_eligibility_table()


@st.cache_data(ttl=86400, show_spinner=False)
def cached_fetch_tract_geoid(lat_rounded: float, lon_rounded: float):
    return fetch_tract_geoid(lat_rounded, lon_rounded)


def verify_site_tract(lat: float, lon: float, enabled: bool):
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


def reset_drawn_boundary_state(session_state) -> None:
    """Clear only drawing-related session state keys so sidebar controls like basemap_style_selector persist."""
    drawing_exact_keys = {"drawn_boundary", "last_active_drawing", "active_drawn_polygon"}
    for key in list(session_state.keys()):
        if key.startswith("interactive_map_") or key in drawing_exact_keys:
            del session_state[key]
    session_state["draw_reset_nonce"] = int(session_state.get("draw_reset_nonce", 0)) + 1


def format_ports_display(ports_val) -> str:
    """Format charger port counts honestly, returning 'Unknown' when unavailable."""
    if ports_val is None or pd.isna(ports_val):
        return "Unknown"
    if isinstance(ports_val, str) and not ports_val.strip():
        return "Unknown"
    try:
        num = float(ports_val)
        if np.isnan(num) or num <= 0:
            return "Unknown"
        return str(int(num))
    except (TypeError, ValueError):
        return str(ports_val)


def format_miles(value) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):.2f}"


def normalize_text_field(value, default: str = "Unknown") -> str:
    if value is None or pd.isna(value):
        return default
    text = str(value).strip()
    return text if text else default


def normalize_ports_field(value, default: str = "Unknown") -> str:
    formatted = format_ports_display(value)
    return default if formatted == "Unknown" else formatted


def _safe_float(value, default: float) -> float:
    """Convert value to finite float, returning default for None/NaN/unparseable values."""
    if value is None:
        return float(default)
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not np.isfinite(parsed):
        return float(default)
    return parsed


def _validate_geojson_coordinates(geom_dict, max_vertices):
    """Validate GeoJSON Polygon/MultiPolygon coordinate structure, finiteness, and vertex count before Shapely parsing."""
    geom_type = geom_dict.get("type")
    coords = geom_dict.get("coordinates")
    if not isinstance(coords, (list, tuple)):
        return None, "Drawn polygon coordinates are malformed."

    polygons = [coords] if geom_type == "Polygon" else coords
    total = 0
    for poly in polygons:
        if not isinstance(poly, (list, tuple)):
            return None, "Drawn polygon coordinates are malformed."
        for ring in poly:
            if not isinstance(ring, (list, tuple)):
                return None, "Drawn polygon coordinates are malformed."
            total += len(ring)
            if total > max_vertices:
                return (
                    None,
                    f"Drawn polygon has too many vertices (maximum {max_vertices}). "
                    "Please simplify your boundary.",
                )
            for coord in ring:
                if not isinstance(coord, (list, tuple)) or len(coord) < 2:
                    return None, "Drawn polygon coordinates are malformed."
                x, y = coord[0], coord[1]
                if (
                    isinstance(x, bool)
                    or isinstance(y, bool)
                    or not isinstance(x, (int, float))
                    or not isinstance(y, (int, float))
                    or not (math.isfinite(x) and math.isfinite(y))
                ):
                    return None, "Drawn polygon contains non-finite coordinates."
    return total, None


def validate_custom_polygon(geom_dict):
    """
    Validate a user-drawn GeoJSON geometry before dispatching PostGIS queries.
    Returns (shapely_geometry, None) on success or (None, reason_message) on failure.
    """
    if not isinstance(geom_dict, dict):
        return None, "Drawn geometry is missing or malformed."

    geom_type = geom_dict.get("type")
    if geom_type not in ("Polygon", "MultiPolygon"):
        return (
            None,
            f"Only Polygon or MultiPolygon boundaries are supported (received '{geom_type}').",
        )

    _, precheck_err = _validate_geojson_coordinates(geom_dict, MAX_CUSTOM_POLYGON_VERTICES)
    if precheck_err:
        return None, precheck_err

    try:
        geom = shape(geom_dict)
    except (TypeError, ValueError):
        return None, "Could not parse drawn geometry into a valid polygon."

    if not isinstance(geom, (Polygon, MultiPolygon)):
        return (
            None,
            f"Only Polygon or MultiPolygon boundaries are supported (received '{geom.geom_type}').",
        )

    if geom.is_empty:
        return None, "Drawn polygon is empty. Please draw a closed area on the map."

    polygons = [geom] if isinstance(geom, Polygon) else list(geom.geoms)
    vertex_count = 0
    for poly in polygons:
        rings = [poly.exterior, *poly.interiors]
        for ring in rings:
            coords = list(ring.coords)
            vertex_count += len(coords)
            if vertex_count > MAX_CUSTOM_POLYGON_VERTICES:
                return (
                    None,
                    f"Drawn polygon has too many vertices (maximum {MAX_CUSTOM_POLYGON_VERTICES}). "
                    "Please simplify your boundary.",
                )
            for coord in coords:
                if len(coord) < 2 or not (math.isfinite(coord[0]) and math.isfinite(coord[1])):
                    return None, "Drawn polygon contains non-finite coordinates."

    if not geom.is_valid:
        return (
            None,
            "Drawn polygon is invalid or self-intersecting. Please draw a simple closed boundary.",
        )

    if geom.area <= 0:
        return None, "Drawn polygon must enclose a non-zero area."

    minx, miny, maxx, maxy = geom.bounds
    conus_minx, conus_miny, conus_maxx, conus_maxy = CONUS_BOUNDS
    if minx < conus_minx or miny < conus_miny or maxx > conus_maxx or maxy > conus_maxy:
        return (
            None,
            "Drawn polygon extends outside the continental U.S. service area "
            f"(lon {conus_minx} to {conus_maxx}, lat {conus_miny} to {conus_maxy}).",
        )

    if geom.area > MAX_CUSTOM_POLYGON_AREA_DEG2:
        return (
            None,
            f"Drawn polygon area ({geom.area:.1f} deg²) exceeds the maximum allowed "
            f"({MAX_CUSTOM_POLYGON_AREA_DEG2:.1f} deg²). Please draw a smaller region or select a preset ISO.",
        )

    return geom, None


def canonicalize_polygon_geojson(polygon) -> str:
    """Serialize a Shapely polygon deterministically with rounded coordinates for cache keys."""

    def _round_coords(obj):
        if isinstance(obj, (list, tuple)):
            if len(obj) >= 2 and all(isinstance(v, (int, float)) for v in obj[:2]):
                return [round(float(v), 5) for v in obj]
            return [_round_coords(item) for item in obj]
        return obj

    mapping = dict(polygon.__geo_interface__)
    if "coordinates" in mapping:
        mapping["coordinates"] = _round_coords(mapping["coordinates"])
    return json.dumps(mapping, sort_keys=True, separators=(",", ":"))


def compute_zoom_for_bounds(
    bounds,
    map_width_px: int = 900,
    map_height_px: int = 600,
    min_zoom: float = 3.0,
    max_zoom: float = 14.0,
) -> float:
    """Compute a PyDeck Web Mercator zoom level that frames the full (minx, miny, maxx, maxy) bounds."""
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


def estimate_national_site_defaults(dist_miles, iso_code: str) -> dict:
    """
    Deterministic national utilization and commercial electricity rate preset lookup
    mapping nearest-charger gap (`dist_miles`) and governing ISO code to editable
    planning defaults.
    """
    gap = max(0.0, _safe_float(dist_miles, 2.0))
    raw_util = 9.0 + min(gap / 5.0, 1.0) * 14.0
    utilization_pct = round(float(np.clip(raw_util, MIN_UTILIZATION_PCT, MAX_UTILIZATION_PCT)), 1)

    normalized_iso = str(iso_code or "").strip().upper()
    utility_rate_kwh = float(
        ISO_COMMERCIAL_RATE_PRESETS.get(normalized_iso, DEFAULT_NATIONAL_UTILITY_RATE_KWH)
    )
    retail_price_kwh = round(max(DEFAULT_RETAIL_PRICE_KWH, utility_rate_kwh + 0.25), 2)

    return {
        "iso_code": normalized_iso or "MISO",
        "utilization_pct": utilization_pct,
        "utility_rate_kwh": utility_rate_kwh,
        "retail_price_kwh": retail_price_kwh,
    }


def calculate_national_section_30c_credit(
    gross_capex: float,
    ports: int,
    pwa_met: bool,
    is_j40_dac: bool,
    apply_credit: bool = True,
) -> float:
    """
    Compute optional IRS Section 30C planning credit (30% with PWA, 6% base,
    capped at $100,000 per port) when enabled and site is marked Justice40 DAC.
    """
    if not apply_credit or not is_j40_dac:
        return 0.0
    credit_rate = 0.30 if pwa_met else 0.06
    potential_credit = max(0.0, _safe_float(gross_capex, 0.0)) * credit_rate
    max_allowable_credit = max(0, int(ports)) * 100000.0
    return float(min(potential_credit, max_allowable_credit))


def calculate_payback_metrics(
    ports: int,
    power_kw: float,
    net_capex: float,
    utilization_pct: float,
    retail_price_kwh: float,
    utility_cost_kwh: float,
    monthly_om_per_port: float,
) -> dict:
    """
    Calculate annual energy dispensed, gross annual revenue, utility + O&M costs,
    annual net operating income (NOI), simple payback years, and 5-year cumulative ROI.
    """
    ports_val = max(0, int(ports))
    power_val = max(0.0, _safe_float(power_kw, 0.0))
    net_capex_val = max(0.0, _safe_float(net_capex, 0.0))
    util_val = max(0.0, _safe_float(utilization_pct, 0.0))
    retail_val = max(0.0, _safe_float(retail_price_kwh, 0.0))
    utility_val = max(0.0, _safe_float(utility_cost_kwh, 0.0))
    om_val = max(0.0, _safe_float(monthly_om_per_port, 0.0))

    annual_kwh = ports_val * power_val * HOURS_PER_YEAR * (util_val / 100.0)
    annual_revenue = annual_kwh * retail_val
    annual_energy_cost = annual_kwh * utility_val
    annual_om_cost = ports_val * om_val * 12.0
    annual_operating_cost = annual_energy_cost + annual_om_cost
    annual_noi = annual_revenue - annual_operating_cost

    if annual_noi <= 0.0:
        is_viable = False
        simple_payback_years = None
    else:
        is_viable = True
        simple_payback_years = 0.0 if net_capex_val <= 0.0 else (net_capex_val / annual_noi)

    five_year_net_profit = (5.0 * annual_noi) - net_capex_val
    five_year_roi_pct = (
        (five_year_net_profit / net_capex_val) * 100.0 if net_capex_val > 0.0 else None
    )

    return {
        "annual_kwh": annual_kwh,
        "annual_revenue": annual_revenue,
        "annual_energy_cost": annual_energy_cost,
        "annual_om_cost": annual_om_cost,
        "annual_operating_cost": annual_operating_cost,
        "annual_noi": annual_noi,
        "is_viable": is_viable,
        "simple_payback_years": simple_payback_years,
        "five_year_net_profit": five_year_net_profit,
        "five_year_roi_pct": five_year_roi_pct,
    }


@st.cache_resource
def get_db_pool():
    """Return a thread-safe psycopg2 connection pool configured from DATABASE_URL."""
    db_url = _get_secret("DATABASE_URL")
    if not db_url:
        raise RuntimeError("MISSING_DATABASE_URL")
    return create_connection_pool(db_url)


@st.cache_resource
def _get_connection_holder():
    return {"conn": None}


def reset_db_connection() -> None:
    """Close and clear any cached psycopg2 connection and SQLAlchemy engine."""
    holder = _get_connection_holder()
    conn = holder.get("conn")
    if conn is not None:
        try:
            conn.close()
        except psycopg2.Error:
            pass
        holder["conn"] = None
    if hasattr(get_db_engine, "clear"):
        get_db_engine.clear()


def get_db_connection(force_reconnect: bool = False):
    """Return a live psycopg2 connection, reconnecting automatically if closed."""
    holder = _get_connection_holder()
    conn = holder.get("conn")
    if force_reconnect or conn is None or getattr(conn, "closed", 1) != 0:
        reset_db_connection()
        db_url = _get_secret("DATABASE_URL")
        if not db_url:
            raise RuntimeError("MISSING_DATABASE_URL")
        conn = psycopg2.connect(db_url)
        holder["conn"] = conn
    return conn


def _normalize_db_url(url: str) -> str:
    if url.startswith("postgres://"):
        return "postgresql://" + url[len("postgres://") :]
    return url


@st.cache_resource
def get_db_engine():
    db_url = _get_secret("DATABASE_URL")
    if not db_url:
        raise RuntimeError("MISSING_DATABASE_URL")
    return create_engine(_normalize_db_url(db_url), pool_pre_ping=True)


def get_ev_chargers_columns(conn) -> set[str]:
    """Introspect ev_chargers column names so optional columns are queried safely."""
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_name = 'ev_chargers'
                """
            )
            return {row[0] for row in cur.fetchall()}
    except psycopg2.Error:
        return set()


def build_spatial_queries(
    charger_columns: set[str] | None = None,
    candidate_cap: int = MAX_CANDIDATE_ROWS,
    charger_cap: int = MAX_CHARGER_ROWS,
    transmission_cap: int = MAX_TRANSMISSION_ROWS,
) -> tuple[str, str, str]:
    """Build parameterized PostGIS spatial queries for candidates, active chargers, and transmission lines."""
    cols = charger_columns or set()
    network_expr = (
        "COALESCE(ev_network, 'Unspecified Network')"
        if "ev_network" in cols
        else "'Unspecified Network'"
    )
    base_candidates_query = build_candidates_query().strip().rstrip(";")
    candidates_query = f"SELECT * FROM ({base_candidates_query}) AS _q LIMIT {int(candidate_cap)};"
    chargers_query = f"""
        SELECT
            station_name,
            ports,
            {network_expr} AS ev_network,
            ST_X(geom::geometry) AS lon,
            ST_Y(geom::geometry) AS lat
        FROM ev_chargers
        WHERE ST_Intersects(geom::geometry, ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326))
        LIMIT {int(charger_cap)};
    """
    transmission_query = f"""
        SELECT
            voltage,
            ST_AsGeoJSON(geom) AS geom_json
        FROM transmission_lines
        WHERE ST_Intersects(geom::geometry, ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326))
        LIMIT {int(transmission_cap)};
    """
    return candidates_query, chargers_query, transmission_query


def execute_postgis_queries(
    polygon_geojson: str,
    include_transmission: bool,
    candidate_cap: int = MAX_CANDIDATE_ROWS,
    charger_cap: int = MAX_CHARGER_ROWS,
    transmission_cap: int = MAX_TRANSMISSION_ROWS,
) -> DataEnvelope[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    """Run regional PostGIS queries concurrently via ThreadedConnectionPool with automatic retry."""
    candidates_query, chargers_query, transmission_query = build_spatial_queries(
        candidate_cap=candidate_cap,
        charger_cap=charger_cap,
        transmission_cap=transmission_cap,
    )
    try:
        pool = get_db_pool()
    except RuntimeError as exc:
        if str(exc) == "MISSING_DATABASE_URL":
            return DataEnvelope(
                status=DataStatus.UNAVAILABLE,
                data=(pd.DataFrame(), pd.DataFrame(), pd.DataFrame()),
                message="MISSING_DATABASE_URL",
                source="PostGIS",
            )
        logger.exception("Database query failed")
        return DataEnvelope(
            status=DataStatus.UNAVAILABLE,
            data=(pd.DataFrame(), pd.DataFrame(), pd.DataFrame()),
            message=GENERIC_DB_ERROR_MESSAGE,
            source="PostGIS",
        )

    try:
        df_out, chargers_out, trans_out = execute_regional_queries(
            pool=pool,
            candidates_query=candidates_query,
            chargers_query=chargers_query,
            transmission_query=transmission_query,
            polygon_str=polygon_geojson,
            show_transmission=include_transmission,
            max_workers=MAX_QUERY_WORKERS,
        )
        return DataEnvelope(
            status=DataStatus.LIVE,
            data=(df_out, chargers_out, trans_out),
            message="PostGIS regional queries succeeded.",
            source="PostGIS",
        )
    except psycopg2.pool.PoolError:
        logger.exception("Database query failed")
        return DataEnvelope(
            status=DataStatus.UNAVAILABLE,
            data=(pd.DataFrame(), pd.DataFrame(), pd.DataFrame()),
            message="Database connection pool is currently exhausted. Please retry shortly.",
            source="PostGIS",
        )
    except psycopg2.Error:
        logger.exception("Database query failed")
        return DataEnvelope(
            status=DataStatus.UNAVAILABLE,
            data=(pd.DataFrame(), pd.DataFrame(), pd.DataFrame()),
            message=GENERIC_DB_ERROR_MESSAGE,
            source="PostGIS",
        )


@st.cache_resource
def _get_eia_http_session() -> requests.Session:
    return create_eia_http_session()


def probe_eia_endpoint(
    respondent: str, timeout: tuple[float, float] = (5.0, 25.0)
) -> dict[str, Any]:
    """Run a non-cached diagnostic probe against EIA v2 with bounded retries."""
    eia_key, key_source = _get_secret_with_source("EIA_API_KEY")
    cleaned_key = (eia_key or "").strip()
    info: dict[str, Any] = {
        "respondent": respondent,
        "key_source": key_source,
        "key_present": bool(cleaned_key and cleaned_key != "YOUR_EIA_API_KEY_HERE"),
        "key_len": len(cleaned_key),
        "http_status": None,
        "attempts": 0,
        "row_count": 0,
        "paired_periods": 0,
        "latest_period": None,
        "computed_load_pct": None,
        "error": None,
    }
    if not info["key_present"]:
        info["error"] = "EIA_API_KEY missing or placeholder"
        return info

    url = "https://api.eia.gov/v2/electricity/rto/region-data/data/"
    params = [
        ("api_key", cleaned_key),
        ("frequency", "hourly"),
        ("data[0]", "value"),
        ("facets[respondent][]", respondent),
        ("facets[type][]", "D"),
        ("facets[type][]", "DF"),
        ("sort[0][column]", "period"),
        ("sort[0][direction]", "desc"),
        ("length", "48"),
    ]
    payload: Any = None
    backoffs = (0.75, 1.5)
    for attempt in range(len(backoffs) + 1):
        info["attempts"] = attempt + 1
        try:
            resp = _get_eia_http_session().get(url, params=params, timeout=timeout)
            info["http_status"] = resp.status_code
            resp.raise_for_status()
            payload = resp.json()
            info["error"] = None
            break
        except (requests.RequestException, ValueError) as exc:
            detail = getattr(exc, "response", None)
            status = getattr(detail, "status_code", None) if detail is not None else None
            if status is not None:
                info["http_status"] = status
                info["error"] = _redact_api_error(getattr(detail, "text", str(exc)), cleaned_key)
            else:
                info["error"] = _redact_api_error(str(exc), cleaned_key)

            retryable = isinstance(exc, (requests.Timeout, requests.ConnectionError)) or status in (
                429,
                500,
                502,
                503,
                504,
            )
            if retryable and attempt < len(backoffs):
                time.sleep(backoffs[attempt])
                continue
            return info

    if isinstance(payload, dict) and payload.get("error"):
        err = payload["error"]
        msg = err.get("message", err) if isinstance(err, dict) else err
        info["error"] = _redact_api_error(str(msg), cleaned_key)
        return info

    rows = payload.get("response", {}).get("data", []) if isinstance(payload, dict) else []
    info["row_count"] = len(rows)

    by_period: dict[str, dict[str, float]] = {}
    for row in rows:
        period = row.get("period")
        series_type = row.get("type")
        val = row.get("value")
        if period is None or series_type not in ("D", "DF") or val is None:
            continue
        try:
            by_period.setdefault(str(period), {})[str(series_type)] = float(val)
        except (TypeError, ValueError):
            continue

    paired = [p for p, pair in by_period.items() if "D" in pair and "DF" in pair and pair["DF"] > 0]
    info["paired_periods"] = len(paired)
    if not paired:
        info["error"] = "No paired D/DF records in response"
        return info

    latest_period = max(paired)
    pair = by_period[latest_period]
    info["latest_period"] = latest_period
    info["computed_load_pct"] = round((pair["D"] / pair["DF"]) * 100.0, 1)
    return info


@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_eia_cached(respondent: str) -> tuple[float, bool, str]:
    """Cached EIA-930 v2 fetch without session_state side effects."""
    eia_key = _get_secret("EIA_API_KEY")
    if not eia_key or eia_key == "YOUR_EIA_API_KEY_HERE":
        return (BASELINE_REGION_LOAD_PCT, False, "EIA-930 Offline")
    return fetch_eia_region_load(
        respondent=respondent,
        api_key=eia_key,
        session=_get_eia_http_session(),
    )


def fetch_real_time_grid_load(respondent: str) -> tuple[float, bool, str]:
    """Fetch live EIA-930 load with last-known-good session fallback before 70.0% baseline."""
    load_pct, is_live, source = _fetch_eia_cached(respondent)
    try:
        last_good = st.session_state.setdefault("eia_last_good", {})
    except (AttributeError, KeyError, RuntimeError, TypeError):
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
    """Format regional grid load clearly distinguishing live telemetry vs. baseline fallback."""
    if is_unmapped_iso(iso_code):
        return f"{load_pct:.1f}% (Baseline — Unmapped Balancing Authority)"
    if is_live:
        return f"{load_pct:.1f}% (Live EIA-930)"
    return f"{load_pct:.1f}% (Baseline Fallback)"


def _clear_j40_filter() -> None:
    st.session_state["j40_filter"] = False


def enrich_candidate_sites(
    df: pd.DataFrame,
    is_stress_mode: bool,
    load_fetcher: Callable[[str], tuple[float, bool, str]] = fetch_real_time_grid_load,
    j40_filter: bool = False,
) -> tuple[pd.DataFrame, dict[str, tuple[float, bool, str]], str, int]:
    """Round distances, resolve per-site ISOs & EIA-930 loads, and compute unified stress/tiers."""
    if df is None or df.empty:
        return (
            pd.DataFrame(),
            {},
            (KPI_CRITICAL_STRESS_SITES if is_stress_mode else KPI_EV_DESERT_SITES),
            0,
        )

    enriched = round_distance_columns(df, columns=("dist_miles", "trans_dist_miles"))
    enriched, _tract_warnings = normalize_tract_eligibility(
        enriched, table_available=True, metadata=TRACT_METADATA
    )

    resolved_isos = resolve_site_isos(enriched["source_lon"], enriched["source_lat"])
    enriched["site_iso_code"] = [code for code, _ in resolved_isos]
    enriched["site_iso_name"] = [name for _, name in resolved_isos]

    iso_loads = fetch_loads_for_iso_codes(enriched["site_iso_code"].tolist(), load_fetcher)

    enriched["site_region_load"] = enriched["site_iso_code"].apply(lambda code: iso_loads[code][0])
    enriched["site_load_is_live"] = enriched["site_iso_code"].apply(lambda code: iso_loads[code][1])
    enriched["site_load_source"] = enriched["site_iso_code"].apply(lambda code: iso_loads[code][2])
    enriched["site_load_display"] = [
        format_load_display(load_pct, is_live, code)
        for load_pct, is_live, code in zip(
            enriched["site_region_load"],
            enriched["site_load_is_live"],
            enriched["site_iso_code"],
            strict=True,
        )
    ]

    enriched["real_grid_stress"] = [
        compute_grid_stress(dist, load_pct)
        for dist, load_pct in zip(
            enriched["trans_dist_miles"], enriched["site_region_load"], strict=True
        )
    ]
    enriched["stress_display"] = enriched["real_grid_stress"].apply(format_stress_index)

    if j40_filter and "is_j40_dac" in enriched.columns:
        enriched = enriched[enriched["is_j40_dac"].fillna(False).astype(bool)].copy()

    if enriched.empty:
        return (
            enriched,
            iso_loads,
            (KPI_CRITICAL_STRESS_SITES if is_stress_mode else KPI_EV_DESERT_SITES),
            0,
        )

    if is_stress_mode:
        enriched["elevation"] = (enriched["real_grid_stress"] * 12.0).clip(50.0, 1800.0)

        def _apply_stress_tier(row):
            tier = classify_stress_tier(row["real_grid_stress"], row["trans_dist_miles"])
            return pd.Series([tier.status, tier.insight, tier.pillar_color, tier.arc_color])

        enriched[["status", "insight", "pillar_color", "arc_color"]] = enriched.apply(
            _apply_stress_tier, axis=1
        )
        metric_label = KPI_CRITICAL_STRESS_SITES
        metric_val = int((enriched["real_grid_stress"] >= STRESS_CRITICAL_THRESHOLD).sum())
    else:
        enriched["elevation"] = (enriched["dist_miles"] * 180.0).clip(50.0, 1800.0)

        def _apply_distance_tier(row):
            tier = classify_distance_tier(row["dist_miles"])
            return pd.Series([tier.status, tier.insight, tier.pillar_color, tier.arc_color])

        enriched[["status", "insight", "pillar_color", "arc_color"]] = enriched.apply(
            _apply_distance_tier, axis=1
        )
        metric_label = KPI_EV_DESERT_SITES
        metric_val = int((enriched["dist_miles"] >= 2.0).sum())

    enriched["arc_target_color"] = [list(ARC_TARGET_RGBA)] * len(enriched)
    enriched["site_title"] = enriched["site_name"]
    return enriched, iso_loads, metric_label, metric_val


def enrich_active_chargers(
    chargers_df: pd.DataFrame,
    iso_loads: dict[str, tuple[float, bool, str]],
    load_fetcher: Callable[[str], tuple[float, bool, str]] = fetch_real_time_grid_load,
) -> pd.DataFrame:
    """Enrich active fast-charging hubs with per-site ISO telemetry and unified display fields."""
    if chargers_df is None or chargers_df.empty:
        return pd.DataFrame()

    out = chargers_df.copy()
    resolved_isos = resolve_site_isos(out["lon"], out["lat"])
    out["site_iso_code"] = [code for code, _ in resolved_isos]
    out["site_iso_name"] = [name for _, name in resolved_isos]

    missing_codes = [c for c in out["site_iso_code"].unique() if c not in iso_loads]
    if missing_codes:
        iso_loads.update(fetch_loads_for_iso_codes(missing_codes, load_fetcher))

    out["site_region_load"] = out["site_iso_code"].apply(lambda code: iso_loads[code][0])
    out["site_load_is_live"] = out["site_iso_code"].apply(lambda code: iso_loads[code][1])
    out["site_load_source"] = out["site_iso_code"].apply(lambda code: iso_loads[code][2])
    out["site_load_display"] = [
        format_load_display(load_pct, is_live, code)
        for load_pct, is_live, code in zip(
            out["site_region_load"],
            out["site_load_is_live"],
            out["site_iso_code"],
            strict=True,
        )
    ]

    if "ev_network" in out.columns:
        out["ev_network"] = (
            out["ev_network"].fillna("").astype(str).str.strip().replace("", "Unspecified Network")
        )
    else:
        out["ev_network"] = "Unspecified Network"

    out["site_title"] = out["station_name"]
    out["status"] = "Active DC Fast-Charging Hub"
    out["dist_miles"] = 0.0
    out["trans_dist_miles"] = 0.0
    out["dist_miles_str"] = format_distance(0.0)
    out["trans_dist_miles_str"] = format_distance(0.0)
    out["stress_display"] = "Active Hub"
    out["insight"] = "Active fast-charging hub serving as a regional anchor station."
    out["color_core"] = [list(HUB_CORE_RGBA)] * len(out)
    out["color_halo"] = [list(HUB_HALO_RGBA)] * len(out)
    return out


def _determine_location_zoom(result: dict) -> int:
    place_type = str(result.get("type", "")).lower()
    if place_type in {"state", "administrative"}:
        return 6
    if place_type in {"county"}:
        return 9
    return 11


def geocode_location(query: str) -> tuple[float, float, int, str] | None:
    """Resolve a U.S. city, ZIP, or corridor query via Nominatim."""
    cleaned = str(query or "").strip()
    if not cleaned:
        return None
    try:
        resp = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": cleaned, "format": "json", "limit": 1, "countrycodes": "us"},
            headers={"User-Agent": "national-grid-simulator/1.0"},
            timeout=6,
        )
        resp.raise_for_status()
        results = resp.json()
        if not results:
            return None
        first = results[0]
        return (
            float(first["lat"]),
            float(first["lon"]),
            _determine_location_zoom(first),
            str(first.get("display_name", cleaned)),
        )
    except (requests.RequestException, KeyError, TypeError, ValueError):
        return None


def get_tile_proxy_url() -> str | None:
    return _get_secret("CARTO_TILE_PROXY_URL")


def create_folium_map(
    style_key: str,
    center: list[float],
    zoom: int,
    boundary_geojson: dict | None = None,
    tile_proxy_url: str | None = None,
) -> folium.Map:
    """Create a Folium boundary-drawing map using public CARTO basemaps without embedded API keys."""
    resolved_proxy = tile_proxy_url or _get_secret("TILE_PROXY_URL")
    style_slug = STYLE_MAP.get(style_key, "positron")
    folium_builtin_tiles = {
        "positron": "CartoDB positron",
        "voyager": "CartoDB positron",
        "darkmatter": "CartoDB dark_matter",
    }

    if resolved_proxy:
        tiles_arg: Any = resolved_proxy.replace("{style}", style_slug)
        attr_arg = "&copy; CARTO"
    else:
        tiles_arg = folium_builtin_tiles.get(style_slug, "CartoDB positron")
        attr_arg = "&copy; OpenStreetMap contributors &copy; CARTO"

    m = folium.Map(
        location=center,
        zoom_start=zoom,
        tiles=tiles_arg,
        attr=attr_arg,
    )
    if boundary_geojson:
        folium.GeoJson(
            boundary_geojson,
            name="Active Boundary",
            style_function=lambda _: {
                "color": "#58a6ff",
                "weight": 2,
                "fillColor": "#58a6ff",
                "fillOpacity": 0.12,
            },
        ).add_to(m)
    return m


def _match_national_clicked_site_id(clicked_obj, expected_type, site_catalog, site_coords):
    title = clicked_obj.get("site_title")
    c_lat = float(clicked_obj.get("source_lat", clicked_obj.get("lat", 0.0)))
    c_lon = float(clicked_obj.get("source_lon", clicked_obj.get("lon", 0.0)))
    best_id = None
    best_dist = float("inf")
    for sid, (stype, rec) in site_catalog.items():
        if stype != expected_type:
            continue
        r_lat, r_lon = site_coords[sid]
        dist = abs(r_lat - c_lat) + abs(r_lon - c_lon)
        if rec.get("site_title") == title and dist < 1e-3:
            return sid
        if dist < best_dist:
            best_dist = dist
            best_id = sid
    return best_id if best_dist < 1e-3 else None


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

    if show_transmission and not trans_df.empty:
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
                get_width="width",
                width_min_pixels=1.5,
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
            priority_col="real_grid_stress"
            if "real_grid_stress" in candidates_df.columns
            else None,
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
                    stroked=True,
                    filled=False,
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


def _extract_hexagon_selection(map_selection: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Extract an aggregated HexagonLayer bin click from a Streamlit pydeck selection."""
    if not map_selection:
        return None, None
    selection = (
        map_selection.get("selection")
        if isinstance(map_selection, dict)
        else getattr(map_selection, "selection", None)
    )
    if not isinstance(selection, dict):
        return None, None
    sel_objects = selection.get("objects", {})
    if isinstance(sel_objects, dict) and sel_objects.get("all_points_hexagon"):
        return sel_objects["all_points_hexagon"][0], "hexagon"
    return None, None


# ---------------------------------------------------------
# Main Streamlit Application
# ---------------------------------------------------------
def render_app() -> None:
    """Render the Nationwide EV Grid Command & Corridor Reach Simulator."""
    st.set_page_config(layout="wide", page_title="National EV Grid Pro Terminal")

    inject_accessible_theme(include_iso_badge=True)
    inject_a11y_styles(theme="dark")

    st.markdown(
        """
        <style>
            :root, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] {
                color-scheme: dark;
            }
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
            .st-key-critical_kpi_alert [data-testid="stMetricValue"],
            .st-key-critical_kpi_alert [data-testid="stMetricValue"] > div {
                color: #ff7b72;
            }
            .st-key-critical_kpi_alert [data-testid="stMetric"] {
                border-left: 3px solid #f5a623;
                padding-left: 0.75rem;
            }
            .iso-badge {
                background-color: #1f2937;
                color: #c9d1d9;
                padding: 0.25rem 0.625rem;
                border-radius: 0.25rem;
                font-size: 0.875rem;
                line-height: 1.4;
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                border: 1px solid #30363d;
                display: inline-block;
                margin: 0.125rem;
            }
            .iso-badge code {
                font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
                font-size: 0.8125rem;
                color: #58a6ff;
                background-color: rgba(88, 166, 255, 0.14);
                padding: 0.0625rem 0.3125rem;
                border-radius: 0.1875rem;
            }
            .fallback-badge {
                background-color: #3b2e13;
                color: #f5c542;
                padding: 0.25rem 0.6rem;
                border-radius: 0.25rem;
                font-size: 0.8125rem;
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                border: 1px solid #d29922;
                display: inline-block;
                margin: 0.2rem 0;
                font-weight: 600;
            }
            .live-badge {
                background-color: #133124;
                color: #3fb950;
                padding: 0.25rem 0.6rem;
                border-radius: 0.25rem;
                font-size: 0.8125rem;
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                border: 1px solid #2ea043;
                display: inline-block;
                margin: 0.2rem 0;
                font-weight: 600;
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

    st.session_state.setdefault("draw_map_center", list(DEFAULT_MAP_CENTER))
    st.session_state.setdefault("draw_map_zoom", DEFAULT_MAP_ZOOM)
    st.session_state.setdefault("draw_reset_nonce", 0)

    # ---------------------------------------------------------
    # Sidebar Spatial & Visual Controls
    # ---------------------------------------------------------
    render_heading("Spatial Boundary Tool", level=2, emoji="🎯", sidebar=True)
    input_mode = st.sidebar.radio(
        "Selection Mode",
        [CONTROL_SELECT_REGION, CONTROL_CUSTOM_BOUNDARY],
    )

    active_polygon = None
    selected_iso_info = None
    map_center = list(DEFAULT_MAP_CENTER)
    map_zoom = DEFAULT_MAP_ZOOM

    if input_mode == CONTROL_SELECT_REGION:
        selected_iso_key = st.sidebar.selectbox(
            "Select Regional Grid / ISO",
            list(ISO_FOOTPRINTS.keys()),
            format_func=lambda x: ISO_FOOTPRINTS[x]["name"],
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
        if st.sidebar.button("Reset / Clear Drawn Boundary", width="stretch"):
            reset_drawn_boundary_state(st.session_state)
            st.rerun()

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
        help="Isolate projected brownfield retrofits vs. existing active EV charging infrastructure.",
    )

    st.sidebar.markdown("---")
    render_heading("GIS Overlays", level=2, emoji="🗺️", sidebar=True)
    show_transmission = st.sidebar.checkbox(
        CONTROL_SHOW_TRANSMISSION,
        value=True,
        help="Query and render real transmission corridors from PostGIS within the active boundary.",
    )
    show_arcs = st.sidebar.checkbox(CONTROL_SHOW_ARCS, value=True)
    basemap_style = st.sidebar.selectbox(
        "Basemap Style",
        ["Positron", "Voyager", "Dark Matter"],
        index=0,
        key="basemap_style_selector",
    )

    st.sidebar.markdown("---")
    render_heading("Visual Engine Modes", level=2, emoji="🕹️", sidebar=True)
    visual_mode = st.sidebar.radio(
        "3D Telemetry Mapping Mode",
        list(VISUAL_MODES),
        help="Switch between physical distance visualization and real-time infrastructure capacity strain.",
    )
    is_stress_mode = visual_mode == MODE_STRESS_INDEX

    st.sidebar.markdown("---")
    render_heading("Equity & Policy Filters", level=2, emoji="⚖️", sidebar=True)
    j40_filter = st.sidebar.checkbox(
        "Isolate Justice40 DAC Sites",
        value=False,
        key="j40_filter",
        help="Filter candidate sites to verified CEJST v1.0 Disadvantaged Communities.",
    )
    live_lookup_enabled = st.sidebar.checkbox(
        "Enable On-Demand Census Tract Lookup",
        value=False,
        key="live_tract_lookup_toggle",
        help="Verify clicked sites against live Census Geocoder / TIGERweb APIs.",
    )

    st.sidebar.markdown("---")
    render_heading("Spatial Parameters", level=2, emoji="📐", sidebar=True)
    camera_pitch = st.sidebar.slider("Camera Pitch", min_value=30, max_value=60, value=52, step=1)
    camera_bearing = st.sidebar.slider(
        "Camera Rotation", min_value=-180, max_value=180, value=-22, step=2
    )

    with st.sidebar.expander("Methodology & Critical Context", expanded=False):
        for title, body in SHARED_METHODOLOGY_SECTIONS:
            render_heading(title, level=3, visual_level="compact")
            st.markdown(body)
        render_heading("National Grid Oversight Architecture", level=3, visual_level="compact")
        render_semantic_list(
            [
                "**Per-Site Balancing Authority Resolution**",
                "Each site is matched against 14 U.S. balancing authority footprints using its exact coordinates.",
                f"Live EIA-930 load is fetched directly from EIA Open Data v2 (paired D/DF hours) with retries and cached for 1 hour. Unmapped or failing regions reuse the last live reading if available, otherwise reporting the error and falling back to {BASELINE_REGION_LOAD_PCT:.1f}%.",
                "**Justice40 & IRS Section 30C Tract Verification**",
                f"Uses verified PostGIS census-tract joins ({DATASET_VINTAGE}) when populated, with on-demand Census Geocoder / TIGERweb verification on selected sites. Planning guidance only; not formal tax or legal advice.",
                "**EV Desert Pillars, Hubs & Impact Arcs**",
                "Default `Bucketed LOD Columns` keeps candidate pillars, active DCFC hubs, and top-N impact arcs distinct while preserving 100% of fetched ISO rows in the shortlist table and exports.",
                f"Arcs are filtered for finite non-zero endpoints within {MAX_ARC_SPAN_MILES:.0f} mi and kept non-pickable so mobile taps hit pillars and hubs cleanly.",
            ]
        )

    # ---------------------------------------------------------
    # Custom Boundary Input (Map Draw + Keyboard Coordinate Form)
    # ---------------------------------------------------------
    if input_mode == CONTROL_CUSTOM_BOUNDARY:
        render_heading("Custom Geographic Boundary Selection", level=2, emoji="✏️")

        search_col, btn_col = st.columns([4, 1])
        with search_col:
            location_query = st.text_input(
                "Jump to U.S. City, State, or ZIP Code",
                placeholder="e.g., Austin, TX or 15222",
                key="draw_location_search",
            )
        with btn_col:
            st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
            if st.button("Locate", key="draw_locate_btn", width="stretch") and location_query:
                geo = geocode_location(location_query)
                if geo:
                    st.session_state["draw_map_center"] = [geo[0], geo[1]]
                    st.session_state["draw_map_zoom"] = geo[2]
                    st.success(f"Centered on {geo[3]}")
                else:
                    st.warning("Location could not be resolved. Try a city and state.")

        # Keyboard & Coordinate Boundary Input (renders accessible form expander)
        form_polygon = render_coordinate_boundary_form(
            state_key="custom_boundary_geojson",
            source_key="custom_boundary_source",
            map_key_prefix="national_boundary_map",
        )
        if form_polygon is not None:
            validated, val_err = validate_custom_polygon(form_polygon.__geo_interface__)
            if val_err:
                alert_live_region.announce(val_err)
                st.error(val_err)
            else:
                st.session_state["active_drawn_polygon"] = validated.__geo_interface__

        b_center = st.session_state.get("draw_map_center", map_center)
        b_zoom = st.session_state.get("draw_map_zoom", map_zoom)
        boundary_lat, boundary_lon, boundary_zoom = render_map_navigation_controls(
            key_prefix="national_boundary_map",
            default_lat=float(b_center[0]),
            default_lon=float(b_center[1]),
            default_zoom=float(b_zoom),
            context_key=f"draw:{st.session_state.get('draw_reset_nonce', 0)}",
            min_zoom=3.0,
            max_zoom=16.0,
            zoom_step=1.0,
            label="Boundary Map Navigation (Keyboard & Single-Pointer)",
        )

        saved_geojson = st.session_state.get("active_drawn_polygon")
        m = create_folium_map(
            style_key=basemap_style,
            center=[boundary_lat, boundary_lon],
            zoom=round(boundary_zoom),
            boundary_geojson=saved_geojson,
            tile_proxy_url=get_tile_proxy_url(),
        )
        Draw(export=False).add_to(m)

        draw_map_key = (
            f"interactive_map_{basemap_style}_{st.session_state.get('draw_reset_nonce', 0)}"
        )
        draw_output = st_folium(m, width="100%", height=400, key=draw_map_key)
        last_drawing = (draw_output or {}).get("last_active_drawing")
        if isinstance(last_drawing, dict) and last_drawing.get("geometry"):
            geom_candidate, val_err = validate_custom_polygon(last_drawing["geometry"])
            if val_err:
                alert_live_region.announce(val_err)
                st.error(val_err)
            else:
                st.session_state["active_drawn_polygon"] = geom_candidate.__geo_interface__
                active_polygon = geom_candidate
        elif saved_geojson:
            geom_candidate, val_err = validate_custom_polygon(saved_geojson)
            if not val_err and geom_candidate is not None:
                active_polygon = geom_candidate

        if active_polygon is None:
            st.info(
                "Draw a closed polygon/rectangle on the map above or submit coordinates in "
                "**Keyboard & Coordinate Boundary Input** to run regional grid telemetry."
            )
            return

    # ---------------------------------------------------------
    # Governing Jurisdiction & Live EIA-930 Telemetry
    # ---------------------------------------------------------
    if input_mode == CONTROL_SELECT_REGION and selected_iso_info:
        region_governing_isos = [(selected_iso_info["code"], selected_iso_info["name"])]
    else:
        centroid = active_polygon.centroid
        region_governing_isos = get_iso_for_point(centroid.x, centroid.y)

    primary_iso_code, primary_iso_name = region_governing_isos[0]
    iso_names_str = ", ".join(label for _, label in region_governing_isos)

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        f"{decorative_icon('⚡')} **Governing Jurisdiction:**", unsafe_allow_html=True
    )
    for code, label in region_governing_isos:
        st.sidebar.markdown(
            f"<span class='iso-badge'>{label} <code>{code}</code></span>",
            unsafe_allow_html=True,
        )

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
                width="stretch",
            ):
                _fetch_eia_cached.clear()
                st.rerun()
            probe_res = probe_eia_endpoint(primary_iso_code)
            st.json(
                {
                    "respondent": probe_res["respondent"],
                    "key_source": probe_res["key_source"],
                    "key_present": probe_res["key_present"],
                    "key_len": probe_res["key_len"],
                    "http_status": probe_res["http_status"],
                    "attempts": probe_res["attempts"],
                    "row_count": probe_res["row_count"],
                    "paired_periods": probe_res["paired_periods"],
                    "latest_period": probe_res["latest_period"],
                    "computed_load_pct": probe_res["computed_load_pct"],
                    "error": probe_res["error"],
                }
            )

    live_region_load, is_eia_live, eia_source = fetch_real_time_grid_load(primary_iso_code)
    if is_eia_live:
        st.sidebar.markdown(
            f"<span class='live-badge'>LIVE EIA-930 LOAD ({primary_iso_code}): {live_region_load:.1f}%</span>",
            unsafe_allow_html=True,
        )
        st.sidebar.caption(eia_source)
    else:
        st.sidebar.markdown(
            f"<span class='fallback-badge'>FALLBACK LOAD: {live_region_load:.1f}%</span>",
            unsafe_allow_html=True,
        )
        st.sidebar.caption(eia_source)
        st.warning(
            f"**EIA-930 Live Fetch Failed ({eia_source}):** "
            f"using {live_region_load:.1f}% planning fallback. "
            'Set `EIA_DEBUG = "true"` in Secrets to inspect diagnostics.'
        )

    filter_actions = [
        f"- **Balancing Authorities in Selection:** {iso_names_str}",
        f"- **Infrastructure Layer:** {layer_focus}",
        f"- **Telemetry Mode:** {visual_mode}",
        f"- **Basemap Style:** {basemap_style}",
    ]
    st.info("**Active Evaluation Settings:**\n\n" + "\n".join(filter_actions))

    # ---------------------------------------------------------
    # Execute Spatial Queries Against PostGIS
    # ---------------------------------------------------------
    polygon_str = canonicalize_polygon_geojson(active_polygon)
    cand_cap = FULL_ISO_CANDIDATE_CAP if full_iso_mode else MAX_CANDIDATE_ROWS
    chg_cap = FULL_ISO_CHARGER_CAP if full_iso_mode else MAX_CHARGER_ROWS
    trans_cap = FULL_ISO_TRANSMISSION_CAP if full_iso_mode else MAX_TRANSMISSION_ROWS
    db_envelope = execute_postgis_queries(
        polygon_str,
        include_transmission=show_transmission,
        candidate_cap=cand_cap,
        charger_cap=chg_cap,
        transmission_cap=trans_cap,
    )

    if db_envelope.status != DataStatus.LIVE:
        if db_envelope.message == "MISSING_DATABASE_URL":
            alert_live_region.announce(
                "PostGIS database configuration required. Set DATABASE_URL and retry."
            )
            st.error(
                "**PostGIS Database Configuration Required**\n\n"
                "No `DATABASE_URL` connection string was found in Streamlit secrets or environment variables.\n\n"
                "- Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`.\n"
                "- Set `DATABASE_URL` to your PostgreSQL / PostGIS connection string.\n"
                "- Click **Retry Database Query** below once configured."
            )
        else:
            alert_live_region.announce(db_envelope.message)
            st.error(db_envelope.message)

        if st.button("Retry Database Query", key="retry_postgis_query"):
            st.cache_resource.clear()
            st.rerun()
        return

    raw_df, raw_chargers_df, trans_df = db_envelope.data

    df, iso_loads, metric_label, metric_val = enrich_candidate_sites(
        raw_df,
        is_stress_mode=is_stress_mode,
        load_fetcher=fetch_real_time_grid_load,
        j40_filter=j40_filter,
    )
    chargers_df = enrich_active_chargers(
        raw_chargers_df,
        iso_loads=iso_loads,
        load_fetcher=fetch_real_time_grid_load,
    )

    show_candidates = layer_focus != "Existing EV Charging Hubs Only"
    show_chargers = layer_focus != "Candidate Gas Station Retrofits Only"

    if j40_filter and df.empty and not raw_df.empty:
        alert_live_region.announce(
            "No candidate sites match the Justice40 DAC filter in this boundary."
        )
        st.warning(
            "**No Candidate Sites Match the Justice40 DAC Filter:** "
            "Clear the Justice40 filter to view all candidate brownfield sites in this boundary."
        )
        st.button(
            "Clear Justice40 Filter",
            on_click=_clear_j40_filter,
            key="clear_j40_filter_btn",
        )

    if (not show_candidates or df.empty) and (not show_chargers or chargers_df.empty):
        alert_live_region.announce("No sites found within the active boundary.")
        st.info("No candidate sites or active charging hubs were found in this geographic scope.")
        return

    # ---------------------------------------------------------
    # Top-Level KPI Ribbon
    # ---------------------------------------------------------
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Candidate Brownfield Sites", f"{len(df):,}")
    with col2:
        with st.container(key="critical_kpi_alert"):
            col2.metric(metric_label, f"{metric_val:,}")
    avg_metric_label = KPI_AVG_STRESS_INDEX if is_stress_mode else KPI_AVG_CHARGER_DISTANCE
    if not df.empty:
        avg_metric_val = (
            f"{df['real_grid_stress'].mean():.1f}%"
            if is_stress_mode
            else f"{df['dist_miles'].mean():.2f} mi"
        )
    else:
        avg_metric_val = "N/A"
    col3.metric(avg_metric_label, avg_metric_val)
    col4.metric("Active EV Charging Hubs", f"{len(chargers_df):,}")

    kpi_live_region.announce(
        f"Loaded {len(df):,} candidate sites, {metric_val:,} {metric_label}, "
        f"and {len(chargers_df):,} active charging hubs for {primary_iso_code}."
    )

    # ---------------------------------------------------------
    # 3D PyDeck Telemetry Map (Bucketed LOD Default) & Accessible Controls
    # ---------------------------------------------------------
    render_heading("3D National Grid Telemetry Map", level=2, emoji="🛰️")

    trans_paths = extract_transmission_paths(trans_df) if show_transmission else pd.DataFrame()
    centroid = active_polygon.centroid
    default_pdk_zoom = compute_zoom_for_bounds(active_polygon.bounds)
    focus_point = st.session_state.get("lod_focus_point")
    effective_zoom = 10.5 if focus_point else default_pdk_zoom
    effective_render_mode = render_mode

    # Shared layer builder (`build_pydeck_layers`) & viewport density/LOD builder both use id="charger_core".
    active_layers, lod_notes = build_viewport_deck_layers(
        trans_df=trans_paths,
        candidates_df=df,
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
        st.caption(
            f"{effective_render_mode}: aggregating all {lod_notes['candidates_rendered'] + lod_notes['chargers_rendered']:,} points "
            f"({lod_notes['candidates_rendered']:,} candidates + {lod_notes['chargers_rendered']:,} hubs) with zero rows dropped{guard_suffix}."
        )
    elif lod_notes["bucketed"]:
        st.caption(
            f"LOD view active: rendering {lod_notes['candidates_rendered']:,} of {len(df):,} candidates and "
            f"{lod_notes['chargers_rendered']:,} of {len(chargers_df):,} hubs{guard_suffix}."
        )
    else:
        st.caption(
            f"Uncapped view active: rendering {lod_notes['candidates_rendered']:,} candidates and "
            f"{lod_notes['chargers_rendered']:,} hubs{guard_suffix}."
        )

    nav_default_lat = float(focus_point[0]) if focus_point else centroid.y
    nav_default_lon = float(focus_point[1]) if focus_point else centroid.x
    nav_default_zoom = effective_zoom
    nav_context_key = f"{polygon_str}::focus={focus_point}" if focus_point else polygon_str
    pdk_lat, pdk_lon, pdk_zoom = render_map_navigation_controls(
        key_prefix="national_pydeck_view",
        default_lat=nav_default_lat,
        default_lon=nav_default_lon,
        default_zoom=nav_default_zoom,
        context_key=nav_context_key,
        min_zoom=3.0,
        max_zoom=16.0,
        zoom_step=1.0,
        label="3D Telemetry Map Navigation (Keyboard & Single-Pointer)",
    )
    view_state = pdk.ViewState(
        latitude=pdk_lat,
        longitude=pdk_lon,
        zoom=pdk_zoom,
        pitch=camera_pitch,
        bearing=camera_bearing,
    )

    if effective_render_mode == "HexagonLayer (All Points)" and not lod_notes["arcs_rendered"]:
        tooltip_html = (
            "<b>Aggregated Density Bin</b><br/>"
            "Elevation Value: {elevationValue}<br/>"
            "Color Value: {colorValue}"
        )
    else:
        tooltip_html = build_national_tooltip_html(
            iso_names_str, primary_iso_code, live_region_load
        )
    tooltip = {"html": tooltip_html, "style": get_pydeck_tooltip_style()}
    deck_kwargs: dict[str, Any] = {
        "map_style": PDK_STYLE_MAP.get(basemap_style, "light"),
        "layers": active_layers,
        "initial_view_state": view_state,
        "tooltip": tooltip,
    }
    try:
        deck = pdk.Deck(map_provider="carto", **deck_kwargs)
    except TypeError:
        deck = pdk.Deck(**deck_kwargs)

    st.markdown(
        build_map_legend_html(
            is_stress_mode=is_stress_mode,
            show_arcs=show_arcs and not lod_notes["arcs_guarded"],
        ),
        unsafe_allow_html=True,
    )
    map_selection = st.pydeck_chart(
        deck,
        width="stretch",
        height=600,
        on_select="rerun",
        selection_mode="single-object",
        key="national_map",
    )

    # Accessible Visualization Summary & Companion Tables
    if not df.empty:
        avg_metric_str = (
            f"average regional stress {df['real_grid_stress'].mean():.1f}%"
            if is_stress_mode
            else f"average nearest-DCFC distance {df['dist_miles'].mean():.2f} mi"
        )
        top_candidate = df.sort_values(
            "real_grid_stress" if is_stress_mode else "dist_miles", ascending=False
        ).iloc[0]
        top_candidate_str = (
            f"Top priority candidate: {top_candidate['site_title']} ({top_candidate['status']}, "
            f"nearest DCFC {top_candidate['dist_miles']:.2f} mi, "
            f"transmission gap {top_candidate['trans_dist_miles']:.2f} mi)."
        )
    else:
        avg_metric_str = "no candidate sites in current filter"
        top_candidate_str = "No candidate brownfield sites match the active filters."

    pydeck_summary_text = (
        f"Governing jurisdiction: {iso_names_str} ({primary_iso_code}: "
        f"{format_load_display(live_region_load, is_eia_live, primary_iso_code)}). "
        f"Layer focus: {layer_focus}. Telemetry mode: {visual_mode}. "
        f"Justice40 DAC filter: {'Enabled' if j40_filter else 'Disabled'}. "
        f"Showing {len(df):,} candidate brownfield sites ({metric_label}: {metric_val:,}; "
        f"{avg_metric_str}), {len(chargers_df):,} existing active EV hubs, and "
        f"{len(trans_df):,} transmission corridor segments. {top_candidate_str}"
    )
    render_viz_summary(
        "3D National Grid Telemetry Map Summary",
        pydeck_summary_text,
        region_label="3D National Grid Telemetry Map Summary",
    )

    tab_nat_candidates, tab_nat_chargers, tab_shortlist = st.tabs(
        [
            f"Candidate Brownfield Sites ({len(df):,})",
            f"Active EV Charging Hubs ({len(chargers_df):,})",
            "Ranked Shortlist & Export",
        ]
    )
    with tab_nat_candidates:
        sorted_df = (
            df.sort_values("real_grid_stress" if is_stress_mode else "dist_miles", ascending=False)
            if not df.empty
            else df
        )
        render_accessible_table(
            sorted_df,
            caption="Filtered Candidate Brownfield Gas Station Sites",
            columns=[
                "site_title",
                "status",
                "j40_status",
                "dist_miles",
                "trans_dist_miles",
                "real_grid_stress",
                "insight",
            ],
            column_labels={
                "site_title": "Site Name",
                "status": "Classification",
                "j40_status": "Justice40 DAC",
                "dist_miles": "Nearest DCFC (mi)",
                "trans_dist_miles": "Transmission Gap (mi)",
                "real_grid_stress": "Grid Stress (%)",
                "insight": "Executive Insight",
            },
            formatters={
                "dist_miles": lambda v: f"{float(v):.2f}" if pd.notna(v) else "N/A",
                "trans_dist_miles": lambda v: f"{float(v):.2f}" if pd.notna(v) else "N/A",
                "real_grid_stress": lambda v: f"{float(v):.1f}%" if pd.notna(v) else "N/A",
            },
            page_size=15,
            key_prefix="nat_candidates_table",
            empty_message="No candidate brownfield sites match the current filters.",
        )

    with tab_nat_chargers:
        render_accessible_table(
            chargers_df,
            caption="Existing Active DC Fast-Charging Anchor Hubs",
            columns=["site_title", "status", "ports", "lat", "lon", "insight"],
            column_labels={
                "site_title": "Station Name",
                "status": "Classification",
                "ports": "Active Ports",
                "lat": "Latitude",
                "lon": "Longitude",
                "insight": "Executive Insight",
            },
            formatters={
                "ports": format_ports_display,
                "lat": lambda v: f"{float(v):.5f}" if pd.notna(v) else "N/A",
                "lon": lambda v: f"{float(v):.5f}" if pd.notna(v) else "N/A",
            },
            page_size=15,
            key_prefix="nat_chargers_table",
            empty_message="No active EV charging hubs found in this boundary.",
        )

    with tab_shortlist:
        if not df.empty:
            shortlist_df = compute_suitability_scores(df, weights=DEFAULT_WEIGHTS)
            display_cols = [c for c in SHORTLIST_DISPLAY_COLUMNS if c in shortlist_df.columns]
            st.dataframe(shortlist_df[display_cols], width="stretch")
            dl_col1, dl_col2 = st.columns(2)
            with dl_col1:
                st.download_button(
                    "Export Shortlist CSV",
                    data=export_shortlist_csv(shortlist_df),
                    file_name=f"national_grid_shortlist_{primary_iso_code.lower()}.csv",
                    mime="text/csv",
                    key="export_shortlist_csv_btn",
                )
            with dl_col2:
                st.download_button(
                    "Export Shortlist GeoJSON",
                    data=export_shortlist_geojson(shortlist_df),
                    file_name=f"national_grid_shortlist_{primary_iso_code.lower()}.geojson",
                    mime="application/geo+json",
                    key="export_shortlist_geojson_btn",
                )
        else:
            st.info("No candidate sites available to score or export.")

    # ---------------------------------------------------------
    # Dynamic Bottom Drawer: Site Due Diligence Dossier
    # ---------------------------------------------------------
    st.markdown("---")
    render_heading("Site Due Diligence Dossier", level=2, emoji="📋")

    site_catalog: dict[str, tuple[str, dict]] = {}
    site_labels: dict[str, str] = {}
    site_coords: dict[str, tuple[float, float]] = {}

    if show_candidates and not df.empty:
        for idx, row in df.reset_index(drop=True).iterrows():
            sid = f"candidate:{idx}"
            rec = row.to_dict()
            lat_val = float(rec.get("source_lat", 0.0))
            lon_val = float(rec.get("source_lon", 0.0))
            site_catalog[sid] = ("candidate", rec)
            site_labels[sid] = (
                f"[Candidate] {rec.get('site_title', 'Candidate Site')} — "
                f"{rec.get('status', 'Candidate')} ({lat_val:.4f}, {lon_val:.4f})"
            )
            site_coords[sid] = (lat_val, lon_val)

    if show_chargers and not chargers_df.empty:
        for idx, row in chargers_df.reset_index(drop=True).iterrows():
            sid = f"charger:{idx}"
            rec = row.to_dict()
            lat_val = float(rec.get("lat", 0.0))
            lon_val = float(rec.get("lon", 0.0))
            site_catalog[sid] = ("charger", rec)
            site_labels[sid] = (
                f"[Active Charger Hub] {rec.get('site_title', 'DCFC Hub')} — "
                f"{format_ports_display(rec.get('ports'))} ports ({lat_val:.4f}, {lon_val:.4f})"
            )
            site_coords[sid] = (lat_val, lon_val)

    sel_obj, sel_type = parse_map_selection(map_selection)
    if sel_obj is None:
        sel_obj, sel_type = _extract_hexagon_selection(map_selection)
    map_selected_id = None
    if sel_obj is not None and sel_type in ("candidate", "charger"):
        map_selected_id = _match_national_clicked_site_id(
            sel_obj, sel_type, site_catalog, site_coords
        )
        if map_selected_id:
            sync_selection_from_map(
                map_selected_id,
                selector_key="nat_keyboard_site_selector",
                options=list(site_catalog.keys()),
            )

    chosen_site_id = render_synced_selectbox(
        label="Select a Site for Due Diligence (Keyboard & Screen-Reader Accessible)",
        options=list(site_catalog.keys()),
        format_func=lambda sid: site_labels.get(sid, sid),
        key="nat_keyboard_site_selector",
        placeholder="Select a candidate site or active hub...",
    )

    active_site_type = None
    active_site = None
    if sel_obj is not None and sel_type == "hexagon":
        active_site_type, active_site = sel_type, sel_obj
    elif chosen_site_id and chosen_site_id in site_catalog:
        active_site_type, active_site = site_catalog[chosen_site_id]
    elif sel_obj is not None and sel_type is not None:
        active_site_type, active_site = sel_type, sel_obj

    if active_site is None:
        st.info(
            "Select a site from the dropdown above or click any 3D pillar, hexagon bin, "
            "or charging hub on the map to open its engineering due diligence dossier."
        )
        return

    if active_site_type == "hexagon":
        pos = active_site.get("position") or [0.0, 0.0]
        h_lon, h_lat = float(pos[0]), float(pos[1])
        h_count = len(active_site.get("points") or [])
        z_col1, z_col2 = st.columns([1, 5])
        with z_col1:
            if st.button("🔎 Zoom to Bin", width="stretch"):
                st.session_state["lod_focus_point"] = (h_lat, h_lon)
                st.rerun()
        with z_col2:
            if focus_point and st.button("🌐 Reset ISO View"):
                st.session_state.pop("lod_focus_point", None)
                st.rerun()
        render_heading(f"Aggregated Hexagon Bin ({h_count:,} points)", level=3)
        st.markdown(
            f"**Center:** `{h_lat:.5f}, {h_lon:.5f}` · Click **Zoom to Bin** to switch to "
            "individual clickable stations and local arcs."
        )
        briefing_live_region.announce(
            f"Viewing aggregated hexagon bin with {h_count:,} points centered at "
            f"{h_lat:.4f}, {h_lon:.4f}."
        )
        return

    s_lat = float(active_site.get("source_lat", active_site.get("lat", 0.0)))
    s_lon = float(active_site.get("source_lon", active_site.get("lon", 0.0)))
    z_col1, z_col2 = st.columns([1, 5])
    with z_col1:
        if st.button("🔎 Zoom to Detail", width="stretch"):
            st.session_state["lod_focus_point"] = (s_lat, s_lon)
            st.rerun()
    with z_col2:
        if focus_point and st.button("🌐 Reset ISO View"):
            st.session_state.pop("lod_focus_point", None)
            st.rerun()

    if active_site_type == "charger":
        render_heading(str(active_site.get("site_title", "Active EV Charging Hub")), level=3)
        st.markdown(
            f"**Classification:** {active_site.get('status', 'Active DC Fast-Charging Hub')}"
        )
        st.markdown(
            f"**Charging Network:** {normalize_text_field(active_site.get('ev_network'), 'Unspecified Network')}"
        )
        st.markdown(f"**Active DCFC Ports:** {format_ports_display(active_site.get('ports'))}")
        st.markdown(
            f"**Executive Insight:** {active_site.get('insight', 'Active regional anchor station.')}"
        )
        briefing_live_region.announce(
            f"Viewing active charging hub {active_site.get('site_title', 'DCFC Hub')}."
        )
        return

    # Candidate site due diligence dossier
    site_name = str(active_site.get("site_title", "Candidate Site"))
    site_iso = str(active_site.get("site_iso_code", primary_iso_code))
    dist_mi = _safe_float(active_site.get("dist_miles"), 2.0)
    trans_mi = _safe_float(active_site.get("trans_dist_miles"), 1.0)
    is_j40 = bool(active_site.get("is_j40_dac", False))
    nearest_name = normalize_text_field(active_site.get("nearest_charger"), "Unknown Charger")
    t_lat = active_site.get("target_lat")
    t_lon = active_site.get("target_lon")

    render_heading(site_name, level=3)
    st.markdown(f"**Classification:** {active_site.get('status', 'Candidate Site')}")
    st.markdown(
        f"**Governing Balancing Authority:** {active_site.get('site_iso_name', primary_iso_name)} (`{site_iso}`)"
    )
    st.markdown(
        f"**Nearest Existing DCFC:** `{nearest_name}` ({format_miles(dist_mi)} mi) | "
        f"**Transmission Corridor Gap:** {format_miles(trans_mi)} mi"
    )
    if t_lat is not None and t_lon is not None and pd.notna(t_lat) and pd.notna(t_lon):
        st.caption(f"Arc target sanity check: `{float(t_lat):.5f}, {float(t_lon):.5f}`")
    st.markdown(f"**Justice40 DAC Status:** {active_site.get('j40_status', 'Unverified')}")
    st.markdown(
        f"**Executive Insight:** {active_site.get('insight', 'Candidate conversion site.')}"
    )

    if live_lookup_enabled:
        tract_res = verify_site_tract(
            active_site.get("source_lat", 0.0),
            active_site.get("source_lon", 0.0),
            enabled=True,
        )
        st.caption(
            f"On-Demand Tract Lookup ({tract_res.source}): GEOID `{tract_res.geoid}` | "
            f"J40: {tract_res.j40_status} | 30C: {tract_res.section_30c_status}"
        )

    briefing_live_region.announce(
        f"Viewing candidate site {site_name} in {site_iso}, nearest DCFC {dist_mi:.2f} miles."
    )

    # CAPEX & Payback Estimator
    render_heading("Engineering CAPEX & Payback Estimator", level=4)
    c_arch, c_pow, c_ports = st.columns(3)
    with c_arch:
        arch = st.selectbox("Charger Architecture", list(ARCHITECTURES), key="nat_capex_arch")
    with c_pow:
        power_kw = st.selectbox("Dispenser Power (kW)", list(POWER_OPTIONS), key="nat_capex_power")
    with c_ports:
        ports = st.slider(
            "Number of Ports", min_value=2, max_value=16, value=4, step=2, key="nat_capex_ports"
        )

    breakdown = calculate_capex(
        architecture=arch,
        power_kw=power_kw,
        ports=ports,
        trans_dist_miles=trans_mi,
    )
    gross_capex = float(breakdown["gross_capex"])

    apply_30c = st.checkbox(
        "Apply IRS Section 30C Planning Credit",
        value=False,
        key="nat_apply_30c",
    )
    pwa_met = st.checkbox(
        "Prevailing Wage & Apprenticeship (PWA) Met (30% vs. 6%)",
        value=True,
        key="nat_pwa_met",
        disabled=not apply_30c,
    )
    credit_30c = calculate_national_section_30c_credit(
        gross_capex=gross_capex,
        ports=ports,
        pwa_met=pwa_met,
        is_j40_dac=is_j40,
        apply_credit=apply_30c,
    )
    net_capex = max(0.0, gross_capex - credit_30c)

    defaults = estimate_national_site_defaults(dist_miles=dist_mi, iso_code=site_iso)
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        util_pct = st.number_input(
            "Utilization (%)",
            min_value=1.0,
            max_value=80.0,
            value=float(defaults["utilization_pct"]),
            step=1.0,
            key="nat_payback_util",
        )
    with p2:
        retail_price = st.number_input(
            "Retail Price ($/kWh)",
            min_value=0.10,
            max_value=1.50,
            value=float(defaults["retail_price_kwh"]),
            step=0.05,
            key="nat_payback_retail",
        )
    with p3:
        utility_cost = st.number_input(
            "Utility Cost ($/kWh)",
            min_value=0.02,
            max_value=0.80,
            value=float(defaults["utility_rate_kwh"]),
            step=0.01,
            key="nat_payback_utility",
        )
    with p4:
        monthly_om = st.number_input(
            "Monthly O&M / Port ($)",
            min_value=0.0,
            max_value=2000.0,
            value=DEFAULT_MONTHLY_OM_PER_PORT,
            step=25.0,
            key="nat_payback_om",
        )

    payback = calculate_payback_metrics(
        ports=ports,
        power_kw=power_kw,
        net_capex=net_capex,
        utilization_pct=util_pct,
        retail_price_kwh=retail_price,
        utility_cost_kwh=utility_cost,
        monthly_om_per_port=monthly_om,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Gross CAPEX", f"${gross_capex:,.0f}")
    m2.metric("Net CAPEX", f"${net_capex:,.0f}")
    m3.metric("Annual NOI", f"${payback['annual_noi']:,.0f}")
    payback_str = (
        f"{payback['simple_payback_years']:.1f} yrs"
        if payback["is_viable"] and payback["simple_payback_years"] is not None
        else "Not Viable"
    )
    m4.metric("Simple Payback", payback_str)

    capex_live_region.announce(
        f"Estimated net CAPEX ${net_capex:,.0f} with annual NOI ${payback['annual_noi']:,.0f} "
        f"and simple payback {payback_str}."
    )


if __name__ == "__main__":
    render_app()
