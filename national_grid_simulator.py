"""Nationwide EV Grid Command & Corridor Reach Simulator."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
import json
import logging
import math
import os
import sys
import time
from typing import Any, Callable, Generic, TypeVar
import warnings

import folium
from folium.plugins import Draw
import numpy as np
import pandas as pd
import psycopg2
from psycopg2.pool import ThreadedConnectionPool
import pydeck as pdk
import requests
from shapely.geometry import MultiPolygon, Polygon, box, shape
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.pool import NullPool
import streamlit as st
from streamlit_folium import st_folium

from a11y_controls import (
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
from grid_domain import (
    ARC_TARGET_RGBA,
    ARCHITECTURES,
    BASELINE_REGION_LOAD_PCT,
    CONTROL_CUSTOM_BOUNDARY,
    CONTROL_SELECT_REGION,
    CONTROL_SHOW_ARCS,
    CONTROL_SHOW_TRANSMISSION,
    DEFAULT_EIA_MAX_WORKERS,
    EIA_CACHE_TTL_SECONDS,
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
    STRESS_MODERATE_THRESHOLD,
    UNMAPPED_ISO_CODE,
    VISUAL_MODES,
    build_map_legend_html,
    build_tooltip_html,
    calculate_capex,
    classify_distance_tier,
    classify_stress_tier,
    compute_grid_stress,
    create_eia_http_session,
    fetch_loads_for_iso_codes,
    format_distance,
    format_stress_index,
    get_iso_for_point,
    get_or_fetch_iso_load,
    is_unmapped_iso,
    resolve_site_iso,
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

# Optional / sibling modules loaded defensively across PR revisions
try:
    from db_pool import (
        DB_POOL_MAXCONN,
        DB_POOL_MINCONN,
        create_connection_pool,
    )
except ImportError:
    DB_POOL_MINCONN = 1
    DB_POOL_MAXCONN = 10
    create_connection_pool = None

try:
    from tract_eligibility import (
        DEFAULT_VINTAGE,
        build_candidates_query,
        load_tract_metadata,
        normalize_tract_eligibility,
    )
except ImportError:
    DEFAULT_VINTAGE = "CEJST v1.0 / IRS 30C (2020 Tracts)"
    build_candidates_query = None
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

try:
    import ui_theme as _ui_theme
except Exception:
    _ui_theme = None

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


# ---------------------------------------------------------
# Constants & Planning Defaults
# ---------------------------------------------------------
TRACT_METADATA = load_tract_metadata()
DATASET_VINTAGE = TRACT_METADATA.get("dataset_vintage", DEFAULT_VINTAGE)

DB_STATEMENT_TIMEOUT_MS = 15000
MAX_CANDIDATE_ROWS = 5000
MAX_CHARGER_ROWS = 5000
MAX_TRANSMISSION_ROWS = 2500
SPATIAL_CACHE_TTL = 3600
SPATIAL_CACHE_MAX_ENTRIES = 32

DEFAULT_MAP_CENTER = [39.8283, -98.5795]
DEFAULT_MAP_ZOOM = 4
CONUS_BOUNDS = (-125.5, 24.0, -66.5, 49.5)
MAX_CUSTOM_POLYGON_VERTICES = 500

ISOLATION_MODES = [
    "All Layers",
    "Basemap Only (No Layers)",
    "Candidate Columns Only",
    "Chargers Only",
    "Arcs Only",
    "Transmission Only",
]


def _iso_bounds(info: dict[str, Any]) -> tuple[float, float, float, float]:
    if "bounds" in info and info["bounds"] is not None:
        return tuple(info["bounds"])
    if "polygon" in info and info["polygon"] is not None:
        return tuple(info["polygon"].bounds)
    return CONUS_BOUNDS


MAX_CUSTOM_POLYGON_AREA_DEG2 = max(
    (b[2] - b[0]) * (b[3] - b[1])
    for b in (_iso_bounds(info) for info in ISO_FOOTPRINTS.values())
)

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
    "house", "building", "road", "street", "residential", "apartments",
    "commercial", "industrial", "retail", "amenity", "shop", "office",
    "address", "yes",
}
STREET_ADDRESS_CLASSES = {
    "building", "highway", "amenity", "shop", "office", "tourism", "leisure",
}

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


# ---------------------------------------------------------
# Secret, Formatting & Accessibility Wrappers
# ---------------------------------------------------------
def _get_secret_with_source(key: str, default: str | None = None) -> tuple[str | None, str]:
    """Read Streamlit secrets or environment variables and report where the value came from."""
    try:
        if key in st.secrets:
            val = st.secrets[key]
            if val is not None and str(val).strip():
                return str(val).strip(), "st.secrets"
    except Exception:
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
# Database Connection Pool & SQLAlchemy Engine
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
            )
        except TypeError:
            pass
    return ThreadedConnectionPool(
        minconn=DB_POOL_MINCONN,
        maxconn=DB_POOL_MAXCONN,
        dsn=db_url,
        options=f"-c statement_timeout={DB_STATEMENT_TIMEOUT_MS}",
    )


@st.cache_resource(show_spinner=False)
def get_sqlalchemy_engine() -> Engine:
    db_url = _get_secret("DATABASE_URL")
    if not db_url:
        raise RuntimeError("MISSING_DATABASE_URL")
    sqlalchemy_url = (
        "postgresql+psycopg2://" + db_url.split("://", 1)[1]
        if db_url.startswith("postgresql://")
        else db_url
    )
    return create_engine(sqlalchemy_url, poolclass=NullPool, future=True)


def _is_connection_error(exc: BaseException) -> bool:
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (psycopg2.OperationalError, psycopg2.InterfaceError)):
            return True
        current = current.__cause__ or current.__context__
    return False


@contextmanager
def get_db_connection():
    db_pool = get_db_pool()
    conn = None
    is_broken = False
    try:
        for _ in range(DB_POOL_MAXCONN):
            candidate = db_pool.getconn()
            if getattr(candidate, "closed", 0) == 0:
                conn = candidate
                break
            db_pool.putconn(candidate, close=True)
        if conn is None:
            raise psycopg2.InterfaceError("Unable to acquire an open database connection from pool.")
        yield conn
    except Exception as exc:
        if _is_connection_error(exc) or (conn is not None and getattr(conn, "closed", 0) != 0):
            is_broken = True
        elif conn is not None:
            try:
                conn.rollback()
            except Exception:
                is_broken = True
        raise
    finally:
        if conn is not None:
            if getattr(conn, "closed", 0) != 0:
                is_broken = True
            try:
                db_pool.putconn(conn, close=is_broken)
            except Exception:
                try:
                    db_pool.putconn(conn, close=True)
                except Exception:
                    pass


def reset_db_connection() -> None:
    if hasattr(get_db_pool, "clear"):
        get_db_pool.clear()
    if hasattr(get_sqlalchemy_engine, "clear"):
        get_sqlalchemy_engine.clear()


def get_ev_chargers_columns(conn) -> set[str]:
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_name = 'ev_chargers'
                  AND table_schema = ANY(current_schemas(false));
                """
            )
            return {row[0] for row in cur.fetchall()}
    except Exception:
        try:
            conn.rollback()
        except Exception:
            pass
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


def _validate_geojson_coordinates(geom_dict: dict[str, Any], max_vertices: int):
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


def validate_custom_polygon(geom_dict: Any):
    if not isinstance(geom_dict, dict):
        return None, "Drawn geometry is missing or malformed."

    geom_type = geom_dict.get("type")
    if geom_type not in ("Polygon", "MultiPolygon"):
        return None, f"Only Polygon or MultiPolygon boundaries are supported (received '{geom_type}')."

    _, precheck_err = _validate_geojson_coordinates(geom_dict, MAX_CUSTOM_POLYGON_VERTICES)
    if precheck_err:
        return None, precheck_err

    try:
        geom = shape(geom_dict)
    except Exception:
        return None, "Could not parse drawn geometry into a valid polygon."

    if not isinstance(geom, (Polygon, MultiPolygon)):
        return None, f"Only Polygon or MultiPolygon boundaries are supported (received '{geom.geom_type}')."

    if geom.is_empty:
        return None, "Drawn polygon is empty. Please draw a closed area on the map."

    polygons = [geom] if isinstance(geom, Polygon) else list(geom.geoms)
    vertex_count = 0
    for poly in polygons:
        for ring in [poly.exterior, *poly.interiors]:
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
        return None, "Drawn polygon is invalid or self-intersecting. Please draw a simple closed boundary."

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


def reset_drawn_boundary_state(session_state) -> None:
    drawing_exact_keys = {
        "drawn_boundary",
        "drawn_polygon_geojson",
        "last_active_drawing",
        "active_drawn_polygon",
        "custom_boundary_geojson",
        "custom_boundary_source",
        "custom_boundary_last_draw_json",
    }
    for key in list(session_state.keys()):
        if str(key).startswith("interactive_map_") or key in drawing_exact_keys:
            del session_state[key]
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
    ST_AsGeoJSON(transmission_lines.geometry) AS geojson
FROM transmission_lines, input_poly
WHERE ST_Intersects(transmission_lines.geometry, input_poly.geom)
LIMIT %s;
"""


def _build_chargers_query(charger_columns: set[str]) -> str:
    has_ports = (not charger_columns) or ("ports" in charger_columns)
    has_network = "ev_network" in charger_columns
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
    has_ports = (not charger_columns) or ("ports" in charger_columns)
    has_network = "ev_network" in charger_columns
    return DEFAULT_CANDIDATES_QUERY.format(
        sub_ports_col="e.nearest_charger_ports",
        sub_network_col="e.nearest_charger_network",
        sub_ports_expr="e_sub.ports AS nearest_charger_ports" if has_ports else "NULL::integer AS nearest_charger_ports",
        sub_network_expr="e_sub.ev_network AS nearest_charger_network" if has_network else "NULL::text AS nearest_charger_network",
    )


def get_voltage_color(v: float) -> list[int]:
    if v >= 500:
        return [255, 107, 158, 195]
    if v >= 230:
        return [245, 166, 35, 185]
    return [86, 180, 233, 175]


def get_voltage_width(v: float) -> float:
    if v >= 500:
        return 6.0
    if v >= 230:
        return 4.0
    return 2.0


def extract_transmission_paths(rows: list[tuple[Any, Any]]) -> pd.DataFrame:
    paths: list[dict[str, Any]] = []
    for row in rows:
        voltage = row[0] or 0
        geojson_str = row[1]
        if not geojson_str:
            continue
        geom_dict = json.loads(geojson_str)
        coords = geom_dict.get("coordinates", [])
        geom_type = geom_dict.get("type")
        if geom_type == "LineString":
            paths.append({"path": coords, "voltage": voltage})
        elif geom_type == "MultiLineString":
            for line_coords in coords:
                paths.append({"path": line_coords, "voltage": voltage})

    trans_df = pd.DataFrame(paths)
    if not trans_df.empty:
        trans_df["color"] = trans_df["voltage"].apply(get_voltage_color)
        trans_df["width"] = trans_df["voltage"].apply(get_voltage_width)
    return trans_df


@st.cache_data(ttl=SPATIAL_CACHE_TTL, max_entries=SPATIAL_CACHE_MAX_ENTRIES, show_spinner=False)
def fetch_regional_sites(polygon_geojson: str) -> tuple[pd.DataFrame, pd.DataFrame, bool, list[str]]:
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            engine = get_sqlalchemy_engine()
            with get_db_connection() as conn:
                truncated: list[str] = []
                charger_cols = get_ev_chargers_columns(conn)
                chargers_sql = _build_chargers_query(charger_cols)
                tract_table_available = False

                with engine.connect() as sa_conn:
                    df: pd.DataFrame
                    if callable(build_candidates_query):
                        try:
                            tract_sql = build_candidates_query(include_tracts=True).strip().rstrip(";")
                            if tract_sql.count("%s") == 1:
                                bounded_sql = f"SELECT * FROM ({tract_sql}) AS _q LIMIT %s;"
                                df = pd.read_sql(bounded_sql, sa_conn, params=(polygon_geojson, MAX_CANDIDATE_ROWS + 1))
                            else:
                                df = pd.read_sql(tract_sql, sa_conn, params=(polygon_geojson,))
                            tract_table_available = True
                        except Exception as tract_err:
                            if "census_tracts_eligibility" in str(tract_err).lower():
                                sa_conn.rollback()
                                fallback_sql = _build_fallback_candidates_query(charger_cols)
                                df = pd.read_sql(fallback_sql, sa_conn, params=(polygon_geojson, MAX_CANDIDATE_ROWS + 1))
                                tract_table_available = False
                            else:
                                raise
                    else:
                        fallback_sql = _build_fallback_candidates_query(charger_cols)
                        df = pd.read_sql(fallback_sql, sa_conn, params=(polygon_geojson, MAX_CANDIDATE_ROWS + 1))

                    if len(df) > MAX_CANDIDATE_ROWS:
                        truncated.append(f"candidate sites (capped at {MAX_CANDIDATE_ROWS:,})")
                        df = df.iloc[:MAX_CANDIDATE_ROWS].copy()

                    chargers_df = pd.read_sql(
                        chargers_sql,
                        sa_conn,
                        params=(polygon_geojson, MAX_CHARGER_ROWS + 1),
                    )
                    if len(chargers_df) > MAX_CHARGER_ROWS:
                        truncated.append(f"EV chargers (capped at {MAX_CHARGER_ROWS:,})")
                        chargers_df = chargers_df.iloc[:MAX_CHARGER_ROWS].copy()

                if not df.empty and {"nearest_charger", "target_lon", "target_lat"}.issubset(df.columns):
                    target_cols = ["nearest_charger", "target_lon", "target_lat"]
                    if "nearest_charger_ports" in df.columns:
                        target_cols.append("nearest_charger_ports")
                    if "nearest_charger_network" in df.columns:
                        target_cols.append("nearest_charger_network")
                    target_chargers = (
                        df[target_cols]
                        .drop_duplicates(subset=["target_lon", "target_lat"])
                        .copy()
                    )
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
                    chargers_df = pd.concat(
                        [chargers_df, target_chargers[["station_name", "ports", "ev_network", "lon", "lat"]]],
                        ignore_index=True,
                    ).drop_duplicates(subset=["lon", "lat"], keep="first")

                return df, chargers_df, tract_table_available, truncated
        except (psycopg2.OperationalError, psycopg2.InterfaceError) as exc:
            last_exc = exc
            logger.warning("PostGIS site query connection error on attempt %s; reconnecting.", attempt + 1)
            reset_db_connection()
    assert last_exc is not None
    raise last_exc


@st.cache_data(ttl=SPATIAL_CACHE_TTL, max_entries=SPATIAL_CACHE_MAX_ENTRIES, show_spinner=False)
def fetch_transmission_lines(polygon_geojson: str) -> tuple[pd.DataFrame, list[str]]:
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            with get_db_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(TRANSMISSION_QUERY, (polygon_geojson, MAX_TRANSMISSION_ROWS + 1))
                    rows = cur.fetchall()
            truncated: list[str] = []
            if len(rows) > MAX_TRANSMISSION_ROWS:
                truncated.append(f"transmission lines (capped at {MAX_TRANSMISSION_ROWS:,})")
                rows = rows[:MAX_TRANSMISSION_ROWS]
            return extract_transmission_paths(rows), truncated
        except (psycopg2.OperationalError, psycopg2.InterfaceError) as exc:
            last_exc = exc
            logger.warning("PostGIS transmission query connection error on attempt %s; reconnecting.", attempt + 1)
            reset_db_connection()
    assert last_exc is not None
    raise last_exc


# ---------------------------------------------------------
# Live EIA-930 Telemetry & Domain Enrichment
# ---------------------------------------------------------
@st.cache_resource(show_spinner=False)
def _get_eia_http_session() -> requests.Session:
    return create_eia_http_session(pool_size=DEFAULT_EIA_MAX_WORKERS)


def probe_eia_endpoint(respondent: str, timeout: tuple[float, float] = (5.0, 25.0)) -> dict[str, Any]:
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
        except Exception as exc:
            detail = getattr(exc, "response", None)
            status = getattr(detail, "status_code", None) if detail is not None else None
            if status is not None:
                info["http_status"] = status
                info["error"] = _redact_api_error(getattr(detail, "text", str(exc)), cleaned_key)
            else:
                info["error"] = _redact_api_error(str(exc), cleaned_key)

            retryable = isinstance(exc, (requests.Timeout, requests.ConnectionError)) or status in (429, 500, 502, 503, 504)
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


@st.cache_data(ttl=EIA_CACHE_TTL_SECONDS, show_spinner=False)
def _fetch_eia_cached(respondent: str) -> tuple[float, bool, str]:
    """Cached EIA-930 v2 fetch without session_state side effects."""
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
    """Fetch live EIA-930 load with last-known-good session fallback before 70.0% baseline."""
    load_pct, is_live, source = _fetch_eia_cached(respondent)
    try:
        last_good = st.session_state.setdefault("eia_last_good", {})
    except Exception:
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
) -> tuple[pd.DataFrame, dict[str, tuple[float, bool, str]], str, int, list[str]]:
    metric_label = KPI_CRITICAL_STRESS_SITES if is_stress_mode else KPI_EV_DESERT_SITES
    tract_warnings: list[str] = []
    if df is None or df.empty:
        return pd.DataFrame(), {}, metric_label, 0, tract_warnings

    enriched = round_distance_columns(df.copy(), columns=("dist_miles", "trans_dist_miles"))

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
    enriched["dist_miles_str"] = enriched["dist_miles"].apply(format_distance)
    enriched["trans_dist_miles_str"] = enriched["trans_dist_miles"].apply(format_distance)

    if j40_filter and tract_table_available:
        enriched = enriched[enriched["is_j40_dac"] == True].copy()  # noqa: E712

    if enriched.empty:
        return enriched, iso_loads, metric_label, 0, tract_warnings

    if is_stress_mode:
        enriched["elevation"] = (enriched["real_grid_stress"] * 12.0).clip(50.0, 1800.0)

        def _apply_stress_tier(row):
            tier = classify_stress_tier(row["real_grid_stress"], row["trans_dist_miles"])
            return pd.Series([tier.status, tier.insight, tier.pillar_color, tier.arc_color])

        enriched[["status", "insight", "pillar_color", "arc_color"]] = enriched.apply(
            _apply_stress_tier, axis=1
        )
        metric_val = int((enriched["real_grid_stress"] >= STRESS_CRITICAL_THRESHOLD).sum())
    else:
        enriched["elevation"] = (enriched["dist_miles"] * 180.0).clip(50.0, 1800.0)

        def _apply_distance_tier(row):
            tier = classify_distance_tier(row["dist_miles"])
            return pd.Series([tier.status, tier.insight, tier.pillar_color, tier.arc_color])

        enriched[["status", "insight", "pillar_color", "arc_color"]] = enriched.apply(
            _apply_distance_tier, axis=1
        )
        metric_val = int((enriched["dist_miles"] >= 2.0).sum())

    enriched["arc_target_color"] = [list(ARC_TARGET_RGBA)] * len(enriched)
    enriched["site_title"] = enriched["site_name"]
    return enriched, iso_loads, metric_label, metric_val, tract_warnings


def enrich_active_chargers(
    chargers_df: pd.DataFrame,
    iso_loads: dict[str, tuple[float, bool, str]],
    load_fetcher: Callable[[str], tuple[float, bool, str]] = fetch_real_time_grid_load,
) -> pd.DataFrame:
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
        out["ev_network"] = out["ev_network"].map(lambda v: normalize_text_field(v, "Unspecified Network"))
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
    out["color_core"] = [list(HUB_CORE_RGBA)] * len(out)
    out["color_halo"] = [list(HUB_HALO_RGBA)] * len(out)
    return out


# ---------------------------------------------------------
# CAPEX, Section 30C & 5-Year Payback Financial Helpers
# ---------------------------------------------------------
def estimate_national_site_defaults(dist_miles: Any, iso_code: str) -> dict[str, Any]:
    gap = max(0.0, _safe_float(dist_miles, 2.0))
    raw_util = 9.0 + min(gap / 5.0, 1.0) * 14.0
    utilization_pct = round(float(np.clip(raw_util, MIN_UTILIZATION_PCT, MAX_UTILIZATION_PCT)), 1)

    normalized_iso = str(iso_code or "").strip().upper()
    utility_rate_kwh = float(ISO_COMMERCIAL_RATE_PRESETS.get(normalized_iso, DEFAULT_NATIONAL_UTILITY_RATE_KWH))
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
) -> dict[str, Any]:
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


# ---------------------------------------------------------
# Map Rendering & Selection Helpers
# ---------------------------------------------------------
def create_folium_map(
    style_key: str,
    center: list[float],
    zoom: float,
    saved_geojson: dict[str, Any] | None = None,
) -> folium.Map:
    tile_proxy_url = _get_secret("TILE_PROXY_URL")
    style_slug = STYLE_MAP.get(style_key, "positron")
    folium_builtin_tiles = {
        "positron": "CartoDB positron",
        "voyager": "CartoDB positron",
        "darkmatter": "CartoDB dark_matter",
    }

    if tile_proxy_url:
        tiles_arg: Any = tile_proxy_url.replace("{style}", style_slug)
        attr_arg = "&copy; CARTO"
    else:
        tiles_arg = folium_builtin_tiles.get(style_slug, "CartoDB positron")
        attr_arg = "&copy; OpenStreetMap contributors &copy; CARTO"

    m = folium.Map(
        location=center,
        zoom_start=int(round(zoom)),
        tiles=tiles_arg,
        attr=attr_arg,
    )
    Draw(
        export=False,
        draw_options={
            "polyline": False,
            "circle": False,
            "marker": False,
            "circlemarker": False,
            "polygon": True,
            "rectangle": True,
        },
    ).add_to(m)
    if saved_geojson:
        folium.GeoJson(
            saved_geojson,
            name="Active Custom Boundary",
            style_function=lambda _: {
                "color": "#58a6ff",
                "weight": 2,
                "fillColor": "#58a6ff",
                "fillOpacity": 0.15,
            },
        ).add_to(m)
    return m


def build_pydeck_layers(
    trans_df: pd.DataFrame,
    candidates_df: pd.DataFrame,
    chargers_df: pd.DataFrame,
    show_transmission: bool,
    show_arcs: bool,
    show_candidates: bool,
    show_chargers: bool,
) -> list[pdk.Layer]:
    layers: list[pdk.Layer] = []

    if show_transmission and not trans_df.empty:
        layers.append(
            pdk.Layer(
                "PathLayer",
                id="transmission_lines_layer",
                data=trans_df,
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

    if show_arcs and show_candidates and not candidates_df.empty:
        arc_df = candidates_df.copy()
        if "arc_color" in arc_df.columns:
            arc_df["arc_color"] = arc_df["arc_color"].apply(
                lambda c: [c[0], c[1], c[2], 140] if isinstance(c, (list, tuple)) and len(c) >= 3 else c
            )
        layers.append(
            pdk.Layer(
                "ArcLayer",
                id="charger_distance_arcs",
                data=arc_df,
                get_source_position=["source_lon", "source_lat"],
                get_target_position=["target_lon", "target_lat"],
                get_source_color="arc_color",
                get_target_color="arc_target_color",
                get_width=1.5,
                get_tilt=10,
                pickable=False,
            )
        )

    if show_candidates and not candidates_df.empty:
        layers.append(
            pdk.Layer(
                "ColumnLayer",
                id="candidate_sites",
                data=candidates_df,
                get_position=["source_lon", "source_lat"],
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

    if show_chargers and not chargers_df.empty:
        halo_df = chargers_df.copy()
        if "color_halo" in halo_df.columns:
            halo_df["color_halo"] = halo_df["color_halo"].apply(
                lambda c: [c[0], c[1], c[2], 170] if isinstance(c, (list, tuple)) and len(c) >= 3 else c
            )
        layers.extend(
            [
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
                    get_radius=1200,
                    radius_units="meters",
                    pickable=False,
                ),
                pdk.Layer(
                    "ColumnLayer",
                    id="charger_core",
                    data=chargers_df,
                    get_position=["lon", "lat"],
                    get_elevation=20,
                    elevation_scale=1,
                    radius=600,
                    radius_units="meters",
                    disk_resolution=12,
                    get_fill_color="color_core",
                    extruded=True,
                    pickable=True,
                    auto_highlight=True,
                ),
            ]
        )

    return layers


def filter_layers_for_isolation(layers: list[pdk.Layer], isolation_mode: str) -> list[pdk.Layer]:
    if isolation_mode == "Basemap Only (No Layers)":
        return []
    if isolation_mode == "Candidate Columns Only":
        return [lyr for lyr in layers if getattr(lyr, "id", "") == "candidate_sites"]
    if isolation_mode == "Chargers Only":
        return [lyr for lyr in layers if getattr(lyr, "id", "") in {"charger_halo", "charger_core"}]
    if isolation_mode == "Arcs Only":
        return [lyr for lyr in layers if getattr(lyr, "id", "") == "charger_distance_arcs"]
    if isolation_mode == "Transmission Only":
        return [lyr for lyr in layers if getattr(lyr, "id", "") == "transmission_lines_layer"]
    return layers


def parse_map_selection(map_selection: Any) -> tuple[dict[str, Any] | None, str | None]:
    if not map_selection or not getattr(map_selection, "selection", None):
        return None, None
    sel_objects = map_selection.selection.get("objects", {})
    if sel_objects.get("candidate_sites"):
        return sel_objects["candidate_sites"][0], "candidate"
    if sel_objects.get("charger_core"):
        return sel_objects["charger_core"][0], "charger"
    return None, None


# ---------------------------------------------------------
# Main Streamlit Application
# ---------------------------------------------------------
def render_app() -> None:
    st.set_page_config(layout="wide", page_title="National EV Grid Pro Terminal")
    _safe_inject_theme()

    st.markdown(
        """
        <style>
            :root, .stApp, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] {
                color-scheme: dark;
            }
            .stApp { background-color: #0d1117; color: #c9d1d9; }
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
            div[data-testid="stMetricValue"],
            div[data-testid="stMetricValue"] > div {
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                font-variant-numeric: tabular-nums;
                font-size: 1.75rem;
                color: #f0f6fc;
            }
            div[data-testid="stMetricLabel"] {
                font-size: 0.875rem;
                text-transform: uppercase;
                letter-spacing: 0.05rem;
                color: #8b949e;
            }
            .st-key-critical_kpi_alert div[data-testid="stMetricValue"],
            .st-key-critical_kpi_alert div[data-testid="stMetricValue"] > div {
                color: #ff7b72;
            }
            .st-key-critical_kpi_alert div[data-testid="stMetric"] {
                border-left: 3px solid #f5a623;
                padding-left: 0.75rem;
            }
            hr { border-color: #30363d; margin: 0.5rem 0; }
            .iso-badge {
                background-color: #1f2937;
                color: #c9d1d9;
                padding: 0.25rem 0.625rem;
                border-radius: 0.25rem;
                font-size: 0.875rem;
                line-height: 1.4;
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
    national_alert_region = mount_live_region("national-render-alert-status", politeness="assertive")
    national_shortlist_region = mount_live_region("national-shortlist-status", politeness="polite")
    flush_live_announcement(national_shortlist_region, "national_pending_shortlist_status")
    flush_live_announcement(national_alert_region, "national_pending_alert_status")

    # ---------------------------------------------------------
    # Sidebar Spatial & Visual Controls
    # ---------------------------------------------------------
    st.session_state.setdefault("draw_map_center", list(DEFAULT_MAP_CENTER))
    st.session_state.setdefault("draw_map_zoom", DEFAULT_MAP_ZOOM)
    st.session_state.setdefault("draw_search_label", None)
    st.session_state.setdefault("draw_reset_nonce", 0)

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
    else:
        st.sidebar.markdown(
            "Draw a polygon or rectangle on the map or use the **Keyboard & Coordinate Boundary Input** form below."
        )
        with st.sidebar.form("location_search_form"):
            location_query = st.text_input(
                "Search Address, City, or ZIP",
                placeholder="e.g., Pittsburgh, PA or 15206",
            )
            search_submitted = st.form_submit_button("Go to Location", use_container_width=True)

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

        if st.sidebar.button("Reset / Clear Drawn Boundary", use_container_width=True):
            reset_drawn_boundary_state(st.session_state)
            queue_live_announcement(
                "national_pending_alert_status",
                "Drawn boundary cleared. Select a region or define a new custom boundary.",
            )
            st.rerun()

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
    render_heading("Layer Isolation Test", level=2, emoji="🧪", sidebar=True)
    isolation_mode = st.sidebar.radio(
        "Isolate One Layer (map_style=None)",
        ISOLATION_MODES,
        index=0,
        key="layer_isolation_mode",
        help="Toggle layers one at a time on a styleless deck to pinpoint which layer causes the rose tint.",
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
        ["Positron", "Voyager", "Dark Matter"],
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
        help="Verify clicked candidate site coordinates against CEJST v1.0 & IRS 30C federal tract tables.",
    )
    j40_filter = st.sidebar.checkbox(
        "Isolate Justice40 Disadvantaged Community Sites",
        value=False,
        key="j40_filter",
        help="Filter candidate sites using verified PostGIS census-tract joins when available.",
    )

    st.sidebar.markdown("---")
    render_heading("Suitability Ranking Weights", level=2, emoji="🏆", sidebar=True)
    w_ev_desert = st.sidebar.slider(
        "EV Desert Distance Weight",
        min_value=0,
        max_value=100,
        value=int(DEFAULT_WEIGHTS["ev_desert"]),
        step=5,
    )
    w_grid_proximity = st.sidebar.slider(
        "Grid Proximity & Low Stress Weight",
        min_value=0,
        max_value=100,
        value=int(DEFAULT_WEIGHTS["grid_proximity"]),
        step=5,
    )
    w_justice40 = st.sidebar.slider(
        "Justice40 DAC Equity Weight",
        min_value=0,
        max_value=100,
        value=int(DEFAULT_WEIGHTS["justice40"]),
        step=5,
    )
    shortlist_weights = {
        "ev_desert": float(w_ev_desert),
        "grid_proximity": float(w_grid_proximity),
        "justice40": float(w_justice40),
    }

    st.sidebar.markdown("---")
    render_heading("Spatial Parameters", level=2, emoji="📐", sidebar=True)
    show_arcs = st.sidebar.checkbox(CONTROL_SHOW_ARCS, value=True)
    camera_pitch = st.sidebar.slider("Camera Pitch", min_value=30, max_value=60, value=52, step=1)
    camera_bearing = st.sidebar.slider("Camera Rotation", min_value=-180, max_value=180, value=-22, step=2)

    with st.sidebar.expander("🧠 Methodology & Critical Context", expanded=False):
        methodology_blocks: list[str] = []
        for heading, bullets in SHARED_METHODOLOGY_SECTIONS:
            methodology_blocks.append(f"**{heading}**")
            methodology_blocks.extend(f"* {b}" for b in bullets)
        methodology_blocks.extend(
            [
                "**Per-Site Balancing Authority Resolution**",
                "* Each site is matched against 14 U.S. balancing authority footprints using its exact coordinates.",
                f"* Live EIA-930 load is fetched directly from EIA Open Data v2 (paired D/DF hours) with retries and cached for 1 hour. Unmapped or failing regions reuse the last live reading if available, otherwise reporting the error and falling back to {BASELINE_REGION_LOAD_PCT:.1f}%.",
                "**Justice40 & IRS Section 30C Tract Verification**",
                f"* Uses verified PostGIS census-tract joins ({DATASET_VINTAGE}) when populated, with on-demand Census Geocoder / TIGERweb verification on selected sites. Planning guidance only; not formal tax or legal advice.",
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
            active_polygon = form_polygon

        boundary_lat, boundary_lon, boundary_zoom = render_map_navigation_controls(
            key_prefix="boundary_map_view",
            default_lat=float(map_center[0]),
            default_lon=float(map_center[1]),
            default_zoom=float(map_zoom),
            context_key=f"custom:{st.session_state['draw_reset_nonce']}:{st.session_state.get('draw_search_label')}",
            label="Boundary Map Navigation Controls (Keyboard & Single-Pointer)",
        )
        saved_geojson = st.session_state.get("drawn_polygon_geojson")
        m = create_folium_map(
            basemap_style,
            [boundary_lat, boundary_lon],
            round(boundary_zoom),
            saved_geojson=saved_geojson,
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
                if validation_error:
                    st.warning(f"Invalid custom boundary: {validation_error}")
                    alert_live_region.announce(f"Invalid custom boundary: {validation_error}")
                    st.stop()
                st.session_state["drawn_polygon_geojson"] = geom_dict
                active_polygon = validated_polygon
        elif saved_geojson and active_polygon is None:
            validated_polygon, validation_error = validate_custom_polygon(saved_geojson)
            if not validation_error:
                active_polygon = validated_polygon

    if not active_polygon:
        st.info(
            "Select a regional balancing authority from the sidebar, draw a custom boundary "
            "on the map, or enter coordinates in the **Keyboard & Coordinate Boundary Input** form above to evaluate sites."
        )
        st.stop()

    # ---------------------------------------------------------
    # Primary Balancing Authority EIA-930 Status & Gated Diagnostics
    # ---------------------------------------------------------
    if selected_iso_info is not None:
        primary_iso_code = selected_iso_info["code"]
    else:
        centroid = active_polygon.centroid
        primary_iso_code, _ = resolve_site_iso(centroid.x, centroid.y)

    show_eia_debug = str(_get_secret("EIA_DEBUG", "false")).strip().lower() in {"1", "true", "yes", "on"}
    if show_eia_debug:
        with st.sidebar.expander("🧪 EIA-930 Diagnostics", expanded=False):
            if st.button("🔄 Refresh EIA-930 Cache", key="refresh_eia_cache_btn", use_container_width=True):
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

    primary_load, primary_is_live, primary_load_source = fetch_real_time_grid_load(primary_iso_code)
    if not primary_is_live:
        st.sidebar.markdown(
            f"<span class='fallback-badge'>FALLBACK LOAD: {primary_load:.1f}%</span>",
            unsafe_allow_html=True,
        )
        st.sidebar.caption(primary_load_source)
        st.warning(
            f"**EIA-930 Live Fetch Failed ({primary_load_source}):** "
            f"using {primary_load:.1f}% planning fallback. Set `EIA_DEBUG = \"true\"` in Secrets to inspect diagnostics."
        )
    else:
        st.sidebar.markdown(
            f"<span class='live-badge'>LIVE EIA-930 LOAD ({primary_iso_code}): {primary_load:.1f}%</span>",
            unsafe_allow_html=True,
        )
        st.sidebar.caption(primary_load_source)

    # ---------------------------------------------------------
    # PostGIS Spatial Queries
    # ---------------------------------------------------------
    polygon_str = canonicalize_polygon_geojson(active_polygon)
    truncated_layers: list[str] = []

    with st.spinner("Loading regional charging stations, candidate sites, and transmission corridors..."):
        try:
            cached_df, cached_chargers_df, tract_table_available, site_trunc = fetch_regional_sites(polygon_str)
            df = cached_df.copy(deep=True)
            chargers_df = cached_chargers_df.copy(deep=True)
            truncated_layers.extend(site_trunc)

            if show_transmission:
                cached_trans_df, trans_trunc = fetch_transmission_lines(polygon_str)
                trans_df = cached_trans_df.copy(deep=True)
                truncated_layers.extend(trans_trunc)
            else:
                trans_df = pd.DataFrame()
        except Exception as exc:
            if isinstance(exc, RuntimeError) and str(exc) == "MISSING_DATABASE_URL":
                st.error(
                    "**Database Configuration Required**\n\n"
                    "No `DATABASE_URL` connection string was found in Streamlit secrets or environment variables.\n\n"
                    "- Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`.\n"
                    "- Set `DATABASE_URL` to your PostgreSQL / Supabase PostGIS connection string.\n"
                    "- Click **Retry Connection** below once configured."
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
                st.cache_resource.clear()
                st.cache_data.clear()
                queue_live_announcement(
                    "national_pending_alert_status",
                    "Retrying regional spatial database connection.",
                )
                st.rerun()
            st.stop()

    if truncated_layers:
        trunc_msg = (
            "Results were truncated to protect database and browser performance: "
            + ", ".join(truncated_layers)
            + ". Draw a smaller custom boundary for full regional detail."
        )
        st.warning(trunc_msg)
        alert_live_region.announce(trunc_msg)

    if df.empty and chargers_df.empty:
        empty_sites_msg = (
            "No sites found within the active boundary. Try selecting a different region or expanding your custom boundary."
        )
        st.warning(empty_sites_msg)
        alert_live_region.announce(empty_sites_msg)
        st.stop()

    if j40_filter and not tract_table_available:
        st.info(
            "ℹ️ PostGIS `census_tracts_eligibility` table is unavailable in this environment, so map-wide Justice40 filtering "
            "is skipped. Click any candidate site to verify its Census tract on-demand."
        )

    # ---------------------------------------------------------
    # Per-Site ISO Resolution, EIA-930 Telemetry & Unified Scoring
    # ---------------------------------------------------------
    is_stress_mode = visual_mode == MODE_STRESS_INDEX
    df, iso_loads, metric_label, metric_val, tract_warnings = enrich_candidate_sites(
        df=df,
        is_stress_mode=is_stress_mode,
        j40_filter=j40_filter,
        tract_table_available=tract_table_available,
        load_fetcher=fetch_real_time_grid_load,
    )
    for warning_msg in tract_warnings:
        st.warning(f"⚠️ **Census-Tract Verification Warning:** {warning_msg}")

    ranked_df = compute_suitability_scores(df, shortlist_weights) if not df.empty else pd.DataFrame()
    chargers_df = enrich_active_chargers(
        chargers_df=chargers_df,
        iso_loads=iso_loads,
        load_fetcher=fetch_real_time_grid_load,
    )

    if not df.empty:
        active_isos: dict[str, str] = dict(zip(df["site_iso_code"], df["site_iso_name"], strict=True))
    elif not chargers_df.empty:
        active_isos = dict(zip(chargers_df["site_iso_code"], chargers_df["site_iso_name"], strict=True))
    else:
        centroid = active_polygon.centroid
        active_isos = dict(get_iso_for_point(centroid.x, centroid.y))

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        f"{decorative_icon('⚡')} **Active Balancing Authorities:**",
        unsafe_allow_html=True,
    )
    for code, name in active_isos.items():
        load_val, is_live, _ = get_or_fetch_iso_load(iso_loads, code, fetch_real_time_grid_load)
        load_tag = format_load_display(load_val, is_live, code)
        st.sidebar.markdown(
            f"<span class='iso-badge'>{name} <code>{code}</code> · {load_tag}</span>",
            unsafe_allow_html=True,
        )

    # ---------------------------------------------------------
    # Executive KPI Metrics
    # ---------------------------------------------------------
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Selected Candidate Sites", f"{len(df):,}")
    with col2:
        if metric_val > 0:
            with st.container(key="critical_kpi_alert"):
                st.metric(metric_label, f"{metric_val:,}", delta="Action required", delta_color="inverse")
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
    for code, name in active_isos.items():
        load_val, is_live, _ = get_or_fetch_iso_load(iso_loads, code, fetch_real_time_grid_load)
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

    filter_actions.append(f"**Basemap:** {basemap_style} | **Isolation:** {isolation_mode}")
    render_semantic_list(filter_actions, intro="**Active Evaluation Settings:**")
    briefing_live_region.announce(
        f"Active evaluation settings updated for {iso_names_str}: {layer_focus}, "
        f"{'Grid Stress Index' if is_stress_mode else 'Spatial Distance'}, "
        f"Justice40 {'enabled' if j40_filter else 'disabled'}."
    )
    st.markdown("---")

    # ---------------------------------------------------------
    # PyDeck 3D Visualization Layer & Persistent Legend
    # ---------------------------------------------------------
    show_candidates = layer_focus in ["Comparative (Both Layers)", "Candidate Gas Station Retrofits Only"]
    show_chargers = layer_focus in ["Comparative (Both Layers)", "Existing EV Charging Hubs Only"]

    all_layers = build_pydeck_layers(
        trans_df=trans_df,
        candidates_df=df,
        chargers_df=chargers_df,
        show_transmission=show_transmission,
        show_arcs=show_arcs,
        show_candidates=show_candidates,
        show_chargers=show_chargers,
    )
    active_layers = filter_layers_for_isolation(all_layers, isolation_mode)

    centroid = active_polygon.centroid
    dynamic_zoom = compute_zoom_for_bounds(active_polygon.bounds)
    pdk_lat, pdk_lon, pdk_zoom = render_map_navigation_controls(
        key_prefix="national_pydeck_view",
        default_lat=float(centroid.y),
        default_lon=float(centroid.x),
        default_zoom=float(dynamic_zoom),
        context_key=polygon_str,
        label="3D Map Navigation Controls (Keyboard & Single-Pointer)",
    )
    view_state = pdk.ViewState(
        latitude=pdk_lat,
        longitude=pdk_lon,
        zoom=pdk_zoom,
        pitch=camera_pitch,
        bearing=camera_bearing,
    )

    tooltip = {
        "html": build_tooltip_html(include_iso_telemetry=True),
        "style": {
            "backgroundColor": "rgba(13, 17, 23, 0.96)",
            "color": "#f0f6fc",
            "border": "1px solid #30363d",
            "borderRadius": "6px",
            "fontSize": "0.8125rem",
        },
    }

    if isolation_mode == "All Layers":
        deck_kwargs: dict[str, Any] = {
            "map_style": PDK_STYLE_MAP.get(basemap_style, "dark"),
            "layers": active_layers,
            "initial_view_state": view_state,
            "tooltip": tooltip,
        }
        try:
            r = pdk.Deck(map_provider="carto", **deck_kwargs)
        except TypeError:
            r = pdk.Deck(**deck_kwargs)
    else:
        r = pdk.Deck(
            map_style=None,
            layers=active_layers,
            initial_view_state=view_state,
            tooltip=tooltip,
        )

    st.markdown(
        build_map_legend_html(is_stress_mode=is_stress_mode, show_arcs=show_arcs),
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
        (
            f"Balancing authorities: {iso_names_str}. Layer focus: {layer_focus}. "
            f"Isolation: {isolation_mode}. Mode: {visual_mode}. "
            f"Displaying {len(df):,} candidate sites ({metric_label}: {metric_val:,}), "
            f"{len(chargers_df):,} active EV hubs, and {len(trans_df):,} transmission corridor segments."
        ),
    )

    # ---------------------------------------------------------
    # Ranked Candidate Shortlist Table & CSV / GeoJSON Export
    # ---------------------------------------------------------
    st.markdown("---")
    header_col, csv_col, geojson_col = st.columns([3, 1, 1])
    with header_col:
        render_heading(
            f"Ranked Candidate Shortlist ({len(ranked_df):,} sites)",
            level=2,
            visual_level=3,
            emoji="🏆",
        )

    csv_payload = export_shortlist_csv(ranked_df) if not ranked_df.empty else b""
    geojson_payload = (
        export_shortlist_geojson(ranked_df)
        if not ranked_df.empty
        else b'{"type":"FeatureCollection","features":[]}'
    )
    export_disabled = ranked_df.empty

    with csv_col:
        st.download_button(
            label="Export Ranked CSV",
            data=csv_payload,
            file_name=f"national_ev_shortlist_{primary_iso_code.lower()}.csv",
            mime="text/csv",
            disabled=export_disabled,
            use_container_width=True,
            key="national_download_csv",
        )
    with geojson_col:
        st.download_button(
            label="Export GeoJSON",
            data=geojson_payload,
            file_name=f"national_ev_shortlist_{primary_iso_code.lower()}.geojson",
            mime="application/geo+json",
            disabled=export_disabled,
            use_container_width=True,
            key="national_download_geojson",
        )

    table_selection = None
    if ranked_df.empty:
        empty_shortlist_msg = (
            "No candidate sites match the active filters. Adjust your boundary or filters to view and export ranked candidates."
        )
        st.warning(empty_shortlist_msg)
        national_alert_region.announce(empty_shortlist_msg)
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
            selection_mode="single-row",
            key="national_shortlist_table",
            column_config={
                "rank": st.column_config.NumberColumn("Rank", format="%d"),
                "site_title": st.column_config.TextColumn("Site Name"),
                "suitability_score": st.column_config.ProgressColumn(
                    "Suitability Score",
                    min_value=0.0,
                    max_value=100.0,
                    format="%.1f",
                ),
                "status": st.column_config.TextColumn("Classification"),
                "dist_miles": st.column_config.NumberColumn("Nearest DCFC (mi)", format="%.2f"),
                "trans_dist_miles": st.column_config.NumberColumn("Transmission Gap (mi)", format="%.2f"),
                "real_grid_stress": st.column_config.NumberColumn("Grid Stress", format="%.1f"),
                "j40_status": st.column_config.TextColumn("Justice40 DAC"),
                "source_lat": st.column_config.NumberColumn("Latitude", format="%.5f"),
                "source_lon": st.column_config.NumberColumn("Longitude", format="%.5f"),
                "nearest_charger": st.column_config.TextColumn("Nearest Active DCFC"),
            },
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
                    "suitability_score": lambda v: f"{float(v):.1f}" if pd.notna(v) else "Unavailable",
                    "dist_miles": lambda v: f"{float(v):.2f}" if pd.notna(v) else "Unavailable",
                    "trans_dist_miles": lambda v: f"{float(v):.2f}" if pd.notna(v) else "Unavailable",
                    "real_grid_stress": lambda v: f"{float(v):.1f}" if pd.notna(v) else "Unavailable",
                    "source_lat": lambda v: f"{float(v):.5f}" if pd.notna(v) else "Unavailable",
                    "source_lon": lambda v: f"{float(v):.5f}" if pd.notna(v) else "Unavailable",
                },
                page_size=15,
                key_prefix="national_shortlist_a11y_table",
                empty_message="No candidate sites match the active filters.",
            )

    # ---------------------------------------------------------
    # Keyboard-Accessible Site Selector + Site Due Diligence Dossier
    # ---------------------------------------------------------
    st.markdown("---")
    render_heading("Site Due Diligence Dossier", level=2, visual_level=3, emoji="📋")

    site_lookup: dict[str, tuple[str, dict[str, Any]]] = {}
    selector_options: list[str] = []
    selector_labels: dict[str, str] = {}
    center_lookup: dict[str, tuple[float, float]] = {}

    if show_candidates and not df.empty:
        for idx, row in df.reset_index(drop=True).iterrows():
            key = f"candidate::{idx}"
            row_dict = row.to_dict()
            site_lookup[key] = ("candidate", row_dict)
            selector_options.append(key)
            selector_labels[key] = (
                f"[Candidate] {row['site_title']} — {row['status']} "
                f"(DCFC: {row['dist_miles']:.2f} mi, Stress: {row['real_grid_stress']:.1f})"
            )
            center_lookup[key] = (
                float(row_dict.get("source_lat", row_dict.get("lat", centroid.y))),
                float(row_dict.get("source_lon", row_dict.get("lon", centroid.x))),
            )

    if show_chargers and not chargers_df.empty:
        for idx, row in chargers_df.reset_index(drop=True).iterrows():
            key = f"charger::{idx}"
            row_dict = row.to_dict()
            site_lookup[key] = ("charger", row_dict)
            selector_options.append(key)
            selector_labels[key] = (
                f"[Active DCFC] {row['site_title']} ({row.get('ports_display', 'Unknown')} ports)"
            )
            center_lookup[key] = (
                float(row_dict.get("lat", row_dict.get("source_lat", centroid.y))),
                float(row_dict.get("lon", row_dict.get("source_lon", centroid.x))),
            )

    selected_site, site_type = parse_map_selection(map_selection)
    map_selected_key: str | None = None
    if selected_site is not None:
        sel_title = selected_site.get("site_title")
        for key, (k_type, k_row) in site_lookup.items():
            if k_type == site_type and k_row.get("site_title") == sel_title:
                map_selected_key = key
                break

    sync_selection_from_map(
        state_prefix="national_site",
        selector_key="nat_keyboard_site_selector",
        map_selected_id=map_selected_key,
        valid_ids=selector_options,
    )

    chosen_key = render_synced_selectbox(
        label="Site Selector (Keyboard & Screen Reader Alternative)",
        options=selector_options,
        format_func=lambda k: selector_labels.get(k, str(k)),
        state_prefix="national_site",
        selector_key="nat_keyboard_site_selector",
        placeholder="Select a site here or click a map marker / table row...",
        center_lookup=center_lookup,
        map_key_prefix="national_pydeck_view",
        focus_min_zoom=11.0,
    )

    if selected_site is None and table_selection and getattr(table_selection, "selection", None):
        selected_rows = table_selection.selection.get("rows", [])
        if selected_rows:
            row_idx = selected_rows[0]
            if 0 <= row_idx < len(ranked_df):
                selected_site = ranked_df.iloc[row_idx].to_dict()
                site_type = "candidate"

    if selected_site is None and chosen_key and chosen_key in site_lookup:
        site_type, selected_site = site_lookup[chosen_key]

    if selected_site:
        site_lon = float(selected_site.get("source_lon", selected_site.get("lon", 0.0)))
        site_lat = float(selected_site.get("source_lat", selected_site.get("lat", 0.0)))
        site_iso_code = selected_site.get("site_iso_code")
        site_iso_name = selected_site.get("site_iso_name")
        if not site_iso_code or not site_iso_name:
            site_iso_code, site_iso_name = resolve_site_iso(site_lon, site_lat)

        site_load_display = selected_site.get("site_load_display")
        if not site_load_display:
            load_val, is_live, _ = get_or_fetch_iso_load(
                iso_loads, site_iso_code, fetch_real_time_grid_load
            )
            site_load_display = format_load_display(load_val, is_live, site_iso_code)

        tract_result = None
        if site_type == "candidate" and HAS_TRACT_LOOKUP and not tract_table_available:
            with st.spinner("Verifying Census tract GEOID via Census Geocoder / TIGERweb..."):
                tract_result = verify_site_tract(site_lat, site_lon, enabled=live_lookup_enabled)

        col_a, col_b, col_c = st.columns(3)

        with col_a:
            render_heading(selected_site.get("site_title", "Unknown Site"), level=3)
            if site_type == "candidate":
                if "suitability_score" in selected_site and pd.notna(selected_site.get("suitability_score")):
                    rank_text = f" (#{int(selected_site['rank'])})" if pd.notna(selected_site.get("rank")) else ""
                    st.markdown(f"**Suitability Score:** `{float(selected_site['suitability_score']):.1f} / 100`{rank_text}")
                st.markdown(f"**Classification:** {selected_site.get('status', 'N/A')}")
                if tract_result is not None:
                    st.markdown(f"**Census Tract GEOID:** `{tract_result.geoid if tract_result.verified else 'Unverified'}`")
                    st.markdown(f"**Justice40 DAC Status:** `{format_j40_status(tract_result)}`")
                    st.markdown(f"**IRS Section 30C Status:** `{format_30c_status(tract_result)}`")
                    if tract_result.verified:
                        st.caption(f"Verified via {tract_result.source} | {tract_result.dataset_vintage}")
                    else:
                        st.warning(f"Unverified Mode: {tract_result.error}")
                else:
                    st.markdown(f"**Census Tract GEOID:** `{selected_site.get('tract_geoid', 'Unverified')}`")
                    st.markdown(f"**Justice40 DAC Status:** `{selected_site.get('j40_status', 'Unverified')}`")
                    st.markdown(f"**IRS Section 30C Status:** `{selected_site.get('section_30c_status', 'Unverified')}`")
                st.markdown(f"**Coordinates:** `{site_lat:.5f}, {site_lon:.5f}`")
                st.markdown(
                    f"**Distance to Nearest Fast Charger:** `{format_distance(selected_site.get('dist_miles'))} mi`"
                )
                st.markdown(
                    f"**Distance to Nearest Transmission Line:** `{format_distance(selected_site.get('trans_dist_miles'))} mi`"
                )
                st.markdown(f"**Executive Insight:** {selected_site.get('insight', 'N/A')}")
            else:
                st.markdown("**Classification:** Active DC Fast-Charging Hub")
                st.markdown(
                    f"**Operating Network:** `{normalize_text_field(selected_site.get('ev_network'), 'Unspecified Network')}`"
                )
                st.markdown(f"**Coordinates:** `{site_lat:.5f}, {site_lon:.5f}`")
                st.markdown(
                    f"**Active Fast-Charging Ports:** `{format_ports_display(selected_site.get('ports'))}`"
                )
                st.markdown(f"**Executive Insight:** {selected_site.get('insight', 'N/A')}")

        with col_b:
            if site_type == "candidate":
                render_heading("Local Grid Oversight", level=4, emoji="⚡")
                st.markdown(f"**Balancing Authority:** `{site_iso_name}` (`{site_iso_code}`)")
                st.markdown(f"**Regional Grid Load ({site_iso_code}):** `{site_load_display}`")
                stress_val = float(selected_site.get("real_grid_stress", 0.0))
                st.markdown(f"**Grid Stress Index (0-100):** `{format_stress_index(stress_val)}`")
                st.markdown(
                    f"**Transmission Proximity:** `{format_distance(selected_site.get('trans_dist_miles'))} mi`"
                )

                if site_iso_code == UNMAPPED_ISO_CODE:
                    st.info(
                        f"This site lies outside mapped balancing authority polygons and uses the {BASELINE_REGION_LOAD_PCT:.1f}% baseline load."
                    )

                if stress_val >= STRESS_CRITICAL_THRESHOLD:
                    st.error(
                        "Critical Transmission Constraint: High combined load and transmission distance. Utility Make-Ready required."
                    )
                elif stress_val >= STRESS_MODERATE_THRESHOLD:
                    st.warning(
                        "Moderate Upgrade Needed: Interconnection corridor requires transformer support."
                    )
                else:
                    st.success("Prime Interconnection: High-voltage corridor is close and stable.")
            else:
                render_heading("Operating Grid Anchor Telemetry", level=4, emoji="⚡")
                st.success("Active Load Verified: Fully operational DC Fast-Charging hub.")
                st.markdown(f"**Balancing Authority:** `{site_iso_name}` (`{site_iso_code}`)")
                st.markdown(f"**Regional Grid Load ({site_iso_code}):** `{site_load_display}`")
                st.markdown("**Charger Distance Gap:** `0.00 mi` (Active Hub)")

        with col_c:
            render_heading("Unified CAPEX & Payback Calculator", level=4, emoji="⚙️")
            if site_type == "candidate":
                site_widget_key = f"{selected_site.get('site_title', 'site')}_{site_lat:.4f}_{site_lon:.4f}"
                default_30c = bool(
                    (tract_result.is_30c_eligible if (tract_result and tract_result.verified) else False)
                    or selected_site.get("is_30c_eligible", False)
                )

                ports = st.number_input("Active Ports", min_value=2, max_value=20, value=4, step=2)
                power = st.selectbox("Power per Port", POWER_OPTIONS)
                arch = st.selectbox("Infrastructure Architecture", ARCHITECTURES)
                is_30c_eligible = st.checkbox(
                    "Site in IRS Section 30C Eligible Census Tract?",
                    value=default_30c,
                    help="Enable if this site is located in a verified Low-Income or Non-Urban census tract.",
                )
                pwa_met = st.checkbox(
                    "Prevailing Wage & Apprenticeship (PWA) Met?",
                    value=True,
                    help="Unlocks 30% tax credit rate versus 6% base rate for eligible tracts.",
                )

                kw_val = int(power.replace("kW", ""))
                breakdown = calculate_capex(
                    ports=int(ports),
                    power_kw=kw_val,
                    stress_score=float(selected_site.get("real_grid_stress", 50.0)),
                    architecture=arch,
                    pwa_met=bool(pwa_met),
                    is_30c_eligible=bool(is_30c_eligible),
                    tract_verified=True,
                )

                st.markdown("---")
                st.markdown(f"**Site Peak Load:** `{breakdown.total_mw:.2f} MW`")
                st.markdown(f"🚧 **Civil & Trenching:** `${int(breakdown.civil_cost):,}`")
                st.markdown(
                    f"🔌 **Make-Ready (Grid Mult: {breakdown.make_ready_multiplier}x):** "
                    f"`${int(breakdown.make_ready_cost):,}`"
                )
                st.markdown(f"🔋 **DC Fast-Charging Hardware:** `${int(breakdown.hardware_cost):,}`")
                st.markdown(f"**Gross CAPEX:** `${int(breakdown.gross_capex):,}`")
                st.markdown(
                    f"🏛️ **Section 30C Credit (Planning Estimate):** `- ${int(breakdown.tax_credit):,}`"
                )
                st.markdown(f"💰 **Net Project CAPEX (Est.):** **`${int(breakdown.net_capex):,}`**")

                st.markdown("---")
                render_heading(
                    "Utilization & 5-Year Payback Estimator (Editable Heuristic)",
                    level=4,
                    visual_level="compact",
                    emoji="📈",
                )
                site_defaults = estimate_national_site_defaults(
                    dist_miles=selected_site.get("dist_miles", 2.0),
                    iso_code=site_iso_code,
                )

                util_pct = st.number_input(
                    "Port Utilization (%)",
                    min_value=1.0,
                    max_value=100.0,
                    value=float(site_defaults["utilization_pct"]),
                    step=0.5,
                    key=f"nat_util_pct_{site_widget_key}",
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
                        f"Utility Cost ($/kWh · {site_iso_code})",
                        min_value=0.01,
                        max_value=1.50,
                        value=float(site_defaults["utility_rate_kwh"]),
                        step=0.01,
                        format="%.2f",
                        key=f"nat_utility_cost_{site_widget_key}",
                    )
                monthly_om = st.number_input(
                    "Monthly O&M per Port ($/mo)",
                    min_value=0.0,
                    max_value=5000.0,
                    value=float(DEFAULT_MONTHLY_OM_PER_PORT),
                    step=25.0,
                    key=f"nat_monthly_om_{site_widget_key}",
                )

                payback = calculate_payback_metrics(
                    ports=int(ports),
                    power_kw=float(kw_val),
                    net_capex=float(breakdown.net_capex),
                    utilization_pct=float(util_pct),
                    retail_price_kwh=float(retail_price),
                    utility_cost_kwh=float(utility_cost),
                    monthly_om_per_port=float(monthly_om),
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

                st.markdown(f"**Annual Energy Dispensed:** `{int(round(payback['annual_kwh'])):,} kWh/yr`")
                st.markdown(f"**Gross Annual Revenue:** `${int(round(payback['annual_revenue'])):,}/yr`")
                st.markdown(
                    f"**Annual Utility & O&M Costs:** `${int(round(payback['annual_operating_cost'])):,}/yr`"
                )
                st.markdown(f"**Annual Net Operating Income (NOI):** **`${int(round(payback['annual_noi'])):,}/yr`**")
                st.markdown(f"**Simple Payback Period:** **`{payback_str}`**")
                st.markdown(f"**5-Year Cumulative ROI:** **`{roi_5yr_str}`**")
                capex_live_region.announce(
                    f"CAPEX estimate for {selected_site.get('site_title', 'site')}: "
                    f"net CAPEX ${int(breakdown.net_capex):,}, simple payback {payback_str}."
                )
                if not payback["is_viable"]:
                    st.warning("**Not viable** under current tariff, utilization, and O&M assumptions.")
                st.caption(
                    "Planning estimate only; excludes DCF discounting and peak demand charges. "
                    "Confirm Section 30C tract eligibility with official IRS guidance."
                )
            else:
                st.markdown("✅ **Grid Capacity:** Verified active load profile.")
                st.markdown("✅ **Site Permitting:** Complete and Operational.")
                st.markdown("✅ **Utility Interconnection:** Fully Energized.")
    else:
        st.info(
            "👆 Click any 3D pillar (candidate gas station), green marker (active EV charger), "
            "shortlist table row, or select a site from the keyboard selector above to load its Site Due Diligence Dossier."
        )


if __name__ == "__main__":
    render_app()
