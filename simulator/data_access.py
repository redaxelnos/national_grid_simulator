"""Data access, PostGIS pooling/queries, EIA-930 telemetry, and staged enrichment/ranking caches."""

from __future__ import annotations

import json
import logging
import os
import sys
import warnings
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Generic, TypeVar

import numpy as np
import pandas as pd
import psycopg2
import requests
import streamlit as st
from psycopg2.pool import ThreadedConnectionPool

from custom_sites import MAX_CUSTOM_UPLOAD_SITES
from grid_domain import (
    DEFAULT_EIA_MAX_WORKERS,
    DEFAULT_EIA_TOTAL_BUDGET_SECONDS,
    DISTANCE_DESERT_THRESHOLD,
    EIA_BACKGROUND_BACKOFFS,
    EIA_BACKGROUND_MAX_RETRIES,
    EIA_BACKGROUND_TIMEOUT,
    EIA_CACHE_TTL_SECONDS,
    KPI_CRITICAL_STRESS_SITES,
    KPI_EV_DESERT_SITES,
    STRESS_CRITICAL_THRESHOLD,
    TELEMETRY_FRESHNESS_LIVE,
    TELEMETRY_FRESHNESS_REFRESHING,
    TELEMETRY_FRESHNESS_STALE,
    EIATelemetryManager,
    EIATelemetryReading,
    TelemetryFreshness,
    classify_distance_tiers,
    classify_stress_tiers,
    compute_grid_stresses,
    create_eia_http_session,
    fetch_loads_for_iso_codes,
    format_distance,
    format_stress_index,
    infer_telemetry_freshness,
    is_unmapped_iso,
    probe_eia_region_load,
    redact_eia_secret,
    resolve_site_isos,
    round_distance_columns,
)
from grid_domain import (
    DEFAULT_MONTHLY_FIXED_UTILITY_CHARGE as DEFAULT_MONTHLY_FIXED_UTILITY_CHARGE,
)
from grid_domain import (
    DEFAULT_MONTHLY_OM_PER_PORT as DEFAULT_MONTHLY_OM_PER_PORT,
)
from grid_domain import (
    DEFAULT_NATIONAL_DEMAND_CHARGE_KW as DEFAULT_NATIONAL_DEMAND_CHARGE_KW,
)
from grid_domain import (
    DEFAULT_NATIONAL_UTILITY_RATE_KWH as DEFAULT_NATIONAL_UTILITY_RATE_KWH,
)
from grid_domain import (
    DEFAULT_PEAK_COINCIDENCE_PCT as DEFAULT_PEAK_COINCIDENCE_PCT,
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
    ISO_DEMAND_CHARGE_PRESETS as ISO_DEMAND_CHARGE_PRESETS,
)
from grid_domain import (
    MAX_PEAK_COINCIDENCE_PCT as MAX_PEAK_COINCIDENCE_PCT,
)
from grid_domain import (
    MAX_UTILIZATION_PCT as MAX_UTILIZATION_PCT,
)
from grid_domain import (
    MIN_PEAK_COINCIDENCE_PCT as MIN_PEAK_COINCIDENCE_PCT,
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
from shortlist_utils import compute_suitability_scores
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
from ui_theme import DEFAULT_BASEMAP_STYLE, get_basemap_palette

# Optional / sibling modules loaded defensively across PR revisions
try:
    import db_pool as _db_pool_mod
    from db_pool import (
        DB_POOL_MAXCONN,
        DB_POOL_MINCONN,
        create_connection_pool,
        execute_regional_queries,
    )
except ImportError:
    _db_pool_mod = None
    DB_POOL_MINCONN = 1
    DB_POOL_MAXCONN = 12
    create_connection_pool = None
    execute_regional_queries = None

_ORIG_PD_READ_SQL = pd.read_sql
_ORIG_DB_POOL_FETCH_DATAFRAME = (
    getattr(_db_pool_mod, "fetch_dataframe", None) if _db_pool_mod is not None else None
)


try:
    from tract_eligibility import (
        DEFAULT_VINTAGE,
        build_candidates_query,
        build_candidates_query_params,
        build_catchment_lateral_join,
        build_charger_filter_clauses,
        build_custom_sites_query,
        build_custom_sites_query_params,
        load_tract_metadata,
        normalize_selected_networks,
        normalize_tract_eligibility,
    )
except ImportError:
    DEFAULT_VINTAGE = "CEJST v1.0 / IRS 30C (2020 Tracts)"
    build_candidates_query = None
    build_candidates_query_params = None
    build_catchment_lateral_join = None
    build_charger_filter_clauses = None
    build_custom_sites_query = None
    build_custom_sites_query_params = None
    normalize_selected_networks = None

    def load_tract_metadata() -> dict[str, str]:
        return {"dataset_vintage": DEFAULT_VINTAGE}

    normalize_tract_eligibility = None

try:
    import tract_lookup
    from tract_lookup import (
        TractLookupError,
        fetch_tract_geoid,
        format_30c_status,
        format_j40_status,
        is_lookup_disabled_by_env,
        make_unverified_result,
        resolve_tract_from_geoid,
    )

    HAS_TRACT_LOOKUP = True
except ImportError:
    tract_lookup = None
    HAS_TRACT_LOOKUP = False
    TractLookupError = Exception
    format_30c_status = None
    format_j40_status = None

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


def _resolve_hook(name: str, local_obj: Any, original_obj: Any) -> Any:
    """Respect monkeypatches applied to either simulator.data_access or national_grid_simulator."""
    if local_obj is not original_obj:
        return local_obj
    mod = sys.modules.get("national_grid_simulator")
    if mod is not None:
        mod_obj = getattr(mod, name, original_obj)
        if mod_obj is not original_obj:
            return mod_obj
    return local_obj


class DataStatus(StrEnum):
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


_ORIG_GET_SECRET = _get_secret


def _redact_api_error(text: str, secret: str) -> str:
    return redact_eia_secret(text, secret)[:240]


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


# ---------------------------------------------------------
@st.cache_resource
def get_db_pool():
    db_url = _resolve_hook("_get_secret", _get_secret, _ORIG_GET_SECRET)("DATABASE_URL")
    if not db_url:
        raise RuntimeError("MISSING_DATABASE_URL")
    pool_factory = _resolve_hook(
        "create_connection_pool", create_connection_pool, _ORIG_CREATE_CONNECTION_POOL
    )
    if callable(pool_factory):
        try:
            if pool_factory is create_connection_pool:
                return create_connection_pool(
                    db_url,
                    minconn=DB_POOL_MINCONN,
                    maxconn=DB_POOL_MAXCONN,
                    statement_timeout_ms=DB_STATEMENT_TIMEOUT_MS,
                )
            return pool_factory(
                db_url,
                minconn=DB_POOL_MINCONN,
                maxconn=DB_POOL_MAXCONN,
                statement_timeout_ms=DB_STATEMENT_TIMEOUT_MS,
            )
        except TypeError:
            try:
                return pool_factory(
                    db_url,
                    minconn=DB_POOL_MINCONN,
                    maxconn=DB_POOL_MAXCONN,
                    options=f"-c statement_timeout={DB_STATEMENT_TIMEOUT_MS}",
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
    stack: list[BaseException] = [exc]
    while stack:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, (psycopg2.OperationalError, psycopg2.InterfaceError)):
            return True
        stack.extend(
            nxt
            for nxt in (current.__cause__, current.__context__, getattr(current, "orig", None))
            if isinstance(nxt, BaseException) and id(nxt) not in seen
        )
    return False


def _is_conn_closed(conn: Any) -> bool:
    closed = getattr(conn, "closed", 0)
    if isinstance(closed, (int, bool)):
        return bool(closed)
    return False


@contextmanager
def get_db_connection():
    db_pool = _resolve_hook("get_db_pool", get_db_pool, _ORIG_GET_DB_POOL)()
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
        with _resolve_hook(
            "get_db_connection", get_db_connection, _ORIG_GET_DB_CONNECTION
        )() as conn:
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


def _query_dataframe(conn, sql: str, params=None) -> pd.DataFrame:
    """Execute a read-only SQL query and return a DataFrame across psycopg2 and SQLAlchemy 2.x connections."""
    if pd.read_sql is not _ORIG_PD_READ_SQL or getattr(pd.read_sql, "__module__", "").startswith(
        "unittest.mock"
    ):
        return pd.read_sql(sql, conn, params=params)
    if (
        _db_pool_mod is not None
        and _db_pool_mod.fetch_dataframe is not _ORIG_DB_POOL_FETCH_DATAFRAME
    ):
        pool = _resolve_hook("get_db_pool", get_db_pool, _ORIG_GET_DB_POOL)()
        return _db_pool_mod.fetch_dataframe(pool, sql, params=params)
    if hasattr(conn, "cursor"):
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
            cols = [desc[0] for desc in (cur.description or [])]
        return pd.DataFrame(rows, columns=cols)
    if hasattr(conn, "exec_driver_sql"):
        result = (
            conn.exec_driver_sql(sql, params) if params is not None else conn.exec_driver_sql(sql)
        )
        try:
            rows = [tuple(row) for row in result.fetchall()]
            cols = list(result.keys())
        finally:
            close_fn = getattr(result, "close", None)
            if callable(close_fn):
                close_fn()
        return pd.DataFrame(rows, columns=cols)
    if hasattr(conn, "connection") and hasattr(conn.connection, "cursor"):
        with conn.connection.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
            cols = [desc[0] for desc in (cur.description or [])]
        return pd.DataFrame(rows, columns=cols)
    raise TypeError(f"Unsupported database connection object: {type(conn).__name__}")


# ---------------------------------------------------------
# On-Demand Census Tract Verification (tract_lookup)
# ---------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_tract_eligibility_table():
    if not HAS_TRACT_LOOKUP or tract_lookup is None:
        return None
    return tract_lookup.load_eligibility_table()


@st.cache_data(ttl=86400, show_spinner=False)
def cached_fetch_tract_geoid(lat_rounded: float, lon_rounded: float):
    if tract_lookup is not None:
        return tract_lookup.fetch_tract_geoid(lat_rounded, lon_rounded)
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
    ROUND((ST_Distance(c.geom::geography, t.geom::geography) / 1609.34)::numeric, 2)::double precision AS trans_dist_miles,
    COALESCE(catch.hubs_5mi, 0) AS hubs_5mi,
    catch.ports_5mi,
    catch.top_network_5mi,
    COALESCE(catch.hubs_10mi, 0) AS hubs_10mi,
    catch.ports_10mi,
    catch.top_network_10mi
FROM regional_candidates c
LEFT JOIN LATERAL (
    SELECT e_sub.station_name, {sub_ports_expr}, {sub_network_expr}, e_sub.geom AS geom
    FROM ev_chargers e_sub{charger_where_clause}
    ORDER BY c.geom <-> e_sub.geom
    LIMIT 1
) e ON TRUE
{catchment_join}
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


def _build_fallback_candidates_query(
    charger_columns: set[str],
    *,
    selected_networks: Sequence[str] | None = None,
    min_ports: int = 0,
) -> str:
    has_ports, has_network = _charger_column_flags(charger_columns)
    filter_sql = ""
    if callable(build_charger_filter_clauses):
        filter_sql, _ = build_charger_filter_clauses(
            charger_columns,
            selected_networks=selected_networks,
            min_ports=min_ports,
            alias="e_sub",
        )
    charger_where_clause = f"\n    WHERE {filter_sql}" if filter_sql else ""
    catchment_join = (
        build_catchment_lateral_join(
            charger_columns=charger_columns,
            selected_networks=selected_networks,
            min_ports=min_ports,
        )
        if callable(build_catchment_lateral_join)
        else """LEFT JOIN LATERAL (
    SELECT
        0::integer AS hubs_5mi,
        NULL::integer AS ports_5mi,
        NULL::text AS top_network_5mi,
        0::integer AS hubs_10mi,
        NULL::integer AS ports_10mi,
        NULL::text AS top_network_10mi
) catch ON TRUE"""
    )
    return DEFAULT_CANDIDATES_QUERY.format(
        sub_ports_col="e.nearest_charger_ports",
        sub_network_col="e.nearest_charger_network",
        sub_ports_expr="e_sub.ports AS nearest_charger_ports"
        if has_ports
        else "NULL::integer AS nearest_charger_ports",
        sub_network_expr="e_sub.ev_network AS nearest_charger_network"
        if has_network
        else "NULL::text AS nearest_charger_network",
        charger_where_clause=charger_where_clause,
        catchment_join=catchment_join,
    )


def get_voltage_color(v: float, basemap_style: str = DEFAULT_BASEMAP_STYLE) -> list[int]:
    palette = get_basemap_palette(basemap_style)
    val = float(v or 0)
    if val >= 500:
        return list(palette["voltage_high_rgba"])
    if val >= 230:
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


def _run_with_db_reconnect(query_label: str, operation: Callable[[], T]) -> T:
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            return operation()
        except Exception as exc:
            if not _is_connection_error(exc):
                raise
            last_exc = exc
            logger.warning(
                "PostGIS %s query connection error on attempt %s; reconnecting.",
                query_label,
                attempt + 1,
            )
            _resolve_hook("reset_db_connection", reset_db_connection, _ORIG_RESET_DB_CONNECTION)()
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
    target_chargers = (
        df[target_cols]
        .dropna(subset=["target_lon", "target_lat"])
        .drop_duplicates(subset=["target_lon", "target_lat"])
        .copy()
    )
    if target_chargers.empty:
        return chargers_df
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


def merge_simulator_target_chargers(df: pd.DataFrame, chargers_df: pd.DataFrame) -> pd.DataFrame:
    """Merge nearest target chargers from candidate sites into the active chargers DataFrame."""
    return _merge_target_chargers(df, chargers_df)


def _resolve_dataset_isos(df: pd.DataFrame, chargers_df: pd.DataFrame) -> None:
    resolve_fn = _resolve_hook("resolve_site_isos", resolve_site_isos, _ORIG_RESOLVE_SITE_ISOS)
    if (
        not df.empty
        and not {"site_iso_code", "site_iso_name"}.issubset(df.columns)
        and {"source_lon", "source_lat"}.issubset(df.columns)
    ):
        resolved_cand_isos = resolve_fn(df["source_lon"], df["source_lat"])
        df["site_iso_code"] = [code for code, _ in resolved_cand_isos]
        df["site_iso_name"] = [name for _, name in resolved_cand_isos]

    if (
        not chargers_df.empty
        and not {"site_iso_code", "site_iso_name"}.issubset(chargers_df.columns)
        and {"lon", "lat"}.issubset(chargers_df.columns)
    ):
        resolved_chg_isos = resolve_fn(chargers_df["lon"], chargers_df["lat"])
        chargers_df["site_iso_code"] = [code for code, _ in resolved_chg_isos]
        chargers_df["site_iso_name"] = [name for _, name in resolved_chg_isos]


def _execute_regional_dataset(
    polygon_geojson: str,
    candidate_cap: int = MAX_CANDIDATE_ROWS,
    charger_cap: int = MAX_CHARGER_ROWS,
    transmission_cap: int = MAX_TRANSMISSION_ROWS,
    show_transmission: bool = True,
    simplify_tolerance: float = DEFAULT_TRANSMISSION_SIMPLIFY_TOLERANCE,
    query_label: str = "regional",
    selected_networks: tuple[str, ...] = (),
    min_ports: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, bool, list[str], list[str]]:
    tolerance = max(0.0, float(simplify_tolerance))
    norm_networks = (
        normalize_selected_networks(selected_networks)
        if callable(normalize_selected_networks)
        else tuple(str(n).strip() for n in selected_networks if str(n).strip())
    )
    safe_min_ports = max(0, int(min_ports or 0))

    def _execute() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, bool, list[str], list[str]]:
        pool = _resolve_hook("get_db_pool", get_db_pool, _ORIG_GET_DB_POOL)()
        charger_cols = _resolve_hook(
            "get_ev_chargers_columns", get_ev_chargers_columns, _ORIG_GET_EV_CHARGERS_COLUMNS
        )()
        chargers_sql = _build_chargers_query(charger_cols)
        filter_params: tuple[Any, ...] = ()
        if callable(build_charger_filter_clauses):
            _, filter_params = build_charger_filter_clauses(
                charger_cols,
                selected_networks=norm_networks,
                min_ports=safe_min_ports,
            )
        fallback_sql = _build_fallback_candidates_query(
            charger_cols,
            selected_networks=norm_networks,
            min_ports=safe_min_ports,
        )
        fallback_params: tuple[Any, ...] = (
            polygon_geojson,
            candidate_cap + 1,
            *filter_params,
            *filter_params,
        )

        has_tract_query = callable(build_candidates_query)
        if has_tract_query:
            tract_sql = (
                build_candidates_query(
                    include_tracts=True,
                    charger_columns=charger_cols,
                    selected_networks=norm_networks,
                    min_ports=safe_min_ports,
                )
                .strip()
                .rstrip(";")
            )
            expected_inner_placeholders = 1 + (2 * len(filter_params))
            if tract_sql.count("%s") == expected_inner_placeholders:
                candidates_sql = f"SELECT * FROM ({tract_sql}) AS _q LIMIT %s;"
                candidates_params: tuple[Any, ...] = (
                    build_candidates_query_params(
                        polygon_geojson,
                        candidate_limit=candidate_cap + 1,
                        charger_columns=charger_cols,
                        selected_networks=norm_networks,
                        min_ports=safe_min_ports,
                    )
                    if callable(build_candidates_query_params)
                    else (polygon_geojson, *filter_params, *filter_params, candidate_cap + 1)
                )
            else:
                candidates_sql = tract_sql
                candidates_params = (polygon_geojson, *filter_params, *filter_params)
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

        exec_regional = _resolve_hook(
            "execute_regional_queries",
            execute_regional_queries,
            _ORIG_EXECUTE_REGIONAL_QUERIES,
        )
        if not callable(exec_regional):
            raise RuntimeError("db_pool.execute_regional_queries is unavailable")

        query_kwargs = {
            "pool": pool,
            "candidates_query": candidates_sql,
            "chargers_query": chargers_sql,
            "transmission_query": TRANSMISSION_QUERY,
            "polygon_str": polygon_geojson,
            "show_transmission": show_transmission,
            "candidates_params": candidates_params,
            "chargers_params": (polygon_geojson, charger_cap + 1),
            "transmission_params": (polygon_geojson, tolerance, transmission_cap + 1),
            "fallback_candidates_query": active_fallback_sql,
            "fallback_candidates_params": fallback_params,
            "transmission_parser": _parse_transmission,
            "charger_merger": _merge_chargers,
            "query_metadata": query_metadata,
        }
        if exec_regional is execute_regional_queries:
            df, chargers_df, trans_df = execute_regional_queries(**query_kwargs)
        else:
            df, chargers_df, trans_df = exec_regional(**query_kwargs)

        site_truncated: list[str] = []
        if len(df) > candidate_cap:
            site_truncated.append(f"candidate sites (capped at {candidate_cap:,})")
            df = df.iloc[:candidate_cap].copy()
        site_truncated.extend(charger_truncated)

        tract_table_available = (
            bool(query_metadata.get("tract_table_available", True)) if has_tract_query else False
        )

        _resolve_dataset_isos(df, chargers_df)
        return df, chargers_df, trans_df, tract_table_available, site_truncated, trans_truncated

    return _run_with_db_reconnect(query_label, _execute)


@st.cache_data(ttl=SPATIAL_CACHE_TTL, max_entries=SPATIAL_CACHE_MAX_ENTRIES, show_spinner=False)
def fetch_regional_dataset(
    polygon_geojson: str,
    candidate_cap: int = MAX_CANDIDATE_ROWS,
    charger_cap: int = MAX_CHARGER_ROWS,
    transmission_cap: int = MAX_TRANSMISSION_ROWS,
    show_transmission: bool = True,
    simplify_tolerance: float = DEFAULT_TRANSMISSION_SIMPLIFY_TOLERANCE,
    selected_networks: tuple[str, ...] = (),
    min_ports: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, bool, list[str], list[str]]:
    return _execute_regional_dataset(
        polygon_geojson=polygon_geojson,
        candidate_cap=candidate_cap,
        charger_cap=charger_cap,
        transmission_cap=transmission_cap,
        show_transmission=show_transmission,
        simplify_tolerance=simplify_tolerance,
        query_label="regional",
        selected_networks=selected_networks,
        min_ports=min_ports,
    )


@st.cache_data(ttl=SPATIAL_CACHE_TTL, max_entries=SPATIAL_CACHE_MAX_ENTRIES, show_spinner=False)
def fetch_iso_full_dataset(
    polygon_geojson: str,
    candidate_cap: int = MAX_CANDIDATE_ROWS,
    charger_cap: int = MAX_CHARGER_ROWS,
    selected_networks: tuple[str, ...] = (),
    min_ports: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, bool, list[str]]:
    df, chargers_df, _, tract_table_available, site_truncated, _ = _execute_regional_dataset(
        polygon_geojson=polygon_geojson,
        candidate_cap=candidate_cap,
        charger_cap=charger_cap,
        show_transmission=False,
        query_label="site",
        selected_networks=selected_networks,
        min_ports=min_ports,
    )
    return df, chargers_df, tract_table_available, site_truncated


OFFLINE_UNAVAILABLE_LABEL = "Unavailable offline"

# Approximate (lat, lon) centroids for all 50 U.S. states + DC used only as a
# lightweight local fallback when PostGIS / Census Geocoder is unavailable offline.
_US_STATE_CENTROIDS: tuple[tuple[str, float, float], ...] = (
    ("AL", 32.8067, -86.7911),
    ("AK", 61.3707, -152.4044),
    ("AZ", 33.7298, -111.4312),
    ("AR", 34.9697, -92.3731),
    ("CA", 36.1162, -119.6816),
    ("CO", 39.0598, -105.3111),
    ("CT", 41.5978, -72.7554),
    ("DE", 39.3185, -75.5071),
    ("DC", 38.8974, -77.0365),
    ("FL", 27.7663, -81.6868),
    ("GA", 33.0406, -83.6431),
    ("HI", 21.0943, -157.4983),
    ("ID", 44.2405, -114.4788),
    ("IL", 40.3495, -88.9861),
    ("IN", 39.8494, -86.2583),
    ("IA", 42.0115, -93.2105),
    ("KS", 38.5266, -96.7265),
    ("KY", 37.6681, -84.6701),
    ("LA", 31.1695, -91.8678),
    ("ME", 44.6939, -69.3819),
    ("MD", 39.0639, -76.8021),
    ("MA", 42.2302, -71.5301),
    ("MI", 43.3266, -84.5361),
    ("MN", 45.6945, -93.9002),
    ("MS", 32.7416, -89.6787),
    ("MO", 38.4561, -92.2884),
    ("MT", 46.9219, -110.4544),
    ("NE", 41.1254, -98.2681),
    ("NV", 38.3135, -117.0554),
    ("NH", 43.4525, -71.5639),
    ("NJ", 40.2989, -74.5210),
    ("NM", 34.8405, -106.2485),
    ("NY", 42.1657, -74.9481),
    ("NC", 35.6301, -79.8064),
    ("ND", 47.5289, -99.7840),
    ("OH", 40.3888, -82.7649),
    ("OK", 35.5653, -96.9289),
    ("OR", 44.5720, -122.0709),
    ("PA", 40.5908, -77.2098),
    ("RI", 41.6809, -71.5118),
    ("SC", 33.8569, -80.9450),
    ("SD", 44.2998, -99.4388),
    ("TN", 35.7478, -86.6923),
    ("TX", 31.0545, -97.5635),
    ("UT", 40.1500, -111.8624),
    ("VT", 44.0459, -72.7107),
    ("VA", 37.7693, -78.1700),
    ("WA", 47.4009, -121.4905),
    ("WV", 38.4912, -80.9545),
    ("WI", 44.2685, -89.6165),
    ("WY", 42.7559, -107.3025),
)


def _estimate_state_abbr_offline(lat: float, lon: float) -> str:
    """Resolve approximate 2-letter U.S. state code from coordinates without network/DB."""
    if not (np.isfinite(lat) and np.isfinite(lon)):
        return ""
    best_state = ""
    best_dist_sq = float("inf")
    cos_lat = float(np.cos(np.radians(lat)))
    for state_abbr, st_lat, st_lon in _US_STATE_CENTROIDS:
        d_lat = lat - st_lat
        d_lon = (lon - st_lon) * cos_lat
        dist_sq = d_lat * d_lat + d_lon * d_lon
        if dist_sq < best_dist_sq:
            best_dist_sq = dist_sq
            best_state = state_abbr
    return best_state


def enrich_custom_sites_offline(
    points_json: str,
    candidate_cap: int = MAX_CUSTOM_UPLOAD_SITES,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, bool, list[str], list[str]]:
    """Score custom candidate sites strictly in memory using bundled local federal datasets.

    Uses ``data/tract_eligibility.csv.gz``, ``data/county_cost_indices.csv.gz``, and
    ``data/state_commercial_rates.json`` without invoking ``get_db_pool()``.
    Never fabricates PostGIS-only fields (transmission line distance or nearest EV charger).
    """
    from grid_domain import federal_benchmarks as _fb

    safe_candidate_cap = max(1, min(int(candidate_cap), MAX_CUSTOM_UPLOAD_SITES))
    try:
        raw_points = json.loads(points_json) if points_json else []
    except (json.JSONDecodeError, TypeError, ValueError):
        raw_points = []
    if not isinstance(raw_points, list):
        raw_points = []

    truncated: list[str] = []
    if len(raw_points) > safe_candidate_cap:
        truncated.append(f"candidate sites (capped at {safe_candidate_cap:,})")
        raw_points = raw_points[:safe_candidate_cap]

    if not raw_points:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), False, truncated, []

    county_map, state_rates, _meta = _fb.load_local_federal_artifacts()
    eligibility_table = get_tract_eligibility_table() if HAS_TRACT_LOOKUP else {}

    # Compute state-level median electrical wage ratio from bundled county_cost_indices.csv.gz
    state_wage_ratios: dict[str, list[float]] = {}
    for county_row in county_map.values():
        st_code = str(county_row.get("state_abbr") or "").strip().upper()
        ratio_val = _safe_float(county_row.get("electrical_wage_ratio"), float("nan"))
        if st_code and np.isfinite(ratio_val) and ratio_val > 0:
            state_wage_ratios.setdefault(st_code, []).append(ratio_val)
    state_median_wage_ratio: dict[str, float] = {
        st_code: round(float(np.median(vals)), 4)
        for st_code, vals in state_wage_ratios.items()
        if vals
    }

    records: list[dict[str, Any]] = []
    any_tract_verified = False

    for idx, pt in enumerate(raw_points, start=1):
        if not isinstance(pt, dict):
            continue
        lat = _safe_float(pt.get("lat", pt.get("source_lat")), float("nan"))
        lon = _safe_float(pt.get("lon", pt.get("source_lon")), float("nan"))
        if not (np.isfinite(lat) and np.isfinite(lon)):
            continue
        site_name = normalize_text_field(pt.get("site_name"), f"Custom Site #{idx}")

        raw_tract = str(pt.get("tract_geoid") or pt.get("geoid") or "").strip()
        tract_digits = "".join(ch for ch in raw_tract if ch.isdigit())
        tract_geoid = tract_digits.zfill(11) if len(tract_digits) == 11 else None

        raw_county = str(pt.get("county_fips") or "").strip()
        county_digits = "".join(ch for ch in raw_county if ch.isdigit())
        county_fips = (
            county_digits.zfill(5)
            if len(county_digits) == 5
            else (tract_geoid[:5] if tract_geoid else "")
        )

        raw_state = str(pt.get("state_abbr") or "").strip().upper()
        state_abbr = (
            raw_state
            if len(raw_state) == 2 and raw_state in _fb.STATE_FIPS_TO_ABBR.values()
            else (
                _fb.STATE_FIPS_TO_ABBR.get(county_fips[:2], "")
                if len(county_fips) == 5
                else _estimate_state_abbr_offline(lat, lon)
            )
        )

        # Verify against bundled data/tract_eligibility.csv.gz when tract_geoid is supplied
        tract_entry = eligibility_table.get(tract_geoid) if tract_geoid else None
        if isinstance(tract_entry, dict):
            any_tract_verified = True
            is_j40_dac = bool(tract_entry.get("is_j40_dac", False))
            is_30c_eligible = bool(tract_entry.get("is_30c_eligible", False))
            dataset_vintage = str(tract_entry.get("dataset_vintage") or "")
            j40_basis = "CEJST v1.0 DAC (Local Artifact)" if is_j40_dac else None
            section_30c_basis = (
                "IRS 30C Eligible Tract (Local Artifact)" if is_30c_eligible else None
            )
        else:
            is_j40_dac = False
            is_30c_eligible = False
            dataset_vintage = None
            j40_basis = None
            section_30c_basis = None

        # Join local county_cost_indices.csv.gz (direct county or state median benchmark)
        county_row = county_map.get(county_fips) if county_fips else None
        if isinstance(county_row, dict):
            wage_ratio = _safe_float(county_row.get("electrical_wage_ratio"), float("nan"))
            qcew_period = str(county_row.get("qcew_period") or "")
            county_name = str(county_row.get("county_name") or "")
        else:
            wage_ratio = state_median_wage_ratio.get(state_abbr, float("nan"))
            qcew_period = str(_meta.get("qcew_period") or "")
            county_name = ""

        # Join local state_commercial_rates.json
        rate_row = state_rates.get(state_abbr) if state_abbr else None
        rate_usd = (
            _safe_float(rate_row.get("price_usd_kwh"), float("nan"))
            if isinstance(rate_row, dict)
            else float("nan")
        )
        rate_period = str(rate_row.get("period") or "") if isinstance(rate_row, dict) else ""

        records.append(
            {
                "site_name": site_name,
                "source_lon": float(lon),
                "source_lat": float(lat),
                "nearest_charger": OFFLINE_UNAVAILABLE_LABEL,
                "nearest_charger_ports": None,
                "nearest_charger_network": None,
                "hubs_5mi": None,
                "ports_5mi": None,
                "top_network_5mi": None,
                "hubs_10mi": None,
                "ports_10mi": None,
                "top_network_10mi": None,
                "target_lon": float("nan"),
                "target_lat": float("nan"),
                "dist_miles": float("nan"),
                "trans_dist_miles": float("nan"),
                "tract_geoid": tract_geoid,
                "is_j40_dac": is_j40_dac,
                "j40_basis": j40_basis,
                "is_30c_eligible": is_30c_eligible,
                "section_30c_basis": section_30c_basis,
                "dataset_vintage": dataset_vintage,
                "county_fips": county_fips,
                "county_name": county_name,
                "state_abbr": state_abbr,
                "county_wage_ratio": wage_ratio,
                "qcew_period": qcew_period,
                "state_commercial_rate_usd_kwh": rate_usd,
                "state_commercial_rate_period": rate_period,
                "data_mode": "offline",
            }
        )

    df = pd.DataFrame(records)
    if not df.empty:
        _resolve_dataset_isos(df, pd.DataFrame())
    return df, pd.DataFrame(), pd.DataFrame(), any_tract_verified, truncated, []


@st.cache_data(ttl=SPATIAL_CACHE_TTL, max_entries=SPATIAL_CACHE_MAX_ENTRIES, show_spinner=False)
def fetch_custom_sites_dataset(
    points_json: str,
    polygon_geojson: str,
    candidate_cap: int = MAX_CUSTOM_UPLOAD_SITES,
    charger_cap: int = MAX_CHARGER_ROWS,
    transmission_cap: int = MAX_TRANSMISSION_ROWS,
    show_transmission: bool = False,
    simplify_tolerance: float = DEFAULT_TRANSMISSION_SIMPLIFY_TOLERANCE,
    selected_networks: tuple[str, ...] = (),
    min_ports: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, bool, list[str], list[str]]:
    """Enrich uploaded custom points via PostGIS CTE or local federal datasets when offline."""
    safe_candidate_cap = max(1, min(int(candidate_cap), MAX_CUSTOM_UPLOAD_SITES))
    tolerance = max(0.0, float(simplify_tolerance))
    norm_networks = (
        normalize_selected_networks(selected_networks)
        if callable(normalize_selected_networks)
        else tuple(str(n).strip() for n in selected_networks if str(n).strip())
    )
    safe_min_ports = max(0, int(min_ports or 0))

    pool_hook = _resolve_hook("get_db_pool", get_db_pool, _ORIG_GET_DB_POOL)
    if pool_hook is _ORIG_GET_DB_POOL:
        db_url = _resolve_hook("_get_secret", _get_secret, _ORIG_GET_SECRET)("DATABASE_URL")
        if not db_url:
            return enrich_custom_sites_offline(points_json, candidate_cap=safe_candidate_cap)

    def _execute() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, bool, list[str], list[str]]:
        if not callable(build_custom_sites_query):
            raise RuntimeError("Custom sites PostGIS query builder is unavailable.")
        exec_regional = _resolve_hook(
            "execute_regional_queries",
            execute_regional_queries,
            _ORIG_EXECUTE_REGIONAL_QUERIES,
        )
        if not callable(exec_regional):
            raise RuntimeError("db_pool.execute_regional_queries is unavailable")

        pool = pool_hook()
        charger_cols = _resolve_hook(
            "get_ev_chargers_columns", get_ev_chargers_columns, _ORIG_GET_EV_CHARGERS_COLUMNS
        )()
        chargers_sql = _build_chargers_query(charger_cols)
        custom_sql = build_custom_sites_query(
            include_tracts=True,
            charger_columns=charger_cols,
            selected_networks=norm_networks,
            min_ports=safe_min_ports,
        )
        fallback_sql = build_custom_sites_query(
            include_tracts=False,
            charger_columns=charger_cols,
            selected_networks=norm_networks,
            min_ports=safe_min_ports,
        )
        custom_params = (
            build_custom_sites_query_params(
                points_json,
                safe_candidate_cap,
                charger_columns=charger_cols,
                selected_networks=norm_networks,
                min_ports=safe_min_ports,
            )
            if callable(build_custom_sites_query_params)
            else (points_json, safe_candidate_cap)
        )
        truncated: list[str] = []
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
            _truncated: list[str] = truncated,
        ) -> pd.DataFrame:
            if len(raw_chargers_df) > charger_cap:
                _truncated.append(f"EV chargers (capped at {charger_cap:,})")
                bounded_chargers = raw_chargers_df.iloc[:charger_cap].copy()
            else:
                bounded_chargers = raw_chargers_df
            return merge_simulator_target_chargers(raw_df, bounded_chargers)

        df, chargers_df, trans_df = exec_regional(
            pool=pool,
            candidates_query=custom_sql,
            chargers_query=chargers_sql,
            transmission_query=TRANSMISSION_QUERY,
            polygon_str=polygon_geojson,
            show_transmission=show_transmission,
            candidates_params=custom_params,
            chargers_params=(polygon_geojson, charger_cap + 1),
            transmission_params=(polygon_geojson, tolerance, transmission_cap + 1),
            fallback_candidates_query=fallback_sql,
            fallback_candidates_params=custom_params,
            transmission_parser=_parse_transmission,
            charger_merger=_merge_chargers,
            query_metadata=query_metadata,
        )
        tract_table_available = bool(query_metadata.get("tract_table_available", True))
        return df, chargers_df, trans_df, tract_table_available, truncated, trans_truncated

    return _run_with_db_reconnect("custom-site", _execute)


@st.cache_data(ttl=SPATIAL_CACHE_TTL, max_entries=SPATIAL_CACHE_MAX_ENTRIES, show_spinner=False)
def fetch_transmission_lines(
    polygon_geojson: str,
    transmission_cap: int = MAX_TRANSMISSION_ROWS,
    simplify_tolerance: float = DEFAULT_TRANSMISSION_SIMPLIFY_TOLERANCE,
) -> tuple[pd.DataFrame, list[str]]:
    tolerance = max(0.0, float(simplify_tolerance))

    def _execute() -> tuple[pd.DataFrame, list[str]]:
        with _resolve_hook(
            "get_db_connection", get_db_connection, _ORIG_GET_DB_CONNECTION
        )() as conn:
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


@st.cache_resource(show_spinner=False)
def get_eia_telemetry_manager() -> EIATelemetryManager:
    """Return the process-scoped background EIA-930 telemetry manager."""
    return EIATelemetryManager(
        ttl_seconds=float(EIA_CACHE_TTL_SECONDS),
        max_workers=DEFAULT_EIA_MAX_WORKERS,
    )


def probe_eia_endpoint(
    respondent: str,
    timeout: float | tuple[float, float] = EIA_BACKGROUND_TIMEOUT,
    *,
    retries: int = EIA_BACKGROUND_MAX_RETRIES,
    backoffs: tuple[float, ...] = EIA_BACKGROUND_BACKOFFS,
    total_budget: float | None = DEFAULT_EIA_TOTAL_BUDGET_SECONDS,
) -> dict[str, Any]:
    eia_key, key_source = _get_secret_with_source("EIA_API_KEY")
    return probe_eia_region_load(
        respondent,
        eia_key,
        key_source=key_source,
        session=_get_eia_http_session(),
        timeout=timeout,
        retries=retries,
        backoffs=backoffs,
        total_budget=total_budget,
    )


def _clear_eia_cache() -> None:
    get_eia_telemetry_manager().invalidate_all()


def _fetch_eia_cached(respondent: str) -> tuple[float, bool, str]:
    """Compatibility wrapper reading non-blocking EIA-930 snapshots."""
    return fetch_real_time_grid_load(respondent)


_fetch_eia_cached.clear = _clear_eia_cache  # type: ignore[attr-defined]


def fetch_real_time_grid_load_reading(respondent: str) -> EIATelemetryReading:
    """Return a typed in-memory EIA-930 reading immediately and refresh in background."""
    probe_fn = _resolve_hook("probe_eia_endpoint", probe_eia_endpoint, _ORIG_PROBE_EIA_ENDPOINT)
    return get_eia_telemetry_manager().get_load_reading(respondent, probe_fn=probe_fn)


def fetch_real_time_grid_load(respondent: str) -> tuple[float, bool, str]:
    """Return the latest in-memory EIA-930 snapshot immediately and refresh in background."""
    return fetch_real_time_grid_load_reading(respondent).as_tuple()


fetch_real_time_grid_load._is_nonblocking_snapshot_reader = True  # type: ignore[attr-defined]


def get_eia_diagnostics(respondent: str) -> dict[str, Any]:
    """Return stored EIA-930 diagnostic metadata without triggering network I/O."""
    return get_eia_telemetry_manager().get_diagnostics(respondent)


def run_eia_diagnostic_probe(respondent: str) -> dict[str, Any]:
    """Execute an explicit on-demand EIA-930 diagnostic probe and persist its metadata."""
    probe_fn = _resolve_hook("probe_eia_endpoint", probe_eia_endpoint, _ORIG_PROBE_EIA_ENDPOINT)
    return get_eia_telemetry_manager().run_diagnostic_probe(respondent, probe_fn=probe_fn)


def format_load_display(
    load_pct: float,
    is_live: bool,
    iso_code: str,
    source: str = "",
    freshness: TelemetryFreshness | None = None,
) -> str:
    if is_unmapped_iso(iso_code):
        return f"{load_pct:.1f}% (Baseline — Unmapped Balancing Authority)"
    resolved = infer_telemetry_freshness(is_live, source, freshness)
    if resolved == TELEMETRY_FRESHNESS_LIVE:
        return f"{load_pct:.1f}% (Live EIA-930)"
    if resolved == TELEMETRY_FRESHNESS_STALE:
        return f"{load_pct:.1f}% (Stale EIA-930)"
    if resolved == TELEMETRY_FRESHNESS_REFRESHING:
        return f"{load_pct:.1f}% (Refreshing EIA-930)"
    return f"{load_pct:.1f}% (Baseline Fallback)"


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
        _resolve_isos = _resolve_hook(
            "resolve_site_isos", resolve_site_isos, _ORIG_RESOLVE_SITE_ISOS
        )
        resolved_isos = (
            _resolve_isos(enriched["source_lon"], enriched["source_lat"])
            if _resolve_isos is not resolve_site_isos
            else resolve_site_isos(enriched["source_lon"], enriched["source_lat"])
        )
        enriched["site_iso_code"] = [code for code, _ in resolved_isos]
        enriched["site_iso_name"] = [name for _, name in resolved_isos]

    iso_loads = fetch_loads_for_iso_codes(enriched["site_iso_code"].tolist(), load_fetcher)

    load_pct_by_iso = {code: vals[0] for code, vals in iso_loads.items()}
    load_live_by_iso = {code: vals[1] for code, vals in iso_loads.items()}
    load_source_by_iso = {code: vals[2] for code, vals in iso_loads.items()}
    load_freshness_by_iso = {
        code: infer_telemetry_freshness(vals[1], vals[2]) for code, vals in iso_loads.items()
    }
    load_display_by_iso = {
        code: format_load_display(vals[0], vals[1], code, vals[2])
        for code, vals in iso_loads.items()
    }

    enriched["site_region_load"] = enriched["site_iso_code"].map(load_pct_by_iso)
    enriched["site_load_is_live"] = enriched["site_iso_code"].map(load_live_by_iso)
    enriched["site_load_source"] = enriched["site_iso_code"].map(load_source_by_iso)
    enriched["site_load_freshness"] = enriched["site_iso_code"].map(load_freshness_by_iso)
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

    if "nearest_charger_network" in enriched.columns:
        enriched["nearest_charger_network"] = enriched["nearest_charger_network"].map(
            lambda v: normalize_text_field(v, "Unspecified Network")
        )
    else:
        enriched["nearest_charger_network"] = "Unspecified Network"

    if "nearest_charger_ports" not in enriched.columns:
        enriched["nearest_charger_ports"] = None
    enriched["nearest_charger_ports_display"] = enriched["nearest_charger_ports"].map(
        lambda v: (
            "Ports Unreported"
            if format_ports_display(v) == "Unknown"
            else (
                "1 port" if format_ports_display(v) == "1" else f"{format_ports_display(v)} ports"
            )
        )
    )

    for net_col in ("top_network_5mi", "top_network_10mi"):
        if net_col in enriched.columns:
            enriched[net_col] = enriched[net_col].map(
                lambda v: normalize_text_field(v, "") if pd.notna(v) else None
            )

    if "data_mode" in enriched.columns and (enriched["data_mode"] == "offline").any():
        offline_mask = enriched["data_mode"] == "offline"
        if "dist_miles_str" in enriched.columns:
            enriched.loc[offline_mask, "dist_miles_str"] = OFFLINE_UNAVAILABLE_LABEL
        if "trans_dist_miles_str" in enriched.columns:
            enriched.loc[offline_mask, "trans_dist_miles_str"] = OFFLINE_UNAVAILABLE_LABEL
        if "nearest_charger" in enriched.columns:
            enriched.loc[offline_mask, "nearest_charger"] = OFFLINE_UNAVAILABLE_LABEL
        if not is_stress_mode:
            enriched.loc[offline_mask, "elevation"] = 450.0
            enriched.loc[offline_mask, "status"] = "Offline Mode (PostGIS proximity unavailable)"
            enriched.loc[offline_mask, "insight"] = (
                "Scored with local federal datasets (tract eligibility, county cost indices, "
                "state commercial rates); EV charger & transmission distances unavailable offline."
            )
        else:
            enriched.loc[offline_mask, "insight"] = (
                "Regional grid load baseline only; transmission line distance unavailable offline."
            )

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
        _resolve_isos = _resolve_hook(
            "resolve_site_isos", resolve_site_isos, _ORIG_RESOLVE_SITE_ISOS
        )
        resolved_isos = (
            _resolve_isos(out["lon"], out["lat"])
            if _resolve_isos is not resolve_site_isos
            else resolve_site_isos(out["lon"], out["lat"])
        )
        out["site_iso_code"] = [code for code, _ in resolved_isos]
        out["site_iso_name"] = [name for _, name in resolved_isos]

    missing_codes = [c for c in out["site_iso_code"].unique() if c not in iso_loads]
    if missing_codes:
        iso_loads.update(fetch_loads_for_iso_codes(missing_codes, load_fetcher))

    load_pct_by_iso = {code: vals[0] for code, vals in iso_loads.items()}
    load_live_by_iso = {code: vals[1] for code, vals in iso_loads.items()}
    load_source_by_iso = {code: vals[2] for code, vals in iso_loads.items()}
    load_freshness_by_iso = {
        code: infer_telemetry_freshness(vals[1], vals[2]) for code, vals in iso_loads.items()
    }
    load_display_by_iso = {
        code: format_load_display(vals[0], vals[1], code, vals[2])
        for code, vals in iso_loads.items()
    }

    out["site_region_load"] = out["site_iso_code"].map(load_pct_by_iso)
    out["site_load_is_live"] = out["site_iso_code"].map(load_live_by_iso)
    out["site_load_source"] = out["site_iso_code"].map(load_source_by_iso)
    out["site_load_freshness"] = out["site_iso_code"].map(load_freshness_by_iso)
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


def extract_available_ev_networks(chargers_df: pd.DataFrame | None) -> tuple[list[str], bool]:
    """Return sorted normalized ``ev_network`` values and whether real network metadata exists."""
    if chargers_df is None or chargers_df.empty or "ev_network" not in chargers_df.columns:
        return [], False
    normalized = [
        normalize_text_field(v, "Unspecified Network") for v in chargers_df["ev_network"].tolist()
    ]
    real_networks = sorted({n for n in normalized if n != "Unspecified Network"})
    if not real_networks:
        return [], False
    return real_networks, True


def filter_active_chargers(
    chargers_df: pd.DataFrame | None,
    *,
    selected_networks: Sequence[str] = (),
    min_ports: int = 0,
) -> pd.DataFrame:
    """Filter active EV charging hubs by normalized ``ev_network`` and minimum port count."""
    if chargers_df is None or chargers_df.empty:
        return pd.DataFrame() if chargers_df is None else chargers_df.copy()

    networks = (
        normalize_selected_networks(selected_networks)
        if callable(normalize_selected_networks)
        else tuple(str(n).strip() for n in selected_networks if str(n).strip())
    )
    safe_min_ports = max(0, int(min_ports or 0))
    if not networks and safe_min_ports <= 0:
        return chargers_df.copy()

    mask = pd.Series(True, index=chargers_df.index, dtype=bool)
    if networks:
        allowed = {n.lower() for n in networks}
        if "ev_network" in chargers_df.columns:
            net_series = chargers_df["ev_network"].map(
                lambda v: normalize_text_field(v, "Unspecified Network").lower()
            )
            mask &= net_series.isin(allowed)
        else:
            mask &= "unspecified network" in allowed

    if safe_min_ports > 0:
        if "ports" in chargers_df.columns:
            ports_num = pd.to_numeric(chargers_df["ports"], errors="coerce")
            mask &= ports_num.notna() & (ports_num >= safe_min_ports)
        else:
            mask &= False

    return chargers_df.loc[mask].copy()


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
        resolved_cand = _resolve_hook(
            "resolve_site_isos", resolve_site_isos, _ORIG_RESOLVE_SITE_ISOS
        )(cand_out["source_lon"], cand_out["source_lat"])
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
        resolved_chg = _resolve_hook(
            "resolve_site_isos", resolve_site_isos, _ORIG_RESOLVE_SITE_ISOS
        )(chg_out["lon"], chg_out["lat"])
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

    return _resolve_hook(
        "enrich_candidate_sites", enrich_candidate_sites, _ORIG_ENRICH_CANDIDATE_SITES
    )(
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

    return _resolve_hook(
        "enrich_active_chargers", enrich_active_chargers, _ORIG_ENRICH_ACTIVE_CHARGERS
    )(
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
    return _resolve_hook(
        "compute_suitability_scores", compute_suitability_scores, _ORIG_COMPUTE_SUITABILITY_SCORES
    )(_df, _weights)


_ORIG_GET_SECRET = _get_secret
_ORIG_CREATE_CONNECTION_POOL = create_connection_pool
_ORIG_EXECUTE_REGIONAL_QUERIES = execute_regional_queries
_ORIG_GET_DB_POOL = get_db_pool
_ORIG_GET_DB_CONNECTION = get_db_connection
_ORIG_GET_EV_CHARGERS_COLUMNS = get_ev_chargers_columns
_ORIG_RESET_DB_CONNECTION = reset_db_connection
_ORIG_PROBE_EIA_ENDPOINT = probe_eia_endpoint
_ORIG_RESOLVE_SITE_ISOS = resolve_site_isos
_ORIG_ENRICH_CANDIDATE_SITES = enrich_candidate_sites
_ORIG_ENRICH_ACTIVE_CHARGERS = enrich_active_chargers
_ORIG_COMPUTE_SUITABILITY_SCORES = compute_suitability_scores
