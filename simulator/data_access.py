"""Data access, PostGIS spatial queries, EIA-930 telemetry, and site enrichment."""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import time
import warnings
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from typing import Any, Generic, TypeVar

import numpy as np
import pandas as pd
import psycopg2
import psycopg2.pool
import requests
import streamlit as st
from shapely.geometry import MultiPolygon, Polygon, shape
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.pool import NullPool

from db_pool import (
    DB_POOL_MAXCONN,
    DB_POOL_MINCONN,
    create_connection_pool,
    db_connection,
    parse_transmission_rows,
)
from grid_domain import (
    ARC_TARGET_RGBA,
    BASELINE_REGION_LOAD_PCT,
    DEFAULT_EIA_MAX_WORKERS,
    EIA_CACHE_TTL_SECONDS,
    HUB_CORE_RGBA,
    HUB_HALO_RGBA,
    ISO_FOOTPRINTS,
    KPI_CRITICAL_STRESS_SITES,
    KPI_EV_DESERT_SITES,
    classify_distance_tier,
    classify_stress_tier,
    compute_grid_stress,
    create_eia_http_session,
    fetch_loads_for_iso_codes,
    format_distance,
    format_stress_index,
    get_voltage_color,
    get_voltage_width,
    is_unmapped_iso,
    resolve_site_isos,
    round_distance_columns,
)
from tract_eligibility import (
    DEFAULT_VINTAGE,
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

logger = logging.getLogger(__name__)
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stderr)
    _handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)

warnings.filterwarnings(
    "ignore",
    message="pandas only supports SQLAlchemy connectable",
    category=UserWarning,
)

TRACT_METADATA = load_tract_metadata()
DATASET_VINTAGE = TRACT_METADATA.get("dataset_vintage", DEFAULT_VINTAGE)

DB_STATEMENT_TIMEOUT_MS = 15000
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
SPATIAL_CACHE_TTL = 3600
SPATIAL_CACHE_MAX_ENTRIES = 32

CONUS_BOUNDS = (-125.5, 24.0, -66.5, 49.5)
MAX_CUSTOM_POLYGON_VERTICES = 500
MAX_CUSTOM_POLYGON_AREA_DEG2 = max(
    (b[2] - b[0]) * (b[3] - b[1]) for b in (info["bounds"] for info in ISO_FOOTPRINTS.values())
)

ISO_COMMERCIAL_RATE_PRESETS: dict[str, float] = {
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

NOMINATIM_SEARCH_URL = "https://nominatim.openstreetmap.org/search"
NOMINATIM_HEADERS = {"User-Agent": "NationalEVGridSimulator/1.0"}
STREET_ADDRESS_TYPES = {
    "house",
    "building",
    "residential",
    "apartments",
    "commercial",
    "retail",
    "industrial",
    "road",
    "street",
    "avenue",
    "highway",
    "yes",
    "amenity",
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

GENERIC_DB_ERROR_MESSAGE = "Unable to load spatial grid data right now. Please try again later."

CANDIDATES_QUERY = """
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
    e.ports AS nearest_charger_ports,
    e.ev_network AS nearest_charger_network,
    ST_X(e.geom) AS target_lon,
    ST_Y(e.geom) AS target_lat,
    ROUND((ST_Distance(c.geom::geography, e.geom::geography) / 1609.34)::numeric, 2)::double precision AS dist_miles,
    ROUND((ST_Distance(c.geom::geography, t.geom::geography) / 1609.34)::numeric, 2)::double precision AS trans_dist_miles
FROM regional_candidates c
CROSS JOIN LATERAL (
    SELECT e_sub.station_name, e_sub.ports, e_sub.ev_network, e_sub.geom AS geom
    FROM ev_chargers e_sub
    ORDER BY c.geom <-> e_sub.geom
    LIMIT 1
) e
CROSS JOIN LATERAL (
    SELECT t_sub.geometry AS geom
    FROM transmission_lines t_sub
    ORDER BY c.geom <-> t_sub.geometry
    LIMIT 1
) t
LIMIT %s;
"""

CHARGERS_QUERY = """
WITH input_poly AS (
    SELECT ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326) AS geom
)
SELECT
    ev_chargers.station_name,
    ev_chargers.ports,
    ev_chargers.ev_network,
    ST_X(ev_chargers.geom) AS lon,
    ST_Y(ev_chargers.geom) AS lat
FROM ev_chargers, input_poly
WHERE ST_Intersects(ev_chargers.geom, input_poly.geom)
LIMIT %s;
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
    except (KeyError, AttributeError, FileNotFoundError, RuntimeError):
        pass
    env_val = os.environ.get(key)
    if env_val is not None and env_val.strip():
        return env_val.strip(), "os.environ"
    return default, "missing"


def _get_secret(key: str, default: str | None = None) -> str | None:
    """Read Streamlit secrets or environment variables safely when secrets.toml is absent."""
    val, _ = _get_secret_with_source(key, default=default)
    return val


def _redact_api_error(text: str, secret: str) -> str:
    """Redact API secret tokens from error messages and cap message length."""
    redacted = text or ""
    if secret:
        redacted = redacted.replace(secret, "[REDACTED]")
    return redacted[:240]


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


def format_miles(value) -> str:
    """Format a distance in miles cleanly to 2 decimal places."""
    if value is None or pd.isna(value):
        return "N/A"
    try:
        num = float(value)
        if not np.isfinite(num):
            return "N/A"
        return f"{num:.2f}"
    except (TypeError, ValueError):
        return "N/A"


def normalize_text_field(value, default: str = "Unknown") -> str:
    """Normalize nullable text fields to a clean display string."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return default
    text = str(value).strip()
    return text if text else default


def normalize_ports_field(value, default: str = "Unknown") -> str:
    """Format charger port counts cleanly, returning default when unavailable."""
    if value is None or pd.isna(value):
        return default
    if isinstance(value, str) and not value.strip():
        return default
    try:
        num = float(value)
        if np.isnan(num) or num <= 0:
            return default
        return str(int(num))
    except (TypeError, ValueError):
        return str(value)


def format_ports_display(ports_val) -> str:
    """Format charger port counts honestly, returning 'Unknown' when unavailable."""
    return normalize_ports_field(ports_val, default="Unknown")


def get_iso_for_point(lon: float, lat: float) -> list[tuple[str, str]]:
    """Return balancing authorities whose bounding box contains (lon, lat)."""
    governing = []
    for data in ISO_FOOTPRINTS.values():
        minx, miny, maxx, maxy = data["bounds"]
        if minx <= lon <= maxx and miny <= lat <= maxy:
            governing.append((data["code"], data["name"]))
    if not governing:
        return [("MISO", "MISO (Midwest ISO)")]
    return governing


def _validate_geojson_coordinates(geom_dict: dict, max_vertices: int):
    """Validate GeoJSON Polygon/MultiPolygon coordinate structure, finiteness, and vertex count."""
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


def validate_custom_polygon(geom_dict: dict):
    """Validate a user-drawn GeoJSON geometry before dispatching spatial queries."""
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
    except (TypeError, ValueError, KeyError, AttributeError):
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
    """Return a deterministic canonical GeoJSON string for a Shapely geometry."""
    normalized = polygon.normalize() if hasattr(polygon, "normalize") else polygon
    return json.dumps(normalized.__geo_interface__, sort_keys=True, separators=(",", ":"))


@st.cache_resource(show_spinner=False)
def get_db_pool() -> psycopg2.pool.ThreadedConnectionPool:
    """Create and cache a bounded psycopg2 ThreadedConnectionPool."""
    db_url = _get_secret("DATABASE_URL")
    if not db_url or "YOUR_" in db_url or "USER:PASSWORD" in db_url:
        raise RuntimeError("MISSING_DATABASE_URL")
    return create_connection_pool(
        dsn=db_url,
        minconn=DB_POOL_MINCONN,
        maxconn=DB_POOL_MAXCONN,
        options=f"-c statement_timeout={DB_STATEMENT_TIMEOUT_MS}",
    )


@st.cache_resource(show_spinner=False)
def get_sqlalchemy_engine() -> Engine:
    """Create and cache a SQLAlchemy engine for PostgreSQL connections."""
    db_url = _get_secret("DATABASE_URL")
    if not db_url or "YOUR_" in db_url or "USER:PASSWORD" in db_url:
        raise RuntimeError("MISSING_DATABASE_URL")
    sqlalchemy_url = (
        "postgresql+psycopg2://" + db_url.split("://", 1)[1]
        if db_url.startswith("postgresql://")
        else db_url
    )
    return create_engine(sqlalchemy_url, poolclass=NullPool, future=True)


def reset_db_connection() -> None:
    """Clear cached database resources so subsequent queries reconnect cleanly."""
    if hasattr(get_db_pool, "clear"):
        get_db_pool.clear()
    if hasattr(get_sqlalchemy_engine, "clear"):
        get_sqlalchemy_engine.clear()


def _is_connection_error(exc: BaseException) -> bool:
    """Return True if exc or its cause/context is a psycopg2 connection error."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, (psycopg2.OperationalError, psycopg2.InterfaceError)):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


@contextmanager
def get_db_connection():
    """Yield a pooled psycopg2 connection with automatic cleanup and timeout guard."""
    pool = get_db_pool()
    with db_connection(pool) as conn:
        try:
            yield conn
        except Exception as exc:
            if _is_connection_error(exc) and not isinstance(
                exc, (psycopg2.OperationalError, psycopg2.InterfaceError)
            ):
                try:
                    conn.close()
                except (psycopg2.Error, OSError):
                    pass
            elif not _is_connection_error(exc) and getattr(conn, "autocommit", False):
                closed = getattr(conn, "closed", 0)
                if not isinstance(closed, int) or closed == 0:
                    try:
                        conn.rollback()
                    except (psycopg2.Error, OSError):
                        try:
                            conn.close()
                        except (psycopg2.Error, OSError):
                            pass
            raise


def _apply_statement_timeout(conn) -> None:
    """Set a bounded statement timeout on the active connection when supported."""
    try:
        with conn.cursor() as cur:
            cur.execute("SET statement_timeout = %s;", (DB_STATEMENT_TIMEOUT_MS,))
    except (psycopg2.Error, AttributeError, TypeError):
        pass


def _merge_target_chargers(df: pd.DataFrame, chargers_df: pd.DataFrame) -> pd.DataFrame:
    """Merge nearest target chargers from candidate sites into the active chargers DataFrame."""
    if df.empty:
        return chargers_df
    required_cols = {"nearest_charger", "target_lon", "target_lat"}
    if not required_cols.issubset(df.columns):
        return chargers_df

    target_cols = ["nearest_charger", "target_lon", "target_lat"]
    if "nearest_charger_ports" in df.columns:
        target_cols.append("nearest_charger_ports")
    if "nearest_charger_network" in df.columns:
        target_cols.append("nearest_charger_network")

    target_chargers = df[target_cols].drop_duplicates(subset=["target_lon", "target_lat"]).copy()
    target_chargers["station_name"] = target_chargers["nearest_charger"]
    if "nearest_charger_ports" in target_chargers.columns:
        target_chargers["ports"] = target_chargers["nearest_charger_ports"]
    else:
        target_chargers["ports"] = None
    if "nearest_charger_network" in target_chargers.columns:
        target_chargers["ev_network"] = target_chargers["nearest_charger_network"]
    elif "ev_network" in chargers_df.columns:
        target_chargers["ev_network"] = None
    target_chargers["lon"] = target_chargers["target_lon"]
    target_chargers["lat"] = target_chargers["target_lat"]

    keep_cols = ["station_name", "ports", "lon", "lat"]
    if "ev_network" in target_chargers.columns or "ev_network" in chargers_df.columns:
        keep_cols.append("ev_network")
    existing_keep = [c for c in keep_cols if c in target_chargers.columns]
    return pd.concat(
        [chargers_df, target_chargers[existing_keep]],
        ignore_index=True,
    ).drop_duplicates(subset=["lon", "lat"])


@st.cache_data(ttl=SPATIAL_CACHE_TTL, max_entries=SPATIAL_CACHE_MAX_ENTRIES, show_spinner=False)
def fetch_regional_sites(
    polygon_geojson: str,
    candidate_cap: int = MAX_CANDIDATE_ROWS,
    charger_cap: int = MAX_CHARGER_ROWS,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Query bounded candidate sites and active chargers within polygon_geojson."""
    truncated_layers: list[str] = []
    with get_db_connection() as conn:
        df = pd.read_sql(
            CANDIDATES_QUERY,
            conn,
            params=(polygon_geojson, candidate_cap + 1, candidate_cap + 1),
        )
        if len(df) > candidate_cap:
            truncated_layers.append(f"candidate sites (capped at {candidate_cap:,})")
            df = df.iloc[:candidate_cap].copy()

        chargers_df = pd.read_sql(
            CHARGERS_QUERY,
            conn,
            params=(polygon_geojson, charger_cap + 1),
        )
        if len(chargers_df) > charger_cap:
            truncated_layers.append(f"EV chargers (capped at {charger_cap:,})")
            chargers_df = chargers_df.iloc[:charger_cap].copy()

    chargers_df = _merge_target_chargers(df, chargers_df)
    return df, chargers_df, truncated_layers


fetch_iso_full_dataset = fetch_regional_sites


@st.cache_data(ttl=SPATIAL_CACHE_TTL, max_entries=SPATIAL_CACHE_MAX_ENTRIES, show_spinner=False)
def fetch_transmission_lines(
    polygon_geojson: str,
    transmission_cap: int = MAX_TRANSMISSION_ROWS,
) -> tuple[pd.DataFrame, list[str]]:
    """Query bounded high-voltage transmission corridors within polygon_geojson."""
    truncated_layers: list[str] = []
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(TRANSMISSION_QUERY, (polygon_geojson, transmission_cap + 1))
            rows = cur.fetchall()

    if len(rows) > transmission_cap:
        truncated_layers.append(f"transmission lines (capped at {transmission_cap:,})")
        rows = rows[:transmission_cap]

    trans_df = parse_transmission_rows(rows)
    if not trans_df.empty:
        trans_df["color"] = trans_df["voltage"].apply(get_voltage_color)
        trans_df["width"] = trans_df["voltage"].apply(get_voltage_width)
    return trans_df, truncated_layers


def execute_postgis_queries(
    polygon_geojson: str,
    include_transmission: bool,
    full_iso_mode: bool = False,
) -> DataEnvelope[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]]:
    """Execute spatial queries with stale-pool reset and sanitized error envelopes."""
    empty_payload = (pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), [])

    try:
        if full_iso_mode:
            df, chargers_df, site_truncations = fetch_regional_sites(
                polygon_geojson,
                candidate_cap=FULL_ISO_CANDIDATE_CAP,
                charger_cap=FULL_ISO_CHARGER_CAP,
            )
        else:
            df, chargers_df, site_truncations = fetch_regional_sites(polygon_geojson)
        trans_df = pd.DataFrame()
        trans_truncations: list[str] = []
        if include_transmission:
            if full_iso_mode:
                trans_df, trans_truncations = fetch_transmission_lines(
                    polygon_geojson,
                    transmission_cap=FULL_ISO_TRANSMISSION_CAP,
                )
            else:
                trans_df, trans_truncations = fetch_transmission_lines(polygon_geojson)
        truncated = [*site_truncations, *trans_truncations]
        return DataEnvelope(
            status=DataStatus.LIVE,
            data=(df.copy(), chargers_df.copy(), trans_df.copy(), truncated),
            message="Spatial records loaded.",
            source="spatial_db",
        )
    except RuntimeError as exc:
        if str(exc) == "MISSING_DATABASE_URL":
            return DataEnvelope(
                status=DataStatus.UNAVAILABLE,
                data=empty_payload,
                message="MISSING_DATABASE_URL",
                source="spatial_db",
            )
        logger.exception("Database query failed")
        return DataEnvelope(
            status=DataStatus.UNAVAILABLE,
            data=empty_payload,
            message=GENERIC_DB_ERROR_MESSAGE,
            source="spatial_db",
        )
    except psycopg2.pool.PoolError:
        logger.exception("Database query failed")
        return DataEnvelope(
            status=DataStatus.UNAVAILABLE,
            data=empty_payload,
            message="Database connection pool is currently exhausted. Please retry in a moment.",
            source="spatial_db",
        )
    except (psycopg2.OperationalError, psycopg2.InterfaceError):
        reset_db_connection()
        logger.exception("Database query failed")
        return DataEnvelope(
            status=DataStatus.UNAVAILABLE,
            data=empty_payload,
            message=GENERIC_DB_ERROR_MESSAGE,
            source="spatial_db",
        )
    except (psycopg2.Error, pd.errors.DatabaseError, OSError, ValueError, TypeError) as exc:
        if _is_connection_error(exc):
            reset_db_connection()
        logger.exception("Database query failed")
        return DataEnvelope(
            status=DataStatus.UNAVAILABLE,
            data=empty_payload,
            message=GENERIC_DB_ERROR_MESSAGE,
            source="spatial_db",
        )


@st.cache_resource(show_spinner=False)
def _get_eia_http_session() -> requests.Session:
    """Return a shared pooled requests.Session for EIA-930 telemetry requests."""
    return create_eia_http_session(pool_size=DEFAULT_EIA_MAX_WORKERS)


def probe_eia_endpoint(
    respondent: str,
    timeout: float | tuple[float, float] = (5.0, 25.0),
    session: requests.Session | None = None,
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
    http_session = session if session is not None else _get_eia_http_session()
    payload: Any = None
    backoffs = (0.75, 1.5)
    for attempt in range(len(backoffs) + 1):
        info["attempts"] = attempt + 1
        try:
            resp = http_session.get(url, params=params, timeout=timeout)
            info["http_status"] = resp.status_code
            resp.raise_for_status()
            payload = resp.json()
            info["error"] = None
            break
        except (requests.RequestException, ValueError, TypeError) as exc:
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
            numeric_val = float(val)
        except (TypeError, ValueError):
            numeric_val = math.nan
        if math.isfinite(numeric_val):
            by_period.setdefault(str(period), {})[str(series_type)] = numeric_val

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
    probe = probe_eia_endpoint(respondent, session=_get_eia_http_session())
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
    """Format regional grid load clearly distinguishing live telemetry vs. baseline fallback."""
    if is_unmapped_iso(iso_code):
        return f"{load_pct:.1f}% (Baseline - Unmapped Balancing Authority)"
    if is_live:
        return f"{load_pct:.1f}% (Live EIA-930)"
    return f"{load_pct:.1f}% (Baseline Fallback)"


def enrich_candidate_sites(
    df: pd.DataFrame,
    is_stress_mode: bool,
    load_fetcher: Callable[[str], tuple[float, bool, str]] = fetch_real_time_grid_load,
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
    enriched["dist_miles_str"] = enriched["dist_miles"].apply(format_distance)
    enriched["trans_dist_miles_str"] = enriched["trans_dist_miles"].apply(format_distance)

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

    if {"tract_geoid", "is_j40_dac", "is_30c_eligible"}.issubset(enriched.columns):
        enriched, _ = normalize_tract_eligibility(
            enriched,
            table_available=True,
            metadata={"dataset_vintage": DATASET_VINTAGE},
        )
    else:
        enriched["is_j40_dac"] = False
        enriched["is_30c_eligible"] = False
        enriched["j40_status"] = "Unverified (Enable Live Tract Lookup)"
        enriched["section_30c_status"] = "Unverified (Enable Live Tract Lookup)"

    statuses: list[str] = []
    insights: list[str] = []
    pillar_colors: list[list[int]] = []
    arc_colors: list[list[int]] = []
    critical_count = 0

    for row in enriched.itertuples(index=False):
        if is_stress_mode:
            tier = classify_stress_tier(row.real_grid_stress, row.trans_dist_miles)
            if tier.status == "Critical Transmission Constraint":
                critical_count += 1
        else:
            tier = classify_distance_tier(row.dist_miles)
            if tier.status.startswith("EV Charging Desert"):
                critical_count += 1
        statuses.append(tier.status)
        insights.append(tier.insight)
        pillar_colors.append(list(tier.pillar_color))
        arc_colors.append(list(tier.arc_color))

    enriched["site_title"] = enriched["site_name"].apply(
        lambda val: normalize_text_field(val, default="Unnamed Candidate Site")
    )
    enriched["status"] = statuses
    enriched["insight"] = insights
    enriched["pillar_color"] = pillar_colors
    enriched["arc_color"] = arc_colors
    enriched["arc_target_color"] = [list(ARC_TARGET_RGBA) for _ in range(len(enriched))]

    if is_stress_mode:
        enriched["elevation"] = (enriched["real_grid_stress"] * 12.0).clip(50.0, 1800.0)
        kpi_label = KPI_CRITICAL_STRESS_SITES
    else:
        enriched["elevation"] = (enriched["dist_miles"] * 180.0).clip(50.0, 1800.0)
        kpi_label = KPI_EV_DESERT_SITES

    return enriched, iso_loads, kpi_label, critical_count


def enrich_active_chargers(chargers_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize active EV charger records for 3D PyDeck rendering and site dossiers."""
    if chargers_df is None or chargers_df.empty:
        return pd.DataFrame()

    out = chargers_df.copy()
    resolved_isos = resolve_site_isos(out["lon"], out["lat"])
    out["site_iso_code"] = [code for code, _ in resolved_isos]
    out["site_iso_name"] = [name for _, name in resolved_isos]
    out["site_title"] = out["station_name"].apply(
        lambda val: normalize_text_field(val, default="Active EV Hub")
    )
    if "ev_network" in out.columns:
        out["ev_network"] = out["ev_network"].apply(
            lambda val: normalize_text_field(val, default="Unknown")
        )
    else:
        out["ev_network"] = "Unknown"
    if "ports" in out.columns:
        out["ports_display"] = out["ports"].apply(format_ports_display)
    else:
        out["ports"] = None
        out["ports_display"] = "Unknown"

    out["status"] = "Active EV Charging Hub"
    out["j40_status"] = "Existing Infrastructure"
    out["dist_miles"] = 0.0
    out["trans_dist_miles"] = 0.0
    out["insight"] = [
        f"Active DCFC Hub ({net}) with {ports} ports."
        for net, ports in zip(out["ev_network"], out["ports_display"], strict=True)
    ]
    out["color_core"] = [list(HUB_CORE_RGBA) for _ in range(len(out))]
    out["color_halo"] = [list(HUB_HALO_RGBA) for _ in range(len(out))]
    return out


def estimate_national_site_defaults(dist_miles, iso_code: str) -> dict:
    """Return deterministic utilization and utility electricity rate presets for a site."""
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
    """Compute optional IRS Section 30C planning credit (30% with PWA, 6% base, $100k/port cap)."""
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
    """Calculate annual energy dispensed, revenue, costs, NOI, simple payback, and 5-year ROI."""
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


def _determine_location_zoom(result: dict) -> int:
    """Return zoom 14 for street addresses/buildings and 12 for cities or ZIP codes."""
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
def geocode_location(query: str | None) -> dict | None:
    """Geocode a U.S. address, city, or ZIP code via OpenStreetMap Nominatim."""
    if not query or not isinstance(query, str):
        return None
    normalized_query = query.strip()
    if not normalized_query:
        return None

    try:
        response = requests.get(
            NOMINATIM_SEARCH_URL,
            params={
                "q": normalized_query,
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
        lat = float(top["lat"])
        lon = float(top["lon"])
        label = top.get("display_name") or normalized_query
        zoom = _determine_location_zoom(top)
        return {
            "lat": lat,
            "lon": lon,
            "label": label,
            "zoom": zoom,
        }
    except (requests.RequestException, ValueError, KeyError, TypeError, IndexError):
        return None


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
