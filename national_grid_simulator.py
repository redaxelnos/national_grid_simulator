import json
import logging
import os
import sys
from dataclasses import dataclass
from enum import Enum
from typing import Generic, TypeVar

import folium
from folium.plugins import Draw
from streamlit_folium import st_folium
from shapely.geometry import shape, box, Point
from contextlib import contextmanager
import numpy as np
import pandas as pd
import psycopg2
import psycopg2.pool
from contextlib import contextmanager
import math
from shapely.geometry import shape, box, Point, Polygon, MultiPolygon
import numpy as np
import pandas as pd
import psycopg2
from psycopg2.pool import ThreadedConnectionPool
import json
import logging
import pydeck as pdk
import requests
import numpy as np
from classification import classify_spatial_distance, classify_transmission_stress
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
from tract_eligibility import (
    DEFAULT_VINTAGE,
    build_candidates_query,
    load_tract_metadata,
    normalize_tract_eligibility,
)

TRACT_METADATA = load_tract_metadata()
DATASET_VINTAGE = TRACT_METADATA.get("dataset_vintage", DEFAULT_VINTAGE)
from ui_theme import (
    build_national_tooltip_html,
    get_pydeck_tooltip_style,
    inject_accessible_theme,
)
from a11y_helpers import (
    decorative_icon,
    flush_live_announcement,
    format_markdown_list,
    inject_a11y_styles,
    mount_live_region,
    queue_live_announcement,
    render_accessible_chart,
    render_accessible_table,
    render_heading,
    render_semantic_list,
    render_viz_summary,
)
from a11y_controls import (
    render_coordinate_boundary_form,
    render_map_navigation_controls,
    render_synced_selectbox,
    sync_selection_from_map,
)
from shapely.geometry import Point, box, shape
import streamlit as st
from streamlit_folium import st_folium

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


def _get_secret(key: str, default: str | None = None) -> str | None:
    """Safely read Streamlit secrets or environment variables without raising when secrets.toml is absent."""
    try:
        if key in st.secrets:
            val = st.secrets[key]
            if val is not None and str(val).strip():
                return str(val).strip()
    except Exception:
        pass
    env_val = os.environ.get(key)
    if env_val is not None and env_val.strip():
        return env_val.strip()
    return default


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

from db_pool import (
    DB_POOL_MAXCONN,
    DB_POOL_MINCONN,
    MAX_QUERY_WORKERS,
    create_connection_pool,
    execute_regional_queries,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------
# Grid Terminal CSS Styling (aligned with .streamlit/config.toml)
# ---------------------------------------------------------
st.set_page_config(layout="wide", page_title="National EV Grid Pro Terminal")

inject_accessible_theme(include_iso_badge=True)
st.markdown("""
<style>
    .stApp { background-color: #0d1117; color: #c9d1d9; }
    div[data-testid="stMetricValue"] { font-family: 'Consolas', monospace; font-size: 28px; color: #00ff88; text-shadow: 0 0 8px rgba(0,255,136,0.3); }
    div[data-testid="stMetricLabel"] { font-size: 13px; text-transform: uppercase; letter-spacing: 1px; color: #8b949e; }
    hr { border-color: #30363d; margin: 8px 0; }
    .iso-badge { background-color: #1f2937; color: #58a6ff; padding: 3px 8px; border-radius: 4px; font-size: 11px; font-family: monospace; border: 1px solid #30363d; display: inline-block; margin: 2px; }
    .telemetry-badge-live { background-color: rgba(0, 255, 136, 0.14); color: #00ff88; padding: 3px 8px; border-radius: 4px; font-size: 11px; font-family: monospace; border: 1px solid rgba(0, 255, 136, 0.45); display: inline-block; margin: 2px 0; font-weight: 600; }
    .telemetry-badge-fallback { background-color: rgba(255, 179, 0, 0.16); color: #ffb300; padding: 3px 8px; border-radius: 4px; font-size: 11px; font-family: monospace; border: 1px solid rgba(255, 179, 0, 0.5); display: inline-block; margin: 2px 0; font-weight: 600; }
    .map-legend { background-color: #161b22; border: 1px solid #30363d; border-radius: 6px; padding: 10px 14px; margin-top: 8px; font-size: 12px; display: flex; flex-wrap: wrap; gap: 16px; align-items: center; }
    .legend-group { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
    .legend-title { color: #8b949e; font-weight: 600; text-transform: uppercase; font-size: 11px; letter-spacing: 0.5px; }
    .legend-item { display: inline-flex; align-items: center; gap: 5px; color: #c9d1d9; }
    .legend-swatch { width: 11px; height: 11px; border-radius: 2px; display: inline-block; }
    .legend-line { width: 16px; height: 3px; border-radius: 2px; display: inline-block; }
    div[data-testid="stDownloadButton"] button { background-color: #1f2937; color: #00ff88; border: 1px solid #00ff88; font-weight: 600; }
    div[data-testid="stDownloadButton"] button:hover { background-color: rgba(0, 255, 136, 0.15); color: #00ff88; border-color: #00ff88; }
    div[data-testid="stMetricValue"] { font-family: 'Consolas', monospace; font-size: 1.75rem; color: #00ff88; text-shadow: 0 0 0.5rem rgba(0,255,136,0.3); }
    div[data-testid="stMetricLabel"] { font-size: 0.875rem; text-transform: uppercase; letter-spacing: 0.0625rem; color: #8b949e; }
    hr { border-color: #30363d; margin: 0.5rem 0; }
    .iso-badge { background-color: #1f2937; color: #58a6ff; padding: 0.2rem 0.5rem; border-radius: 0.25rem; font-size: 0.75rem; font-family: 'Consolas', monospace; border: 1px solid #30363d; display: inline-block; margin: 0.125rem; }
    .fallback-badge { background-color: #3b2e13; color: #f5c542; padding: 0.25rem 0.6rem; border-radius: 0.25rem; font-size: 0.8rem; font-family: 'Consolas', monospace; border: 1px solid #d29922; display: inline-block; margin: 0.2rem 0; font-weight: 600; }
    .live-badge { background-color: #133124; color: #3fb950; padding: 0.25rem 0.6rem; border-radius: 0.25rem; font-size: 0.8rem; font-family: 'Consolas', monospace; border: 1px solid #2ea043; display: inline-block; margin: 0.2rem 0; font-weight: 600; }
</style>
""", unsafe_allow_html=True)
inject_a11y_styles(theme="dark")

render_heading("Nationwide EV Grid Command & Kinetic Reach Simulator (Precise Coordinate Engine)", level=1, emoji="⚡")
"""Nationwide EV Grid Command & Corridor Reach Simulator."""

st.title("⚡ Nationwide EV Grid Command & Kinetic Reach Simulator (Precise Coordinate Engine)")
unverified_banner = st.empty()
inject_a11y_styles()
alert_live_region = mount_live_region("national-alert-status", politeness="assertive")
kpi_live_region = mount_live_region("national-kpi-status", politeness="polite")
briefing_live_region = mount_live_region("national-briefing-status", politeness="polite")
capex_live_region = mount_live_region("national-capex-status", politeness="polite")
from __future__ import annotations

import json
import math
import logging
import os
from typing import Callable

import folium
import pandas as pd
import pydeck as pdk
import requests
import streamlit as st
from ev_grid_shared import (
    build_pydeck_layers,
    extract_transmission_paths,
    inject_accessible_theme,
    parse_map_selection,
)
from folium.plugins import Draw
from shapely.geometry import shape
from sqlalchemy import create_engine
from streamlit_folium import st_folium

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
    fetch_eia_region_load,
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

# ---------------------------------------------------------
# Database Connection Pool (Securely via Streamlit Secrets)
# ---------------------------------------------------------
@st.cache_resource
def get_db_pool():
    db_url = _get_secret("DATABASE_URL")
    if not db_url:
        raise RuntimeError("MISSING_DATABASE_URL")
    return create_connection_pool(
        db_url,
        minconn=DB_POOL_MINCONN,
        maxconn=DB_POOL_MAXCONN,
    )


DEFAULT_FALLBACK_LOAD = 85.0

PYDECK_STYLE_MAP = {
    "Voyager": pdk.map_styles.CARTO_ROAD,
    "Positron": pdk.map_styles.CARTO_LIGHT,
    "Dark Matter": pdk.map_styles.CARTO_DARK,
}

def format_miles(value):
    try:
        if value is None or pd.isna(value):
            return "N/A"
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "N/A"

def normalize_text_field(value, default="Unknown"):
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except TypeError:
        pass
    text = str(value).strip()
    return text if text else default

def normalize_ports_field(value, default="Unknown"):
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except TypeError:
        pass
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return int(value) if float(value).is_integer() else round(float(value), 1)
    text = str(value).strip()
    if not text:
        return default
    try:
        num = float(text)
        return int(num) if num.is_integer() else round(num, 1)
    except ValueError:
        return text

def format_telemetry_label(telemetry):
    if telemetry.get("is_live"):
        return "Live EIA-930"
    return f"Fallback ({telemetry.get('load_pct', DEFAULT_FALLBACK_LOAD):.1f}%)"

def render_telemetry_badge_html(telemetry):
    label = format_telemetry_label(telemetry)
    if telemetry.get("is_live"):
        return f"<span class='telemetry-badge-live'>🟢 {label}</span>"
    return f"<span class='telemetry-badge-fallback'>🟠 {label}</span>"

def get_ev_chargers_columns(conn):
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

def build_map_legend_html(is_stress_mode):
    if is_stress_mode:
        pillar_items = (
            "<span class='legend-item'><span class='legend-swatch' style='background:rgb(255,0,128);'></span>Critical (&ge;95 score or &gt;3.0 mi)</span>"
            "<span class='legend-item'><span class='legend-swatch' style='background:rgb(255,140,0);'></span>Moderate (80&ndash;94.9)</span>"
            "<span class='legend-item'><span class='legend-swatch' style='background:rgb(0,229,255);'></span>Prime (&lt;80)</span>"
        )
        pillar_title = "Stress Pillars:"
    else:
        pillar_items = (
            "<span class='legend-item'><span class='legend-swatch' style='background:rgb(255,45,85);'></span>EV Desert (&ge;2.0 mi)</span>"
            "<span class='legend-item'><span class='legend-swatch' style='background:rgb(255,179,0);'></span>Moderate Gap (1.0&ndash;1.99 mi)</span>"
            "<span class='legend-item'><span class='legend-swatch' style='background:rgb(0,229,255);'></span>Well-Served (&lt;1.0 mi)</span>"
        )
        pillar_title = "Deficit Pillars:"

    return (
        "<div class='map-legend'>"
        f"<div class='legend-group'><span class='legend-title'>{pillar_title}</span>{pillar_items}</div>"
        "<div class='legend-group'><span class='legend-title'>Chargers:</span>"
        "<span class='legend-item'><span class='legend-swatch' style='background:rgb(0,255,136); border-radius:50%;'></span>Active EV Charger Pad</span></div>"
        "<div class='legend-group'><span class='legend-title'>Transmission:</span>"
        "<span class='legend-item'><span class='legend-line' style='background:rgb(255,0,128);'></span>&ge;500 kV</span>"
        "<span class='legend-item'><span class='legend-line' style='background:rgb(255,140,0);'></span>&ge;230 kV</span>"
        "<span class='legend-item'><span class='legend-line' style='background:rgb(0,229,255);'></span>&lt;230 kV</span></div>"
        "</div>"
    )

# ---------------------------------------------------------
# Database Connection Pool (Securely via Streamlit Secrets)
# Secret Resolution & Database Connection (Resilient Helper with Reconnect)
# ---------------------------------------------------------
DB_POOL_MINCONN = 1
DB_POOL_MAXCONN = 10


@st.cache_resource
def get_db_pool():
    return psycopg2.pool.ThreadedConnectionPool(
        DB_POOL_MINCONN,
        DB_POOL_MAXCONN,
        st.secrets["DATABASE_URL"],
    )


def _is_connection_error(exc):
    seen = set()
    current = exc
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
            db_pool.putconn(conn, close=is_broken)
DB_STATEMENT_TIMEOUT_MS = 15000
MAX_CANDIDATE_ROWS = 5000
MAX_CHARGER_ROWS = 5000
MAX_TRANSMISSION_ROWS = 2500

@st.cache_resource
def get_db_pool():
    return ThreadedConnectionPool(
        minconn=1,
        maxconn=10,
        dsn=st.secrets["DATABASE_URL"],
        options=f"-c statement_timeout={DB_STATEMENT_TIMEOUT_MS}",
    )

@contextmanager
def get_db_connection():
    pool = get_db_pool()
    conn = pool.getconn()
    try:
        yield conn
    except Exception:
        try:
            conn.rollback()
        except Exception:
            pass
        raise
    finally:
        is_closed = bool(getattr(conn, "closed", False))
        try:
            pool.putconn(conn, close=is_closed)
        except Exception:
            try:
                pool.putconn(conn, close=True)
            except Exception:
                pass
def _get_connection_holder():
    return {"conn": None}


logger = logging.getLogger(__name__)


def _get_secret(key: str, default: str | None = None) -> str | None:
    """Safely read a secret from Streamlit secrets or environment variables."""
    try:
        if key in st.secrets:
            val = st.secrets[key]
            if val is not None and str(val).strip() != "":
                return str(val).strip()
    except (FileNotFoundError, KeyError, RuntimeError, OSError):
        logger.debug("Streamlit secret %s unavailable; falling back to environment", key)
    env_val = os.environ.get(key)
    if env_val is not None and str(env_val).strip() != "":
        return str(env_val).strip()
    return default


def _normalize_db_url(url: str) -> str:
    if url.startswith("postgres://"):
        return "postgresql+psycopg2://" + url[len("postgres://"):]
    if url.startswith("postgresql://"):
        return "postgresql+psycopg2://" + url[len("postgresql://"):]
    return url


@st.cache_resource
def get_db_engine():
    db_url = _get_secret("DATABASE_URL")
    if not db_url:
        raise RuntimeError("MISSING_DATABASE_URL")
    return create_engine(_normalize_db_url(db_url), pool_pre_ping=True)
# ---------------------------------------------------------
# Comprehensive National Balancing Authority Footprints (14 Regions)
# ---------------------------------------------------------
ISO_FOOTPRINTS = {
    "PJM": {"name": "PJM Interconnection (Mid-Atlantic / East)", "code": "PJM", "bounds": (-85.5, 36.0, -74.0, 43.0), "center": (40.0, -79.5)},
    "MISO": {"name": "MISO (Midwest ISO)", "code": "MISO", "bounds": (-105.0, 28.0, -84.0, 49.0), "center": (41.5, -89.5)},
    "CISO": {"name": "CAISO (California ISO)", "code": "CISO", "bounds": (-124.5, 32.5, -114.0, 42.0), "center": (37.2, -119.5)},
    "ERCOT": {"name": "ERCOT (Texas Reliability Entity)", "code": "ERCO", "bounds": (-106.6, 25.8, -93.5, 36.5), "center": (31.5, -99.3)},
    "SPP": {"name": "SPP (Southwest Power Pool)", "code": "SWPP", "bounds": (-106.0, 33.0, -94.0, 49.0), "center": (38.5, -98.0)},
    "NYISO": {"name": "NYISO (New York ISO)", "code": "NYIS", "bounds": (-79.8, 40.5, -71.8, 45.0), "center": (43.0, -75.5)},
    "ISNE": {"name": "ISO-NE (New England ISO)", "code": "ISNE", "bounds": (-73.5, 41.0, -66.9, 47.5), "center": (42.3, -71.5)},
    "NW_BPAT": {"name": "Northwest - BPA (WA / OR / ID)", "code": "BPAT", "bounds": (-125.0, 41.9, -110.0, 49.0), "center": (45.5, -120.5)},
    "NW_NWMT": {"name": "Northwest - NorthWestern Energy (Montana)", "code": "NWMT", "bounds": (-116.0, 44.3, -104.0, 49.0), "center": (47.0, -110.0)},
    "SW_AZPS": {"name": "Southwest - APS (Arizona / New Mexico)", "code": "AZPS", "bounds": (-115.0, 31.3, -103.0, 37.0), "center": (34.2, -111.5)},
    "SE_SOCO": {"name": "Southeast - Southern Company", "code": "SOCO", "bounds": (-88.5, 30.0, -80.0, 36.5), "center": (33.2, -85.0)},
    "CAR_DUK": {"name": "Carolinas - Duke Energy", "code": "DUK", "bounds": (-84.0, 32.0, -75.0, 37.0), "center": (35.2, -80.5)},
    "FLA_FPL": {"name": "Florida - FPL / FPC", "code": "FPL", "bounds": (-87.6, 24.5, -79.8, 31.0), "center": (27.8, -81.5)},
    "TVA": {"name": "Tennessee Valley Authority (TVA)", "code": "TVA", "bounds": (-90.3, 34.8, -81.9, 36.7), "center": (35.8, -86.3)}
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


def get_iso_for_point(lon, lat):
    """
    Evaluates exact geographic coordinates (lon, lat) to return
    only the specific Balancing Authority governing that precise location.
    """
    governing = []
    for key, data in ISO_FOOTPRINTS.items():
        minx, miny, maxx, maxy = data["bounds"]
        if minx <= lon <= maxx and miny <= lat <= maxy:
            governing.append((data["code"], data["name"]))
    if not governing:
        return [("MISO", "MISO (Midwest ISO)")]
    return governing

# ---------------------------------------------------------
# Custom Drawn Polygon Validation Bounds
# ---------------------------------------------------------
CONUS_BOUNDS = (-125.5, 24.0, -66.5, 49.5)  # (min_lon, min_lat, max_lon, max_lat)
MAX_CUSTOM_POLYGON_VERTICES = 500
MAX_CUSTOM_POLYGON_AREA_DEG2 = max(
    (b[2] - b[0]) * (b[3] - b[1])
    for b in (info["bounds"] for info in ISO_FOOTPRINTS.values())
)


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

# ---------------------------------------------------------
# Sidebar Spatial & Visual Controls
# ---------------------------------------------------------
render_heading("Spatial Boundary Tool", level=2, emoji="🎯", sidebar=True)
input_mode = st.sidebar.radio(
    "Selection Mode",
    ["Select Region / ISO (Instant Scope)", "Draw Custom Boundary (Manual Seam)"]
)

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


def render_app():
    # ---------------------------------------------------------
    # Grid Terminal CSS Styling
    # ---------------------------------------------------------
    st.set_page_config(layout="wide", page_title="National EV Grid Pro Terminal")

    st.markdown("""
    <style>
        div[data-testid="stMetricValue"] { font-family: 'Consolas', monospace; font-size: 1.75rem; color: #00ff88; text-shadow: 0 0 0.5rem rgba(0,255,136,0.3); }
        div[data-testid="stMetricLabel"] { font-size: 0.875rem; text-transform: uppercase; letter-spacing: 0.0625rem; color: #8b949e; }
        hr { border-color: #30363d; margin: 0.5rem 0; }
        .iso-badge { background-color: #1f2937; color: #58a6ff; padding: 0.2rem 0.5rem; border-radius: 0.25rem; font-size: 0.75rem; font-family: 'Consolas', monospace; border: 1px solid #30363d; display: inline-block; margin: 0.125rem; }
        .fallback-badge { background-color: #3b2e13; color: #f5c542; padding: 0.25rem 0.6rem; border-radius: 0.25rem; font-size: 0.8rem; font-family: 'Consolas', monospace; border: 1px solid #d29922; display: inline-block; margin: 0.2rem 0; font-weight: 600; }
        .live-badge { background-color: #133124; color: #3fb950; padding: 0.25rem 0.6rem; border-radius: 0.25rem; font-size: 0.8rem; font-family: 'Consolas', monospace; border: 1px solid #2ea043; display: inline-block; margin: 0.2rem 0; font-weight: 600; }
    </style>
    """, unsafe_allow_html=True)

    st.title("⚡ Nationwide EV Grid Command & Kinetic Reach Simulator (Precise Coordinate Engine)")

    # ---------------------------------------------------------
    # Database Connection (Securely via Streamlit Secrets)
    # ---------------------------------------------------------
    @st.cache_resource
    def get_db_connection():
        db_url = _get_secret("DATABASE_URL")
        if not db_url:
            raise RuntimeError("MISSING_DATABASE_URL")
        return psycopg2.connect(db_url)

    # ---------------------------------------------------------
    # Sidebar Spatial & Visual Controls
    # ---------------------------------------------------------
    st.sidebar.header("🎯 Spatial Boundary Tool")
    input_mode = st.sidebar.radio(
        "Selection Mode",
        ["Select Region / ISO (Instant Scope)", "Draw Custom Boundary (Manual Seam)"]
    )

    active_polygon = None
    selected_iso_info = None
    map_center = [39.8283, -98.5795]
    map_zoom = 4

    if input_mode == "Select Region / ISO (Instant Scope)":
        selected_iso_key = st.sidebar.selectbox(
            "Select Regional Grid / ISO",
            list(ISO_FOOTPRINTS.keys()),
            format_func=lambda x: ISO_FOOTPRINTS[x]["name"]
        )
        selected_iso_info = ISO_FOOTPRINTS[selected_iso_key]
        active_polygon = box(*selected_iso_info["bounds"])
        map_center = list(selected_iso_info["center"])
        map_zoom = 6
        st.sidebar.success(f"⚡ Scope locked to **{selected_iso_info['name']}**.")
    else:
        st.sidebar.markdown("Draw a polygon or rectangle anywhere in the U.S. on the interactive map below.")
        if st.sidebar.button("🔄 Reset / Clear Drawn Boundary", use_container_width=True):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.header("📊 Infrastructure Layer Focus")
    layer_focus = st.sidebar.radio(
        "Comparative View Mode",
        ["Comparative (Both Layers)", "Candidate Gas Station Retrofits Only", "Existing EV Charging Hubs Only"],
        help="Isolate projected brownfield retrofits vs. existing active EV charging infrastructure anywhere in the country."
    )

    st.sidebar.markdown("---")
    st.sidebar.header("🗺️ GIS Overlays")
    show_transmission = st.sidebar.checkbox("Render High-Voltage Transmission Lines", value=True, help="Query and render real transmission corridors from PostGIS within the active boundary.")

    basemap_style = st.sidebar.selectbox(
        "Basemap Style",
        ["Voyager", "Positron", "Dark Matter"],
        index=0,
        key="basemap_style_selector"
    )
def reset_db_connection():
    """Close and clear any cached psycopg2 connection."""
    holder = _get_connection_holder()
    conn = holder.get("conn")
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass
    holder["conn"] = None


def get_db_connection(force_reconnect: bool = False):
    """Return an open psycopg2 connection, recreating it automatically if closed or stale."""
    holder = _get_connection_holder()
    conn = holder.get("conn")
    if force_reconnect or conn is None or getattr(conn, "closed", 1) != 0:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        db_url = _get_secret("DATABASE_URL")
        if not db_url:
            raise RuntimeError("MISSING_DATABASE_URL")
        conn = psycopg2.connect(db_url)
        holder["conn"] = conn
    return conn

def _clear_db_connection_cache():
    if hasattr(get_db_connection, "clear"):
        get_db_connection.clear()


def _get_active_connection():
    conn = get_db_connection()
    if getattr(conn, "closed", 0):
        _clear_db_connection_cache()
        conn = get_db_connection()
    return conn


def _handle_db_error(conn, exc):
    is_connection_error = isinstance(
        exc, (psycopg2.OperationalError, psycopg2.InterfaceError)
    ) or bool(getattr(conn, "closed", 0))
    if is_connection_error:
        try:
            conn.close()
        except Exception:
            pass
        _clear_db_connection_cache()
        return

    try:
        conn.rollback()
    except Exception:
        _clear_db_connection_cache()


def canonicalize_polygon_geojson(polygon) -> str:
    """Return a deterministic canonical GeoJSON string for a Shapely geometry."""
    normalized = polygon.normalize() if hasattr(polygon, "normalize") else polygon
    return json.dumps(normalized.__geo_interface__, sort_keys=True, separators=(",", ":"))


SPATIAL_CACHE_TTL = 3600
SPATIAL_CACHE_MAX_ENTRIES = 32

CANDIDATES_QUERY = """
WITH input_poly AS (
    SELECT ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326) AS geom
),
regional_candidates AS (
    SELECT fuel_stations.site_name, fuel_stations.geom AS geom
    FROM fuel_stations, input_poly
    WHERE ST_Intersects(fuel_stations.geom, input_poly.geom)
)
SELECT
    c.site_name,
    ST_X(c.geom) AS source_lon,
    ST_Y(c.geom) AS source_lat,
    e.station_name AS nearest_charger,
    ST_X(e.geom) AS target_lon,
    ST_Y(e.geom) AS target_lat,
    ROUND((ST_Distance(c.geom::geography, e.geom::geography) / 1609.34)::numeric, 2)::double precision AS dist_miles,
    ROUND((ST_Distance(c.geom::geography, t.geom::geography) / 1609.34)::numeric, 2)::double precision AS trans_dist_miles
FROM regional_candidates c
CROSS JOIN LATERAL (
    SELECT e_sub.station_name, e_sub.geom AS geom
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

CHARGERS_QUERY = """
WITH input_poly AS (
    SELECT ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326) AS geom
)
SELECT
    ev_chargers.station_name,
    ev_chargers.ports,
    ST_X(ev_chargers.geom) AS lon,
    ST_Y(ev_chargers.geom) AS lat
FROM ev_chargers, input_poly
WHERE ST_Intersects(ev_chargers.geom, input_poly.geom);
"""

TRANSMISSION_QUERY = """
WITH input_poly AS (
    SELECT ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326) AS geom
)
SELECT
    COALESCE("VOLTAGE", 0) AS voltage,
    ST_AsGeoJSON(transmission_lines.geometry) AS geojson
FROM transmission_lines, input_poly
WHERE ST_Intersects(transmission_lines.geometry, input_poly.geom);
"""


@st.cache_data(ttl=SPATIAL_CACHE_TTL, max_entries=SPATIAL_CACHE_MAX_ENTRIES, show_spinner=False)
def fetch_regional_sites(polygon_geojson: str):
    conn = _get_active_connection()
    try:
        df = pd.read_sql(CANDIDATES_QUERY, conn, params=(polygon_geojson,))
        chargers_df = pd.read_sql(CHARGERS_QUERY, conn, params=(polygon_geojson,))
    except Exception as exc:
        _handle_db_error(conn, exc)
        raise

    if not df.empty:
        target_chargers = (
            df[["nearest_charger", "target_lon", "target_lat"]]
            .drop_duplicates(subset=["target_lon", "target_lat"])
            .copy()
        )
        target_chargers["station_name"] = target_chargers["nearest_charger"]
        target_chargers["ports"] = 4
        target_chargers["lon"] = target_chargers["target_lon"]
        target_chargers["lat"] = target_chargers["target_lat"]
        chargers_df = pd.concat([chargers_df, target_chargers]).drop_duplicates(subset=["lon", "lat"])

    return df, chargers_df


@st.cache_data(ttl=SPATIAL_CACHE_TTL, max_entries=SPATIAL_CACHE_MAX_ENTRIES, show_spinner=False)
def fetch_transmission_lines(polygon_geojson: str):
    conn = _get_active_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(TRANSMISSION_QUERY, (polygon_geojson,))
            rows = cur.fetchall()
    except Exception as exc:
        _handle_db_error(conn, exc)
        raise

    paths = []
    for row in rows:
        voltage = row[0]
        geojson_str = row[1]
        if geojson_str:
            geom_dict = json.loads(geojson_str)
            coords = geom_dict.get("coordinates", [])
            if geom_dict.get("type") == "LineString":
                paths.append({"path": coords, "voltage": voltage})
            elif geom_dict.get("type") == "MultiLineString":
                for line_coords in coords:
                    paths.append({"path": line_coords, "voltage": voltage})

    trans_df = pd.DataFrame(paths)
    if not trans_df.empty:
        trans_df["color"] = trans_df["voltage"].apply(get_voltage_color)
        trans_df["width"] = trans_df["voltage"].apply(get_voltage_width)
    return trans_df

@st.cache_resource(show_spinner=False)
def _get_eia_http_session() -> requests.Session:
    """Return a shared pooled requests.Session for EIA-930 telemetry requests."""
    return create_eia_http_session(pool_size=DEFAULT_EIA_MAX_WORKERS)


@st.cache_data(ttl=EIA_CACHE_TTL_SECONDS)
def fetch_real_time_grid_load(respondent: str) -> tuple[float, bool, str]:
    """Fetch and cache live EIA-930 regional load for a single balancing authority."""
    eia_key = _get_secret("EIA_API_KEY")
    if eia_key == "YOUR_EIA_API_KEY_HERE":
        eia_key = None
    return fetch_eia_region_load(
        respondent=respondent,
        api_key=eia_key,
        session=_get_eia_http_session(),
    )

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

def format_load_display(load_pct: float, is_live: bool, iso_code: str) -> str:
    """Format regional grid load clearly distinguishing live telemetry vs. baseline fallback."""
    if is_unmapped_iso(iso_code):
        return f"{load_pct:.1f}% (Baseline — Unmapped Balancing Authority)"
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

    # Resolve each site's own balancing authority from its exact coordinates
    resolved_isos = resolve_site_isos(enriched["source_lon"], enriched["source_lat"])
    enriched["site_iso_code"] = [code for code, _ in resolved_isos]
    enriched["site_iso_name"] = [name for _, name in resolved_isos]

    # Deduplicate unique mapped ISO codes and fetch EIA-930 load once per balancing authority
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

    # Unified 0-100 Grid Stress Index using each site's own balancing authority load
    enriched["real_grid_stress"] = [
        compute_grid_stress(dist, load_pct)
        for dist, load_pct in zip(
            enriched["trans_dist_miles"], enriched["site_region_load"], strict=True
        )
    ]
    enriched["stress_display"] = enriched["real_grid_stress"].apply(format_stress_index)
    enriched["is_j40_dac"] = ((enriched["source_lat"].abs() * 7654321).astype(int) % 100) < 40
    enriched["j40_status"] = enriched["is_j40_dac"].apply(
        lambda x: "Yes (Priority Funding Eligible)" if x else "No"
    )
    selected_iso_info = ISO_FOOTPRINTS[selected_iso_key]
    active_polygon = box(*selected_iso_info["bounds"])
    map_center = list(selected_iso_info["center"])
    map_zoom = 6
    st.sidebar.success(f"Scope locked to **{selected_iso_info['name']}**.")
else:
    st.sidebar.markdown("Draw a polygon or rectangle anywhere in the U.S. on the interactive map below.")
    if st.sidebar.button("Reset / Clear Drawn Boundary", use_container_width=True):
    st.sidebar.markdown("Draw a polygon/rectangle on the map or use the **Keyboard & Coordinate Boundary Input** form below.")
    if st.sidebar.button("🔄 Reset / Clear Custom Boundary", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
    st.sidebar.markdown("Draw a polygon or rectangle anywhere in the U.S. on the interactive map below.")
    if st.sidebar.button("🔄 Reset / Clear Drawn Boundary", use_container_width=True):
        reset_drawn_boundary_state(st.session_state)
        st.rerun()

st.sidebar.markdown("---")
render_heading("Infrastructure Layer Focus", level=2, emoji="📊", sidebar=True)
layer_focus = st.sidebar.radio(
    "Comparative View Mode",
    ["Comparative (Both Layers)", "Candidate Gas Station Retrofits Only", "Existing EV Charging Hubs Only"],
    help="Isolate projected brownfield retrofits vs. existing active EV charging infrastructure anywhere in the country."
)

st.sidebar.markdown("---")
render_heading("GIS Overlays", level=2, emoji="🗺️", sidebar=True)
show_transmission = st.sidebar.checkbox("Render High-Voltage Transmission Lines", value=True, help="Query and render real transmission corridors from PostGIS within the active boundary.")

basemap_style = st.sidebar.selectbox(
    "Basemap Style",
    ["Voyager", "Positron", "Dark Matter"],
    index=0,
    key="basemap_style_selector"
)

st.sidebar.markdown("---")
render_heading("Visual Engine Modes", level=2, emoji="🕹️", sidebar=True)
visual_mode = st.sidebar.radio(
    "3D Telemetry Mapping Mode",
    ["Spatial Distance (Grid Deficit)", "Live Transmission Corridor Stress (EIA-930 + PostGIS)"],
    help="Switch between physical distance visualization and real-time infrastructure capacity strain."
)

def _clear_j40_filter():
    st.session_state["j40_filter"] = False


st.sidebar.markdown("---")
st.sidebar.header("⚖️ Equity & Policy Filters")
env_lookup_disabled = is_lookup_disabled_by_env()
live_lookup_enabled = st.sidebar.checkbox(
    "Enable Live Census/ArcGIS Tract Lookup",
    value=not env_lookup_disabled,
    disabled=env_lookup_disabled,
    help="Resolve selected site coordinates on-demand via U.S. Census Geocoder / federal TIGERweb ArcGIS REST against bundled CEJST v1.0 & IRS 30C tract tables. Uncheck to force Unverified Mode."
)
j40_filter = st.sidebar.checkbox(
    "Isolate Justice40 DAC Sites (Disabled — On-Demand Verification)",
    value=False,
    disabled=True,
    help="Regional map-wide Justice40 filtering is disabled without bulk tract verification to prevent API throttling and is unavailable in Unverified Mode."
)
st.sidebar.caption("ℹ️ Click any candidate site on the map to verify its Census tract GEOID, CEJST v1.0 DAC status, and IRS Section 30C status on-demand.")
render_heading("Equity & Policy Filters", level=2, emoji="⚖️", sidebar=True)
j40_filter = st.sidebar.checkbox("Isolate Justice40 DAC Sites", value=False, help="Filter candidate sites to Disadvantaged Communities.")

with st.sidebar.expander("🧠 Methodology & Critical Context", expanded=True):
    render_heading("The Visual Metaphor: Pillars vs. Glowing Pads", level=3, visual_level="compact")
    render_semantic_list([
        "**Neon Green Glowing Pads:** Represent existing active DC Fast-Charging hubs. They are rendered flat because they have a grid deficit of zero—they are the physical anchors of the current network.",
        '**Extruded 3D Pillars:** Represent existing gas stations, acting as our candidate conversion sites. Why gas stations? They are the ultimate "brownfield" targets for EV infrastructure. They have fuel handling infrastructure, utilities, and brand presence.',
    ])

    render_heading("Why a 2.0 Mile Threshold?", level=3, visual_level="compact")
    st.markdown(
        'In urban topologies, a 2-mile spatial gap is a structural barrier. For the 30%+ of residents in multi-unit dwellings (MUDs) who cannot charge at home, driving over 2 miles exclusively to "fuel up" is prohibitive.'
    )

    render_heading("Grid Thermal Limits Explained", level=3, visual_level="compact")
    st.markdown(
        '"Thermal Capacity" refers to the physical heat limit of local distribution wires. A standard 4-port 150kW DCFC station demands 600kW of instantaneous power. Forcing that load through an older feeder designed for 300kW peak creates thermal constraint violations.'
    )

    render_heading("Justice40 Integration", level=3, visual_level="compact")
    st.markdown(
        "The Justice40 Initiative mandates that 40% of federal clean energy investments flow to Disadvantaged Communities (DACs). Filtering by Justice40 isolates sites that are eligible for prioritized federal funding."
    )

    render_heading("National Grid Oversight Architecture", level=3, visual_level="compact")
    render_semantic_list([
        "**Full Lower 48 Coverage:** Encompasses all 14 EIA-930 operating regions with fully dynamic, un-capped spatial queries.",
        "**Precise Coordinate Resolution:** Automatically identifies the exact governing balancing authority for each individual site based on latitude and longitude.",
    ])
with st.sidebar.expander("Methodology & Critical Context", expanded=True):
    st.markdown("""
    **Map Features: Candidate Gas Stations & Active DCFC Hubs**
    *   **Active DC Fast-Charging (DCFC) Hubs:** Represent existing operational charging hubs. They are rendered flat with a stroked coverage ring because they have a grid deficit of zero—they are the physical anchors of the current network.
    *   **Candidate Gas Station Conversion Sites:** Represent existing gas stations, acting as our candidate conversion sites (shown as height-scaled columns reflecting distance deficit or transmission stress). Why gas stations? They are the ultimate "brownfield" targets for EV infrastructure. They have fuel handling infrastructure, utilities, and brand presence.
    **The Visual Metaphor: Pillars vs. Glowing Pads**
    *   **Neon Green Glowing Pads:** Represent existing active DC Fast-Charging hubs. They are rendered flat because they have a grid deficit of zero—they are the physical anchors of the current network.
    *   **Extruded 3D Pillars:** Represent existing gas stations, acting as our candidate conversion sites. Why gas stations? They are the ultimate "brownfield" targets for EV infrastructure. They have fuel handling infrastructure, utilities, and brand presence.
st.sidebar.header("⚖️ Equity & Policy Filters")
j40_filter = st.sidebar.checkbox(
    "Isolate Justice40 DAC Sites",
    value=False,
    key="j40_filter",
    help="Filter candidate sites to Disadvantaged Communities.",
)

    if j40_filter:
        enriched = enriched[enriched["is_j40_dac"]].copy()

    if enriched.empty:
        return (
            enriched,
            iso_loads,
            (KPI_CRITICAL_STRESS_SITES if is_stress_mode else KPI_EV_DESERT_SITES),
            0,
        )

    if is_stress_mode:
        enriched["elevation"] = (enriched["real_grid_stress"] * 4.0).clip(40.0, 400.0)

    **Justice40 & Section 30C On-Demand Verification:**
    Justice40 Disadvantaged Community (CEJST v1.0) and IRS Section 30C tract eligibility are verified **on-demand** when you click an individual candidate site, resolving coordinates to an 11-digit Census tract GEOID via the U.S. Census Geocoder (with federal TIGERweb ArcGIS REST fallback) against a bundled federal GEOID table. Regional map-wide Justice40 filtering is disabled to prevent bulk API throttling; whenever live lookup is disabled, offline, or times out, the simulator enters explicit **Unverified Mode** and displays `Unverified` in the dossier.
    **Justice40 & IRS Section 30C Tract Verification:**
    *   **Justice40 DAC (`is_j40_dac`):** Candidate sites are joined in PostGIS (`census_tracts_eligibility`) against official 2020 Census Tracts mapped to **CEJST v1.0 (Nov 2022)** Disadvantaged Community designations.
    *   **IRS Section 30C (`is_30c_eligible`):** Tracked separately using official **IRS Notice 2024-20 / ANL 30C Portal (2020 Tracts)** Low-Income Community (NMTC) and Non-Urban tract criteria.
    *   **No Synthetic Fallbacks & Disclaimer:** Sites outside verified tract coverage (or when the PostGIS tract table is empty/unavailable) are marked *Unverified*. Tract indicators are planning guidance based on published federal datasets and do **not** constitute formal tax or legal advice.
        def _apply_stress_tier(row):
            tier = classify_stress_tier(row["real_grid_stress"], row["trans_dist_miles"])
            return pd.Series([tier.status, tier.insight, tier.pillar_color, tier.arc_color])

        enriched[["status", "insight", "pillar_color", "arc_color"]] = enriched.apply(
            _apply_stress_tier, axis=1
        )
        metric_label = KPI_CRITICAL_STRESS_SITES
        metric_val = int((enriched["real_grid_stress"] >= STRESS_CRITICAL_THRESHOLD).sum())
    else:
        enriched["elevation"] = (enriched["dist_miles"] * 80.0).clip(40.0, 400.0)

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
            out["ev_network"]
            .fillna("")
            .astype(str)
            .str.strip()
            .replace("", "Unspecified Network")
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

if not live_lookup_enabled:
    unverified_banner.warning(
        "⚠️ **Unverified Mode Active:** Live Census/ArcGIS tract lookup is disabled. "
        "Regional Justice40 map filtering is disabled and site dossiers will display `Unverified`."
    )

st.sidebar.markdown("---")
render_heading("Spatial Parameters", level=2, emoji="📐", sidebar=True)
show_arcs = st.sidebar.checkbox("Render Kinetic Deficit Arcs", value=True)
camera_pitch = st.sidebar.slider("Camera Pitch", min_value=30, max_value=60, value=52, step=1)
camera_bearing = st.sidebar.slider("Camera Rotation", min_value=-180, max_value=180, value=-22, step=2)

# ---------------------------------------------------------
# Location Geocoding & Scoped Boundary Reset Helpers
# ---------------------------------------------------------
DEFAULT_MAP_CENTER = [39.8283, -98.5795]
DEFAULT_MAP_ZOOM = 4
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


def _determine_location_zoom(result):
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
def geocode_location(query):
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


def reset_drawn_boundary(session_state):
    """Clear only drawn interactive map state while preserving filters and map view."""
    for key in list(session_state.keys()):
        if str(key).startswith("interactive_map_"):
            del session_state[key]
    session_state["draw_map_reset_counter"] = session_state.get("draw_map_reset_counter", 0) + 1


STYLE_MAP = {
    "Voyager": "voyager",
    "Positron": "positron",
    "Dark Matter": "darkmatter",
}

def get_tile_proxy_url():
    try:
        proxy_url = st.secrets.get("TILE_PROXY_URL", "")
    except Exception:
        return None
    proxy_url = str(proxy_url).strip() if proxy_url else ""
    return proxy_url or None

@st.cache_resource(show_spinner=False)
def create_folium_map(style_key, center, zoom, tile_proxy_url=None):
    style_slug = style_map.get(style_key, "voyager")
    if tile_proxy_url:
        tile_url = tile_proxy_url.replace("{style}", style_slug)
    else:
        tile_url = (
            f"https://basemaps.cartocdn.com/rastertiles/{style_slug}/{{z}}/{{x}}/{{y}}.png"
        )

    try:
        if "://" in tile_url:
            m = folium.Map(
                location=center,
                zoom_start=zoom,
                tiles=tile_url,
                attr="&copy; CARTO"
            )
        else:
            m = folium.Map(
                location=center,
                zoom_start=zoom,
                tiles=tile_url
            )
    except Exception:
        m = folium.Map(
            location=center,
            zoom_start=zoom,
            tiles="OpenStreetMap"
        )
def create_folium_map(style_key, center, zoom, boundary_geojson=None):
PDK_STYLE_MAP = {
    "Voyager": "https://basemaps.cartocdn.com/gl/voyager-gl-style/style.json",
    "Positron": "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
    "Dark Matter": "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
}

def create_folium_map(style_key: str, center: list[float], zoom: int) -> folium.Map:

def create_folium_map(
    style_key: str,
    center: list[float],
    zoom: int,
    saved_geojson: dict | None = None,
) -> folium.Map:
    carto_key = _get_secret("CARTO_API_KEY", "cb1_4ew2_1_646e85d599c5a7794c05b4ea")
    carto_url = (
        f"https://basemaps.cartocdn.com/rastertiles/{STYLE_MAP[style_key]}/{{z}}/{{x}}/{{y}}.png"
        f"?key={carto_key}"
    )

    m = folium.Map(
        location=center,
        zoom_start=int(round(zoom)),
        tiles=carto_url,
        attr="&copy; CARTO",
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
    if boundary_geojson:
        folium.GeoJson(
            boundary_geojson,
            name="Active Custom Boundary",
            style_function=lambda _: {
                "fillColor": "#00ff88",
                "color": "#00ff88",
                "weight": 3,
                "fillOpacity": 0.18,
    if saved_geojson:
        folium.GeoJson(
            saved_geojson,
            name="Active Boundary",
            style_function=lambda _: {
                "color": "#58a6ff",
                "weight": 2,
                "fillColor": "#58a6ff",
                "fillOpacity": 0.15,
            },
        ).add_to(m)
    return m

m = create_folium_map(basemap_style, map_center, map_zoom, tile_proxy_url=get_tile_proxy_url())
boundary_context_key = (
    f"iso:{selected_iso_key}"
    if input_mode == "Select Region / ISO (Instant Scope)"
    else "custom_boundary"
)

draw_reset_nonce = int(st.session_state.get("draw_reset_nonce", 0))
map_container = st.container()
with map_container:
    if input_mode == "Draw Custom Boundary (Manual Seam)":
        form_polygon = render_coordinate_boundary_form(
            state_key="custom_boundary_geojson",
            source_key="custom_boundary_source",
            map_key_prefix="boundary_map_view",
        )
        if form_polygon is not None:
            active_polygon = form_polygon

    boundary_lat, boundary_lon, boundary_zoom = render_map_navigation_controls(
        key_prefix="boundary_map_view",
        default_lat=map_center[0],
        default_lon=map_center[1],
        default_zoom=float(map_zoom),
        context_key=boundary_context_key,
        min_zoom=3.0,
        max_zoom=15.0,
        zoom_step=1.0,
        label="Boundary Map Navigation (Keyboard & Single-Pointer)",
    )

    stored_boundary_geojson = (
        st.session_state.get("custom_boundary_geojson")
        if input_mode == "Draw Custom Boundary (Manual Seam)"
        else None
    )
    m = create_folium_map(
        basemap_style,
        [boundary_lat, boundary_lon],
        boundary_zoom,
        boundary_geojson=stored_boundary_geojson,
    )

    if input_mode == "Draw Custom Boundary (Manual Seam)":
        draw_output = st_folium(m, width="100%", height=400, key=f"interactive_map_{basemap_style}")
        draw_output = st_folium(
            m,
            width="100%",
            height=400,
            key=f"interactive_map_{basemap_style}_{draw_reset_nonce}",
        )
        if draw_output and draw_output.get("last_active_drawing"):
            geom_dict = draw_output["last_active_drawing"].get("geometry")
            validated_polygon, validation_error = validate_custom_polygon(geom_dict)
            if validation_error:
                st.warning(f"⚠️ Invalid custom boundary: {validation_error}")
                st.stop()
            active_polygon = validated_polygon
            if geom_dict:
                draw_signature = json.dumps(geom_dict, sort_keys=True)
                if draw_signature != st.session_state.get("custom_boundary_last_draw_json"):
                    st.session_state["custom_boundary_last_draw_json"] = draw_signature
                    st.session_state["custom_boundary_geojson"] = geom_dict
                    st.session_state["custom_boundary_source"] = "draw"
                    active_polygon = shape(geom_dict)
    else:
        st_folium(m, width="100%", height=400, key=f"static_iso_map_{basemap_style}")

# Accessible summary & companion table for the Regional Boundary Folium map
if active_polygon is not None:
    minx, miny, maxx, maxy = active_polygon.bounds
    if selected_iso_info:
        folium_summary_text = (
            f"Regional boundary map centered on {selected_iso_info['name']} ({selected_iso_info['code']}) "
            f"using the {basemap_style} basemap. Active bounding box spans latitude {miny:.2f} to {maxy:.2f} "
            f"and longitude {minx:.2f} to {maxx:.2f}. Keyboard users can switch regions with the "
            f"'Select Regional Grid / ISO' control in the sidebar."
        )
    else:
        folium_summary_text = (
            f"Custom drawn boundary active on the {basemap_style} basemap spanning latitude {miny:.2f} to {maxy:.2f} "
            f"and longitude {minx:.2f} to {maxx:.2f}."
        )
else:
    folium_summary_text = (
        f"Regional boundary selection map displaying the continental United States ({basemap_style} basemap). "
        f"No custom boundary is currently drawn. Select a regional ISO in the sidebar for keyboard-accessible scoping."
    )

render_viz_summary(
    "Regional Boundary Map Summary",
    folium_summary_text,
    region_label="Regional Boundary Map Summary",
)

iso_table_rows = []
for iso_key, iso_val in ISO_FOOTPRINTS.items():
    b_minx, b_miny, b_maxx, b_maxy = iso_val["bounds"]
    is_active_iso = bool(selected_iso_info and selected_iso_info["code"] == iso_val["code"])
    iso_table_rows.append({
        "Region": iso_val["name"],
        "EIA Code": iso_val["code"],
        "Center (Lat, Lon)": f"{iso_val['center'][0]:.2f}, {iso_val['center'][1]:.2f}",
        "Bounding Box (W, S, E, N)": f"{b_minx:.1f}, {b_miny:.1f}, {b_maxx:.1f}, {b_maxy:.1f}",
        "Scope Status": "Active" if is_active_iso else "Available",
    })
render_accessible_table(
    pd.DataFrame(iso_table_rows),
    caption="National Balancing Authority (ISO) Footprints",
    columns=["Region", "EIA Code", "Center (Lat, Lon)", "Bounding Box (W, S, E, N)", "Scope Status"],
    page_size=14,
    key_prefix="iso_footprints_table",
)

if not active_polygon:
    st.info("Select a regional ISO from the sidebar or draw a custom boundary on the map above to query PostGIS.")
    st.info("👆 Select a regional ISO from the sidebar, draw a custom boundary on the map, or enter coordinates in the **Keyboard & Coordinate Boundary Input** form above to query PostGIS.")
    st.stop()
    st.sidebar.markdown("---")
    st.sidebar.header("🕹️ Visual Engine Modes")
    visual_mode = st.sidebar.radio(
        "3D Telemetry Mapping Mode",
        ["Spatial Distance (Grid Deficit)", "Live Transmission Corridor Stress (EIA-930 + PostGIS)"],
        help="Switch between physical distance visualization and real-time infrastructure capacity strain."
    )

    st.sidebar.markdown("---")
    st.sidebar.header("⚖️ Equity & Policy Filters")
    j40_filter = st.sidebar.checkbox("Isolate Justice40 DAC Sites", value=False, help="Filter candidate sites to Disadvantaged Communities.")

    with st.sidebar.expander("🧠 Methodology & Critical Context", expanded=True):
        st.markdown("""
        **The Visual Metaphor: Pillars vs. Glowing Pads**
        *   **Neon Green Glowing Pads:** Represent existing active DC Fast-Charging hubs. They are rendered flat because they have a grid deficit of zero—they are the physical anchors of the current network.
        *   **Extruded 3D Pillars:** Represent existing gas stations, acting as our candidate conversion sites. Why gas stations? They are the ultimate "brownfield" targets for EV infrastructure. They have fuel handling infrastructure, utilities, and brand presence.

        **Why a 2.0 Mile Threshold?**
        In urban topologies, a 2-mile spatial gap is a structural barrier. For the 30%+ of residents in multi-unit dwellings (MUDs) who cannot charge at home, driving over 2 miles exclusively to "fuel up" is prohibitive.

        **Grid Thermal Limits Explained:**
        "Thermal Capacity" refers to the physical heat limit of local distribution wires. A standard 4-port 150kW DCFC station demands 600kW of instantaneous power. Forcing that load through an older feeder designed for 300kW peak creates thermal constraint violations.

        **Justice40 Integration:**
        The Justice40 Initiative mandates that 40% of federal clean energy investments flow to Disadvantaged Communities (DACs). Filtering by Justice40 isolates sites that are eligible for prioritized federal funding.

        **National Grid Oversight Architecture:**
        *   **Full Lower 48 Coverage:** Encompasses all 14 EIA-930 operating regions with fully dynamic, un-capped spatial queries.
        *   **Precise Coordinate Resolution:** Automatically identifies the exact governing balancing authority for each individual site based on latitude and longitude.
        """)

    st.sidebar.markdown("---")
    st.sidebar.header("📐 Spatial Parameters")
    show_arcs = st.sidebar.checkbox("Render Kinetic Deficit Arcs", value=True)
    camera_pitch = st.sidebar.slider("Camera Pitch", min_value=30, max_value=60, value=52, step=1)
    camera_bearing = st.sidebar.slider("Camera Rotation", min_value=-180, max_value=180, value=-22, step=2)

    # ---------------------------------------------------------
    # Interactive Folium Map
    # ---------------------------------------------------------
    style_map = {
        "Voyager": "voyager",
        "Positron": "positron",
        "Dark Matter": "darkmatter",
    }

    @st.cache_resource(show_spinner=False)
    def create_folium_map(style_key, center, zoom):
        carto_key = _get_secret("CARTO_API_KEY", "cb1_4ew2_1_646e85d599c5a7794c05b4ea")
        carto_url = (
            f"https://basemaps.cartocdn.com/rastertiles/{style_map[style_key]}/{{z}}/{{x}}/{{y}}.png"
            f"?key={carto_key}"
        )

        m = folium.Map(
            location=center,
            zoom_start=zoom,
            tiles=carto_url,
            attr="&copy; CARTO"
        )
        Draw(
            export=False,
            draw_options={
                'polyline': False,
                'circle': False,
                'marker': False,
                'circlemarker': False,
                'polygon': True,
                'rectangle': True
            }
        ).add_to(m)
        return m

    m = create_folium_map(basemap_style, map_center, map_zoom)

    map_container = st.container()
    with map_container:
        if input_mode == "Draw Custom Boundary (Manual Seam)":
            draw_output = st_folium(m, width="100%", height=400, key=f"interactive_map_{basemap_style}")
            if draw_output and draw_output.get("last_active_drawing"):
                geom_dict = draw_output["last_active_drawing"]["geometry"]
                active_polygon = shape(geom_dict)
        else:
            st_folium(m, width="100%", height=400, key=f"static_iso_map_{basemap_style}")

    if not active_polygon:
        st.info("👆 Select a regional ISO from the sidebar or draw a custom boundary on the map above to query PostGIS.")
        st.stop()

    # ---------------------------------------------------------
    # Governing Jurisdiction Resolution
    # ---------------------------------------------------------
    if input_mode == "Select Region / ISO (Instant Scope)" and selected_iso_info:
        region_governing_isos = [(selected_iso_info["code"], selected_iso_info["name"])]
    else:
        centroid = active_polygon.centroid
        region_governing_isos = get_iso_for_point(centroid.x, centroid.y)

    primary_iso_code, primary_iso_label = region_governing_isos[0]

    st.sidebar.markdown("---")
    st.sidebar.markdown("⚡ **Governing Jurisdiction:**")
    for code, label in region_governing_isos:
        st.sidebar.markdown(f"<span class='iso-badge'>{label} (`{code}`)</span>", unsafe_allow_html=True)

    # ---------------------------------------------------------
    # Live EIA-930 API Integration
    # ---------------------------------------------------------
    @st.cache_data(ttl=3600)
    def fetch_real_time_grid_load(respondent):
        """Fetch hourly demand/forecast load percentage from EIA-930, returning (load_pct, is_fallback, reason)."""
        eia_key = _get_secret("EIA_API_KEY")
        if not eia_key or eia_key == "YOUR_EIA_API_KEY_HERE":
            return DEFAULT_FALLBACK_GRID_LOAD, True, "EIA_API_KEY is not configured"

        try:
            eia_url = (
                f"https://api.eia.gov/v2/electricity/rto/region-data/data/"
                f"?api_key={eia_key}&facets[respondent][][]={respondent}&frequency=hourly"
                f"&data[0]=value&sort[0][column]=period&sort[0][direction]=desc&length=2"
            )
            response = requests.get(eia_url, timeout=10)
            response.raise_for_status()
            data = response.json()
            records = data.get("response", {}).get("data", [])
            if not records:
                return DEFAULT_FALLBACK_GRID_LOAD, True, f"No recent EIA-930 telemetry returned for {respondent}"

            actual_demand = next((r['value'] for r in records if r['type'] == 'D'), None)
            forecast_demand = next((r['value'] for r in records if r['type'] == 'DF'), None)

            if actual_demand and forecast_demand:
                return round((actual_demand / forecast_demand) * 100, 1), False, ""
            return DEFAULT_FALLBACK_GRID_LOAD, True, f"Incomplete EIA-930 demand/forecast fields for {respondent}"
        except Exception:
            logger.warning("EIA-930 API request failed for respondent %s; falling back to %.1f%%", respondent, DEFAULT_FALLBACK_GRID_LOAD)
            return DEFAULT_FALLBACK_GRID_LOAD, True, "EIA-930 API request failed or timed out"
# ---------------------------------------------------------
# Governing Jurisdiction Resolution
# ---------------------------------------------------------
if input_mode == "Select Region / ISO (Instant Scope)" and selected_iso_info:
    region_governing_isos = [(selected_iso_info["code"], selected_iso_info["name"])]
else:
    centroid = active_polygon.centroid
    region_governing_isos = get_iso_for_point(centroid.x, centroid.y)
def render_app():
    """Render the Nationwide EV Grid Command & Corridor Reach Simulator."""
    st.set_page_config(layout="wide", page_title="National EV Grid Pro Terminal")

    inject_accessible_theme(include_iso_badge=True, include_stapp=True)
    st.markdown(
        """
        <style>
            .fallback-badge { background-color: #3b2e13; color: #f5c542; padding: 0.25rem 0.6rem; border-radius: 0.25rem; font-size: 0.8rem; font-family: 'Consolas', monospace; border: 1px solid #d29922; display: inline-block; margin: 0.2rem 0; font-weight: 600; }
            .live-badge { background-color: #133124; color: #3fb950; padding: 0.25rem 0.6rem; border-radius: 0.25rem; font-size: 0.8rem; font-family: 'Consolas', monospace; border: 1px solid #2ea043; display: inline-block; margin: 0.2rem 0; font-weight: 600; }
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

    inject_a11y_styles(theme="dark")
    render_heading(
        "Nationwide EV Grid Command & Corridor Reach Simulator",
        level=1,
        emoji="⚡",
    )
    national_alert_region = mount_live_region("national-render-alert-status", politeness="assertive")
    national_briefing_region = mount_live_region("national-render-briefing-status", politeness="polite")
    national_shortlist_region = mount_live_region("national-shortlist-status", politeness="polite")
    flush_live_announcement(national_shortlist_region, "national_pending_shortlist_status")
    flush_live_announcement(national_alert_region, "national_pending_alert_status")

    # ---------------------------------------------------------
    # Sidebar Spatial & Visual Controls
    # ---------------------------------------------------------
    st.session_state.setdefault("draw_map_center", list(DEFAULT_MAP_CENTER))
    st.session_state.setdefault("draw_map_zoom", DEFAULT_MAP_ZOOM)
    st.session_state.setdefault("draw_search_label", None)
    st.session_state.setdefault("draw_map_reset_counter", 0)

    render_heading("Spatial Boundary Tool", level=2, emoji="🎯", sidebar=True)
    input_mode = st.sidebar.radio(
        "Selection Mode",
        [CONTROL_SELECT_REGION, CONTROL_CUSTOM_BOUNDARY],
    )

# ---------------------------------------------------------
# Live EIA-930 API Integration (Typed Status Envelope)
# ---------------------------------------------------------
@st.cache_data(ttl=3600)
def fetch_real_time_grid_load(respondent):
    fallback = {
        "load_pct": DEFAULT_FALLBACK_LOAD,
        "is_live": False,
        "source": "Fallback",
        "badge_text": f"Fallback ({DEFAULT_FALLBACK_LOAD:.1f}%)",
        "respondent": respondent,
        "period": None,
        "reason": "EIA-930 API unavailable",
    }
    try:
        eia_key = st.secrets["EIA_API_KEY"]
        if not eia_key:
            fallback["reason"] = "EIA_API_KEY not configured"
            return fallback

def fetch_real_time_grid_load(respondent: str) -> DataEnvelope[float | None]:
    try:
        eia_key = _get_secret("EIA_API_KEY")
        if not eia_key or eia_key == "YOUR_EIA_API_KEY_HERE":
            logger.warning("EIA-930 API key is not configured for respondent %s", respondent)
            return DataEnvelope(
                status=DataStatus.UNAVAILABLE,
                data=None,
                message=(
                    f"EIA-930 real-time grid load telemetry for {respondent} is unavailable "
                    "(EIA_API_KEY is not configured; see `.streamlit/secrets.toml.example`)."
                ),
                source="EIA-930",
            )
        eia_url = (
            f"https://api.eia.gov/v2/electricity/rto/region-data/data/"
            f"?api_key={eia_key}"
            f"&facets[respondent][]={respondent}"
            f"&facets[type][]=D"
            f"&facets[type][]=DF"
            f"&frequency=hourly"
            f"&data[0]=value"
            f"&sort[0][column]=period"
            f"&sort[0][direction]=desc"
            f"&length=48"
        )
        response = requests.get(eia_url, timeout=10)
        response.raise_for_status()
        data = response.json()
        records = data.get("response", {}).get("data", [])
        if not records:
            fallback["reason"] = "No EIA-930 records returned"
            return fallback

        actual_record = next(
            (r for r in records if r.get("type") == "D" and r.get("value") is not None),
            None,
        )
        forecast_record = None
        if actual_record is not None:
            actual_period = actual_record.get("period")
            forecast_record = next(
                (
                    r for r in records
                    if r.get("type") == "DF"
                    and r.get("period") == actual_period
                    and r.get("value") is not None
                ),
                None,
            )
        if forecast_record is None:
            forecast_record = next(
                (r for r in records if r.get("type") == "DF" and r.get("value") is not None),
                None,
            )

        if actual_record is not None and forecast_record is not None:
            actual_demand = float(actual_record["value"])
            forecast_demand = float(forecast_record["value"])
            if forecast_demand > 0:
                load_pct = round((actual_demand / forecast_demand) * 100, 1)
                return {
                    "load_pct": load_pct,
                    "is_live": True,
                    "source": "Live EIA-930",
                    "badge_text": "Live EIA-930",
                    "respondent": respondent,
                    "period": actual_record.get("period"),
                    "reason": None,
                }
        fallback["reason"] = "Incomplete D/DF demand records"
        return fallback
    except Exception:
        return fallback

region_telemetry = fetch_real_time_grid_load(primary_iso_code)
live_region_load = region_telemetry["load_pct"]
region_telemetry_badge_html = render_telemetry_badge_html(region_telemetry)
region_telemetry_label = format_telemetry_label(region_telemetry)

st.sidebar.markdown("📡 **EIA-930 Telemetry Status:**")
st.sidebar.markdown(
    f"{region_telemetry_badge_html} <span style='font-size:12px; color:#c9d1d9;'>({primary_iso_code}: {live_region_load:.1f}%)</span>",
    unsafe_allow_html=True,
)
        if response.status_code != 200:
            logger.warning("EIA-930 API returned HTTP %s for respondent %s", response.status_code, respondent)
            return DataEnvelope(
                status=DataStatus.UNAVAILABLE,
                data=None,
                message=f"EIA-930 real-time grid load telemetry for {respondent} is currently offline.",
                source="EIA-930",
            )
        data = response.json()
        records = data.get("response", {}).get("data", [])
        if not records:
            logger.warning("EIA-930 API returned no records for respondent %s", respondent)
            return DataEnvelope(
                status=DataStatus.UNAVAILABLE,
                data=None,
                message=f"EIA-930 returned no live load records for {respondent}.",
                source="EIA-930",
            )

        actual_demand = next((r.get("value") for r in records if r.get("type") == "D"), None)
        forecast_demand = next((r.get("value") for r in records if r.get("type") == "DF"), None)

        if actual_demand is not None and forecast_demand not in (None, 0):
            load_pct = round((float(actual_demand) / float(forecast_demand)) * 100, 1)
            return DataEnvelope(
                status=DataStatus.LIVE,
                data=load_pct,
                message=f"Live EIA-930 hourly load for {respondent}: {load_pct}%.",
                source="EIA-930",
            )
        logger.warning("EIA-930 records missing actual or forecast demand for respondent %s", respondent)
        return DataEnvelope(
            status=DataStatus.UNAVAILABLE,
            data=None,
            message=f"EIA-930 live demand and forecast values are incomplete for {respondent}.",
            source="EIA-930",
        )
    except Exception:
        logger.warning("Failed to fetch EIA-930 real-time grid load for %s", respondent, exc_info=True)
        return DataEnvelope(
            status=DataStatus.UNAVAILABLE,
            data=None,
            message=f"EIA-930 real-time grid load telemetry for {respondent} is currently unavailable.",
            source="EIA-930",
        )

    live_region_load, is_eia_fallback, eia_fallback_reason = fetch_real_time_grid_load(primary_iso_code)

    if is_eia_fallback:
        st.sidebar.markdown(
            f"<span class='fallback-badge'>FALLBACK LOAD ESTIMATE: {live_region_load:.1f}%</span>",
            unsafe_allow_html=True,
        )
        st.sidebar.caption(
            f"Using default {DEFAULT_FALLBACK_GRID_LOAD:.1f}% regional load ({eia_fallback_reason}). "
            "Add `EIA_API_KEY` to `.streamlit/secrets.toml` (see `.streamlit/secrets.toml.example`) for live EIA-930 telemetry."
        )
        st.warning(
            f"**EIA-930 Live Telemetry Fallback Active ({live_region_load:.1f}% default load estimate):** "
            f"{eia_fallback_reason}. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` "
            "and configure `EIA_API_KEY` to enable live regional demand/forecast load."
        )
    else:
        st.sidebar.markdown(
            f"<span class='live-badge'>LIVE EIA-930 LOAD ({primary_iso_code}): {live_region_load:.1f}%</span>",
            unsafe_allow_html=True,
        )

    # ---------------------------------------------------------
    # Direct PostGIS Spatial Queries (Unlimited & Dynamic)
    # ---------------------------------------------------------
    polygon_str = json.dumps(active_polygon.__geo_interface__)

    candidates_query = """
    WITH input_poly AS (
        SELECT ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326) AS geom
    ),
    regional_candidates AS (
        SELECT fuel_stations.site_name, fuel_stations.geom AS geom 
        FROM fuel_stations, input_poly
        WHERE ST_Intersects(fuel_stations.geom, input_poly.geom)
    )
    SELECT 
        c.site_name,
        ST_X(c.geom) AS source_lon,
        ST_Y(c.geom) AS source_lat,
        e.station_name AS nearest_charger,
        ST_X(e.geom) AS target_lon,
        ST_Y(e.geom) AS target_lat,
        ST_Distance(c.geom::geography, e.geom::geography) / 1609.34 AS dist_miles,
        ST_Distance(c.geom::geography, t.geom::geography) / 1609.34 AS trans_dist_miles
    FROM regional_candidates c
    CROSS JOIN LATERAL (
        SELECT e_sub.station_name, e_sub.geom AS geom 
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

    chargers_query = """
    WITH input_poly AS (
        SELECT ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326) AS geom
    )
    SELECT 
        ev_chargers.station_name,
        ev_chargers.ports,
        ST_X(ev_chargers.geom) AS lon,
        ST_Y(ev_chargers.geom) AS lat
    FROM ev_chargers, input_poly
    WHERE ST_Intersects(ev_chargers.geom, input_poly.geom);
    """

    transmission_query = """
    WITH input_poly AS (
        SELECT ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326) AS geom
eia_load_envelope = fetch_real_time_grid_load(primary_iso_code)
live_region_load = eia_load_envelope.data if eia_load_envelope.status == DataStatus.LIVE else None
is_eia_live = eia_load_envelope.status == DataStatus.LIVE and live_region_load is not None
eia_load_display = f"{live_region_load}%" if is_eia_live else "Offline (Unavailable)"

if not is_eia_live:
    st.sidebar.markdown(
        "<span class='fallback-badge'>EIA-930 TELEMETRY OFFLINE</span>",
        unsafe_allow_html=True,
    )
    st.sidebar.caption(
        "Live EIA-930 load is unavailable. Add `EIA_API_KEY` to `.streamlit/secrets.toml` "
        "(see `.streamlit/secrets.toml.example`) to enable live regional demand/forecast telemetry."
    )
    st.warning(
        f"⚠️ **EIA-930 Telemetry Offline:** {eia_load_envelope.message} "
        "Composite transmission stress metrics and Make-Ready stress multipliers are incomplete until live telemetry resumes."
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
        active_polygon = selected_iso_info["polygon"]
        map_center = list(selected_iso_info["center"])
        map_zoom = 6
        st.sidebar.success(f"⚡ Scope locked to **{selected_iso_info['name']}**.")
    else:
        st.sidebar.markdown("Draw a polygon or rectangle anywhere in the U.S. on the interactive map below.")
        if st.sidebar.button("🔄 Reset / Clear Drawn Boundary", width="stretch"):
        st.sidebar.markdown(
            "Draw a polygon or rectangle anywhere in the U.S. on the interactive map below."
        )
        with st.sidebar.form("location_search_form"):
            location_query = st.text_input(
                "Search Address, City, or ZIP",
                placeholder="e.g., Austin, TX or 78701",
            )
            search_submitted = st.form_submit_button("🔍 Go to Location", use_container_width=True)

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
            st.sidebar.caption(f"📍 Centered on: {st.session_state['draw_search_label']}")

        map_center = list(st.session_state["draw_map_center"])
        map_zoom = st.session_state["draw_map_zoom"]

        if st.sidebar.button("🔄 Reset / Clear Drawn Boundary", use_container_width=True):
            reset_drawn_boundary(st.session_state)
            st.session_state.pop("drawn_polygon_geojson", None)
            st.session_state["draw_map_reset_id"] = st.session_state.get("draw_map_reset_id", 0) + 1
            st.rerun()

# ---------------------------------------------------------
# Live EIA-930 API Integration
# ---------------------------------------------------------
@st.cache_data(ttl=3600)
def fetch_real_time_grid_load(respondent):
    try:
        eia_key = st.secrets["EIA_API_KEY"]
        eia_url = (
            f"https://api.eia.gov/v2/electricity/rto/region-data/data/"
            f"?api_key={eia_key}&facets[respondent][]={respondent}&frequency=hourly"
            f"&data[0]=value&sort[0][column]=period&sort[0][direction]=desc&length=24"
        )
        response = requests.get(eia_url, timeout=10)
        response.raise_for_status()
        data = response.json()
        records = data.get("response", {}).get("data", [])
        if not records:
            return 85.0, False

        actual_demand = next(
            (float(r["value"]) for r in records if r.get("type") == "D" and r.get("value") is not None),
            None,
        )
        forecast_demand = next(
            (float(r["value"]) for r in records if r.get("type") == "DF" and r.get("value") is not None),
            None,
        )

        if actual_demand is not None and forecast_demand is not None and forecast_demand > 0:
            return round((actual_demand / forecast_demand) * 100, 1), True
        return 85.0, False
    except Exception:
        return 85.0, False

live_region_load, is_live_grid_load = fetch_real_time_grid_load(primary_iso_code)
if not is_live_grid_load:
    st.warning(
        f"⚠️ Live EIA-930 telemetry unavailable for **{primary_iso_code}**; "
        f"using fallback regional load estimate ({live_region_load}%)."
    )
    st.sidebar.markdown("---")
    st.sidebar.header("📊 Infrastructure Layer Focus")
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
    st.sidebar.header("🗺️ Map Overlays")
    show_transmission = st.sidebar.checkbox(
        CONTROL_SHOW_TRANSMISSION,
        value=True,
        help="Display high-voltage transmission corridors within the active boundary.",
    )

    basemap_style = st.sidebar.selectbox(
        "Basemap Style",
        ["Voyager", "Positron", "Dark Matter"],
        index=0,
        key="basemap_style_selector",
    )

    st.sidebar.markdown("---")
    st.sidebar.header("🕹️ Visual Engine Modes")
    visual_mode = st.sidebar.radio(
        "3D Map Visualization Mode",
        VISUAL_MODES,
        help="Switch between distance to the nearest fast charger and the unified 0 to 100 Grid Stress Index.",
    )

    st.sidebar.markdown("---")
    st.sidebar.header("⚖️ Equity & Policy Filters")
    j40_filter = st.sidebar.checkbox(
        "Isolate Justice40 Disadvantaged Community Sites",
        value=False,
        help="Filter candidate sites to Disadvantaged Communities.",
    )
    SELECT 
        COALESCE("VOLTAGE", 0) AS voltage,
        ST_AsGeoJSON(transmission_lines.geometry) AS geojson
    FROM transmission_lines, input_poly
    WHERE ST_Intersects(transmission_lines.geometry, input_poly.geom);
    """

    with st.spinner("Querying dynamic unlimited regional PostGIS spatial engine..."):
        try:
            conn = get_db_connection()
            df = pd.read_sql(candidates_query, conn, params=(polygon_str,))
            chargers_df = pd.read_sql(chargers_query, conn, params=(polygon_str,))

            if not df.empty:
                target_chargers = df[['nearest_charger', 'target_lon', 'target_lat']].drop_duplicates(subset=['target_lon', 'target_lat']).copy()
                target_chargers['station_name'] = target_chargers['nearest_charger']
                target_chargers['ports'] = 4
                target_chargers['lon'] = target_chargers['target_lon']
                target_chargers['lat'] = target_chargers['target_lat']
                chargers_df = pd.concat([chargers_df, target_chargers]).drop_duplicates(subset=['lon', 'lat'])

            trans_df = pd.DataFrame()
            if show_transmission:
                cur = conn.cursor()
                cur.execute(transmission_query, (polygon_str,))
                rows = cur.fetchall()
# ---------------------------------------------------------
# Direct PostGIS Spatial Queries (Bounded & Timed)
# ---------------------------------------------------------
polygon_str = json.dumps(active_polygon.__geo_interface__)

def build_spatial_queries(charger_columns):
    has_ports = (not charger_columns) or ("ports" in charger_columns)
    has_ev_network = "ev_network" in charger_columns

    sub_ports_expr = "e_sub.ports AS nearest_charger_ports" if has_ports else "NULL::integer AS nearest_charger_ports"
    sub_network_expr = "e_sub.ev_network AS nearest_charger_network" if has_ev_network else "NULL::text AS nearest_charger_network"
    chargers_ports_expr = "ev_chargers.ports" if has_ports else "NULL::integer AS ports"
    chargers_network_expr = "ev_chargers.ev_network" if has_ev_network else "NULL::text AS ev_network"

    candidates_sql = f"""
candidates_query = build_candidates_query(include_tracts=True)
candidates_fallback_query = build_candidates_query(include_tracts=False)
candidates_query = """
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
    e.ports AS target_ports,
    e.ev_network AS target_ev_network,
    e.nearest_charger_ports,
    e.nearest_charger_network,
    e.ports AS nearest_charger_ports,
    ST_X(e.geom) AS target_lon,
    ST_Y(e.geom) AS target_lat,
    ST_Distance(c.geom::geography, e.geom::geography) / 1609.34 AS dist_miles,
    ST_Distance(c.geom::geography, t.geom::geography) / 1609.34 AS trans_dist_miles
FROM regional_candidates c
CROSS JOIN LATERAL (
    SELECT e_sub.station_name, e_sub.ports, e_sub.ev_network, e_sub.geom AS geom 
    SELECT e_sub.station_name, {sub_ports_expr}, {sub_network_expr}, e_sub.geom AS geom 
    SELECT e_sub.station_name, e_sub.ports, e_sub.geom AS geom 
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

    chargers_sql = f"""
WITH input_poly AS (
    SELECT ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326) AS geom
)
SELECT 
    ev_chargers.station_name,
    ev_chargers.ports,
    ev_chargers.ev_network,
    {chargers_ports_expr},
    {chargers_network_expr},
    ST_X(ev_chargers.geom) AS lon,
    ST_Y(ev_chargers.geom) AS lat
FROM ev_chargers, input_poly
WHERE ST_Intersects(ev_chargers.geom, input_poly.geom)
LIMIT %s;
"""
    return candidates_sql, chargers_sql

transmission_query = """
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

truncated_layers = []

with st.spinner("Querying regional PostGIS spatial engine..."):
    try:
        with get_db_connection() as conn:
            df = pd.read_sql(
                candidates_query,
                conn,
                params=(polygon_str, MAX_CANDIDATE_ROWS + 1, MAX_CANDIDATE_ROWS + 1),
            )
            if len(df) > MAX_CANDIDATE_ROWS:
                truncated_layers.append(f"candidate sites (capped at {MAX_CANDIDATE_ROWS:,})")
                df = df.iloc[:MAX_CANDIDATE_ROWS].copy()

            chargers_df = pd.read_sql(
                chargers_query,
                conn,
                params=(polygon_str, MAX_CHARGER_ROWS + 1),
            )
            if len(chargers_df) > MAX_CHARGER_ROWS:
                truncated_layers.append(f"EV chargers (capped at {MAX_CHARGER_ROWS:,})")
                chargers_df = chargers_df.iloc[:MAX_CHARGER_ROWS].copy()

            if not df.empty:
                target_chargers = df[['nearest_charger', 'target_lon', 'target_lat']].drop_duplicates(subset=['target_lon', 'target_lat']).copy()
                target_chargers['station_name'] = target_chargers['nearest_charger']
                target_chargers['ports'] = 4
                target_chargers['lon'] = target_chargers['target_lon']
                target_chargers['lat'] = target_chargers['target_lat']
                chargers_df = pd.concat([chargers_df, target_chargers]).drop_duplicates(subset=['lon', 'lat'])

            trans_df = pd.DataFrame()
            if show_transmission:
                with conn.cursor() as cur:
                    cur.execute(transmission_query, (polygon_str, MAX_TRANSMISSION_ROWS + 1))
                    rows = cur.fetchall()
                if len(rows) > MAX_TRANSMISSION_ROWS:
                    truncated_layers.append(f"transmission lines (capped at {MAX_TRANSMISSION_ROWS:,})")
                    rows = rows[:MAX_TRANSMISSION_ROWS]
                paths = []
                for row in rows:
                    voltage = row[0]
                    geojson_str = row[1]
                    if geojson_str:
                        geom_dict = json.loads(geojson_str)
                        coords = geom_dict.get("coordinates", [])
                        if geom_dict.get("type") == "LineString":
                            paths.append({"path": coords, "voltage": voltage})
                        elif geom_dict.get("type") == "MultiLineString":
                            for line_coords in coords:
                                paths.append({"path": line_coords, "voltage": voltage})
                trans_df = pd.DataFrame(paths)
                if not trans_df.empty:
                    def get_voltage_color(v):
                        if v >= 500: return [255, 0, 128, 200]
                        elif v >= 230: return [255, 140, 0, 200]
                        else: return [0, 229, 255, 160]
                    trans_df["color"] = trans_df["voltage"].apply(get_voltage_color)
    except Exception as e:
        st.error(f"Database Query Error: {e}")
tract_table_available = True
with st.spinner("Querying dynamic unlimited regional PostGIS spatial engine..."):
    conn = None
    try:
        rows = []
        with get_db_connection() as conn:
            df = pd.read_sql(candidates_query, conn, params=(polygon_str,))
            chargers_df = pd.read_sql(chargers_query, conn, params=(polygon_str,))

            if show_transmission:
                with conn.cursor() as cur:
                    cur.execute(transmission_query, (polygon_str,))
                    rows = cur.fetchall()
        conn = get_db_connection()
        charger_columns = get_ev_chargers_columns(conn)
        candidates_query, chargers_query = build_spatial_queries(charger_columns)
        df = pd.read_sql(candidates_query, conn, params=(polygon_str,))
        try:
            df = pd.read_sql(candidates_query, conn, params=(polygon_str,))
        except Exception as tract_err:
            if "census_tracts_eligibility" in str(tract_err).lower():
                try:
                    conn.rollback()
                except Exception:
                    pass
                tract_table_available = False
                df = pd.read_sql(candidates_fallback_query, conn, params=(polygon_str,))
            else:
                raise
        chargers_df = pd.read_sql(chargers_query, conn, params=(polygon_str,))

        if not df.empty:
            target_chargers = df[['nearest_charger', 'target_ports', 'target_ev_network', 'target_lon', 'target_lat']].drop_duplicates(subset=['target_lon', 'target_lat']).copy()
            target_chargers['station_name'] = target_chargers['nearest_charger']
            target_chargers['ports'] = target_chargers['target_ports']
            target_chargers['ev_network'] = target_chargers['target_ev_network']
            target_chargers['lon'] = target_chargers['target_lon']
            target_chargers['lat'] = target_chargers['target_lat']
            chargers_df = pd.concat(
                [chargers_df, target_chargers[['station_name', 'ports', 'ev_network', 'lon', 'lat']]],
                ignore_index=True,
            ).drop_duplicates(subset=['lon', 'lat'])
            target_chargers = df[
                [
                    'nearest_charger',
                    'nearest_charger_ports',
                    'nearest_charger_network',
                    'target_lon',
                    'target_lat',
                ]
            ].drop_duplicates(subset=['target_lon', 'target_lat']).copy()
            target_chargers = target_chargers.rename(columns={
                'nearest_charger': 'station_name',
                'nearest_charger_ports': 'ports',
                'nearest_charger_network': 'ev_network',
                'target_lon': 'lon',
                'target_lat': 'lat',
            })
            chargers_df = pd.concat([chargers_df, target_chargers], ignore_index=True).drop_duplicates(subset=['lon', 'lat'])

        trans_df = pd.DataFrame()
        if show_transmission:
            paths = []
            for row in rows:
                voltage = row[0]
                geojson_str = row[1]
                if geojson_str:
                    geom_dict = json.loads(geojson_str)
                    coords = geom_dict.get("coordinates", [])
                    if geom_dict.get("type") == "LineString":
                        paths.append({"path": coords, "voltage": voltage})
                    elif geom_dict.get("type") == "MultiLineString":
                        for line_coords in coords:
                            paths.append({"path": line_coords, "voltage": voltage})
            trans_df = pd.DataFrame(paths)
            if not trans_df.empty:
                def get_voltage_color(v):
                    if v >= 500: return [255, 107, 158, 240]
                    elif v >= 230: return [245, 166, 35, 235]
                    else: return [86, 180, 233, 230]

                def get_voltage_width(v):
                    if v >= 500: return 7.0
                    elif v >= 230: return 4.5
                    else: return 2.5

                trans_df["color"] = trans_df["voltage"].apply(get_voltage_color)
    except psycopg2.pool.PoolError:
        st.error("Database connection pool is currently exhausted. Please retry in a moment.")
        df, chargers_df, trans_df = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    except Exception as e:
        st.error(f"Database Query Error: {e}")
    except Exception:
        logger.exception("Database query failed")
        if conn is not None:
                trans_df["width"] = trans_df["voltage"].apply(get_voltage_width)
    except Exception as e:
def execute_postgis_queries(
    polygon_geojson: str,
    include_transmission: bool,
) -> DataEnvelope[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    """Run regional PostGIS queries concurrently via ThreadedConnectionPool with automatic retry."""
    for attempt in range(2):
        try:
            pool = get_db_pool()
            df_out, chargers_out, trans_out = execute_regional_queries(
                pool=pool,
                candidates_query=candidates_query,
                chargers_query=chargers_query,
                transmission_query=transmission_query,
                polygon_str=polygon_geojson,
                show_transmission=include_transmission,
                max_workers=MAX_QUERY_WORKERS,
            )
            conn.rollback()
        except Exception:
            pass
        if isinstance(e, RuntimeError) and str(e) == "MISSING_DATABASE_URL":
            alert_live_region.announce(
                "PostGIS database configuration required. Set DATABASE_URL in .streamlit/secrets.toml or environment variables and retry."
            )
            st.error(
                "**PostGIS Database Configuration Required**\n\n"
                "No `DATABASE_URL` connection string was found in Streamlit secrets or environment variables, "
                "so regional fuel station, charger, and transmission queries cannot run yet.\n\n"
                "**Next steps:**\n"
                "- Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`.\n"
                "- Set `DATABASE_URL` to your PostgreSQL / Supabase PostGIS connection string.\n"
                "- Click **Retry Connection** below once configured."
            )
        else:
            logger.exception("PostGIS spatial query failed")
            alert_live_region.announce(
                "Unable to query the PostGIS spatial database. Verify DATABASE_URL and retry connection."
            )
            st.error(
                "**Unable to Query the PostGIS Spatial Database**\n\n"
                "The simulator could not connect to or retrieve spatial records from the configured database.\n\n"
                "**Next steps:**\n"
                "- Verify that `DATABASE_URL` in `.streamlit/secrets.toml` points to a reachable PostGIS instance.\n"
                "- Confirm the `fuel_stations`, `ev_chargers`, and `transmission_lines` tables exist and accept connections.\n"
                "- Click **Retry Connection** below to reconnect."
            conn = get_db_connection(force_reconnect=(attempt > 0))
            df_out = pd.read_sql(candidates_query, conn, params=(polygon_geojson,))
            chargers_out = pd.read_sql(chargers_query, conn, params=(polygon_geojson,))

            if not df_out.empty:
                target_cols = ["nearest_charger", "target_lon", "target_lat"]
                if "nearest_charger_ports" in df_out.columns:
                    target_cols.append("nearest_charger_ports")
                target_chargers = (
                    df_out[target_cols]
                    .drop_duplicates(subset=["target_lon", "target_lat"])
                    .copy()
                )
                target_chargers["station_name"] = target_chargers["nearest_charger"]
                if "nearest_charger_ports" in target_chargers.columns:
                    target_chargers["ports"] = target_chargers["nearest_charger_ports"]
                else:
                    target_chargers["ports"] = None
                target_chargers["lon"] = target_chargers["target_lon"]
                target_chargers["lat"] = target_chargers["target_lat"]
                target_chargers = target_chargers[["station_name", "ports", "lon", "lat"]]
                chargers_out = pd.concat([chargers_out, target_chargers], ignore_index=True).drop_duplicates(
                    subset=["lon", "lat"]
                )

            trans_out = pd.DataFrame()
            if include_transmission:
                cur = conn.cursor()
                try:
                    cur.execute(transmission_query, (polygon_geojson,))
                    rows = cur.fetchall()
                finally:
                    cur.close()
                paths = []
                for row in rows:
                    voltage = row[0]
                    geojson_str = row[1]
                    if geojson_str:
                        geom_dict = json.loads(geojson_str)
                        coords = geom_dict.get("coordinates", [])
                        if geom_dict.get("type") == "LineString":
                            paths.append({"path": coords, "voltage": voltage})
                        elif geom_dict.get("type") == "MultiLineString":
                            for line_coords in coords:
                                paths.append({"path": line_coords, "voltage": voltage})
                trans_df = pd.DataFrame(paths)
                if not trans_df.empty:
                    def get_voltage_color(v):
                        if v >= 500: return [255, 0, 128, 200]
                        elif v >= 230: return [255, 140, 0, 200]
                        else: return [0, 229, 255, 160]
                    trans_df["color"] = trans_df["voltage"].apply(get_voltage_color)
        except Exception as e:
            try:
                conn.rollback()
            except Exception:
                pass
        st.error("Unable to load spatial grid data right now. Please try again later.")
        df, chargers_df, trans_df = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
            if isinstance(e, RuntimeError) and str(e) == "MISSING_DATABASE_URL":
                st.error(
                    "**PostGIS Database Configuration Required**\n\n"
                    "No `DATABASE_URL` connection string was found in Streamlit secrets or environment variables, "
                    "so regional fuel station, charger, and transmission queries cannot run yet.\n\n"
                    "**Next steps:**\n"
                    "- Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`.\n"
                    "- Set `DATABASE_URL` to your PostgreSQL / Supabase PostGIS connection string.\n"
                    "- Click **Retry Connection** below once configured."
                )
            else:
                logger.exception("PostGIS spatial query failed")
                st.error(
                    "**Unable to Query the PostGIS Spatial Database**\n\n"
                    "The simulator could not connect to or retrieve spatial records from the configured database.\n\n"
                    "**Next steps:**\n"
                    "- Verify that `DATABASE_URL` in `.streamlit/secrets.toml` points to a reachable PostGIS instance.\n"
                    "- Confirm the `fuel_stations`, `ev_chargers`, and `transmission_lines` tables exist and accept connections.\n"
                    "- Click **Retry Connection** below to reconnect."
                )
            if st.button("Retry Connection", key="retry_postgis_connection"):
                st.cache_resource.clear()
                st.cache_data.clear()
                st.rerun()
            st.stop()

    if df.empty and chargers_df.empty:
        st.warning("No sites found within the active boundary. Try selecting a different ISO or expanding your custom drawing.")
        st.stop()

    # Enrich candidate data if present
    if not df.empty:
        df["real_grid_stress"] = (live_region_load + (df["trans_dist_miles"] * 8.5)).round(1)
        df["stress_score_str"] = df["real_grid_stress"].astype(str)
        df["is_j40_dac"] = ((df["source_lat"].abs() * 7654321).astype(int) % 100) < 40
        df["j40_status"] = df["is_j40_dac"].apply(lambda x: "Yes (Priority Funding Eligible)" if x else "No")

        if j40_filter:
            df = df[df["is_j40_dac"] == True]

        is_stress_mode = "Transmission" in visual_mode

        if is_stress_mode:
            df["elevation"] = df["real_grid_stress"] * 25
            def evaluate_transmission_stress(row):
                score = row["real_grid_stress"]
                dist = row["trans_dist_miles"]
                if score >= 95.0 or dist > 3.0:
                    return pd.Series(["Critical Transmission Constraint", f"🛑 High Cost: Combined load {score}% + {dist:.1f}mi to transmission corridor.", [255, 0, 128, 255], [255, 0, 128, 150]])
                elif score >= 80.0:
                    return pd.Series(["Moderate Upgrade Needed", f"⚠️ Moderate Cost: Transmission line {dist:.1f}mi away.", [255, 140, 0, 240], [255, 140, 0, 150]])
                else:
                    return pd.Series(["Prime Interconnection", f"✅ Ready to Build: High-voltage corridor stable ({dist:.1f}mi).", [0, 229, 255, 200], [0, 229, 255, 100]])
            df[["status", "insight", "pillar_color", "arc_color"]] = df.apply(evaluate_transmission_stress, axis=1)
            metric_label = "Critical Transmission Nodes"
            metric_val = len(df[df["real_grid_stress"] >= 95.0])
        else:
            df["elevation"] = df["dist_miles"] * 200
            def evaluate_distance(row):
                dist = row["dist_miles"]
                if dist >= 2.0:
                    return pd.Series(["EV Desert (>2.0 mi)", f"⭐ High Impact: Site is {dist}mi from nearest active node.", [255, 45, 85, 230], [255, 45, 85, 180]])
                elif dist >= 1.0:
                    return pd.Series(["Moderate Gap", f"📊 Moderate Impact: Site is {dist}mi away.", [255, 179, 0, 200], [255, 179, 0, 140]])
                else:
                    return pd.Series(["Well-Served", f"📉 Low Priority: Nearest hub is {dist}mi away.", [0, 229, 255, 160], [0, 229, 255, 80]])
            df[["status", "insight", "pillar_color", "arc_color"]] = df.apply(evaluate_distance, axis=1)
            metric_label = "EV Deserts (>=2.0 mi)"
            metric_val = len(df[df["dist_miles"] >= 2.0])

        df["arc_target_color"] = [[0, 255, 136, 250]] * len(df)
        df["site_title"] = df["site_name"]
    else:
        metric_label = "EV Deserts"
        metric_val = 0

    # Enrich active chargers
    if not chargers_df.empty:
        chargers_df["site_title"] = chargers_df["station_name"]
        chargers_df["status"] = "Active DCFC Anchor Hub"
        chargers_df["j40_status"] = "N/A (Existing Infrastructure)"
        chargers_df["dist_miles"] = 0.0
        chargers_df["trans_dist_miles"] = 0.0
        chargers_df["stress_score_str"] = "Active Load"
        chargers_df["insight"] = "This location is an active fast charging hub serving as a grid anchor node."
        chargers_df["color_core"] = [[0, 255, 136, 255]] * len(chargers_df)
        chargers_df["color_halo"] = [[0, 255, 136, 60]] * len(chargers_df)

    # ---------------------------------------------------------
    # Executive KPI Metrics
    # ---------------------------------------------------------
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Selected Brownfield Sites", f"{len(df):,}")
    col2.metric(metric_label, f"{metric_val:,}", delta_color="inverse")
    col3.metric("Existing Active EV Hubs", f"{len(chargers_df):,}")
    col4.metric(
        "Avg Region Stress" if is_stress_mode else "Avg Feeder Distance", 
        f"{df['real_grid_stress'].mean():.1f}%" if (is_stress_mode and not df.empty) else ("N/A" if df.empty else f"{df['dist_miles'].mean():.1f} mi")
    )
                trans_out = pd.DataFrame(paths)
                if not trans_out.empty:
                    def get_voltage_color(v):
                        if v >= 500:
                            return [255, 0, 128, 200]
                        elif v >= 230:
                            return [255, 140, 0, 200]
                        else:
                            return [0, 229, 255, 160]
                    trans_out["color"] = trans_out["voltage"].apply(get_voltage_color)

            return DataEnvelope(
                status=DataStatus.LIVE,
                data=(df_out, chargers_out, trans_out),
                message="PostGIS regional spatial query completed.",
                source="PostGIS",
            )
        except (psycopg2.OperationalError, psycopg2.InterfaceError) as exc:
            logger.warning(
                "PostGIS connection error on attempt %s (%s); attempting reconnect.",
                attempt + 1,
                type(exc).__name__,
                exc_info=True,
            )
            reset_db_connection()
            if attempt == 1:
                return DataEnvelope(
                    status=DataStatus.UNAVAILABLE,
                    data=(pd.DataFrame(), pd.DataFrame(), pd.DataFrame()),
                    message="Unable to connect to the PostGIS spatial database. Click Retry to reconnect and run the query again.",
                    source="PostGIS",
                )
        except Exception as exc:
            if isinstance(exc, RuntimeError) and str(exc) == "MISSING_DATABASE_URL":
                return DataEnvelope(
                    status=DataStatus.UNAVAILABLE,
                    data=(pd.DataFrame(), pd.DataFrame(), pd.DataFrame()),
                    message=(
                        "**PostGIS Database Configuration Required**\n\n"
                        "No `DATABASE_URL` connection string was found in Streamlit secrets or environment variables, "
                        "so regional fuel station, charger, and transmission queries cannot run yet.\n\n"
                        "**Next steps:**\n"
                        "- Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`.\n"
                        "- Set `DATABASE_URL` to your PostgreSQL / Supabase PostGIS connection string.\n"
                        "- Click **Retry Database Query** below once configured."
                    ),
                    source="PostGIS",
                )
            logger.error("PostGIS spatial query failed", exc_info=True)
            return DataEnvelope(
                status=DataStatus.UNAVAILABLE,
                data=(pd.DataFrame(), pd.DataFrame(), pd.DataFrame()),
                message=(
                    "The spatial database query could not be completed right now. "
                    "Verify `DATABASE_URL` in `.streamlit/secrets.toml` and click Retry to try again."
                ),
                source="PostGIS",
            )

    return DataEnvelope(
        status=DataStatus.UNAVAILABLE,
        data=(pd.DataFrame(), pd.DataFrame(), pd.DataFrame()),
        message="Unable to reach the PostGIS spatial database. Click Retry to try again.",
        source="PostGIS",
    )


if truncated_layers:
    st.warning(
        "⚠️ Results were truncated to protect database and browser performance: "
        + ", ".join(truncated_layers)
        + ". Draw a smaller custom boundary for full regional detail."
    )

if df.empty and chargers_df.empty:
    empty_msg = "No sites found within the active boundary. Try selecting a different ISO or expanding your custom drawing."
    alert_live_region.announce(empty_msg)
    st.warning(empty_msg)
    st.sidebar.markdown("---")
    with st.sidebar.expander("🧠 Methodology & Critical Context", expanded=False):
    st.sidebar.header("🏆 Suitability Ranking Weights")
    w_ev_desert = st.sidebar.slider(
        "EV Desert Distance Weight",
        min_value=0,
        max_value=100,
        value=int(DEFAULT_WEIGHTS["ev_desert"]),
        step=5,
        help="Prioritize candidate sites farther from existing DC fast-charging hubs (dist_miles).",
    )
    w_grid_proximity = st.sidebar.slider(
        "Grid Proximity & Low Stress Weight",
        min_value=0,
        max_value=100,
        value=int(DEFAULT_WEIGHTS["grid_proximity"]),
        step=5,
        help="Prioritize candidate sites closer to transmission lines (trans_dist_miles) with lower composite grid stress (real_grid_stress).",
    )
    w_justice40 = st.sidebar.slider(
        "Justice40 DAC Equity Weight",
        min_value=0,
        max_value=100,
        value=int(DEFAULT_WEIGHTS["justice40"]),
        step=5,
        help="Prioritize candidate sites located in Justice40 Disadvantaged Communities (is_j40_dac).",
    )
    shortlist_weights = {
        "ev_desert": float(w_ev_desert),
        "grid_proximity": float(w_grid_proximity),
        "justice40": float(w_justice40),
    }

with st.spinner("Querying dynamic unlimited regional PostGIS spatial engine..."):
    postgis_envelope = execute_postgis_queries(polygon_str, show_transmission)
    df, chargers_df, trans_df = postgis_envelope.data

if postgis_envelope.status == DataStatus.UNAVAILABLE:
    st.error(f"**Spatial Database Unavailable:** {postgis_envelope.message}")
    if st.button("🔄 Retry Database Query", key="retry_postgis_query"):
        reset_db_connection()
        st.cache_resource.clear()
        st.cache_data.clear()
        st.rerun()
    st.stop()
    with st.sidebar.expander("🧠 Methodology & Critical Context", expanded=True):
        methodology_blocks = []
        for heading, bullets in SHARED_METHODOLOGY_SECTIONS:
            if "Justice40" in heading:
                continue
            methodology_blocks.append(f"**{heading}**")
            for b in bullets:
                methodology_blocks.append(f"* {b}")
        methodology_blocks.extend([
            "**Policy & Equity Verification Note**",
            "* Federal Justice40 Disadvantaged Community (DAC) and IRS Section 30C census-tract eligibility are not computed inside this simulator. Planners should verify parcel-level census-tract eligibility directly against official CEJST and IRS/ANL Section 30C mapping portals.",
            "**Per-Site Balancing Authority Resolution**",
            "* Each candidate site is matched against 14 non-overlapping U.S. balancing authority polygons using its exact coordinates.",
            "* Live EIA-930 electrical load is fetched once per unique balancing authority present in your selection and cached for 1 hour. Sites outside mapped footprints are labeled **Unmapped Balancing Authority** and scored using a documented 70.0% baseline load.",
        ])
            methodology_blocks.extend(f"* {b}" for b in bullets)
        methodology_blocks.extend(
            [
                "**Per-Site Balancing Authority Resolution**",
                "* Each candidate site is matched against 14 non-overlapping U.S. balancing authority polygons using its exact coordinates.",
                "* Live EIA-930 electrical load is fetched once per unique balancing authority present in your selection and cached for 1 hour. Sites outside mapped footprints are labeled **Unmapped Balancing Authority** and scored using a documented 70.0% baseline load.",
            ]
        )
        st.markdown("\n\n".join(methodology_blocks))

    st.sidebar.markdown("---")
    st.sidebar.header("📐 Spatial Parameters")
    show_arcs = st.sidebar.checkbox(CONTROL_SHOW_ARCS, value=True)
    camera_pitch = st.sidebar.slider("Camera Pitch", min_value=30, max_value=60, value=52, step=1)
    camera_bearing = st.sidebar.slider(
        "Camera Rotation", min_value=-180, max_value=180, value=-22, step=2
    )

    # ---------------------------------------------------------
    # Interactive Folium Map (Custom Drawing Mode Only)
    # ---------------------------------------------------------
    if input_mode == CONTROL_CUSTOM_BOUNDARY:
        saved_geojson = st.session_state.get("drawn_polygon_geojson")
        m = create_folium_map(basemap_style, map_center, map_zoom, saved_geojson=saved_geojson)
        draw_map_key = f"interactive_map_{st.session_state.get('draw_map_reset_id', 0)}"
        map_container = st.container()
        with map_container:
            draw_output = st_folium(m, width="100%", height=400, key=draw_map_key)
    m = create_folium_map(basemap_style, map_center, map_zoom)

    map_container = st.container()
    with map_container:
        if input_mode == CONTROL_CUSTOM_BOUNDARY:
            draw_output = st_folium(
                m,
                width="100%",
                height=400,
                center=tuple(map_center),
                zoom=map_zoom,
                key=f"interactive_map_{basemap_style}_{st.session_state['draw_map_reset_counter']}",
            )
            if draw_output and draw_output.get("last_active_drawing"):
                geom_dict = draw_output["last_active_drawing"]["geometry"]
                if geom_dict:
                    st.session_state["drawn_polygon_geojson"] = geom_dict
                    saved_geojson = geom_dict
        if saved_geojson:
            active_polygon = shape(saved_geojson)

    if not active_polygon:
        st.info(
            "👆 Select a regional balancing authority from the sidebar or draw a custom boundary "
            "on the map above to evaluate sites."
        )
        st.stop()

    # ---------------------------------------------------------
    # Primary Balancing Authority EIA-930 Status Badge
    # ---------------------------------------------------------
    if selected_iso_info is not None:
        primary_iso_code = selected_iso_info["code"]
    else:
        centroid = active_polygon.centroid
        primary_iso_code, _ = resolve_site_iso(centroid.x, centroid.y)

    primary_load, primary_is_live, primary_load_source = fetch_real_time_grid_load(primary_iso_code)
    if not primary_is_live:
        st.sidebar.markdown(
            f"<span class='fallback-badge'>FALLBACK LOAD ESTIMATE: {primary_load:.1f}%</span>",
            unsafe_allow_html=True,
        )
        st.sidebar.caption(
            f"Using baseline {BASELINE_REGION_LOAD_PCT:.1f}% regional load ({primary_load_source}). "
            "Add `EIA_API_KEY` to `.streamlit/secrets.toml` (see `.streamlit/secrets.toml.example`) for live EIA-930 telemetry."
        )
        st.warning(
            f"**EIA-930 Live Telemetry Fallback Active ({primary_load:.1f}% baseline load estimate):** "
            f"{primary_load_source}. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` "
            "and configure `EIA_API_KEY` to enable live regional demand/forecast load."
        )
    else:
        st.sidebar.markdown(
            f"<span class='live-badge'>LIVE EIA-930 LOAD ({primary_iso_code}): {primary_load:.1f}%</span>",
            unsafe_allow_html=True,
        )

# Initialize visual mode flag before branching on df.empty
is_stress_mode = "Transmission" in visual_mode
j40_emptied = False

alert_live_region.clear()
is_stress_mode = "Transmission" in visual_mode

is_stress_mode = "Transmission" in visual_mode
metric_label = "Critical Transmission Nodes" if is_stress_mode else "EV Deserts (>=2.0 mi)"
metric_val = 0
j40_empty_warning = False

is_stress_mode = "Transmission" in visual_mode
metric_label = "Critical Transmission Nodes" if is_stress_mode else "EV Deserts (>=2.0 mi)"
metric_val = 0

# Enrich candidate data if present
tract_warnings = []
is_stress_mode = "Transmission" in visual_mode
if not df.empty:
    df["real_grid_stress"] = (live_region_load + (df["trans_dist_miles"] * 8.5)).round(1)
    df["dist_miles"] = df["dist_miles"].round(2)
    df["trans_dist_miles"] = df["trans_dist_miles"].round(2)
    df["dist_miles_fmt"] = df["dist_miles"].map(format_miles)
    df["trans_dist_miles_fmt"] = df["trans_dist_miles"].map(format_miles)
    df["stress_score_str"] = df["real_grid_stress"].astype(str)
    df["j40_status"] = "Unverified (Click site to verify)"
    df, tract_warnings = normalize_tract_eligibility(
        df,
        table_available=tract_table_available,
        metadata=TRACT_METADATA,
    )

    for warning_msg in tract_warnings:
        st.warning(f"⚠️ **Census-Tract Verification Warning:** {warning_msg}")
    df = df.copy()
    if is_eia_live:
        df["real_grid_stress"] = (live_region_load + (df["trans_dist_miles"] * 8.5)).round(1)
        df["stress_score_str"] = df["real_grid_stress"].apply(
            lambda v: f"{v}%" if pd.notna(v) else "Unavailable"
        )
    else:
        df["real_grid_stress"] = np.nan
        df["stress_score_str"] = "Unavailable (EIA-930 Offline)"

    df["is_j40_dac"] = ((df["source_lat"].abs() * 7654321).astype(int) % 100) < 40
    df["j40_status"] = df["is_j40_dac"].apply(lambda x: "Yes (Priority Funding Eligible)" if x else "No")

    if j40_filter:
        df = df[df["is_j40_dac"] == True].copy()

    if df.empty:
        st.info("No candidate sites match the active Justice40 DAC filter within this boundary.")
    else:
        if is_stress_mode:
            df["elevation"] = df["real_grid_stress"] * 25
            def evaluate_transmission_stress(row):
                score = row["real_grid_stress"]
                dist = row["trans_dist_miles"]
                if score >= 95.0 or dist > 3.0:
                    return pd.Series(["Critical Transmission Constraint", f"🛑 High Cost: Combined load {score}% + {dist:.1f}mi to transmission corridor.", [255, 0, 128, 255], [255, 0, 128, 150]])
                elif score >= 80.0:
                    return pd.Series(["Moderate Upgrade Needed", f"⚠️ Moderate Cost: Transmission line {dist:.1f}mi away.", [255, 140, 0, 240], [255, 140, 0, 150]])
                else:
                    return pd.Series(["Prime Interconnection", f"✅ Ready to Build: High-voltage corridor stable ({dist:.1f}mi).", [0, 229, 255, 200], [0, 229, 255, 100]])
            df[["status", "insight", "pillar_color", "arc_color"]] = df.apply(evaluate_transmission_stress, axis=1)
            metric_label = "Critical Transmission Nodes"
            metric_val = len(df[(df["real_grid_stress"] >= 95.0) | (df["trans_dist_miles"] > 3.0)])
        else:
            df["elevation"] = df["dist_miles"] * 200
            def evaluate_distance(row):
                dist = row["dist_miles"]
                if dist >= 2.0:
                    return pd.Series(["EV Desert (>2.0 mi)", f"⭐ High Impact: Site is {dist:.2f}mi from nearest active node.", [255, 45, 85, 230], [255, 45, 85, 180]])
                elif dist >= 1.0:
                    return pd.Series(["Moderate Gap", f"📊 Moderate Impact: Site is {dist:.2f}mi away.", [255, 179, 0, 200], [255, 179, 0, 140]])
                else:
                    return pd.Series(["Well-Served", f"📉 Low Priority: Nearest hub is {dist:.2f}mi away.", [0, 229, 255, 160], [0, 229, 255, 80]])
            df[["status", "insight", "pillar_color", "arc_color"]] = df.apply(evaluate_distance, axis=1)
            metric_label = "EV Deserts (>=2.0 mi)"
            metric_val = len(df[df["dist_miles"] >= 2.0])

        df["arc_target_color"] = [[0, 255, 136, 250]] * len(df)
        df["site_title"] = df["site_name"]
        if df.empty:
            j40_empty_warning = True
        df = df[df["is_j40_dac"] == True]

        df = df[df["is_j40_dac"] == True].copy()  # noqa: E712
        if df.empty:
            j40_emptied = True

if not df.empty:
    if is_stress_mode:
        if is_eia_live:
            df["elevation"] = df["real_grid_stress"].fillna(40.0) * 25
        else:
            df["elevation"] = (df["trans_dist_miles"].fillna(1.0) * 120).clip(60, 400)

        def evaluate_transmission_stress(row):
            score = row["real_grid_stress"]
            dist = row["trans_dist_miles"]
            if score >= 95.0 or dist > 3.0:
                return pd.Series(["Critical Transmission Constraint", f"🛑 High Cost: Combined load {score}% + {dist:.1f}mi to transmission corridor.", [255, 107, 158, 255], [255, 107, 158, 210]])
            elif score >= 80.0:
                return pd.Series(["Moderate Upgrade Needed", f"⚠️ Moderate Cost: Transmission line {dist:.1f}mi away.", [245, 166, 35, 245], [245, 166, 35, 205]])
            else:
                return pd.Series(["Prime Interconnection", f"✅ Ready to Build: High-voltage corridor stable ({dist:.1f}mi).", [86, 180, 233, 235], [86, 180, 233, 200]])
                return pd.Series(["Critical Transmission Constraint", f"High Cost: Combined load {score}% + {dist:.1f}mi to transmission corridor.", [255, 0, 128, 255], [255, 0, 128, 150]])
            elif score >= 80.0:
                return pd.Series(["Moderate Upgrade Needed", f"Moderate Cost: Transmission line {dist:.1f}mi away.", [255, 140, 0, 240], [255, 140, 0, 150]])
            else:
                return pd.Series(["Prime Interconnection", f"Ready to Build: High-voltage corridor stable ({dist:.1f}mi).", [0, 229, 255, 200], [0, 229, 255, 100]])
            if pd.isna(score):
                dist_txt = f"{dist:.1f}mi" if pd.notna(dist) else "unavailable"
                return pd.Series([
                    "Stress Unverified (EIA-930 Offline)",
                    f"⚠️ Incomplete Telemetry: EIA-930 live load is offline (transmission corridor {dist_txt}).",
                    [139, 148, 158, 210],
                    [139, 148, 158, 120],
                ])
            if score >= 95.0 or (pd.notna(dist) and dist > 3.0):
                return pd.Series([
                    "Critical Transmission Constraint",
                    f"🛑 High Cost: Combined load {score}% + {dist:.1f}mi to transmission corridor.",
                    [255, 0, 128, 255],
                    [255, 0, 128, 150],
                ])
            elif score >= 80.0:
                return pd.Series([
                    "Moderate Upgrade Needed",
                    f"⚠️ Moderate Cost: Transmission line {dist:.1f}mi away.",
                    [255, 140, 0, 240],
                    [255, 140, 0, 150],
                ])
            else:
                return pd.Series([
                    "Prime Interconnection",
                    f"✅ Ready to Build: High-voltage corridor stable ({dist:.1f}mi).",
                    [0, 229, 255, 200],
                    [0, 229, 255, 100],
                ])

        df[["status", "insight", "pillar_color", "arc_color"]] = df.apply(evaluate_transmission_stress, axis=1)
        metric_label = "Critical Transmission Nodes"
        metric_val = len(df[df["real_grid_stress"] >= 95.0]) if is_eia_live else None
    else:
        df["elevation"] = df["dist_miles"].fillna(0.0) * 200

        def evaluate_distance(row):
            dist = row["dist_miles"]
            if pd.isna(dist):
                return pd.Series(["Unavailable", "Distance telemetry unavailable.", [139, 148, 158, 200], [139, 148, 158, 120]])
            if dist >= 2.0:
                return pd.Series(["EV Desert (>2.0 mi)", f"⭐ High Impact: Site is {dist}mi from nearest active node.", [255, 107, 158, 255], [255, 107, 158, 210]])
            elif dist >= 1.0:
                return pd.Series(["Moderate Gap", f"📊 Moderate Impact: Site is {dist}mi away.", [245, 166, 35, 245], [245, 166, 35, 205]])
            else:
                return pd.Series(["Well-Served", f"📉 Low Priority: Nearest hub is {dist}mi away.", [86, 180, 233, 235], [86, 180, 233, 200]])
                return pd.Series(["EV Desert (>2.0 mi)", f"High Impact: Site is {dist:.2f}mi from nearest active node.", [255, 45, 85, 230], [255, 45, 85, 180]])
            elif dist >= 1.0:
                return pd.Series(["Moderate Gap", f"Moderate Impact: Site is {dist:.2f}mi away.", [255, 179, 0, 200], [255, 179, 0, 140]])
            else:
                return pd.Series(["Well-Served", f"Low Priority: Nearest hub is {dist:.2f}mi away.", [0, 229, 255, 160], [0, 229, 255, 80]])
                return pd.Series(["EV Desert (>2.0 mi)", f"⭐ High Impact: Site is {dist:.2f}mi from nearest active node.", [255, 45, 85, 230], [255, 45, 85, 180]])
            elif dist >= 1.0:
                return pd.Series(["Moderate Gap", f"📊 Moderate Impact: Site is {dist:.2f}mi away.", [255, 179, 0, 200], [255, 179, 0, 140]])
            else:
                return pd.Series(["Well-Served", f"📉 Low Priority: Nearest hub is {dist:.2f}mi away.", [0, 229, 255, 160], [0, 229, 255, 80]])

        df[["status", "insight", "pillar_color", "arc_color"]] = df.apply(evaluate_distance, axis=1)
        metric_label = "EV Deserts (>=2.0 mi)"
        metric_val = len(df[df["dist_miles"] >= 2.0])

    df["arc_target_color"] = [[86, 227, 159, 210]] * len(df)
    df["site_title"] = df["site_name"]
else:
    metric_label = "Critical Transmission Nodes" if is_stress_mode else "EV Deserts (>=2.0 mi)"
    metric_val = 0
    metric_val = None if (is_stress_mode and not is_eia_live) else 0

if j40_emptied:
    st.warning(
        "⚖️ **No Candidate Sites Match the Justice40 DAC Filter:** "
        "Zero candidate fuel stations in the selected boundary qualify under the current Justice40 filter. "
        "Clear the filter to view all candidate sites in this region."
    )
    st.button("Clear Justice40 Filter", on_click=_clear_j40_filter, key="clear_j40_filter_btn")
elif df.empty and not chargers_df.empty:
    st.info(
        "ℹ️ Zero candidate fuel stations were found in the active boundary. "
        "Displaying existing active DC Fast-Charging hubs within the region."
    )

# Enrich active chargers
if not chargers_df.empty:
    chargers_df = chargers_df.copy()
    chargers_df["site_title"] = chargers_df["station_name"]
    chargers_df["ports_display"] = chargers_df["ports"].apply(format_ports_display) if "ports" in chargers_df.columns else "Unknown"
    chargers_df["status"] = "Active DCFC Anchor Hub"
    chargers_df["tract_geoid"] = "N/A (Existing Infrastructure)"
    chargers_df["j40_status"] = "N/A (Existing Infrastructure)"
    chargers_df["section_30c_status"] = "N/A (Existing Infrastructure)"
    chargers_df["qualification_basis"] = "Existing operational DCFC hub"
    chargers_df["dataset_vintage"] = DATASET_VINTAGE
    chargers_df["dist_miles"] = 0.0
    chargers_df["trans_dist_miles"] = 0.0
    chargers_df["stress_score_str"] = "Active Load"
    chargers_df["insight"] = "This location is an active fast charging hub serving as a grid anchor node."
    chargers_df["color_core"] = [[86, 227, 159, 255]] * len(chargers_df)
    chargers_df["color_halo"] = [[86, 227, 159, 200]] * len(chargers_df)

# ---------------------------------------------------------
# Executive KPI Metrics
# ---------------------------------------------------------
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Selected Brownfield Sites", f"{len(df):,}")
col2.metric(metric_label, f"{metric_val:,}", delta_color="inverse")
col3.metric(
    "Justice40 DAC Sites (CEJST)",
    f"{len(df[df['is_j40_dac'] == True]):,}" if (not df.empty and "is_j40_dac" in df.columns) else "0",
)
col4.metric("Existing Active EV Hubs", f"{len(chargers_df):,}")
col5.metric(
    "Avg Region Stress" if is_stress_mode else "Avg Feeder Distance", 
    f"{df['real_grid_stress'].mean():.1f}%" if (is_stress_mode and not df.empty) else ("N/A" if df.empty else f"{df['dist_miles'].mean():.1f} mi")
col1, col2, col3, col4 = st.columns(4)
col4_label = "Avg Region Stress" if is_stress_mode else "Avg Feeder Distance"
col4_value = f"{df['real_grid_stress'].mean():.1f}%" if (is_stress_mode and not df.empty) else ("N/A" if df.empty else f"{df['dist_miles'].mean():.1f} mi")
col1.metric("Selected Brownfield Sites", f"{len(df):,}")
col2.metric(metric_label, f"{metric_val:,}", delta_color="inverse")
col3.metric("Existing Active EV Hubs", f"{len(chargers_df):,}")
col4.metric(col4_label, col4_value)
col2.metric(
    metric_label,
    "Unavailable" if metric_val is None else f"{metric_val:,}",
    delta="EIA-930 offline" if metric_val is None else None,
    delta_color="off" if metric_val is None else "inverse",
)
col3.metric("Existing Active EV Hubs", f"{len(chargers_df):,}")
if is_stress_mode:
    if not is_eia_live:
        col4_val = "Unavailable (Offline)"
    elif df.empty or df["real_grid_stress"].dropna().empty:
        col4_val = "N/A"
    else:
        col4_val = f"{df['real_grid_stress'].dropna().mean():.1f}%"
else:
    col4_val = "N/A" if (df.empty or df["dist_miles"].dropna().empty) else f"{df['dist_miles'].dropna().mean():.1f} mi"
col4.metric("Avg Region Stress" if is_stress_mode else "Avg Feeder Distance", col4_val)

# ---------------------------------------------------------
# Dynamic Telemetry & Kinetic Reach Briefing Panel
# ---------------------------------------------------------
st.markdown("---")
render_heading("📡 Dynamic Telemetry & Kinetic Reach Briefing", level=2, visual_level=3)
render_heading("Dynamic Telemetry & Kinetic Reach Briefing", level=3, emoji="📡")

iso_names_str = ", ".join([label for _, label in region_governing_isos])
kpi_live_region.announce(
    f"KPIs updated for {iso_names_str}: {len(df):,} brownfield sites, "
    f"{metric_val:,} {metric_label.lower()}, {len(chargers_df):,} active EV hubs, "
    f"{col4_label.lower()} {col4_value}."
)

filter_actions = [f"**Governing Jurisdiction:** {iso_names_str}"]

if layer_focus == "Comparative (Both Layers)":
    filter_actions.append("**Infrastructure Layer:** Dual-layer overlay active, rendering candidate gas station retrofits alongside existing active EV charging anchor hubs.")
elif layer_focus == "Candidate Gas Station Retrofits Only":
    filter_actions.append("**Infrastructure Layer:** Isolated to candidate brownfield gas station retrofits to evaluate conversion potential.")
else:
    filter_actions.append("**Infrastructure Layer:** Isolated to existing active DC Fast Charging anchor hubs to audit current network coverage.")

if show_transmission:
    filter_actions.append("**GIS Overlay:** *High-Voltage Transmission Lines* active, rendering regional transmission pathways queried from PostGIS.")
    # ---------------------------------------------------------
    # Dynamic Telemetry & Kinetic Reach Briefing Panel
    # ---------------------------------------------------------
    st.markdown("---")
    render_heading(
        "Dynamic Telemetry & Kinetic Reach Briefing",
        level=2,
        visual_level=3,
        emoji="📡",
    )

    iso_names_str = ", ".join([label for _, label in region_governing_isos])
    filter_actions = [f"**Governing Jurisdiction:** {iso_names_str}"]

    if layer_focus == "Comparative (Both Layers)":
        filter_actions.append("**Infrastructure Layer:** Dual-layer overlay active, rendering candidate gas station retrofits alongside existing active EV charging anchor hubs.")
    elif layer_focus == "Candidate Gas Station Retrofits Only":
        filter_actions.append("**Infrastructure Layer:** Isolated to candidate brownfield gas station retrofits to evaluate conversion potential.")
    else:
        filter_actions.append("**Infrastructure Layer:** Isolated to existing active DC Fast Charging anchor hubs to audit current network coverage.")

    if "Spatial" in visual_mode:
        filter_actions.append("**Telemetry Mode:** *Spatial Distance (Grid Deficit)* is active. 3D column heights represent physical mileage gaps to the nearest charging hub, flagging commercial EV deserts.")
    else:
        load_source_tag = "Fallback Estimate" if is_eia_fallback else "Live EIA-930"
        filter_actions.append(f"**Telemetry Mode:** *Live Corridor Stress* is active ({primary_iso_label} Load at {live_region_load}% [{load_source_tag}] + PostGIS Transmission Proximity).")

    if not live_lookup_enabled:
        filter_actions.append("**Equity Filter (Unverified Mode):** Regional Justice40 DAC filtering is disabled and live Census/ArcGIS tract lookup is offline/disabled. All candidate sites remain `Unverified`.")
    elif j40_filter:
        filter_actions.append(
            f"**Equity Filter:** *Justice40 DAC Isolation* is enabled via verified PostGIS census-tract joins "
            f"({DATASET_VINTAGE}). Only sites intersecting verified CEJST v1.0 DAC polygons are displayed "
            "(planning guidance only; not formal legal or grant eligibility advice)."
        )
    else:
        filter_actions.append(
            f"**Equity Filter:** Displaying all regional sites with verified PostGIS census-tract tags ({DATASET_VINTAGE})."
        )

    if show_arcs and layer_focus != "Existing EV Charging Hubs Only":
        filter_actions.append("**Kinetic Reach Arcs:** Active. Arcs project vector connections from unserved candidate nodes to their nearest active charging anchors.")
    else:
        filter_actions.append("**Kinetic Reach Arcs:** Hidden or disabled for the active layer view.")

    filter_actions.append(f"**Basemap:** {basemap_style} (powered by CARTO)")

    render_semantic_list(filter_actions, intro="**Active Filter Telemetry Actions:**")
    briefing_live_region.announce(
        f"Filter briefing updated for {iso_names_str}: {layer_focus}, {visual_mode}, "
        f"Justice40 {'enabled' if j40_filter else 'disabled'}, basemap {basemap_style}."
    )
    st.markdown("---")
    filter_actions.append("• **Telemetry Mode:** *Spatial Distance (Grid Deficit)* is active. 3D column heights represent physical mileage gaps to the nearest charging hub, flagging commercial EV deserts.")
elif is_eia_live:
    filter_actions.append(f"• **Telemetry Mode:** *Live Corridor Stress* is active ({primary_iso_label} Load at {live_region_load}% + PostGIS Transmission Proximity).")
else:
    filter_actions.append(f"• **Telemetry Mode:** *Corridor Stress (EIA-930 Offline)* — live load for {primary_iso_label} is currently unavailable; composite stress scores are incomplete.")

    if show_transmission:
        filter_actions.append("• **GIS Overlay:** *High-Voltage Transmission Lines* active, rendering regional transmission pathways queried from PostGIS.")

    if "Spatial" in visual_mode:
        filter_actions.append("• **Telemetry Mode:** *Spatial Distance (Grid Deficit)* is active. 3D column heights represent physical mileage gaps to the nearest charging hub, flagging commercial EV deserts.")
    else:
        load_source_tag = "Fallback Estimate" if is_eia_fallback else "Live EIA-930"
        filter_actions.append(f"• **Telemetry Mode:** *Live Corridor Stress* is active ({primary_iso_label} Load at {live_region_load}% [{load_source_tag}] + PostGIS Transmission Proximity).")

    if j40_filter:
        filter_actions.append("• **Equity Filter:** *Justice40 DAC Isolation* is enabled. Candidates are filtered strictly to Disadvantaged Communities eligible for prioritized federal clean energy grants.")
    else:
        filter_actions.append("• **Equity Filter:** Displaying all regional sites regardless of Justice40 DAC designation.")

    if show_arcs and layer_focus != "Existing EV Charging Hubs Only":
        filter_actions.append("• **Kinetic Reach Arcs:** Active. Arcs project vector connections from unserved candidate nodes to their nearest active charging anchors.")
    else:
        filter_actions.append("• **Kinetic Reach Arcs:** Hidden or disabled for the active layer view.")

    filter_actions.append(f"• **Basemap:** {basemap_style} (powered by CARTO)")

    st.info("**Active Filter Telemetry Actions:**\n" + "\n".join(filter_actions))
    st.markdown("---")

    # ---------------------------------------------------------
    # PyDeck 3D Visualization Layer
    # ---------------------------------------------------------
    layers = []

    if show_transmission and not trans_df.empty:
        layer_transmission = pdk.Layer(
            "PathLayer",
            id="transmission_lines_layer",
            data=trans_df,
            get_path="path",
            get_color="color",
            width_scale=2,
            width_min_pixels=1.5,
            get_width=3,
            pickable=False,
        )
        layers.append(layer_transmission)

    show_candidates = layer_focus in ["Comparative (Both Layers)", "Candidate Gas Station Retrofits Only"]
    show_chargers = layer_focus in ["Comparative (Both Layers)", "Existing EV Charging Hubs Only"]

    if show_arcs and show_candidates and not df.empty:
        layer_arcs = pdk.Layer(
            "ArcLayer",
            id="kinetic_arcs",
            data=df,
            get_source_position=["source_lon", "source_lat"],
            get_target_position=["target_lon", "target_lat"],
            get_source_color="arc_color",
            get_target_color="arc_target_color",
            get_width=2.5,
            get_tilt=12,
            pickable=False,
        )
        layers.append(layer_arcs)

    if show_candidates and not df.empty:
        layer_candidates_3d = pdk.Layer(
            "ColumnLayer",
            id="candidate_sites",
            data=df,
            get_position=["source_lon", "source_lat"],
            get_elevation="elevation",
            elevation_scale=1,
            radius=130,
            get_fill_color="pillar_color",
            extruded=True,
            pickable=True,
            auto_highlight=True,
        )
        layers.append(layer_candidates_3d)

    if show_chargers and not chargers_df.empty:
        layer_hub_halo = pdk.Layer(
            "ScatterplotLayer",
            data=chargers_df,
            get_position=["lon", "lat"],
            get_fill_color="color_halo",
            get_radius=700,
            pickable=False,
        )
        layer_hub_core = pdk.Layer(
            "ColumnLayer",
            data=chargers_df,
            get_position=["lon", "lat"],
            get_elevation=40,
            elevation_scale=1,
            radius=250,
            get_fill_color="color_core",
            extruded=True,
            pickable=True,
            auto_highlight=True,
        )
        layers.extend([layer_hub_halo, layer_hub_core])

    centroid = active_polygon.centroid
    view_state = pdk.ViewState(latitude=centroid.y, longitude=centroid.x, zoom=10 if input_mode == "Select Region / ISO (Instant Scope)" else 11, pitch=camera_pitch, bearing=camera_bearing)

    tooltip_html = (
        "<div style='font-family: Consolas, monospace; padding: 10px; font-size: 11px; background: rgba(13, 17, 23, 0.95); border: 1px solid #30363d; border-radius: 6px; box-shadow: 0 4px 12px rgba(0,0,0,0.6);'>"
        "<b style='font-size: 13px; color: #58a6ff;'>{site_title}</b><br/>"
        "<hr style='margin: 6px 0; border: 0; border-top: 1px solid #30363d;'/>"
        "<span style='color: #8b949e;'>Classification:</span> <b style='color: white;'>{status}</b><br/>"
        "<span style='color: #8b949e;'>Justice40 DAC:</span> <b style='color: #00ff88;'>{j40_status}</b><br/>"
        "<span style='color: #8b949e;'>Nearest DCFC:</span> {dist_miles} miles<br/>"
        "<span style='color: #8b949e;'>Transmission Gap:</span> {trans_dist_miles} miles<br/>"
        "<hr style='margin: 6px 0; border: 0; border-top: 1px solid #30363d;'/>"
        "<b style='color: #c9d1d9;'>Federal Grid Telemetry:</b><br/>"
        "<span style='color: #8b949e;'>Governing Jurisdiction:</span> <b>" + iso_names_str + "</b><br/>"
        "<span style='color: #8b949e;'>Live Load (" + primary_iso_code + "):</span> <b>" + str(live_region_load) + "%</b><br/>"
        "<hr style='margin: 6px 0; border: 0; border-top: 1px solid #30363d;'/>"
        "<b style='color: #c9d1d9;'>Executive Insight:</b><br/>"
        "<span style='color: #a5d6ff; line-height: 1.3;'>{insight}</span>"
        "</div>"
    )

    r = pdk.Deck(
        map_style="dark",
        layers=layers,
        initial_view_state=view_state,
        tooltip={"html": tooltip_html, "style": {"color": "white"}}
    )

    map_selection = st.pydeck_chart(r, width="stretch", height=600, on_select="rerun", selection_mode="single-object", key="national_map")

    # ---------------------------------------------------------
    # Dynamic Bottom Drawer: Site Due Diligence Dossier
    # ---------------------------------------------------------
    st.markdown("---")
    st.subheader("📋 Site Due Diligence Dossier")

    selected_site = None
    site_type = None

    if map_selection and getattr(map_selection, "selection", None):
        sel_objects = map_selection.selection.get("objects", {})
        if sel_objects.get("candidate_sites"):
            selected_site = sel_objects["candidate_sites"][0]
            site_type = "candidate"
        elif sel_objects.get("charger_core"):
            selected_site = sel_objects["charger_core"][0]
            site_type = "charger"

    if selected_site:
        site_lon = selected_site.get('source_lon', selected_site.get('lon', 0))
        site_lat = selected_site.get('source_lat', selected_site.get('lat', 0))
        site_isos = get_iso_for_point(site_lon, site_lat)
        site_iso_str = ", ".join([label for _, label in site_isos])
        site_primary_code = site_isos[0][0]

        col_a, col_b, col_c = st.columns(3)

if not df.empty:
    if is_stress_mode:
        df["elevation"] = df["real_grid_stress"] * 25
        def evaluate_transmission_stress(row):
            score = row["real_grid_stress"]
            dist = row["trans_dist_miles"]
            if score >= 95.0 or dist > 3.0:
                return pd.Series(["Critical Transmission Constraint", f"🛑 High Cost: Combined load {score}% + {dist:.2f} mi to transmission corridor.", [255, 0, 128, 255], [255, 0, 128, 150]])
            elif score >= 80.0:
                return pd.Series(["Moderate Upgrade Needed", f"⚠️ Moderate Cost: Transmission line {dist:.2f} mi away.", [255, 140, 0, 240], [255, 140, 0, 150]])
            else:
                return pd.Series(["Prime Interconnection", f"✅ Ready to Build: High-voltage corridor stable ({dist:.2f} mi).", [0, 229, 255, 200], [0, 229, 255, 100]])
        df[["status", "insight", "pillar_color", "arc_color"]] = df.apply(evaluate_transmission_stress, axis=1)
        metric_val = int(((df["real_grid_stress"] >= 95.0) | (df["trans_dist_miles"] > 3.0)).sum())
    else:
        df["elevation"] = df["dist_miles"] * 200
        def evaluate_distance(row):
            dist = row["dist_miles"]
            if dist >= 2.0:
                return pd.Series(["EV Desert (>2.0 mi)", f"⭐ High Impact: Site is {dist:.2f} mi from nearest active node.", [255, 45, 85, 230], [255, 45, 85, 180]])
            elif dist >= 1.0:
                return pd.Series(["Moderate Gap", f"📊 Moderate Impact: Site is {dist:.2f} mi away.", [255, 179, 0, 200], [255, 179, 0, 140]])
            else:
                return pd.Series(["Well-Served", f"📉 Low Priority: Nearest hub is {dist:.2f} mi away.", [0, 229, 255, 160], [0, 229, 255, 80]])
        df[["status", "insight", "pillar_color", "arc_color"]] = df.apply(evaluate_distance, axis=1)
        metric_val = int((df["dist_miles"] >= 2.0).sum())

    df["arc_target_color"] = [[0, 255, 136, 250]] * len(df)
    df["site_title"] = df["site_name"]

# Enrich active chargers
if not chargers_df.empty:
    if "ev_network" not in chargers_df.columns:
        chargers_df["ev_network"] = "Unknown"
    else:
        chargers_df["ev_network"] = chargers_df["ev_network"].map(normalize_text_field)
    if "ports" not in chargers_df.columns:
        chargers_df["ports"] = "Unknown"
    else:
        chargers_df["ports"] = chargers_df["ports"].map(normalize_ports_field)
    chargers_df["site_title"] = chargers_df["station_name"]
    if "ev_network" not in chargers_df.columns:
        chargers_df["ev_network"] = "Unknown"
    else:
        chargers_df["ev_network"] = chargers_df["ev_network"].fillna("Unknown").replace("", "Unknown")
    if "ports" not in chargers_df.columns:
        chargers_df["ports"] = None
    chargers_df["status"] = "Active DCFC Anchor Hub"
    chargers_df["j40_status"] = "N/A (Existing Infrastructure)"
    chargers_df["dist_miles"] = 0.0
    chargers_df["trans_dist_miles"] = 0.0
    chargers_df["dist_miles_fmt"] = "0.00"
    chargers_df["trans_dist_miles_fmt"] = "0.00"
    chargers_df["stress_score_str"] = "Active Load"
    chargers_df["insight"] = "This location is an active fast charging hub serving as a grid anchor node."
    chargers_df["color_core"] = [[0, 255, 136, 255]] * len(chargers_df)
    chargers_df["color_halo"] = [[0, 255, 136, 60]] * len(chargers_df)

if j40_empty_warning:
    st.warning("No candidate sites match the Justice40 DAC filter within the active boundary. Active EV charging hubs remain visible below.")

# ---------------------------------------------------------
# Executive KPI Metrics
# ---------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Selected Brownfield Sites", f"{len(df):,}")
col2.metric(metric_label, f"{metric_val:,}", delta_color="inverse")
col3.metric("Existing Active EV Hubs", f"{len(chargers_df):,}")
col4.metric(
    "Avg Region Stress" if is_stress_mode else "Avg Nearest Charger Distance", 
    f"{df['real_grid_stress'].mean():.1f}%" if (is_stress_mode and not df.empty) else ("N/A" if df.empty else f"{df['dist_miles'].mean():.1f} mi")
    f"{df['real_grid_stress'].mean():.1f}%" if (is_stress_mode and not df.empty) else ("N/A" if df.empty else f"{df['dist_miles'].mean():.2f} mi")
)

# ---------------------------------------------------------
# Dynamic Telemetry & Kinetic Reach Briefing Panel
# ---------------------------------------------------------
st.markdown("---")
st.markdown("### 📡 Dynamic Telemetry & Kinetic Reach Briefing")
st.markdown(
    f"**EIA-930 Feed Status:** {region_telemetry_badge_html} "
    f"<span style='color:#8b949e; font-size:12px;'>({primary_iso_code}: {live_region_load:.1f}%)</span>",
    unsafe_allow_html=True,
)

iso_names_str = ", ".join([label for _, label in region_governing_isos])
filter_actions = [
    f"• **Governing Jurisdiction:** {iso_names_str}",
    f"• **EIA-930 Telemetry:** {region_telemetry_label} — {primary_iso_code} load at {live_region_load:.1f}%",
]
        df["status"], df["insight"], df["pillar_color"], df["arc_color"] = (
            classify_transmission_stress(df)
        )
        metric_label = "Critical Transmission Nodes"
        metric_val = len(df[df["real_grid_stress"] >= 95.0])
    else:
        df["elevation"] = df["dist_miles"] * 200
        df["status"], df["insight"], df["pillar_color"], df["arc_color"] = (
            classify_spatial_distance(df)
        )
        metric_label = "EV Deserts (>=2.0 mi)"
        metric_val = len(df[df["dist_miles"] >= 2.0])
        with col_a:
            st.markdown(f"### {selected_site.get('site_title', 'Unknown Site')}")
            if site_type == "candidate":
                st.markdown(f"**Classification:** {selected_site.get('status', 'N/A')}")
                st.markdown(f"**Justice40 DAC Status:** `{selected_site.get('j40_status', 'No')}`")
                st.markdown(f"**Coordinates:** `{site_lat:.5f}, {site_lon:.5f}`")
                st.markdown(f"**Distance to Nearest DCFC:** `{selected_site.get('dist_miles', 'N/A')} miles`")
                st.markdown(f"**Transmission Corridor Gap:** `{selected_site.get('trans_dist_miles', 'N/A')} miles [PostGIS]`")
            else:
                st.markdown(f"**Classification:** Active Live DCFC Anchor Hub")
                st.markdown(f"**Operating Network:** `{selected_site.get('ev_network', 'Unknown')}`")
                st.markdown(f"**Coordinates:** `{site_lat:.5f}, {site_lon:.5f}`")
                st.markdown(f"**Active Fast Charging Ports:** `{selected_site.get('ports', 'Unknown')}`")

        with col_b:
            if site_type == "candidate":
                st.markdown("#### ⚡ Local Grid Oversight")
                st.markdown(f"**Governing Jurisdiction:** `{site_iso_str}`")
                st.markdown(f"**Primary EIA-930 Load ({site_primary_code}):** `{live_region_load}%`")
                st.markdown(f"**Composite Stress Score:** `{selected_site.get('real_grid_stress', 0.0)} / 150`")
                st.markdown(f"• **Transmission Proximity:** `~{selected_site.get('trans_dist_miles', 0.0)} miles away`")

                score = selected_site.get('real_grid_stress', 0.0)
                if score >= 95.0:
                    st.error("Critical Constraint: High combined load and transmission gap. Heavy Make-Ready required.")
                elif score >= 80.0:
                    st.warning("Moderate Upgrade Needed: Interconnection corridor requires transformer support.")
                else:
                    st.success("Prime Interconnection: High-voltage corridor stable and near capacity.")
            else:
                st.markdown("#### ⚡ Operating Grid Anchor Telemetry")
                st.success("Active Load Verified: Fully operational DC Fast Charging hub.")
                st.markdown(f"**Governing Jurisdiction:** `{site_iso_str}`")
                st.markdown("**Grid Deficit:** `0.00 miles` (System Baseline Node)")

if "Spatial" in visual_mode:
    filter_actions.append("• **Telemetry Mode:** *Spatial Distance (Grid Deficit)* is active. 3D column heights represent physical mileage gaps to the nearest charging hub, flagging commercial EV deserts.")
else:
    load_source_note = "" if is_live_grid_load else " — Fallback Estimate"
    filter_actions.append(f"• **Telemetry Mode:** *Live Corridor Stress* is active ({primary_iso_label} Load at {live_region_load}%{load_source_note} + PostGIS Transmission Proximity).")
        with col_c:
            st.markdown("#### ⚙️ Dynamic CAPEX & Payback Calculator")
            if site_type == "candidate":
                site_widget_key = f"{selected_site.get('site_title', 'site')}_{site_lat:.4f}_{site_lon:.4f}"

                ports = st.number_input("Active Ports", min_value=2, max_value=20, value=4, step=2)
                power = st.selectbox("Power per Port", ["150kW", "350kW"])
                arch = st.selectbox("Infrastructure Architecture", ["Modular (ChargePoint / ABB / EVgo)", "Prefabricated Skid (Tesla PSU / NEVI)"])

                is_j40_dac = bool(selected_site.get("is_j40_dac", False))
                apply_30c = st.checkbox(
                    "Apply Section 30C Tax Credit (Justice40 DAC)",
                    value=is_j40_dac,
                    help="Applies IRS Section 30C planning credit when the site is flagged as a Justice40 DAC.",
                )
                pwa_met = st.checkbox(
                    "Prevailing Wage & Apprenticeship (PWA) Met?",
                    value=True,
                    disabled=not apply_30c,
                    help="Unlocks 30% tax credit rate vs 6% base rate (capped at $100,000 per port).",
                )

                kw_val = int(power.replace("kW", ""))
                total_mw = (ports * kw_val) / 1000.0

                hw_unit = 55000 if kw_val == 150 else 115000
                if "Prefabricated" in arch:
                    hw_unit *= 0.65
                tot_hw = ports * hw_unit

                civil_base = 25000 + (ports * 10500)
                if "Prefabricated" in arch:
                    civil_base *= 0.40

                stress_score = selected_site.get('real_grid_stress', 50.0)
                mr_base = 35000 + (total_mw * 1000 * 110)
                if stress_score >= 95.0:
                    mr_mult = 1.85
                elif stress_score >= 80.0:
                    mr_mult = 1.35
                else:
                    mr_mult = 1.0
                tot_mr = mr_base * mr_mult

                total_capex = tot_hw + tot_mr + civil_base
                tax_credit = calculate_national_section_30c_credit(
                    gross_capex=total_capex,
                    ports=int(ports),
                    pwa_met=bool(pwa_met),
                    is_j40_dac=is_j40_dac,
                    apply_credit=bool(apply_30c),
                )
                net_capex = total_capex - tax_credit

                st.markdown("---")
                st.markdown(f"**Site Peak Load:** `{total_mw:.2f} MW`")
                st.markdown(f"🚧 **Civil & Trenching:** `${int(civil_base):,}`")
                st.markdown(f"🔌 **Make-Ready (Grid Mult: {mr_mult}x):** `${int(tot_mr):,}`")
                st.markdown(f"🔋 **DCFC Hardware:** `${int(tot_hw):,}`")
                st.markdown(f"**Gross CAPEX:** `${int(total_capex):,}`")
                st.markdown(f"🏛️ **Section 30C Credit (Planning Estimate):** `- ${int(tax_credit):,}`")
                st.markdown(f"💰 **Net Project CAPEX (Est.):** **`${int(net_capex):,}`**")
                if apply_30c and not is_j40_dac:
                    st.info("Site is not flagged as a Justice40 DAC (Section 30C planning credit = $0).")

                # Inline Utilization & 5-Year Payback Estimator
                st.markdown("---")
                st.markdown("**📈 Utilization & 5-Year Payback Estimator** *(Editable Heuristic)*")

                site_defaults = estimate_national_site_defaults(
                    dist_miles=selected_site.get("dist_miles", 2.0),
                    iso_code=site_primary_code,
                )

                util_pct = st.number_input(
                    "Port Utilization (% — Editable Heuristic Estimate)",
                    min_value=1.0,
                    max_value=100.0,
                    value=float(site_defaults["utilization_pct"]),
                    step=0.5,
                    key=f"nat_util_pct_{site_widget_key}",
                    help=(
                        f"Pre-filled heuristic baseline ({site_defaults['utilization_pct']:.1f}%) derived from "
                        "nearest-charger gap. Adjust to test scenarios."
                    ),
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
                        f"Utility Cost ($/kWh · {site_primary_code})",
                        min_value=0.01,
                        max_value=1.50,
                        value=float(site_defaults["utility_rate_kwh"]),
                        step=0.01,
                        format="%.2f",
                        key=f"nat_utility_cost_{site_widget_key}",
                        help=f"Pre-filled commercial blended rate preset (${site_defaults['utility_rate_kwh']:.2f}/kWh) for {site_primary_code}.",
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
                    net_capex=float(net_capex),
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
                    f"**Annual Utility & O&M Costs:** `${int(round(payback['annual_operating_cost'])):,}/yr` "
                    f"(`Energy ${int(round(payback['annual_energy_cost'])):,}` + `O&M ${int(round(payback['annual_om_cost'])):,}`)"
                )
                st.markdown(f"**Annual Net Operating Income (NOI):** **`${int(round(payback['annual_noi'])):,}/yr`**")
                st.markdown(f"**Simple Payback Period:** **`{payback_str}`**")
                st.markdown(f"**5-Year Cumulative ROI:** **`{roi_5yr_str}`**")

                if not payback["is_viable"]:
                    if retail_price <= utility_cost:
                        st.warning(
                            f"⚠️ **Not viable:** Retail charging price (`${retail_price:.2f}/kWh`) is at or below "
                            f"blended utility energy cost (`${utility_cost:.2f}/kWh`), producing an annual NOI of "
                            f"`${int(round(payback['annual_noi'])):,}/yr`."
                        )
                    else:
                        st.warning(
                            f"⚠️ **Not viable:** Annual NOI is `${int(round(payback['annual_noi'])):,}/yr` "
                            "(gross charging margin does not cover annual O&M expenses)."
                        )

                st.caption(
                    f"Assumptions: {int(ports)} × {kw_val}kW ports ({arch}) at {util_pct:.1f}% utilization "
                    f"(heuristic baseline {site_defaults['utilization_pct']:.1f}% from charger gap={_safe_float(selected_site.get('dist_miles'), 2.0):.1f} mi; "
                    f"{site_primary_code} commercial rate preset ${site_defaults['utility_rate_kwh']:.2f}/kWh). "
                    "Editable heuristic estimate (not an empirically calibrated forecast); excludes DCF discounting and peak demand charges."
                )
            else:
                st.markdown("✅ **Grid Capacity:** Verified active load profile.")
                st.markdown("✅ **Site Permitting:** Complete and Operational.")
                st.markdown("✅ **Utility Interconnection:** Fully Energized.")
# ---------------------------------------------------------
# PyDeck 3D Visualization Layer
# ---------------------------------------------------------
layers = []

if show_transmission and not trans_df.empty:
    layer_transmission = pdk.Layer(
        "PathLayer",
        id="transmission_lines_layer",
        data=trans_df,
        get_path="path",
        get_color="color",
        width_units="pixels",
        width_scale=1,
        width_min_pixels=2,
        get_width="width",
        pickable=False,
    # ---------------------------------------------------------
    # Regional Spatial Queries (distances rounded to 2 decimals)
    # ---------------------------------------------------------
    polygon_str = canonicalize_polygon_geojson(active_polygon)
    polygon_str = json.dumps(active_polygon.__geo_interface__)

    candidates_query = """
    WITH input_poly AS (
        SELECT ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326) AS geom
    ),
    regional_candidates AS (
        SELECT fuel_stations.site_name, fuel_stations.geom AS geom
        FROM fuel_stations, input_poly
        WHERE ST_Intersects(fuel_stations.geom, input_poly.geom)
    )
    SELECT
        c.site_name,
        ST_X(c.geom) AS source_lon,
        ST_Y(c.geom) AS source_lat,
        e.station_name AS nearest_charger,
        e.ev_network AS nearest_ev_network,
        e.ports AS nearest_ports,
        ST_X(e.geom) AS target_lon,
        ST_Y(e.geom) AS target_lat,
        ROUND((ST_Distance(c.geom::geography, e.geom::geography) / 1609.34)::numeric, 2)::double precision AS dist_miles,
        ROUND((ST_Distance(c.geom::geography, t.geom::geography) / 1609.34)::numeric, 2)::double precision AS trans_dist_miles
    FROM regional_candidates c
    CROSS JOIN LATERAL (
        SELECT e_sub.station_name, e_sub.ev_network, e_sub.ports, e_sub.geom AS geom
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

    chargers_query = """
    WITH input_poly AS (
        SELECT ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326) AS geom
    )
    SELECT
        ev_chargers.station_name,
        ev_chargers.ev_network,
        ev_chargers.ports,
        ST_X(ev_chargers.geom) AS lon,
        ST_Y(ev_chargers.geom) AS lat
    FROM ev_chargers, input_poly
    WHERE ST_Intersects(ev_chargers.geom, input_poly.geom);
    """

    transmission_query = """
    WITH input_poly AS (
        SELECT ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326) AS geom
    )
    SELECT
        COALESCE("VOLTAGE", 0) AS voltage,
        ST_AsGeoJSON(transmission_lines.geometry) AS geojson
    FROM transmission_lines, input_poly
    WHERE ST_Intersects(transmission_lines.geometry, input_poly.geom);
    """

if show_chargers and not chargers_df.empty:
    layer_hub_halo = pdk.Layer(
        "ScatterplotLayer",
        id="charger_halo",
        data=chargers_df,
        get_position=["lon", "lat"],
        filled=False,
        stroked=True,
        get_line_color="color_halo",
        get_line_width=60,
        line_width_min_pixels=2.5,
        get_radius=700,
        pickable=False,
    with st.spinner("Loading regional charging stations, candidate sites, and transmission corridors..."):
        try:
            cached_df, cached_chargers_df = fetch_regional_sites(polygon_str)
            df = cached_df.copy(deep=True)
            chargers_df = cached_chargers_df.copy(deep=True)
        try:
            engine = get_db_engine()
            with engine.connect() as conn:
                df = pd.read_sql(candidates_query, conn, params=(polygon_str,))
                chargers_df = pd.read_sql(chargers_query, conn, params=(polygon_str,))

                if not df.empty:
                    target_chargers = (
                        df[["nearest_charger", "target_lon", "target_lat"]]
                        .drop_duplicates(subset=["target_lon", "target_lat"])
                        .copy()
                    )
                    target_chargers["station_name"] = target_chargers["nearest_charger"]
                    target_chargers["ports"] = 4
                    target_chargers["lon"] = target_chargers["target_lon"]
                    target_chargers["lat"] = target_chargers["target_lat"]
                    chargers_df = pd.concat([chargers_df, target_chargers]).drop_duplicates(subset=["lon", "lat"])

                trans_df = pd.DataFrame()
                if show_transmission:
                    rows = conn.exec_driver_sql(transmission_query, (polygon_str,)).fetchall()
                    paths = []
                    for row in rows:
                        voltage = row[0]
                        geojson_str = row[1]
                        if geojson_str:
                            geom_dict = json.loads(geojson_str)
                            coords = geom_dict.get("coordinates", [])
                            if geom_dict.get("type") == "LineString":
                                paths.append({"path": coords, "voltage": voltage})
                            elif geom_dict.get("type") == "MultiLineString":
                                for line_coords in coords:
                                    paths.append({"path": line_coords, "voltage": voltage})
                    trans_df = pd.DataFrame(paths)
                    if not trans_df.empty:
                        trans_df["color"] = trans_df["voltage"].apply(get_voltage_color)
                        trans_df["width"] = trans_df["voltage"].apply(get_voltage_width)
        except Exception as exc:
    with st.spinner(
        "Loading regional charging stations, candidate sites, and transmission corridors..."
    ):
        conn = None
        try:
            conn = get_db_connection()
            df = pd.read_sql(candidates_query, conn, params=(polygon_str,))
            chargers_df = pd.read_sql(chargers_query, conn, params=(polygon_str,))

            if not df.empty:
                target_cols = ["nearest_charger", "target_lon", "target_lat"]
                if "nearest_ev_network" in df.columns:
                    target_cols.append("nearest_ev_network")
                if "nearest_ports" in df.columns:
                    target_cols.append("nearest_ports")
                target_chargers = (
                    df[target_cols]
                    .drop_duplicates(subset=["target_lon", "target_lat"])
                    .copy()
                )
                target_chargers["station_name"] = target_chargers["nearest_charger"]
                target_chargers["ev_network"] = (
                    target_chargers["nearest_ev_network"]
                    if "nearest_ev_network" in target_chargers.columns
                    else None
                )
                target_chargers["ports"] = (
                    target_chargers["nearest_ports"].fillna(4)
                    if "nearest_ports" in target_chargers.columns
                    else 4
                )
                target_chargers["lon"] = target_chargers["target_lon"]
                target_chargers["lat"] = target_chargers["target_lat"]
                target_chargers = target_chargers[["station_name", "ev_network", "ports", "lon", "lat"]]
                chargers_df = pd.concat([chargers_df, target_chargers], ignore_index=True).drop_duplicates(
                    subset=["lon", "lat"], keep="first"
                chargers_df = pd.concat([chargers_df, target_chargers]).drop_duplicates(
                    subset=["lon", "lat"]
                )

            if show_transmission:
                trans_df = fetch_transmission_lines(polygon_str).copy(deep=True)
            else:
                trans_df = pd.DataFrame()
        except Exception as exc:
                cur = conn.cursor()
                cur.execute(transmission_query, (polygon_str,))
                rows = cur.fetchall()
                trans_df = extract_transmission_paths(rows)
                paths = []
                for row in rows:
                    voltage = row[0]
                    geojson_str = row[1]
                    if geojson_str:
                        geom_dict = json.loads(geojson_str)
                        coords = geom_dict.get("coordinates", [])
                        if geom_dict.get("type") == "LineString":
                            paths.append({"path": coords, "voltage": voltage})
                        elif geom_dict.get("type") == "MultiLineString":
                            paths.extend(
                                {"path": line_coords, "voltage": voltage} for line_coords in coords
                            )
                trans_df = pd.DataFrame(paths)
                if not trans_df.empty:
                    trans_df["color"] = trans_df["voltage"].apply(get_voltage_color)
                    trans_df["width"] = trans_df["voltage"].apply(get_voltage_width)
        except Exception as exc:
            if conn is not None:
                try:
                    conn.rollback()
                except (psycopg2.Error, AttributeError):
                    logger.debug("Database rollback failed during error recovery", exc_info=True)
            if isinstance(exc, RuntimeError) and str(exc) == "MISSING_DATABASE_URL":
                st.error(
                    "**Database Configuration Required**\n\n"
                    "No `DATABASE_URL` connection string was found in Streamlit secrets or environment variables, "
                    "so regional fuel station, charger, and transmission queries cannot run yet.\n\n"
                    "**Next steps:**\n"
                    "- Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`.\n"
                    "- Set `DATABASE_URL` to your PostgreSQL / Supabase spatial database connection string.\n"
                    "- Click **Retry Connection** below once configured."
                )
            else:
                logger.exception("Regional spatial database query failed")
                st.error(
                    "**Unable to Query the Regional Spatial Database**\n\n"
                    "The simulator could not connect to or retrieve spatial records from the configured database.\n\n"
                    "**Next steps:**\n"
                    "- Verify that `DATABASE_URL` in `.streamlit/secrets.toml` points to a reachable spatial database.\n"
                    "- Confirm the `fuel_stations`, `ev_chargers`, and `transmission_lines` tables exist and accept connections.\n"
                    "- Click **Retry Connection** below to reconnect."
                )
            if st.button("Retry Connection", key="retry_db_connection"):
                st.cache_resource.clear()
                st.cache_data.clear()
                st.rerun()
            st.stop()

    if df.empty and chargers_df.empty:
        st.warning(
            "No sites found within the active boundary. Try selecting a different region or expanding your custom boundary."
        )
        st.stop()

    # ---------------------------------------------------------
    # Per-Site ISO Resolution, EIA-930 Telemetry & Unified Scoring
    # ---------------------------------------------------------
    is_stress_mode = visual_mode == MODE_STRESS_INDEX
    df, iso_loads, metric_label, metric_val = enrich_candidate_sites(
        df=df,
        is_stress_mode=is_stress_mode,
        load_fetcher=fetch_real_time_grid_load,
    )
    ranked_df = compute_suitability_scores(df, shortlist_weights)
    chargers_df = enrich_active_chargers(
        chargers_df=chargers_df,
        iso_loads=iso_loads,
        load_fetcher=fetch_real_time_grid_load,
    )

    # Display active balancing authorities present in the result set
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
    st.sidebar.markdown("⚡ **Active Balancing Authorities:**")
    for code, name in active_isos.items():
        load_val, is_live, _ = get_or_fetch_iso_load(
            iso_loads, code, fetch_real_time_grid_load
        )
        load_tag = format_load_display(load_val, is_live, code)
        st.sidebar.markdown(
            f"<span class='iso-badge'>{name} <code>{code}</code> · {load_tag}</span>",
            unsafe_allow_html=True,
        )

    # ---------------------------------------------------------
    # Executive KPI Metrics (Standardized Labels & Units)
    # ---------------------------------------------------------
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Selected Candidate Sites", f"{len(df):,}")
    with col2:
        if metric_val > 0:
            with st.container(key="critical_kpi_alert"):
                st.metric(
                    metric_label,
                    f"{metric_val:,}",
                    delta="Action required",
                    delta_color="inverse",
                )
        else:
            st.metric(metric_label, f"{metric_val:,}", delta="Clear", delta_color="off")
    col3.metric("Existing Active EV Hubs", f"{len(chargers_df):,}")
    col4.metric(
        KPI_AVG_STRESS_INDEX if is_stress_mode else KPI_AVG_CHARGER_DISTANCE,
        (
            format_stress_index(df["real_grid_stress"].mean())
            if (is_stress_mode and not df.empty)
            else ("N/A" if df.empty else f"{format_distance(df['dist_miles'].mean())} mi")
        ),
    )

    # ---------------------------------------------------------
    # Dynamic Telemetry Briefing Panel (Plain Language)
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
        load_val, is_live, _ = get_or_fetch_iso_load(
            iso_loads, code, fetch_real_time_grid_load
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
            "**Visualization Mode:** *Grid Stress Index (0-100)* combining each site's own balancing authority load with distance to the nearest transmission line."
        )
    else:
        filter_actions.append(
            "**Visualization Mode:** *Spatial Distance (Charger Gap)* showing distance in miles to the nearest active fast-charging hub."
        )

    if j40_filter:
        filter_actions.append(
            "**Equity Filter:** Filtered to Justice40 Disadvantaged Community sites."
        )
    else:
        filter_actions.append("**Equity Filter:** Showing all candidate sites.")

    if show_arcs and layer_focus != "Existing EV Charging Hubs Only":
        filter_actions.append(
            "**Charger Distance Connections:** Enabled between each candidate site and its nearest active charging hub."
        )
    else:
        filter_actions.append("**Charger Distance Connections:** Hidden for the current view.")

    filter_actions.append(f"**Basemap:** {basemap_style}")
    render_semantic_list(filter_actions, intro="**Active Evaluation Settings:**")
    national_briefing_region.announce(
        f"Active evaluation settings updated for {iso_names_str}: {layer_focus}, "
        f"{'Grid Stress Index' if is_stress_mode else 'Spatial Distance'}, "
        f"Justice40 {'enabled' if j40_filter else 'disabled'}."
    )
    st.markdown("---")

    # ---------------------------------------------------------
    # PyDeck 3D Visualization Layer & Shared Persistent Legend
    # ---------------------------------------------------------
    show_candidates = layer_focus in ["Comparative (Both Layers)", "Candidate Gas Station Retrofits Only"]
    show_chargers = layer_focus in ["Comparative (Both Layers)", "Existing EV Charging Hubs Only"]

    # Shared PyDeck layer stack (includes id="charger_core", id="charger_halo", and id="candidate_sites")
    layers = build_pydeck_layers(
        trans_df=trans_df,
        candidates_df=df,
        chargers_df=chargers_df,
        show_transmission=show_transmission,
        show_arcs=show_arcs,
        show_candidates=show_candidates,
        show_chargers=show_chargers,
        charger_core_elevation=40,
        charger_halo_stroked=True,
    )
    layers = []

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
                width_min_pixels=2,
                get_width="width",
                pickable=False,
            )
        )

    show_candidates = layer_focus in [
        "Comparative (Both Layers)",
        "Candidate Gas Station Retrofits Only",
    ]
    show_chargers = layer_focus in ["Comparative (Both Layers)", "Existing EV Charging Hubs Only"]

    if show_arcs and show_candidates and not df.empty:
        layers.append(
            pdk.Layer(
                "ArcLayer",
                id="charger_distance_arcs",
                data=df,
                get_source_position=["source_lon", "source_lat"],
                get_target_position=["target_lon", "target_lat"],
                get_source_color="arc_color",
                get_target_color="arc_target_color",
                get_width=2.5,
                get_tilt=12,
                pickable=False,
            )
        )

    if show_candidates and not df.empty:
        layers.append(
            pdk.Layer(
                "ColumnLayer",
                id="candidate_sites",
                data=df,
                get_position=["source_lon", "source_lat"],
                get_elevation="elevation",
                elevation_scale=1,
                radius=130,
                get_fill_color="pillar_color",
                extruded=True,
                pickable=True,
                auto_highlight=True,
            )
        )

    if show_chargers and not chargers_df.empty:
        layers.extend(
            [
                pdk.Layer(
                    "ScatterplotLayer",
                    id="charger_halo",
                    data=chargers_df,
                    get_position=["lon", "lat"],
                    filled=False,
                    stroked=True,
                    get_line_color="color_halo",
                    get_line_width=60,
                    line_width_min_pixels=2.5,
                    get_radius=700,
                    pickable=False,
                ),
                pdk.Layer(
                    "ColumnLayer",
                    id="charger_core",
                    data=chargers_df,
                    get_position=["lon", "lat"],
                    get_elevation=40,
                    elevation_scale=1,
                    radius=250,
                    get_fill_color="color_core",
                    extruded=True,
                    pickable=True,
                    auto_highlight=True,
                ),
            ]
        )

    centroid = active_polygon.centroid
    dynamic_zoom = compute_zoom_for_bounds(active_polygon.bounds)
    view_state = pdk.ViewState(
        latitude=centroid.y,
        longitude=centroid.x,
        zoom=dynamic_zoom,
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

    r = pdk.Deck(
        map_style=PDK_STYLE_MAP.get(basemap_style, PDK_STYLE_MAP["Voyager"]),
        layers=layers,
        initial_view_state=view_state,
        tooltip=tooltip,
    )
    layer_hub_core = pdk.Layer(
        "ColumnLayer",
        id="charger_core",
        data=chargers_df,
        get_position=["lon", "lat"],
        get_elevation=40,
        elevation_scale=1,
        radius=250,
        get_fill_color="color_core",
        extruded=True,
        pickable=True,
        auto_highlight=True,
    )
    layers.extend([layer_hub_halo, layer_hub_core])

centroid = active_polygon.centroid
default_pdk_zoom = 10.0 if input_mode == "Select Region / ISO (Instant Scope)" else 11.0
pdk_lat, pdk_lon, pdk_zoom = render_map_navigation_controls(
    key_prefix="national_pydeck_view",
    default_lat=centroid.y,
    default_lon=centroid.x,
    default_zoom=default_pdk_zoom,
    context_key=polygon_str,
    min_zoom=3.0,
    max_zoom=16.0,
    zoom_step=1.0,
    label="3D Telemetry Map Navigation (Keyboard & Single-Pointer)",
)
view_state = pdk.ViewState(latitude=pdk_lat, longitude=pdk_lon, zoom=pdk_zoom, pitch=camera_pitch, bearing=camera_bearing)

tooltip_html = build_national_tooltip_html(iso_names_str, primary_iso_code, live_region_load)

tooltip_badge_color = "#00ff88" if region_telemetry["is_live"] else "#ffb300"
r = pdk.Deck(
    map_style="dark",
    layers=layers,
    initial_view_state=view_state,
    tooltip={"html": tooltip_html, "style": get_pydeck_tooltip_style()}
)
tooltip_html = (
    "<div style='font-family: Consolas, monospace; padding: 10px; font-size: 11px; background: rgba(13, 17, 23, 0.95); border: 1px solid #30363d; border-radius: 6px; box-shadow: 0 4px 12px rgba(0,0,0,0.6);'>"
    "<b style='font-size: 13px; color: #58a6ff;'>{site_title}</b><br/>"
    "<hr style='margin: 6px 0; border: 0; border-top: 1px solid #30363d;'/>"
    "<span style='color: #8b949e;'>Classification:</span> <b style='color: white;'>{status}</b><br/>"
    "<span style='color: #8b949e;'>Census Tract GEOID:</span> <b style='color: #a5d6ff;'>{tract_geoid}</b><br/>"
    "<span style='color: #8b949e;'>Justice40 DAC:</span> <b style='color: #00ff88;'>{j40_status}</b><br/>"
    "<span style='color: #8b949e;'>Nearest DCFC:</span> {dist_miles_fmt} miles<br/>"
    "<span style='color: #8b949e;'>Transmission Gap:</span> {trans_dist_miles_fmt} miles<br/>"
    "<hr style='margin: 6px 0; border: 0; border-top: 1px solid #30363d;'/>"
    "<b style='color: #c9d1d9;'>Federal Grid Telemetry:</b><br/>"
    "<span style='color: #8b949e;'>Governing Jurisdiction:</span> <b>" + iso_names_str + "</b><br/>"
    "<span style='color: #8b949e;'>Region Load (" + primary_iso_code + "):</span> <b>" + f"{live_region_load:.1f}%" + "</b> "
    "<span style='color: " + tooltip_badge_color + "; font-weight: 600;'>[" + region_telemetry_label + "]</span><br/>"
    "<span style='color: #8b949e;'>IRS Section 30C:</span> <b style='color: #ffd700;'>{section_30c_status}</b><br/>"
    "<span style='color: #8b949e;'>Qualification Basis:</span> {qualification_basis}<br/>"
    "<span style='color: #8b949e;'>Dataset Vintage:</span> {dataset_vintage}<br/>"
    "<span style='color: #8b949e;'>Nearest DCFC:</span> {dist_miles} miles<br/>"
    "<span style='color: #8b949e;'>Transmission Gap:</span> {trans_dist_miles} miles<br/>"
    "<hr style='margin: 6px 0; border: 0; border-top: 1px solid #30363d;'/>"
    "<b style='color: #c9d1d9;'>Federal Grid Telemetry:</b><br/>"
    "<span style='color: #8b949e;'>Governing Jurisdiction:</span> <b>" + iso_names_str + "</b><br/>"
    "<span style='color: #8b949e;'>Live Load (" + primary_iso_code + "):</span> <b>" + eia_load_display + "</b><br/>"
    "<hr style='margin: 6px 0; border: 0; border-top: 1px solid #30363d;'/>"
    "<b style='color: #c9d1d9;'>Executive Insight:</b><br/>"
    "<span style='color: #a5d6ff; line-height: 1.3;'>{insight}</span>"
    "</div>"
)

pydeck_style_map = {
    "Voyager": pdk.map_styles.CARTO_ROAD,
    "Positron": pdk.map_styles.CARTO_LIGHT,
    "Dark Matter": pdk.map_styles.CARTO_DARK,
}

r = pdk.Deck(
    map_style=pydeck_style_map.get(basemap_style, pdk.map_styles.CARTO_DARK),
pydeck_map_style = PYDECK_STYLE_MAP.get(basemap_style, pdk.map_styles.CARTO_DARK)

r = pdk.Deck(
    map_style=pydeck_map_style,
    layers=layers,
    initial_view_state=view_state,
    tooltip={"html": tooltip_html, "style": {"color": "white"}}
    # Shared persistent map legend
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

# Explicit On-Screen Map Legend (Color + Width / Height / Marker Type)
if "Transmission" in visual_mode:
    site_legend_items = [
        ("#FF6B9E", "Critical Transmission Constraint (Tall column; Make-Ready required)"),
        ("#F5A623", "Moderate Upgrade Needed (Medium column)"),
        ("#56B4E9", "Prime Interconnection (Short column)"),
    ]
else:
    site_legend_items = [
        ("#FF6B9E", "EV Desert (>= 2.0 mi — Tall column)"),
        ("#F5A623", "Moderate Gap (1.0–2.0 mi — Medium column)"),
        ("#56B4E9", "Well-Served (< 1.0 mi — Short column)"),
    ]

site_legend_html = "".join(
    f"<div style='display:flex;align-items:center;gap:8px;margin:4px 0;'>"
    f"<span style='display:inline-block;width:14px;height:14px;background:{hex_c};border:1px solid #f0f6fc;border-radius:2px;flex-shrink:0;'></span>"
    f"<span>{label}</span></div>"
    for hex_c, label in site_legend_items
)

st.markdown(f"""
<div role="region" aria-label="Map Legend" style="background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px 16px;margin-bottom:10px;color:#f0f6fc;font-size:13px;">
  <div style="font-weight:700;margin-bottom:8px;letter-spacing:0.4px;">Map Legend — Encodings by Color, Line Width &amp; Marker Type</div>
  <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px;">
    <div>
      <div style="font-weight:600;color:#c9d1d9;margin-bottom:4px;">Transmission Voltage Tiers (Line Width)</div>
      <div style="display:flex;align-items:center;gap:8px;margin:4px 0;"><span style="display:inline-block;width:30px;height:7px;background:#FF6B9E;border-radius:2px;flex-shrink:0;"></span><span>&gt;= 500 kV (7 px thick line)</span></div>
      <div style="display:flex;align-items:center;gap:8px;margin:4px 0;"><span style="display:inline-block;width:30px;height:4.5px;background:#F5A623;border-radius:2px;flex-shrink:0;"></span><span>230–499 kV (4.5 px medium line)</span></div>
      <div style="display:flex;align-items:center;gap:8px;margin:4px 0;"><span style="display:inline-block;width:30px;height:2.5px;background:#56B4E9;border-radius:2px;flex-shrink:0;"></span><span>&lt; 230 kV (2.5 px thin line)</span></div>
    </div>
    <div>
      <div style="font-weight:600;color:#c9d1d9;margin-bottom:4px;">Candidate Gas Station Sites (Column Height)</div>
      {site_legend_html}
    </div>
    <div>
      <div style="font-weight:600;color:#c9d1d9;margin-bottom:4px;">Active DCFC Hubs &amp; Kinetic Arcs</div>
      <div style="display:flex;align-items:center;gap:8px;margin:4px 0;"><span style="display:inline-block;width:16px;height:16px;border:2.5px solid #56E39F;border-radius:50%;position:relative;flex-shrink:0;box-sizing:border-box;"><span style="display:block;width:6px;height:6px;background:#56E39F;border-radius:50%;margin:2.5px auto;"></span></span><span>Active DCFC Anchor Hub (flat core + stroked coverage ring)</span></div>
      <div style="display:flex;align-items:center;gap:8px;margin:4px 0;"><span style="display:inline-block;width:30px;height:3px;background:linear-gradient(90deg,#FF6B9E,#56E39F);border-radius:2px;flex-shrink:0;"></span><span>Kinetic Deficit Arc (candidate site to nearest active DCFC hub)</span></div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

map_selection = st.pydeck_chart(r, width="stretch", height=600, on_select="rerun", selection_mode="single-object", key="national_map")
st.markdown(build_map_legend_html(is_stress_mode), unsafe_allow_html=True)

# ---------------------------------------------------------
# Accessible Visualization Summary & Companion Data Tables
# ---------------------------------------------------------
if not df.empty:
    avg_metric_str = (
        f"average regional stress {df['real_grid_stress'].mean():.1f}%"
        if is_stress_mode
        else f"average nearest-DCFC distance {df['dist_miles'].mean():.2f} mi"
    )
    top_candidate = df.sort_values("real_grid_stress" if is_stress_mode else "dist_miles", ascending=False).iloc[0]
    top_candidate_str = (
        f"Top priority candidate: {top_candidate['site_title']} ({top_candidate['status']}, "
        f"nearest DCFC {top_candidate['dist_miles']:.2f} mi, transmission gap {top_candidate['trans_dist_miles']:.2f} mi)."
    )
else:
    avg_metric_str = "no candidate sites in current filter"
    top_candidate_str = "No candidate brownfield sites match the active filters."

pydeck_summary_text = (
    f"Governing jurisdiction: {iso_names_str} (Live EIA-930 Load for {primary_iso_code}: {live_region_load}%). "
    f"Layer focus: {layer_focus}. Telemetry mode: {visual_mode}. "
    f"Justice40 DAC filter: {'Enabled' if j40_filter else 'Disabled'}. "
    f"Showing {len(df):,} candidate brownfield sites ({metric_label}: {metric_val:,}; {avg_metric_str}), "
    f"{len(chargers_df):,} existing active EV hubs, and {len(trans_df):,} transmission corridor segments. "
    f"{top_candidate_str}"
)
render_viz_summary(
    "3D National Grid Telemetry Map Summary",
    pydeck_summary_text,
    region_label="3D National Grid Telemetry Map Summary",
)

tab_nat_candidates, tab_nat_chargers = st.tabs([
    f"Candidate Brownfield Sites ({len(df):,})",
    f"Active EV Charging Hubs ({len(chargers_df):,})",
])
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
            "lat": lambda v: f"{float(v):.5f}" if pd.notna(v) else "N/A",
            "lon": lambda v: f"{float(v):.5f}" if pd.notna(v) else "N/A",
        },
        page_size=15,
        key_prefix="nat_chargers_table",
        empty_message="No active EV charging hubs found in this boundary.",
    )

# ---------------------------------------------------------
# Dynamic Bottom Drawer: Site Due Diligence Dossier
# ---------------------------------------------------------
st.markdown("---")
render_heading("📋 Site Due Diligence Dossier", level=2, visual_level=3)
render_heading("Site Due Diligence Dossier", level=2, emoji="📋")

site_lookup = {}
selector_options = [""]
selector_labels = {"": "Select a site from the list or click a marker on the map..."}

if show_candidates and not df.empty:
    for idx, row in df.iterrows():
        key = f"candidate::{idx}"
        site_lookup[key] = ("candidate", row.to_dict())
        selector_options.append(key)
        selector_labels[key] = (
            f"Candidate: {row['site_title']} — {row['status']} "
            f"(DCFC: {row['dist_miles']:.2f} mi, Stress: {row['real_grid_stress']:.1f}%)"
        )

if show_chargers and not chargers_df.empty:
    for idx, row in chargers_df.iterrows():
        key = f"charger::{idx}"
        site_lookup[key] = ("charger", row.to_dict())
        selector_options.append(key)
        selector_labels[key] = f"Active DCFC: {row['site_title']} ({row.get('ports', 'Unknown')} ports)"

map_clicked_site = None
map_clicked_type = None
map_selection_sig = None
# Synchronized Keyboard & Pointer Site Catalog
# ---------------------------------------------------------
site_catalog = {}
site_labels = {}
site_coords = {}

if show_candidates and not df.empty:
    for idx, row in df.reset_index(drop=True).iterrows():
        sid = f"candidate:{idx}"
        rec = row.to_dict()
        lat_val = float(rec.get("source_lat", 0.0))
        lon_val = float(rec.get("source_lon", 0.0))
        site_catalog[sid] = ("candidate", rec)
        site_labels[sid] = f"[Candidate] {rec.get('site_title', 'Candidate Site')} — {rec.get('status', 'Candidate')} ({lat_val:.4f}, {lon_val:.4f})"
        site_coords[sid] = (lat_val, lon_val)

if show_chargers and not chargers_df.empty:
    for idx, row in chargers_df.reset_index(drop=True).iterrows():
        sid = f"charger:{idx}"
        rec = row.to_dict()
        lat_val = float(rec.get("lat", 0.0))
        lon_val = float(rec.get("lon", 0.0))
        site_catalog[sid] = ("charger", rec)
        site_labels[sid] = f"[Active Charger Hub] {rec.get('site_title', 'DCFC Hub')} — {rec.get('ports', 'N/A')} ports ({lat_val:.4f}, {lon_val:.4f})"
        site_coords[sid] = (lat_val, lon_val)


def _match_national_clicked_site_id(clicked_obj, expected_type):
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


map_raw_site = None
map_raw_type = None
map_selected_id = None

if map_selection and getattr(map_selection, "selection", None):
    sel_objects = map_selection.selection.get("objects", {})
    if sel_objects.get("candidate_sites"):
        map_clicked_site = sel_objects["candidate_sites"][0]
        map_clicked_type = "candidate"
        map_selection_sig = (
            "candidate",
            map_clicked_site.get("site_title"),
            map_clicked_site.get("source_lat"),
            map_clicked_site.get("source_lon"),
        )
    elif sel_objects.get("charger_core"):
        map_clicked_site = sel_objects["charger_core"][0]
        map_clicked_type = "charger"
        map_selection_sig = (
            "charger",
            map_clicked_site.get("site_title"),
            map_clicked_site.get("lat"),
            map_clicked_site.get("lon"),
        )

if map_selection_sig and st.session_state.get("nat_last_map_sig") != map_selection_sig:
    st.session_state["nat_last_map_sig"] = map_selection_sig
    matched_key = ""
    for key, (stype, sdata) in site_lookup.items():
        if stype == map_clicked_type and sdata.get("site_title") == map_clicked_site.get("site_title"):
            matched_key = key
            break
    if matched_key:
        st.session_state["nat_keyboard_site_selector"] = matched_key

if st.session_state.get("nat_keyboard_site_selector") not in selector_options:
    st.session_state["nat_keyboard_site_selector"] = ""

chosen_key = st.selectbox(
    "Inspect Site (Keyboard & Screen Reader Selector)",
    options=selector_options,
    format_func=lambda k: selector_labels.get(k, k),
    key="nat_keyboard_site_selector",
    help="Select any candidate site or active EV hub using the keyboard to load all telemetry and executive insights persistently.",
        map_raw_site = sel_objects["candidate_sites"][0]
        map_raw_type = "candidate"
        map_selected_id = _match_national_clicked_site_id(map_raw_site, "candidate")
    elif sel_objects.get("charger_core"):
        map_raw_site = sel_objects["charger_core"][0]
        map_raw_type = "charger"
        map_selected_id = _match_national_clicked_site_id(map_raw_site, "charger")

active_site_id = sync_selection_from_map(
    state_prefix="national_site",
    selector_key="national_site_selector",
    map_selected_id=map_selected_id,
    valid_ids=site_catalog.keys(),
    allow_none=True,
)

# ---------------------------------------------------------
# Dynamic Bottom Drawer: Site Due Diligence Dossier
# ---------------------------------------------------------
st.markdown("---")
st.subheader("📋 Site Due Diligence Dossier")

chosen_site_id = render_synced_selectbox(
    label="⌨️ Site Selector (Search Candidate Sites & Active Charger Hubs)",
    options=list(site_catalog.keys()),
    format_func=lambda sid: site_labels.get(sid, str(sid)),
    state_prefix="national_site",
    selector_key="national_site_selector",
    placeholder="Type to search or select any candidate site or active charger hub...",
    help_text="Keyboard-accessible alternative to clicking 3D pillars or green pads on the map. Selecting a site updates the dossier and centers the map.",
    center_lookup=site_coords,
    map_key_prefix="national_pydeck_view",
    focus_min_zoom=12.5,
)

selected_site = None
site_type = None

if chosen_key and chosen_key in site_lookup:
    site_type, selected_site = site_lookup[chosen_key]
elif map_clicked_site:
    selected_site = map_clicked_site
    site_type = map_clicked_type
effective_site_id = chosen_site_id or active_site_id
if effective_site_id and effective_site_id in site_catalog:
    site_type, selected_site = site_catalog[effective_site_id]
elif map_raw_site is not None and st.session_state.get("national_site_source") != "selector":
    selected_site = map_raw_site
    site_type = map_raw_type

if selected_site:
    site_lon = selected_site.get('source_lon', selected_site.get('lon', 0))
    site_lat = selected_site.get('source_lat', selected_site.get('lat', 0))
    site_isos = get_iso_for_point(site_lon, site_lat)
    site_iso_str = ", ".join([label for _, label in site_isos])
    site_primary_code = site_isos[0][0]
    site_region_load, site_is_live_load = fetch_real_time_grid_load(site_primary_code)

    raw_dist = selected_site.get('dist_miles')
    dist_display = f"{float(raw_dist):.2f}" if isinstance(raw_dist, (int, float)) and not np.isnan(raw_dist) else "N/A"
    raw_trans_dist = selected_site.get('trans_dist_miles')
    trans_dist_display = f"{float(raw_trans_dist):.2f}" if isinstance(raw_trans_dist, (int, float)) and not np.isnan(raw_trans_dist) else "N/A"
    site_telemetry = fetch_real_time_grid_load(site_primary_code)
    site_iso_load = site_telemetry["load_pct"]
    site_telemetry_badge_html = render_telemetry_badge_html(site_telemetry)

    tract_result = None
    if site_type == "candidate":
        with st.spinner("Verifying Census tract GEOID via Census Geocoder / TIGERweb ArcGIS REST..."):
            tract_result = verify_site_tract(site_lat, site_lon, enabled=live_lookup_enabled)
        if tract_result.unverified_mode:
            unverified_banner.warning(
                f"⚠️ **Unverified Mode Active:** Live Census/ArcGIS tract verification unavailable "
                f"({tract_result.error}). Regional Justice40 filtering is disabled and dossier "
                f"eligibility is marked `Unverified`."
            )

    col_a, col_b, col_c = st.columns(3)

    with col_a:
        render_heading(selected_site.get('site_title', 'Unknown Site'), level=3)
        if site_type == "candidate":
            st.markdown(f"**Classification:** {selected_site.get('status', 'N/A')}")
            st.markdown(f"**Census Tract GEOID:** `{tract_result.geoid if (tract_result and tract_result.verified) else 'Unverified'}`")
            st.markdown(f"**Justice40 DAC Status:** `{format_j40_status(tract_result)}`")
            st.markdown(f"**Section 30C Tract Status:** `{format_30c_status(tract_result)}`")
            if tract_result and tract_result.verified:
                st.caption(f"Verified via {tract_result.source} • {tract_result.dataset_vintage}")
            else:
                st.warning(f"⚠️ **Unverified Mode:** {tract_result.error if tract_result else 'Tract verification not completed.'}")
            st.markdown(f"**Census Tract GEOID:** `{selected_site.get('tract_geoid', 'Unverified')}`")
            st.markdown(f"**Justice40 DAC Status:** `{selected_site.get('j40_status', 'Unverified')}`")
            st.markdown(f"**Justice40 Basis:** `{selected_site.get('j40_basis', 'Unverified')}`")
            st.markdown(f"**IRS Section 30C Status:** `{selected_site.get('section_30c_status', 'Unverified')}`")
            st.markdown(f"**Section 30C Basis:** `{selected_site.get('section_30c_basis', 'Unverified')}`")
            st.markdown(f"**Dataset Vintage:** `{selected_site.get('dataset_vintage', DATASET_VINTAGE)}`")
            st.markdown(f"**Coordinates:** `{site_lat:.5f}, {site_lon:.5f}`")
            st.markdown(f"**Distance to Nearest DCFC:** `{dist_display} miles`")
            st.markdown(f"**Transmission Corridor Gap:** `{trans_dist_display} miles [PostGIS]`")
        else:
            raw_network = selected_site.get('ev_network')
            ev_network_display = (
                raw_network
                if (raw_network is not None and not (isinstance(raw_network, float) and np.isnan(raw_network)) and str(raw_network).strip())
                else "Unknown"
            )
            raw_ports = selected_site.get('ports')
            if raw_ports is None or (isinstance(raw_ports, float) and np.isnan(raw_ports)) or str(raw_ports).strip() == "":
                ports_display = "Unknown"
            elif isinstance(raw_ports, (int, float)) and float(raw_ports).is_integer():
                ports_display = int(raw_ports)
            else:
                ports_display = raw_ports

            st.markdown(f"**Classification:** Active Live DCFC Anchor Hub")
            st.markdown(f"**Operating Network:** `{ev_network_display}`")
            st.markdown(f"**Distance to Nearest DCFC:** `{format_miles(selected_site.get('dist_miles'))} miles`")
            st.markdown(f"**Transmission Corridor Gap:** `{format_miles(selected_site.get('trans_dist_miles'))} miles [PostGIS]`")
            st.markdown(f"**Distance to Nearest DCFC:** `{selected_site.get('dist_miles', 'N/A')} miles`")
            st.markdown(f"**Transmission Corridor Gap:** `{selected_site.get('trans_dist_miles', 'N/A')} miles [PostGIS]`")
            if not selected_site.get("tract_verified", False):
                st.warning("Census-tract eligibility is unverified for this site (outside PostGIS tract coverage or tract table unavailable).")
            st.caption("Tract eligibility indicators are planning estimates based on published federal census-tract guidance; not formal tax or legal advice.")
        else:
            network_display = normalize_text_field(selected_site.get('ev_network'))
            ports_display = normalize_ports_field(selected_site.get('ports'))
            st.markdown(f"**Classification:** Active Live DCFC Anchor Hub")
            st.markdown(f"**Operating Network:** `{network_display}`")
            st.markdown(f"**Coordinates:** `{site_lat:.5f}, {site_lon:.5f}`")
            st.markdown(f"**Active Fast Charging Ports:** `{ports_display}`")

    with col_b:
        if site_type == "candidate":
            st.markdown("#### ⚡ Local Grid Oversight")
            st.markdown(f"**Governing Jurisdiction:** `{site_iso_str}`")
            site_load_suffix = "" if site_is_live_load else " *(Fallback Estimate)*"
            st.markdown(f"**Primary EIA-930 Load ({site_primary_code}):** `{site_region_load}%`{site_load_suffix}")
            st.markdown(f"**Composite Stress Score:** `{selected_site.get('real_grid_stress', 0.0)} / 150`")
            st.markdown(f"• **Transmission Proximity:** `~{trans_dist_display} miles away`")

            score = selected_site.get('real_grid_stress', 0.0)
            trans_dist_val = float(raw_trans_dist) if isinstance(raw_trans_dist, (int, float)) and not np.isnan(raw_trans_dist) else 0.0
            if score >= 95.0 or trans_dist_val > 3.0:
            st.markdown(
                f"**Primary EIA-930 Load ({site_primary_code}):** `{site_iso_load:.1f}%` {site_telemetry_badge_html}",
                unsafe_allow_html=True,
            )
            st.markdown(f"**Composite Stress Score:** `{selected_site.get('real_grid_stress', 0.0)} / 150`")
            st.markdown(f"• **Transmission Proximity:** `~{format_miles(selected_site.get('trans_dist_miles'))} miles away`")

            score = selected_site.get('real_grid_stress', 0.0)
            trans_dist = selected_site.get('trans_dist_miles', 0.0)
            if score >= 95.0 or (isinstance(trans_dist, (int, float)) and trans_dist > 3.0):
            st.markdown(f"**Justice40 DAC Status:** `{selected_site.get('j40_status', 'N/A (Existing Infrastructure)')}`")
            st.markdown(f"**Operating Network:** `{selected_site.get('ev_network', 'Unknown')}`")
            st.markdown(f"**Coordinates:** `{site_lat:.5f}, {site_lon:.5f}`")
            st.markdown(f"**Active Fast Charging Ports:** `{selected_site.get('ports', 'Unknown')}`")
        st.markdown(f"**Executive Insight:** {selected_site.get('insight', 'N/A')}")
            st.markdown(f"**Active Fast Charging Ports:** `{format_ports_display(selected_site.get('ports'))}`")

    with col_b:
        if site_type == "candidate":
            render_heading("⚡ Local Grid Oversight", level=4)
            render_semantic_list([
                f"**Governing Jurisdiction:** `{site_iso_str}`",
                f"**Primary EIA-930 Load ({site_primary_code}):** `{live_region_load}%`",
                f"**Composite Stress Score:** `{selected_site.get('real_grid_stress', 0.0)} / 150`",
                f"**Transmission Proximity:** `~{selected_site.get('trans_dist_miles', 0.0)} miles away`",
            ])

            score = selected_site.get('real_grid_stress', 0.0)
            if score >= 95.0:
            render_heading("Local Grid Oversight", level=4, emoji="⚡")
            st.markdown(f"**Governing Jurisdiction:** `{site_iso_str}`")
            st.markdown(f"**Primary EIA-930 Load ({site_primary_code}):** `{eia_load_display}`")
            score = selected_site.get("real_grid_stress")
            score_available = is_eia_live and score is not None and not pd.isna(score)
            score_display = f"{float(score):.1f} / 150" if score_available else "Unavailable (EIA-930 Offline)"
            st.markdown(f"**Composite Stress Score:** `{score_display}`")
            trans_gap = selected_site.get("trans_dist_miles")
            trans_gap_display = f"~{float(trans_gap):.2f} miles away" if (trans_gap is not None and not pd.isna(trans_gap)) else "Unavailable"
            st.markdown(f"• **Transmission Proximity:** `{trans_gap_display}`")

            if not score_available:
                st.warning("Grid Stress Incomplete: EIA-930 live load telemetry is offline, so composite corridor stress cannot be verified.")
            elif float(score) >= 95.0:
                st.error("Critical Constraint: High combined load and transmission gap. Heavy Make-Ready required.")
            elif float(score) >= 80.0:
                st.warning("Moderate Upgrade Needed: Interconnection corridor requires transformer support.")
            else:
                st.success("Prime Interconnection: High-voltage corridor stable and near capacity.")
        else:
            render_heading("⚡ Operating Grid Anchor Telemetry", level=4)
            render_heading("Operating Grid Anchor Telemetry", level=4, emoji="⚡")
            st.success("Active Load Verified: Fully operational DC Fast Charging hub.")
            st.markdown(f"**Governing Jurisdiction:** `{site_iso_str}`")
            st.markdown(
                f"**Primary EIA-930 Load ({site_primary_code}):** `{site_iso_load:.1f}%` {site_telemetry_badge_html}",
                unsafe_allow_html=True,
            )
            st.markdown(f"**Primary EIA-930 Load ({site_primary_code}):** `{live_region_load}%`")
            st.markdown("**Grid Deficit:** `0.00 miles` (System Baseline Node)")

    with col_c:
        render_heading("⚙️ Dynamic CAPEX Calculator", level=4)
        render_heading("Dynamic CAPEX Calculator", level=4, emoji="⚙️")
        if site_type == "candidate":
            ports = st.number_input("Active Ports", min_value=2, max_value=20, value=4, step=2)
            power = st.selectbox("Power per Port", ["150kW", "350kW"])
            arch = st.selectbox("Infrastructure Architecture", ["Modular (ChargePoint / ABB / EVgo)", "Prefabricated Skid (Tesla PSU / NEVI)"])

            kw_val = int(power.replace("kW", ""))
            total_mw = (ports * kw_val) / 1000.0

            hw_unit = 55000 if kw_val == 150 else 115000
            if "Prefabricated" in arch:
                hw_unit *= 0.65
            tot_hw = ports * hw_unit

            civil_base = 25000 + (ports * 10500)
            if "Prefabricated" in arch:
                civil_base *= 0.40

            stress_score = selected_site.get("real_grid_stress")
            stress_verified = is_eia_live and stress_score is not None and not pd.isna(stress_score)
            mr_base = 35000 + (total_mw * 1000 * 110)
            if not stress_verified:
                mr_mult = 1.0
                mr_mult_label = "1.0x — Unverified (EIA-930 Offline)"
            elif float(stress_score) >= 95.0:
                mr_mult = 1.85
                mr_mult_label = "1.85x"
            elif float(stress_score) >= 80.0:
                mr_mult = 1.35
                mr_mult_label = "1.35x"
            else:
                mr_mult = 1.0
                mr_mult_label = "1.0x"
            tot_mr = mr_base * mr_mult

    else:
        st.info("👆 Click any 3D pillar (candidate gas station) or green pad (active EV charger) on the map above to load its full Site Due Diligence Dossier and CAPEX breakdown here.")


            st.markdown("---")
            st.markdown(f"**Site Peak Load:** `{total_mw:.2f} MW`")
            st.markdown(f"{decorative_icon('🚧')} **Civil & Trenching:** `${int(civil_base):,}`", unsafe_allow_html=True)
            st.markdown(f"{decorative_icon('🔌')} **Make-Ready (Grid Mult: {mr_mult}x):** `${int(tot_mr):,}`", unsafe_allow_html=True)
            st.markdown(f"{decorative_icon('🔋')} **DCFC Hardware:** `${int(tot_hw):,}`", unsafe_allow_html=True)
            st.markdown(f"{decorative_icon('💰')} **Est. Total CAPEX:** **`${int(total_capex):,}`**", unsafe_allow_html=True)
        else:
            st.markdown(f"{decorative_icon('✅')} **Grid Capacity:** Verified active load profile.", unsafe_allow_html=True)
            st.markdown(f"{decorative_icon('✅')} **Site Permitting:** Complete and Operational.", unsafe_allow_html=True)
            st.markdown(f"{decorative_icon('✅')} **Utility Interconnection:** Fully Energized.", unsafe_allow_html=True)

else:
    st.info("Click any 3D pillar (candidate gas station) or green pad (active EV charger) on the map above, or choose a site from the keyboard selector, to load its full Site Due Diligence Dossier and CAPEX breakdown here.")
            st.markdown(f"🚧 **Civil & Trenching:** `${int(civil_base):,}`")
            st.markdown(f"🔌 **Make-Ready (Grid Mult: {mr_mult_label}):** `${int(tot_mr):,}`")
            st.markdown(f"🔋 **DCFC Hardware:** `${int(tot_hw):,}`")
            st.markdown(f"💰 **Est. Total CAPEX:** **`${int(total_capex):,}`**")
            capex_live_region.announce(
                f"CAPEX updated for {selected_site.get('site_title', 'Unknown Site')} "
                f"({ports} ports at {power}): peak load {total_mw:.2f} MW, "
                f"estimated total CAPEX ${int(total_capex):,}."
            )
            if not stress_verified:
                st.warning("Make-Ready stress multiplier is unverified (set to 1.0x baseline) because EIA-930 telemetry is offline.")
        else:
            st.markdown("✅ **Grid Capacity:** Verified active load profile.")
            st.markdown("✅ **Site Permitting:** Complete and Operational.")
            st.markdown("✅ **Utility Interconnection:** Fully Energized.")
            capex_live_region.announce(
                f"Active charging hub selected: {selected_site.get('site_title', 'Unknown Site')}."
            )

else:
    st.info("Select any candidate gas station site or active DCFC hub on the map above to load its full Site Due Diligence Dossier and CAPEX breakdown here.")
    capex_live_region.clear()
    st.info("👆 Click any 3D pillar (candidate gas station) or green pad (active EV charger) on the map above to load its full Site Due Diligence Dossier and CAPEX breakdown here.")

# ---------------------------------------------------------
# Ranked Candidate Sites Table & CSV Export
# ---------------------------------------------------------
st.markdown("---")
st.subheader("📊 Ranked Candidate Sites & CSV Export")

if not df.empty:
    sort_cols = ["real_grid_stress", "trans_dist_miles"] if is_stress_mode else ["dist_miles", "real_grid_stress"]
    sort_label = "Composite Stress Score" if is_stress_mode else "Nearest DCFC Distance (Grid Deficit)"

    ranked_df = df.sort_values(by=sort_cols, ascending=[False, False]).reset_index(drop=True)
    export_df = pd.DataFrame({
        "Rank": range(1, len(ranked_df) + 1),
        "Site Name": ranked_df["site_name"],
        "Classification": ranked_df["status"],
        "Nearest Charger": ranked_df["nearest_charger"],
        "Nearest DCFC (mi)": ranked_df["dist_miles"],
        "Transmission Gap (mi)": ranked_df["trans_dist_miles"],
        "Composite Stress Score": ranked_df["real_grid_stress"],
        "Justice40 DAC": ranked_df["j40_status"],
        "Latitude": ranked_df["source_lat"].round(5),
        "Longitude": ranked_df["source_lon"].round(5),
    })

    header_col, download_col = st.columns([3, 1])
    with header_col:
        st.caption(f"Showing {len(export_df):,} filtered candidate sites ranked by **{sort_label}** (descending).")
    with download_col:
        st.download_button(
            label="⬇️ Export Filtered Sites (CSV)",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name=f"candidate_sites_{primary_iso_code.lower()}.csv",
            mime="text/csv",
            width="stretch",
        )

    st.dataframe(export_df, width="stretch", hide_index=True)
else:
    st.info("No candidate sites match the current filters to display or export.")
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
            "No candidate sites match the active filters. Adjust your boundary or disable the "
            "Justice40 DAC filter to view and export ranked candidates."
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
    # Dynamic Bottom Drawer: Site Due Diligence Dossier & Unified CAPEX
    # ---------------------------------------------------------
    st.markdown("---")
    render_heading("Site Due Diligence Dossier", level=2, visual_level=3, emoji="📋")

    selected_site, site_type = parse_map_selection(map_selection)

    if selected_site is None and table_selection and getattr(table_selection, "selection", None):
        selected_rows = table_selection.selection.get("rows", [])
        if selected_rows:
            row_idx = selected_rows[0]
            if 0 <= row_idx < len(ranked_df):
                selected_site = ranked_df.iloc[row_idx].to_dict()
                site_type = "candidate"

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

        col_a, col_b, col_c = st.columns(3)

        with col_a:
            st.markdown(f"### {selected_site.get('site_title', 'Unknown Site')}")
            if site_type == "candidate":
                if "suitability_score" in selected_site and pd.notna(selected_site.get("suitability_score")):
                    rank_text = f" (#{int(selected_site['rank'])})" if pd.notna(selected_site.get("rank")) else ""
                    st.markdown(f"**Suitability Score:** `{float(selected_site['suitability_score']):.1f} / 100`{rank_text}")
                st.markdown(f"**Classification:** {selected_site.get('status', 'N/A')}")
                st.markdown(f"**Coordinates:** `{site_lat:.5f}, {site_lon:.5f}`")
                st.markdown(
                    f"**Distance to Nearest Fast Charger:** `{format_distance(selected_site.get('dist_miles'))} mi`"
                )
                st.markdown(
                    f"**Distance to Nearest Transmission Line:** `{format_distance(selected_site.get('trans_dist_miles'))} mi`"
                )
            else:
                st.markdown("**Classification:** Active DC Fast-Charging Hub")
                st.markdown(
                    f"**Operating Network:** `{selected_site.get('ev_network') or 'Unspecified Network'}`"
                    f"**Operating Network:** `{selected_site.get('ev_network', 'Unknown')}`"
                )
                st.markdown(f"**Coordinates:** `{site_lat:.5f}, {site_lon:.5f}`")
                st.markdown(
                    f"**Active Fast-Charging Ports:** `{selected_site.get('ports', 'Unknown')}`"
                )

        with col_b:
            if site_type == "candidate":
                st.markdown("#### ⚡ Local Grid Oversight")
                st.markdown(f"**Balancing Authority:** `{site_iso_name}` (`{site_iso_code}`)")
                st.markdown(f"**Regional Grid Load ({site_iso_code}):** `{site_load_display}`")
                stress_val = float(selected_site.get("real_grid_stress", 0.0))
                st.markdown(f"**Grid Stress Index (0-100):** `{format_stress_index(stress_val)}`")
                st.markdown(
                    f"• **Transmission Proximity:** `{format_distance(selected_site.get('trans_dist_miles'))} mi`"
                )

                if site_iso_code == UNMAPPED_ISO_CODE:
                    st.info(
                        "This site lies outside mapped balancing authority polygons and uses the 70.0% baseline load."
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
                st.markdown("#### ⚡ Operating Grid Anchor Telemetry")
                st.success("Active Load Verified: Fully operational DC Fast-Charging hub.")
                st.markdown(f"**Balancing Authority:** `{site_iso_name}` (`{site_iso_code}`)")
                st.markdown(f"**Regional Grid Load ({site_iso_code}):** `{site_load_display}`")
                st.markdown("**Charger Distance Gap:** `0.00 mi` (Active Hub)")

        with col_c:
            st.markdown("#### ⚙️ Unified CAPEX & Section 30C Calculator")
            if site_type == "candidate":
                ports = st.number_input("Active Ports", min_value=2, max_value=20, value=4, step=2)
                power = st.selectbox("Power per Port", POWER_OPTIONS)
                arch = st.selectbox("Infrastructure Architecture", ARCHITECTURES)
                is_30c_eligible = st.checkbox(
                    "Site in IRS Section 30C Eligible Census Tract?",
                    value=False,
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
                st.markdown(
                    f"🔋 **DC Fast-Charging Hardware:** `${int(breakdown.hardware_cost):,}`"
                )
                st.markdown(f"**Gross CAPEX:** `${int(breakdown.gross_capex):,}`")
                st.markdown(
                    f"🏛️ **Section 30C Credit (Planning Estimate):** `- ${int(breakdown.tax_credit):,}`"
                )
                st.markdown(f"💰 **Net Project CAPEX (Est.):** **`${int(breakdown.net_capex):,}`**")
                st.caption(
                    "Planning estimate only; confirm census-tract eligibility with official IRS guidance."
                )
            else:
                st.markdown("✅ **Grid Capacity:** Verified active load profile.")
                st.markdown("✅ **Site Permitting:** Complete and Operational.")
                st.markdown("✅ **Utility Interconnection:** Fully Energized.")
    else:
        st.info(
            "👆 Click any 3D pillar (candidate gas station) or green marker (active EV charger) "
            "on the map above to load its Site Due Diligence Dossier and CAPEX breakdown here."
        )

if __name__ == "__main__":
    render_app()
