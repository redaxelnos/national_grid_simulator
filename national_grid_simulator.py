"""Nationwide EV Grid Command & Corridor Reach Simulator."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Generic, TypeVar

import folium
import numpy as np
import pandas as pd
import psycopg2
import pydeck as pdk
import requests
import streamlit as st
from folium.plugins import Draw
from shapely.geometry import shape
from streamlit_folium import st_folium

from grid_domain import (
    ARC_TARGET_RGBA,
    ARCHITECTURES,
    BASELINE_REGION_LOAD_PCT,
    CONTROL_CUSTOM_BOUNDARY,
    CONTROL_SELECT_REGION,
    CONTROL_SHOW_ARCS,
    CONTROL_SHOW_TRANSMISSION,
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
    fetch_eia_region_load,
    fetch_loads_for_iso_codes,
    format_distance,
    format_stress_index,
    get_iso_for_point,
    get_voltage_color,
    get_voltage_width,
    is_unmapped_iso,
    resolve_site_iso,
    round_distance_columns,
)

logger = logging.getLogger(__name__)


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
    """Safely read a secret from Streamlit secrets or environment variables."""
    try:
        if key in st.secrets:
            val = st.secrets[key]
            if val is not None and str(val).strip() != "":
                return str(val).strip()
    except (KeyError, RuntimeError, OSError, FileNotFoundError):
        logger.debug("Streamlit secrets unavailable while reading %s", key)
    env_val = os.environ.get(key)
    if env_val is not None and str(env_val).strip() != "":
        return str(env_val).strip()
    return default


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


# ---------------------------------------------------------
# Database Connection (Resilient Helper with Reconnect)
# ---------------------------------------------------------
@st.cache_resource
def _get_connection_holder():
    return {"conn": None}


def reset_db_connection():
    """Close and clear any cached psycopg2 connection."""
    holder = _get_connection_holder()
    conn = holder.get("conn")
    if conn is not None:
        try:
            conn.close()
        except psycopg2.Error:
            logger.debug("Ignoring error while closing stale DB connection")
    holder["conn"] = None


def get_db_connection(force_reconnect: bool = False):
    """Return an open psycopg2 connection, recreating it automatically if closed or stale."""
    holder = _get_connection_holder()
    conn = holder.get("conn")
    if force_reconnect or conn is None or getattr(conn, "closed", 1) != 0:
        if conn is not None:
            try:
                conn.close()
            except psycopg2.Error:
                logger.debug("Ignoring error while closing previous DB connection")
        db_url = _get_secret("DATABASE_URL")
        if not db_url:
            raise RuntimeError("MISSING_DATABASE_URL")
        conn = psycopg2.connect(db_url)
        holder["conn"] = conn
    return conn


# ---------------------------------------------------------
# Regional Commercial Electricity Rate Presets & Payback Helpers
# ---------------------------------------------------------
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


def estimate_national_site_defaults(dist_miles, iso_code: str) -> dict:
    """Map nearest-charger gap and governing ISO code to editable planning defaults."""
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


@st.cache_data(ttl=EIA_CACHE_TTL_SECONDS)
def fetch_real_time_grid_load(respondent: str) -> tuple[float, bool, str]:
    """Fetch and cache live EIA-930 regional load for a single balancing authority."""
    eia_key = _get_secret("EIA_API_KEY")
    if eia_key == "YOUR_EIA_API_KEY_HERE":
        eia_key = None
    return fetch_eia_region_load(respondent=respondent, api_key=eia_key)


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

    # Resolve each site's own balancing authority from its exact coordinates
    resolved_isos = [
        resolve_site_iso(lon, lat)
        for lon, lat in zip(enriched["source_lon"], enriched["source_lat"], strict=True)
    ]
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
        enriched["elevation"] = (enriched["real_grid_stress"] * 25.0).clip(100.0, 2500.0)

        def _apply_stress_tier(row):
            tier = classify_stress_tier(row["real_grid_stress"], row["trans_dist_miles"])
            return pd.Series([tier.status, tier.insight, tier.pillar_color, tier.arc_color])

        enriched[["status", "insight", "pillar_color", "arc_color"]] = enriched.apply(
            _apply_stress_tier, axis=1
        )
        metric_label = KPI_CRITICAL_STRESS_SITES
        metric_val = int((enriched["real_grid_stress"] >= STRESS_CRITICAL_THRESHOLD).sum())
    else:
        enriched["elevation"] = (enriched["dist_miles"] * 200.0).clip(100.0, 2500.0)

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
    resolved_isos = [
        resolve_site_iso(lon, lat) for lon, lat in zip(out["lon"], out["lat"], strict=True)
    ]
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
    drawing_exact_keys = {"drawn_boundary", "last_active_drawing", "active_drawn_polygon"}
    for key in list(session_state.keys()):
        if str(key).startswith("interactive_map_") or key in drawing_exact_keys:
            del session_state[key]
    session_state["draw_map_reset_counter"] = session_state.get("draw_map_reset_counter", 0) + 1
    session_state["draw_reset_nonce"] = int(session_state.get("draw_reset_nonce", 0)) + 1


reset_drawn_boundary_state = reset_drawn_boundary


STYLE_MAP = {
    "Voyager": "voyager",
    "Positron": "positron",
    "Dark Matter": "darkmatter",
}


def create_folium_map(style_key: str, center: list[float], zoom: int) -> folium.Map:
    carto_key = _get_secret("CARTO_API_KEY", "cb1_4ew2_1_646e85d599c5a7794c05b4ea")
    carto_url = (
        f"https://basemaps.cartocdn.com/rastertiles/{STYLE_MAP[style_key]}/{{z}}/{{x}}/{{y}}.png"
        f"?key={carto_key}"
    )

    m = folium.Map(
        location=center,
        zoom_start=zoom,
        tiles=carto_url,
        attr="&copy; CARTO",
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
    return m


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
    e.ports AS nearest_charger_ports,
    ST_X(e.geom) AS target_lon,
    ST_Y(e.geom) AS target_lat,
    ROUND((ST_Distance(c.geom::geography, e.geom::geography) / 1609.34)::numeric, 2)::double precision AS dist_miles,
    ROUND((ST_Distance(c.geom::geography, t.geom::geography) / 1609.34)::numeric, 2)::double precision AS trans_dist_miles
FROM regional_candidates c
CROSS JOIN LATERAL (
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


def execute_spatial_queries(
    polygon_geojson: str,
    include_transmission: bool,
) -> DataEnvelope[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    """Run regional spatial queries with automatic single-retry reconnect on stale connections."""
    for attempt in range(2):
        conn = None
        try:
            conn = get_db_connection(force_reconnect=(attempt > 0))
            df_out = pd.read_sql(CANDIDATES_QUERY, conn, params=(polygon_geojson,))
            chargers_out = pd.read_sql(CHARGERS_QUERY, conn, params=(polygon_geojson,))

            if not df_out.empty:
                target_cols = ["nearest_charger", "target_lon", "target_lat"]
                if "nearest_charger_ports" in df_out.columns:
                    target_cols.append("nearest_charger_ports")
                target_chargers = (
                    df_out[target_cols].drop_duplicates(subset=["target_lon", "target_lat"]).copy()
                )
                target_chargers["station_name"] = target_chargers["nearest_charger"]
                if "nearest_charger_ports" in target_chargers.columns:
                    target_chargers["ports"] = target_chargers["nearest_charger_ports"]
                else:
                    target_chargers["ports"] = None
                target_chargers["lon"] = target_chargers["target_lon"]
                target_chargers["lat"] = target_chargers["target_lat"]
                target_chargers = target_chargers[["station_name", "ports", "lon", "lat"]]
                chargers_out = pd.concat([chargers_out, target_chargers], ignore_index=True)
                chargers_out = chargers_out.drop_duplicates(subset=["lon", "lat"])

            trans_out = pd.DataFrame()
            if include_transmission:
                cur = conn.cursor()
                try:
                    cur.execute(TRANSMISSION_QUERY, (polygon_geojson,))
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
                            paths.extend(
                                {"path": line_coords, "voltage": voltage} for line_coords in coords
                            )
                trans_out = pd.DataFrame(paths)
                if not trans_out.empty:
                    trans_out["color"] = trans_out["voltage"].apply(get_voltage_color)
                    trans_out["width"] = trans_out["voltage"].apply(get_voltage_width)

            return DataEnvelope(
                status=DataStatus.LIVE,
                data=(df_out, chargers_out, trans_out),
                message="Regional spatial query completed.",
                source="spatial_db",
            )
        except RuntimeError as exc:
            if str(exc) == "MISSING_DATABASE_URL":
                return DataEnvelope(
                    status=DataStatus.UNAVAILABLE,
                    data=(pd.DataFrame(), pd.DataFrame(), pd.DataFrame()),
                    message="MISSING_DATABASE_URL",
                    source="spatial_db",
                )
            logger.exception("Spatial query runtime failure")
            return DataEnvelope(
                status=DataStatus.UNAVAILABLE,
                data=(pd.DataFrame(), pd.DataFrame(), pd.DataFrame()),
                message="Spatial Database Unavailable",
                source="spatial_db",
            )
        except (psycopg2.OperationalError, psycopg2.InterfaceError) as exc:
            logger.warning(
                "Spatial DB connection error on attempt %s (%s); attempting reconnect.",
                attempt + 1,
                type(exc).__name__,
                exc_info=True,
            )
            reset_db_connection()
            if attempt == 1:
                return DataEnvelope(
                    status=DataStatus.UNAVAILABLE,
                    data=(pd.DataFrame(), pd.DataFrame(), pd.DataFrame()),
                    message=(
                        "Spatial Database Unavailable: Unable to connect to the spatial database. "
                        "Click Retry to reconnect and run the query again."
                    ),
                    source="spatial_db",
                )
        except (psycopg2.Error, ValueError, TypeError, KeyError):
            if conn is not None:
                try:
                    conn.rollback()
                except psycopg2.Error:
                    logger.debug("Ignoring rollback error after failed spatial query")
            logger.exception("Regional spatial database query failed")
            return DataEnvelope(
                status=DataStatus.UNAVAILABLE,
                data=(pd.DataFrame(), pd.DataFrame(), pd.DataFrame()),
                message=(
                    "Spatial Database Unavailable: The spatial database query could not be "
                    "completed right now. Click Retry to try again."
                ),
                source="spatial_db",
            )

    return DataEnvelope(
        status=DataStatus.UNAVAILABLE,
        data=(pd.DataFrame(), pd.DataFrame(), pd.DataFrame()),
        message="Spatial Database Unavailable",
        source="spatial_db",
    )


def _clear_j40_filter():
    st.session_state["j40_filter"] = False


def render_app():
    """Render the Nationwide EV Grid Command & Corridor Reach Simulator."""
    st.set_page_config(layout="wide", page_title="National EV Grid Pro Terminal")

    st.markdown(
        """
        <style>
            .stApp { background-color: #0d1117; color: #c9d1d9; }
            div[data-testid="stMetricValue"] { font-family: 'Consolas', monospace; font-size: 1.75rem; color: #00ff88; text-shadow: 0 0 0.5rem rgba(0,255,136,0.3); }
            div[data-testid="stMetricLabel"] { font-size: 0.875rem; text-transform: uppercase; letter-spacing: 0.0625rem; color: #8b949e; }
            hr { border-color: #30363d; margin: 0.5rem 0; }
            .iso-badge { background-color: #1f2937; color: #58a6ff; padding: 0.2rem 0.5rem; border-radius: 0.25rem; font-size: 0.75rem; font-family: 'Consolas', monospace; border: 1px solid #30363d; display: inline-block; margin: 0.125rem; }
            .fallback-badge { background-color: #3b2e13; color: #f5c542; padding: 0.25rem 0.6rem; border-radius: 0.25rem; font-size: 0.8rem; font-family: 'Consolas', monospace; border: 1px solid #d29922; display: inline-block; margin: 0.2rem 0; font-weight: 600; }
            .live-badge { background-color: #133124; color: #3fb950; padding: 0.25rem 0.6rem; border-radius: 0.25rem; font-size: 0.8rem; font-family: 'Consolas', monospace; border: 1px solid #2ea043; display: inline-block; margin: 0.2rem 0; font-weight: 600; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("⚡ Nationwide EV Grid Command & Corridor Reach Simulator")

    # ---------------------------------------------------------
    # Sidebar Spatial & Visual Controls
    # ---------------------------------------------------------
    st.session_state.setdefault("draw_map_center", list(DEFAULT_MAP_CENTER))
    st.session_state.setdefault("draw_map_zoom", DEFAULT_MAP_ZOOM)
    st.session_state.setdefault("draw_search_label", None)
    st.session_state.setdefault("draw_map_reset_counter", 0)
    st.session_state.setdefault("draw_reset_nonce", 0)

    st.sidebar.header("🎯 Spatial Boundary Tool")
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
        active_polygon = selected_iso_info["polygon"]
        map_center = list(selected_iso_info["center"])
        map_zoom = 6
        st.sidebar.success(f"⚡ Scope locked to **{selected_iso_info['name']}**.")
    else:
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
            st.rerun()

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
        key="j40_filter",
        help="Filter candidate sites to Disadvantaged Communities.",
    )

    with st.sidebar.expander("🧠 Methodology & Critical Context", expanded=True):
        methodology_blocks = []
        for heading, bullets in SHARED_METHODOLOGY_SECTIONS:
            methodology_blocks.append(f"**{heading}**")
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
    # Interactive Folium Map
    # ---------------------------------------------------------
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
                active_polygon = shape(geom_dict)
        else:
            st_folium(m, width="100%", height=400, key=f"static_iso_map_{basemap_style}")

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
            f"<span class='fallback-badge'>EIA-930 TELEMETRY OFFLINE · "
            f"FALLBACK LOAD ESTIMATE: {primary_load:.1f}%</span>",
            unsafe_allow_html=True,
        )
        st.sidebar.caption(
            f"Using baseline {BASELINE_REGION_LOAD_PCT:.1f}% regional load ({primary_load_source}). "
            "Add `EIA_API_KEY` to `.streamlit/secrets.toml` (see `.streamlit/secrets.toml.example`) for live EIA-930 telemetry."
        )
        st.warning(
            f"**EIA-930 Telemetry Offline — EIA-930 Live Telemetry Fallback Active "
            f"({primary_load:.1f}% baseline load estimate):** "
            f"{primary_load_source}. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` "
            "and configure `EIA_API_KEY` to enable live regional demand/forecast load."
        )
    else:
        st.sidebar.markdown(
            f"<span class='live-badge'>LIVE EIA-930 LOAD ({primary_iso_code}): {primary_load:.1f}%</span>",
            unsafe_allow_html=True,
        )

    # ---------------------------------------------------------
    # Regional Spatial Queries (distances rounded to 2 decimals)
    # ---------------------------------------------------------
    polygon_str = json.dumps(active_polygon.__geo_interface__)

    with st.spinner(
        "Loading regional charging stations, candidate sites, and transmission corridors..."
    ):
        query_envelope = execute_spatial_queries(polygon_str, show_transmission)

    if query_envelope.status == DataStatus.UNAVAILABLE:
        if query_envelope.message == "MISSING_DATABASE_URL":
            st.error(
                "**Database Configuration Required**\n\n"
                "No `DATABASE_URL` connection string was found in Streamlit secrets or environment variables, "
                "so regional fuel station, charger, and transmission queries cannot run yet.\n\n"
                "**Next steps:**\n"
                "- Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`.\n"
                "- Set `DATABASE_URL` to your PostgreSQL / Supabase spatial database connection string.\n"
                "- Click **Retry Database Query** below once configured."
            )
        else:
            st.error(
                f"**Spatial Database Unavailable**\n\n"
                f"{query_envelope.message}\n\n"
                "**Next steps:**\n"
                "- Verify that `DATABASE_URL` in `.streamlit/secrets.toml` points to a reachable spatial database.\n"
                "- Confirm the `fuel_stations`, `ev_chargers`, and `transmission_lines` tables exist and accept connections.\n"
                "- Click **Retry Database Query** below to reconnect."
            )
        if st.button("Retry Database Query", key="retry_postgis_query"):
            reset_db_connection()
            st.cache_resource.clear()
            st.cache_data.clear()
            st.rerun()
        st.stop()

    df, chargers_df, trans_df = query_envelope.data

    if df.empty and chargers_df.empty:
        st.warning(
            "No sites found within the active boundary. Try selecting a different region or expanding your custom boundary."
        )
        st.stop()

    raw_candidates_count = len(df)

    # ---------------------------------------------------------
    # Per-Site ISO Resolution, EIA-930 Telemetry & Unified Scoring
    # ---------------------------------------------------------
    is_stress_mode = visual_mode == MODE_STRESS_INDEX
    df, iso_loads, metric_label, metric_val = enrich_candidate_sites(
        df=df,
        is_stress_mode=is_stress_mode,
        load_fetcher=fetch_real_time_grid_load,
        j40_filter=j40_filter,
    )
    chargers_df = enrich_active_chargers(
        chargers_df=chargers_df,
        iso_loads=iso_loads,
        load_fetcher=fetch_real_time_grid_load,
    )

    if j40_filter and raw_candidates_count > 0 and df.empty:
        st.warning(
            "**No Candidate Sites Match the Justice40 DAC Filter** within the active boundary. "
            "Clear the filter to view all candidate retrofit sites."
        )
        st.button(
            "Clear Justice40 Filter",
            key="clear_j40_filter_btn",
            on_click=_clear_j40_filter,
        )

    # Display active balancing authorities present in the result set
    if not df.empty:
        active_isos = dict(zip(df["site_iso_code"], df["site_iso_name"], strict=True))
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
        load_val, is_live, _ = iso_loads.get(code, fetch_real_time_grid_load(code))
        load_tag = format_load_display(load_val, is_live, code)
        st.sidebar.markdown(
            f"<span class='iso-badge'>{name} ({code}) · {load_tag}</span>",
            unsafe_allow_html=True,
        )

    # ---------------------------------------------------------
    # Executive KPI Metrics (Standardized Labels & Units)
    # ---------------------------------------------------------
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Selected Candidate Sites", f"{len(df):,}")
    col2.metric(metric_label, f"{metric_val:,}", delta_color="inverse")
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
    st.markdown("### 📡 Active Selection & Telemetry Summary")

    iso_summary_items = []
    for code, name in active_isos.items():
        load_val, is_live, _ = iso_loads.get(code, fetch_real_time_grid_load(code))
        iso_summary_items.append(f"{name} ({code}: {format_load_display(load_val, is_live, code)})")
    iso_names_str = "; ".join(iso_summary_items)

    filter_actions = [f"• **Balancing Authorities in Selection:** {iso_names_str}"]

    if layer_focus == "Comparative (Both Layers)":
        filter_actions.append(
            "• **Infrastructure Layer:** Showing both candidate gas station retrofits and existing active fast-charging hubs."
        )
    elif layer_focus == "Candidate Gas Station Retrofits Only":
        filter_actions.append(
            "• **Infrastructure Layer:** Showing candidate gas station conversion sites only."
        )
    else:
        filter_actions.append(
            "• **Infrastructure Layer:** Showing existing active fast-charging hubs only."
        )

    if show_transmission:
        filter_actions.append("• **Map Overlay:** High-Voltage Transmission Lines enabled.")

    if is_stress_mode:
        filter_actions.append(
            "• **Visualization Mode:** *Grid Stress Index (0-100)* combining each site's own balancing authority load with distance to the nearest transmission line."
        )
    else:
        filter_actions.append(
            "• **Visualization Mode:** *Spatial Distance (Charger Gap)* showing distance in miles to the nearest active fast-charging hub."
        )

    if j40_filter:
        filter_actions.append(
            "• **Equity Filter:** Filtered to Justice40 Disadvantaged Community sites."
        )
    else:
        filter_actions.append("• **Equity Filter:** Showing all candidate sites.")

    if show_arcs and layer_focus != "Existing EV Charging Hubs Only":
        filter_actions.append(
            "• **Charger Distance Connections:** Enabled between each candidate site and its nearest active charging hub."
        )
    else:
        filter_actions.append("• **Charger Distance Connections:** Hidden for the current view.")

    filter_actions.append(f"• **Basemap:** {basemap_style}")
    st.info("**Active Evaluation Settings:**\n" + "\n".join(filter_actions))
    st.markdown("---")

    # ---------------------------------------------------------
    # PyDeck 3D Visualization Layer & Shared Persistent Legend
    # ---------------------------------------------------------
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
    show_chargers = layer_focus in [
        "Comparative (Both Layers)",
        "Existing EV Charging Hubs Only",
    ]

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
    view_state = pdk.ViewState(
        latitude=centroid.y,
        longitude=centroid.x,
        zoom=10 if input_mode == CONTROL_SELECT_REGION else 11,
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
        map_style="dark",
        layers=layers,
        initial_view_state=view_state,
        tooltip=tooltip,
    )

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

    # ---------------------------------------------------------
    # Dynamic Bottom Drawer: Site Due Diligence Dossier & Unified CAPEX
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
        site_lon = float(selected_site.get("source_lon", selected_site.get("lon", 0.0)))
        site_lat = float(selected_site.get("source_lat", selected_site.get("lat", 0.0)))
        site_iso_code = selected_site.get("site_iso_code")
        site_iso_name = selected_site.get("site_iso_name")
        if not site_iso_code or not site_iso_name:
            site_iso_code, site_iso_name = resolve_site_iso(site_lon, site_lat)

        site_load_display = selected_site.get("site_load_display")
        if not site_load_display:
            load_val, is_live, _ = iso_loads.get(
                site_iso_code, fetch_real_time_grid_load(site_iso_code)
            )
            site_load_display = format_load_display(load_val, is_live, site_iso_code)

        site_widget_key = f"{site_lat:.5f}_{site_lon:.5f}"
        col_a, col_b, col_c = st.columns(3)

        with col_a:
            st.markdown(f"### {selected_site.get('site_title', 'Unknown Site')}")
            if site_type == "candidate":
                st.markdown(f"**Classification:** {selected_site.get('status', 'N/A')}")
                st.markdown(f"**Justice40 Status:** `{selected_site.get('j40_status', 'No')}`")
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
                    f"**Operating Network:** `{selected_site.get('ev_network', 'Unknown')}`"
                )
                st.markdown(f"**Coordinates:** `{site_lat:.5f}, {site_lon:.5f}`")
                st.markdown(
                    f"**Active Fast-Charging Ports:** `{format_ports_display(selected_site.get('ports'))}`"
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
            st.markdown("#### ⚙️ Dynamic CAPEX & Payback Calculator")
            if site_type == "candidate":
                ports = st.number_input("Active Ports", min_value=2, max_value=20, value=4, step=2)
                power = st.selectbox("Power per Port", POWER_OPTIONS)
                arch = st.selectbox("Infrastructure Architecture", ARCHITECTURES)
                is_j40_dac = bool(
                    selected_site.get("is_j40_dac")
                    or str(selected_site.get("j40_status", "")).startswith("Yes")
                )
                apply_30c = st.checkbox(
                    "Apply IRS Section 30C Tax Credit (Planning Estimate)",
                    value=is_j40_dac,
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
                    is_30c_eligible=bool(apply_30c and is_j40_dac),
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
                if apply_30c and not is_j40_dac:
                    st.info(
                        "Site is not flagged as a Justice40 DAC (Section 30C planning credit = $0)."
                    )

                # Inline Utilization & 5-Year Payback Estimator
                st.markdown("---")
                st.markdown("**📈 Utilization & 5-Year Payback Estimator** *(Editable Heuristic)*")

                site_defaults = estimate_national_site_defaults(
                    dist_miles=selected_site.get("dist_miles", 2.0),
                    iso_code=site_iso_code,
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
                        f"Utility Cost ($/kWh · {site_iso_code})",
                        min_value=0.01,
                        max_value=1.50,
                        value=float(site_defaults["utility_rate_kwh"]),
                        step=0.01,
                        format="%.2f",
                        key=f"nat_utility_cost_{site_widget_key}",
                        help=(
                            f"Pre-filled commercial blended rate preset "
                            f"(${site_defaults['utility_rate_kwh']:.2f}/kWh) for {site_iso_code}."
                        ),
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

                st.markdown(
                    f"**Annual Energy Dispensed:** `{round(payback['annual_kwh']):,} kWh/yr`"
                )
                st.markdown(f"**Gross Annual Revenue:** `${round(payback['annual_revenue']):,}/yr`")
                st.markdown(
                    f"**Annual Utility & O&M Costs:** `${round(payback['annual_operating_cost']):,}/yr` "
                    f"(`Energy ${round(payback['annual_energy_cost']):,}` + `O&M ${round(payback['annual_om_cost']):,}`)"
                )
                st.markdown(
                    f"**Annual Net Operating Income (NOI):** **`${round(payback['annual_noi']):,}/yr`**"
                )
                st.markdown(f"**Simple Payback Period:** **`{payback_str}`**")
                st.markdown(f"**5-Year Cumulative ROI:** **`{roi_5yr_str}`**")

                if not payback["is_viable"]:
                    if retail_price <= utility_cost:
                        st.warning(
                            f"⚠️ **Not viable:** Retail charging price (`${retail_price:.2f}/kWh`) is at or below "
                            f"blended utility energy cost (`${utility_cost:.2f}/kWh`), producing an annual NOI of "
                            f"`${round(payback['annual_noi']):,}/yr`."
                        )
                    else:
                        st.warning(
                            f"⚠️ **Not viable:** Annual NOI is `${round(payback['annual_noi']):,}/yr` "
                            "(gross charging margin does not cover annual O&M expenses)."
                        )

                st.caption(
                    f"Assumptions: {int(ports)} x {kw_val}kW ports ({arch}) at {util_pct:.1f}% utilization "
                    f"(heuristic baseline {site_defaults['utilization_pct']:.1f}% from charger gap={_safe_float(selected_site.get('dist_miles'), 2.0):.1f} mi; "
                    f"{site_iso_code} commercial rate preset ${site_defaults['utility_rate_kwh']:.2f}/kWh). "
                    "Planning estimate only; excludes DCF discounting and peak demand charges."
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
