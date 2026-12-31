"""Nationwide EV Grid Command & Corridor Reach Simulator (thin entrypoint)."""

from __future__ import annotations

import concurrent.futures
import logging
import sys
import time
import warnings
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any, TypeVar

import pandas as pd
import psycopg2
import pydeck as pdk
import streamlit as st
from psycopg2.pool import ThreadedConnectionPool

from a11y_helpers import (
    flush_live_announcement,
    inject_a11y_styles,
    mount_live_region,
    render_heading,
    render_semantic_list,
    render_viz_summary,
)
from custom_sites import MAX_CUSTOM_UPLOAD_SITES
from grid_domain import (
    BASELINE_REGION_LOAD_PCT as BASELINE_REGION_LOAD_PCT,
)
from grid_domain import (
    CONTROL_CUSTOM_BOUNDARY,
    CONTROL_UPLOAD_CUSTOM_SITES,
    DEFAULT_EIA_BATCH_DEADLINE_SECONDS,
    KPI_AVG_CHARGER_DISTANCE,
    KPI_AVG_STRESS_INDEX,
    MODE_STRESS_INDEX,
    build_map_legend_html,
    fetch_loads_for_iso_codes,
    format_distance,
    format_stress_index,
    get_iso_for_point,
    get_last_good_iso_load,
    get_or_fetch_iso_load,
    resolve_site_iso,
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
    ISO_FOOTPRINTS as ISO_FOOTPRINTS,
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
from grid_domain import (
    render_site_dossier as render_site_dossier,
)
from grid_domain import (
    resolve_site_isos as resolve_site_isos,
)
from shortlist_utils import (
    COMPARISON_BASKET_STATE_KEY,
    COMPARISON_WARNING_STATE_KEY,
    MAX_COMPARISON_SITES,
    SHORTLIST_DISPLAY_COLUMNS,
    export_shortlist_csv,
    export_shortlist_geojson,
    pin_sites_to_basket,
    sync_basket_with_ranked_df,
)
from shortlist_utils import (
    compute_suitability_scores as compute_suitability_scores,
)
from simulator import (
    ALLOWED_TILE_PROXY_SCHEMES as ALLOWED_TILE_PROXY_SCHEMES,
)
from simulator import (
    ARC_LAYER_COLUMNS as ARC_LAYER_COLUMNS,
)
from simulator import (
    CANDIDATE_COLUMN_REQUIRED_COLUMNS as CANDIDATE_COLUMN_REQUIRED_COLUMNS,
)
from simulator import (
    CANDIDATE_LAYER_COLUMNS as CANDIDATE_LAYER_COLUMNS,
)
from simulator import (
    CANDIDATE_SCATTER_REQUIRED_COLUMNS as CANDIDATE_SCATTER_REQUIRED_COLUMNS,
)
from simulator import (
    CHARGER_CORE_LAYER_COLUMNS as CHARGER_CORE_LAYER_COLUMNS,
)
from simulator import (
    CHARGER_CORE_REQUIRED_COLUMNS as CHARGER_CORE_REQUIRED_COLUMNS,
)
from simulator import (
    CHARGER_HALO_LAYER_COLUMNS as CHARGER_HALO_LAYER_COLUMNS,
)
from simulator import (
    DATASET_VINTAGE as DATASET_VINTAGE,
)
from simulator import (
    DB_POOL_MAXCONN as DB_POOL_MAXCONN,
)
from simulator import (
    DB_POOL_MINCONN as DB_POOL_MINCONN,
)
from simulator import (
    DB_STATEMENT_TIMEOUT_MS as DB_STATEMENT_TIMEOUT_MS,
)
from simulator import (
    DEFAULT_CANDIDATES_QUERY as DEFAULT_CANDIDATES_QUERY,
)
from simulator import (
    DEFAULT_MAP_CENTER as DEFAULT_MAP_CENTER,
)
from simulator import (
    DEFAULT_MAP_ZOOM as DEFAULT_MAP_ZOOM,
)
from simulator import (
    DEFAULT_TOP_N_ARCS as DEFAULT_TOP_N_ARCS,
)
from simulator import (
    DEFAULT_TRANSMISSION_COORD_PRECISION as DEFAULT_TRANSMISSION_COORD_PRECISION,
)
from simulator import (
    DEFAULT_TRANSMISSION_SIMPLIFY_TOLERANCE as DEFAULT_TRANSMISSION_SIMPLIFY_TOLERANCE,
)
from simulator import (
    ENRICHMENT_CACHE_MAX_ENTRIES as ENRICHMENT_CACHE_MAX_ENTRIES,
)
from simulator import (
    ENRICHMENT_CACHE_TTL as ENRICHMENT_CACHE_TTL,
)
from simulator import (
    FULL_ISO_CANDIDATE_CAP,
    FULL_ISO_CHARGER_CAP,
    FULL_ISO_TRANSMISSION_CAP,
    MAX_CANDIDATE_ROWS,
    MAX_CHARGER_ROWS,
    MAX_HALO_CHARGERS,
    MAX_SAFE_ARCS,
    MAX_TRANSMISSION_ROWS,
    PDK_STYLE_MAP,
    _compute_suitability_scores_cached,
    _dataset_frame_signature,
    _enrich_active_chargers_cached,
    _enrich_candidate_sites_cached,
    _resolve_dataset_isos_cached,
    build_viewport_deck_layers,
    canonicalize_polygon_geojson,
    clear_focus_state,
    compute_zoom_for_bounds,
    fetch_real_time_grid_load,
    format_load_display,
    normalize_ranking_weights_key,
    parse_map_selection,
    render_accessible_candidates_table,
    render_custom_boundary_selector,
    render_dossier_section,
    render_sidebar,
    render_sidebar_telemetry_status,
    resolve_effective_render_mode,
    snapshot_iso_loads_key,
    sync_focus_state_for_scope,
)
from simulator import (
    HAS_TRACT_LOOKUP as HAS_TRACT_LOOKUP,
)
from simulator import (
    LOD_CANDIDATE_RENDER_CAP as LOD_CANDIDATE_RENDER_CAP,
)
from simulator import (
    LOD_CHARGER_RENDER_CAP as LOD_CHARGER_RENDER_CAP,
)
from simulator import (
    LOD_TRANSMISSION_RENDER_CAP as LOD_TRANSMISSION_RENDER_CAP,
)
from simulator import (
    MAX_ARC_SPAN_MILES as MAX_ARC_SPAN_MILES,
)
from simulator import (
    MAX_FORCED_ARCS as MAX_FORCED_ARCS,
)
from simulator import (
    NOMINATIM_HEADERS as NOMINATIM_HEADERS,
)
from simulator import (
    NOMINATIM_SEARCH_URL as NOMINATIM_SEARCH_URL,
)
from simulator import (
    RANKING_CACHE_MAX_ENTRIES as RANKING_CACHE_MAX_ENTRIES,
)
from simulator import (
    RANKING_CACHE_TTL as RANKING_CACHE_TTL,
)
from simulator import (
    RENDER_MODES as RENDER_MODES,
)
from simulator import (
    SPATIAL_CACHE_MAX_ENTRIES as SPATIAL_CACHE_MAX_ENTRIES,
)
from simulator import (
    SPATIAL_CACHE_TTL as SPATIAL_CACHE_TTL,
)
from simulator import (
    STYLE_MAP as STYLE_MAP,
)
from simulator import (
    TRACT_METADATA as TRACT_METADATA,
)
from simulator import (
    TRANSMISSION_LAYER_COLUMNS as TRANSMISSION_LAYER_COLUMNS,
)
from simulator import (
    TRANSMISSION_QUERY as TRANSMISSION_QUERY,
)
from simulator import (
    DataEnvelope as DataEnvelope,
)
from simulator import (
    DataStatus as DataStatus,
)
from simulator import (
    SidebarState as SidebarState,
)
from simulator import (
    _append_guarded_arc_layer as _append_guarded_arc_layer,
)
from simulator import (
    _append_pinned_sites_highlight_layer as _append_pinned_sites_highlight_layer,
)
from simulator import (
    _bucket_points_for_lod as _bucket_points_for_lod,
)
from simulator import (
    _build_all_points_density_df as _build_all_points_density_df,
)
from simulator import (
    _build_chargers_query as _build_chargers_query,
)
from simulator import (
    _build_comparison_card_html as _build_comparison_card_html,
)
from simulator import (
    _build_fallback_candidates_query as _build_fallback_candidates_query,
)
from simulator import (
    _determine_location_zoom as _determine_location_zoom,
)
from simulator import (
    _extract_selected_table_rows as _extract_selected_table_rows,
)
from simulator import (
    _fetch_eia_cached as _fetch_eia_cached,
)
from simulator import (
    _filter_valid_arc_endpoints as _filter_valid_arc_endpoints,
)
from simulator import (
    _format_metric_number as _format_metric_number,
)
from simulator import (
    _get_eia_http_session as _get_eia_http_session,
)
from simulator import (
    _get_read_sql_connectable as _get_read_sql_connectable,
)
from simulator import (
    _get_secret as _get_secret,
)
from simulator import (
    _get_secret_with_source as _get_secret_with_source,
)
from simulator import (
    _iso_loads_from_key as _iso_loads_from_key,
)
from simulator import (
    _lookup_ranked_site as _lookup_ranked_site,
)
from simulator import (
    _normalize_line_coords as _normalize_line_coords,
)
from simulator import (
    _project_layer_df as _project_layer_df,
)
from simulator import (
    _redact_api_error as _redact_api_error,
)
from simulator import (
    _render_comparison_panel as _render_comparison_panel,
)
from simulator import (
    _safe_float as _safe_float,
)
from simulator import (
    _sanitize_tile_proxy_url as _sanitize_tile_proxy_url,
)
from simulator import (
    build_deck_tooltip as build_deck_tooltip,
)
from simulator import (
    cached_fetch_tract_geoid as cached_fetch_tract_geoid,
)
from simulator import (
    create_folium_map as create_folium_map,
)
from simulator import (
    enrich_active_chargers as enrich_active_chargers,
)
from simulator import (
    enrich_candidate_sites as enrich_candidate_sites,
)
from simulator import (
    extract_transmission_paths as extract_transmission_paths,
)
from simulator import (
    format_ports_display as format_ports_display,
)
from simulator import (
    geocode_location as geocode_location,
)
from simulator import (
    get_tract_eligibility_table as get_tract_eligibility_table,
)
from simulator import (
    get_voltage_color as get_voltage_color,
)
from simulator import (
    get_voltage_width as get_voltage_width,
)
from simulator import (
    normalize_text_field as normalize_text_field,
)
from simulator import (
    probe_eia_endpoint as probe_eia_endpoint,
)
from simulator import (
    reset_drawn_boundary as reset_drawn_boundary,
)
from simulator import (
    reset_drawn_boundary_state as reset_drawn_boundary_state,
)
from simulator import (
    verify_site_tract as verify_site_tract,
)
from simulator.sidebar import (
    _read_and_parse_uploaded_file as _read_and_parse_uploaded_file,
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
        format_30c_status,
        format_j40_status,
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
            "hub_rgba": [86, 227, 159, 255],
            "hub_halo_rgba": [86, 227, 159, 180],
            "arc_critical_rgba": [255, 107, 158, 210],
            "arc_moderate_rgba": [245, 166, 35, 205],
            "arc_prime_rgba": [86, 180, 233, 200],
            "arc_target_rgba": [86, 227, 159, 210],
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


def merge_simulator_target_chargers(df: pd.DataFrame, chargers_df: pd.DataFrame) -> pd.DataFrame:
    """Merge nearest target chargers from candidate sites into the active chargers DataFrame."""
    return _merge_target_chargers(df, chargers_df)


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
        [chargers_df, target_chargers[["station_name", "ports", "ev_network", "lon", "lat"]]],
        ignore_index=True,
    ).drop_duplicates(subset=["lon", "lat"], keep="first")


T = TypeVar("T")


def _run_with_db_reconnect(query_label: str, operation: Callable[[], T]) -> T:
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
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


@st.cache_data(ttl=SPATIAL_CACHE_TTL, max_entries=SPATIAL_CACHE_MAX_ENTRIES, show_spinner=False)
def fetch_regional_dataset(
    polygon_geojson: str,
    candidate_cap: int = MAX_CANDIDATE_ROWS,
    charger_cap: int = MAX_CHARGER_ROWS,
    transmission_cap: int = MAX_TRANSMISSION_ROWS,
    show_transmission: bool = True,
    simplify_tolerance: float = DEFAULT_TRANSMISSION_SIMPLIFY_TOLERANCE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, bool, list[str], list[str]]:
    tolerance = max(0.0, float(simplify_tolerance))

    def _execute() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, bool, list[str], list[str]]:
        pool = get_db_pool()
        with get_db_connection() as conn:
            charger_cols = get_ev_chargers_columns(conn)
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
            bool(query_metadata.get("tract_table_available", True)) if has_tract_query else False
        )

        _resolve_dataset_isos(df, chargers_df)
        return df, chargers_df, trans_df, tract_table_available, site_truncated, trans_truncated

    return _run_with_db_reconnect("regional", _execute)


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

    def _execute() -> tuple[pd.DataFrame, pd.DataFrame, bool, list[str]]:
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

    return _run_with_db_reconnect("custom-site", _execute)


@st.cache_data(ttl=SPATIAL_CACHE_TTL, max_entries=SPATIAL_CACHE_MAX_ENTRIES, show_spinner=False)
def fetch_transmission_lines(
    polygon_geojson: str,
    transmission_cap: int = MAX_TRANSMISSION_ROWS,
    simplify_tolerance: float = DEFAULT_TRANSMISSION_SIMPLIFY_TOLERANCE,
) -> tuple[pd.DataFrame, list[str]]:
    tolerance = max(0.0, float(simplify_tolerance))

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


try:
    from ui_theme import inject_accessible_theme
except ImportError:
    inject_accessible_theme = None

try:
    import a11y_controls as _a11y_controls
except ImportError:
    _a11y_controls = None

logger = logging.getLogger(__name__)
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stderr)
    _handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)


def _safe_inject_theme() -> None:
    if callable(inject_accessible_theme):
        try:
            inject_accessible_theme(include_iso_badge=True)
        except TypeError:
            inject_accessible_theme()
    inject_a11y_styles(theme="dark")


def _safe_render_viz_summary(title: str, summary_text: str) -> None:
    render_viz_summary(title, summary_text)


def render_app() -> None:
    """Render the Nationwide EV Grid Command & Corridor Reach Simulator."""
    st.set_page_config(layout="wide", page_title="National EV Grid Pro Terminal")
    _safe_inject_theme()

    alert_live = mount_live_region("national-alert-status", politeness="assertive")
    render_alert_live = mount_live_region("national-render-alert-status", politeness="assertive")
    kpi_live = mount_live_region("national-kpi-status", politeness="polite")
    briefing_live = mount_live_region("national-briefing-status", politeness="polite")
    shortlist_live = mount_live_region("national-shortlist-status", politeness="polite")
    mount_live_region("national-capex-status", politeness="polite")
    flush_live_announcement(shortlist_live, "national_pending_shortlist_status")
    flush_live_announcement(render_alert_live, "national_pending_alert_status")

    st.title("⚡ Nationwide EV Grid Command & Corridor Reach Simulator")

    st.session_state.setdefault(COMPARISON_BASKET_STATE_KEY, [])
    st.session_state.setdefault(COMPARISON_WARNING_STATE_KEY, None)

    # ---------------------------------------------------------
    # Sidebar Spatial & Visual Controls (always rendered)
    # ---------------------------------------------------------
    sidebar_state = render_sidebar(st_mod=st)
    active_polygon = sidebar_state.active_polygon
    input_mode = sidebar_state.input_mode
    selected_iso_key = sidebar_state.selected_iso_key
    selected_iso_info = sidebar_state.selected_iso_info
    custom_points_json = sidebar_state.custom_points_json
    custom_validation_result = sidebar_state.custom_validation_result
    custom_upload_filename = sidebar_state.custom_upload_filename
    show_transmission = sidebar_state.show_transmission
    basemap_style = sidebar_state.basemap_style

    # ---------------------------------------------------------
    # Interactive Folium Map (Custom Drawing Mode)
    # ---------------------------------------------------------
    if input_mode == CONTROL_CUSTOM_BOUNDARY:
        active_polygon = render_custom_boundary_selector(
            basemap_style=sidebar_state.basemap_style,
            map_center=sidebar_state.map_center,
            map_zoom=sidebar_state.map_zoom,
            active_polygon=active_polygon,
        )

    scope_polygon_str = canonicalize_polygon_geojson(active_polygon) if active_polygon else "none"
    scope_signature = f"{input_mode}:{selected_iso_key or 'custom'}:{scope_polygon_str}"
    sync_focus_state_for_scope(st.session_state, scope_signature)

    if not active_polygon:
        if input_mode == CONTROL_UPLOAD_CUSTOM_SITES:
            if custom_upload_filename is None:
                st.info(
                    "👆 Upload a CSV or GeoJSON file of candidate sites in the sidebar "
                    "(or download the sample CSV template) to enrich and rank your portfolio."
                )
            else:
                st.warning(
                    f"⚠️ No valid continental U.S. candidate sites were found in `{custom_upload_filename}`. "
                    "Adjust the column mapping or inspect the skipped rows report in the sidebar."
                )
        else:
            st.info(
                "👆 Select a regional balancing authority or draw a custom boundary to evaluate sites."
            )
        st.stop()

    # ---------------------------------------------------------
    # Primary Balancing Authority EIA-930 Status & Diagnostics
    # (Started concurrently so PostGIS spatial queries never block on EIA-930)
    # ---------------------------------------------------------
    if selected_iso_info is not None:
        primary_iso_code = selected_iso_info["code"]
    else:
        centroid = active_polygon.centroid
        primary_iso_code, _ = resolve_site_iso(centroid.x, centroid.y)

    primary_telemetry_start = time.monotonic()
    primary_telemetry_executor = ThreadPoolExecutor(max_workers=1)
    primary_telemetry_future = primary_telemetry_executor.submit(
        fetch_real_time_grid_load, primary_iso_code
    )
    primary_telemetry_rendered = False

    def _finalize_primary_telemetry() -> tuple[float, bool, str]:
        nonlocal primary_telemetry_rendered
        remaining = max(
            0.0,
            DEFAULT_EIA_BATCH_DEADLINE_SECONDS - (time.monotonic() - primary_telemetry_start),
        )
        try:
            load_val, is_live_val, source_val = primary_telemetry_future.result(timeout=remaining)
        except concurrent.futures.TimeoutError:
            primary_telemetry_future.cancel()
            cached_good = get_last_good_iso_load(primary_iso_code)
            if cached_good is not None:
                stale_pct, stale_source = cached_good
                load_val = float(stale_pct)
                is_live_val = True
                source_val = (
                    f"Stale cache · {stale_source} "
                    f"(retry failed: EIA-930 timeout ({DEFAULT_EIA_BATCH_DEADLINE_SECONDS:.1f}s))"
                )
            else:
                load_val = BASELINE_REGION_LOAD_PCT
                is_live_val = False
                source_val = (
                    f"Baseline Fallback ({primary_iso_code}, "
                    f"EIA-930 timeout ({DEFAULT_EIA_BATCH_DEADLINE_SECONDS:.1f}s))"
                )
        except (RuntimeError, ValueError, TypeError, KeyError, OSError) as exc:
            logger.warning(
                "Primary EIA-930 telemetry failed for %s (%s); using fallback",
                primary_iso_code,
                type(exc).__name__,
            )
            cached_good = get_last_good_iso_load(primary_iso_code)
            if cached_good is not None:
                stale_pct, stale_source = cached_good
                load_val = float(stale_pct)
                is_live_val = True
                source_val = (
                    f"Stale cache · {stale_source} "
                    f"(retry failed: worker error ({type(exc).__name__}))"
                )
            else:
                load_val = BASELINE_REGION_LOAD_PCT
                is_live_val = False
                source_val = f"Baseline Fallback ({primary_iso_code}, EIA-930 offline)"
        finally:
            primary_telemetry_executor.shutdown(wait=False, cancel_futures=True)

        if not primary_telemetry_rendered:
            primary_telemetry_rendered = True
            render_sidebar_telemetry_status(
                primary_iso_code=primary_iso_code,
                primary_load=load_val,
                primary_is_live=is_live_val,
                primary_load_source=source_val,
                st_mod=st,
            )
            if not is_live_val and not _get_secret("EIA_API_KEY"):
                st.warning(
                    "⚠️ Live EIA-930 telemetry is running in baseline fallback mode because `EIA_API_KEY` is not configured."
                )
        return load_val, is_live_val, source_val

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
            _finalize_primary_telemetry()
            st.warning(
                f"⚠️ Invalid custom boundary: {active_validation_error or 'Boundary validation failed.'}"
            )
            st.stop()
        active_polygon = validated_active

    polygon_str = canonicalize_polygon_geojson(active_polygon)
    cand_cap = FULL_ISO_CANDIDATE_CAP if sidebar_state.full_iso_mode else MAX_CANDIDATE_ROWS
    chg_cap = FULL_ISO_CHARGER_CAP if sidebar_state.full_iso_mode else MAX_CHARGER_ROWS
    trans_cap = FULL_ISO_TRANSMISSION_CAP if sidebar_state.full_iso_mode else MAX_TRANSMISSION_ROWS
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
        except psycopg2.pool.PoolError:
            _finalize_primary_telemetry()
            alert_live.announce("Database connection pool is currently exhausted.")
            st.error("Database connection pool is currently exhausted. Please retry in a moment.")
            if st.button("🔄 Retry Connection", key="retry_db_connection"):
                reset_db_connection()
                st.cache_resource.clear()
                st.cache_data.clear()
                st.rerun()
            st.stop()
        except Exception as exc:
            _finalize_primary_telemetry()
            if isinstance(exc, RuntimeError) and str(exc) == "MISSING_DATABASE_URL":
                alert_live.announce("DATABASE_URL secret is not configured.")
                st.warning(
                    "⚠️ Spatial database is running in degraded mode because `DATABASE_URL` is not configured in Streamlit secrets."
                )
            else:
                logger.exception("Database query failed")
                alert_live.announce("Unable to load spatial grid data right now.")
                st.error("Unable to load spatial grid data right now. Please try again later.")
            if st.button("🔄 Retry Connection", key="retry_db_connection"):
                reset_db_connection()
                st.session_state.pop("_loaded_regional_with_trans", None)
                st.session_state.pop("_loaded_regional_no_trans", None)
                st.cache_resource.clear()
                st.cache_data.clear()
                st.rerun()
            st.stop()

    _finalize_primary_telemetry()

    if custom_validation_result is not None and custom_validation_result.skipped_count > 0:
        st.warning(
            f"⚠️ **{custom_upload_filename}:** Scored {custom_validation_result.valid_count:,} valid site(s) "
            f"and skipped {custom_validation_result.skipped_count:,} invalid row(s). "
            "Open **View issues** in the sidebar to inspect row numbers or download the validation report."
        )

    if truncated_layers:
        st.warning("⚠️ Hit safety ceiling (truncated): " + ", ".join(truncated_layers) + ".")

    if df.empty and chargers_df.empty:
        alert_live.announce("No sites found within the active boundary.")
        st.warning("No sites found within the active boundary.")
        st.stop()

    # ---------------------------------------------------------
    # Enrichment & Ranking (Full ISO Dataset)
    # ---------------------------------------------------------
    is_custom_upload = input_mode == CONTROL_UPLOAD_CUSTOM_SITES and custom_points_json is not None
    base_dataset_key = (
        f"custom:{custom_points_json}:{polygon_str}" if is_custom_upload else polygon_str
    )
    effective_cand_cap = MAX_CUSTOM_UPLOAD_SITES if is_custom_upload else cand_cap
    is_stress_mode = sidebar_state.visual_mode == MODE_STRESS_INDEX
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
        sidebar_state.j40_filter,
        tract_table_available,
        iso_loads_key,
    )

    df, _iso_loads, metric_label, metric_val, tract_warnings = _enrich_candidate_sites_cached(
        cand_dataset_key,
        effective_cand_cap,
        chg_cap,
        is_stress_mode,
        sidebar_state.j40_filter,
        tract_table_available,
        iso_loads_key,
        df,
    )
    for warning_msg in tract_warnings:
        st.warning(f"⚠️ **Census-Tract Verification Warning:** {warning_msg}")

    normalized_weights = normalize_ranking_weights_key(sidebar_state.shortlist_weights)
    ranked_df = (
        _compute_suitability_scores_cached(
            candidate_enrichment_key,
            normalized_weights,
            df,
            sidebar_state.shortlist_weights,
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
    col4.metric(
        KPI_AVG_STRESS_INDEX if is_stress_mode else KPI_AVG_CHARGER_DISTANCE,
        (
            format_stress_index(df["real_grid_stress"].mean())
            if (is_stress_mode and not df.empty)
            else ("N/A" if df.empty else f"{format_distance(df['dist_miles'].mean())} mi")
        ),
    )
    kpi_live.announce(
        f"Loaded {len(df):,} candidate sites and {len(chargers_df):,} active EV hubs."
    )

    iso_summary_items = []
    summary_iso_loads = dict(resolved_iso_loads)
    for code, name in active_isos.items():
        load_val, is_live, _ = get_or_fetch_iso_load(
            summary_iso_loads, code, fetch_real_time_grid_load
        )
        iso_summary_items.append(f"{name} ({code}: {format_load_display(load_val, is_live, code)})")
    iso_names_str = "; ".join(iso_summary_items)
    render_semantic_list(
        [
            f"**Jurisdiction:** {iso_names_str}",
            f"**Layer Focus:** {sidebar_state.layer_focus}",
            f"**Visual Mode:** {sidebar_state.visual_mode}",
            f"**Basemap:** {sidebar_state.basemap_style}",
        ],
        intro="**Active Evaluation Settings:**",
    )
    briefing_live.announce(f"Balancing authorities in view: {iso_names_str}.")

    # ---------------------------------------------------------
    # PyDeck 3D Visualization Layer (Bucketed LOD Default)
    # ---------------------------------------------------------
    show_candidates = sidebar_state.layer_focus in [
        "Comparative (Both Layers)",
        "Candidate Gas Station Retrofits Only",
    ]
    show_chargers = sidebar_state.layer_focus in [
        "Comparative (Both Layers)",
        "Existing EV Charging Hubs Only",
    ]

    centroid = active_polygon.centroid
    dynamic_zoom = compute_zoom_for_bounds(active_polygon.bounds)
    focus_point = st.session_state.get("lod_focus_point")
    default_view_lat = focus_point[0] if focus_point else centroid.y
    default_view_lon = focus_point[1] if focus_point else centroid.x
    default_view_zoom = 10.5 if focus_point else dynamic_zoom
    nav_context_key = f"{primary_iso_code}:{len(polygon_str)}:{hash(polygon_str)}"

    nav_controls_fn = getattr(_a11y_controls, "render_map_navigation_controls", None)
    if callable(nav_controls_fn):
        nav_lat, nav_lon, nav_zoom = nav_controls_fn(
            key_prefix="national_map_view",
            default_lat=default_view_lat,
            default_lon=default_view_lon,
            default_zoom=default_view_zoom,
            context_key=nav_context_key,
            label="Map Navigation Controls (Keyboard & Single-Pointer)",
        )
    else:
        nav_lat, nav_lon, nav_zoom = default_view_lat, default_view_lon, default_view_zoom

    effective_zoom = nav_zoom
    effective_render_mode = resolve_effective_render_mode(
        render_mode=sidebar_state.render_mode,
        focus_point=focus_point,
        focus_render_mode=st.session_state.get("lod_focus_render_mode"),
    )

    layers, lod_notes = build_viewport_deck_layers(
        trans_df=trans_df,
        candidates_df=ranked_df,
        chargers_df=chargers_df,
        show_transmission=sidebar_state.show_transmission,
        show_arcs=sidebar_state.show_arcs,
        show_candidates=show_candidates,
        show_chargers=show_chargers,
        zoom=effective_zoom,
        render_mode=effective_render_mode,
        is_stress_mode=is_stress_mode,
        hex_radius_m=sidebar_state.hex_radius_m,
        hex_elevation_scale=sidebar_state.hex_elevation_scale,
        top_n_arcs=sidebar_state.top_n_arcs,
        uncapped_all_points=sidebar_state.uncapped_all_points,
        force_arcs=sidebar_state.force_arcs,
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
                st.rerun()
    else:
        st.caption(map_status_caption)

    view_state = pdk.ViewState(
        latitude=nav_lat,
        longitude=nav_lon,
        zoom=effective_zoom,
        pitch=sidebar_state.camera_pitch,
        bearing=sidebar_state.camera_bearing,
    )

    r = pdk.Deck(
        map_style=PDK_STYLE_MAP.get(sidebar_state.basemap_style, "dark"),
        layers=layers,
        initial_view_state=view_state,
        tooltip=False,
    )

    st.markdown(
        build_map_legend_html(
            is_stress_mode=is_stress_mode,
            show_arcs=sidebar_state.show_arcs and show_candidates and not lod_notes["arcs_guarded"],
            show_candidates=show_candidates,
            show_chargers=show_chargers,
            show_transmission=sidebar_state.show_transmission,
            render_mode=effective_render_mode,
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
    if not ranked_df.empty:
        display_cols = [c for c in SHORTLIST_DISPLAY_COLUMNS if c in ranked_df.columns]
        table_selection = st.dataframe(
            ranked_df[display_cols],
            width="stretch",
            hide_index=True,
            on_select="rerun",
            selection_mode="multi-row",
            key="national_shortlist_table",
        )
        render_accessible_candidates_table(ranked_df)

    # ---------------------------------------------------------
    # Side-by-Side Site Comparison Basket & Curated Exports
    # ---------------------------------------------------------
    _render_comparison_panel(comparison_basket, primary_iso_code)

    # ---------------------------------------------------------
    # Site Due Diligence Dossier & Synced Keyboard Selector
    # ---------------------------------------------------------
    selected_site, site_type = parse_map_selection(map_selection)
    render_dossier_section(
        selected_site=selected_site,
        site_type=site_type,
        table_selection=table_selection,
        ranked_df=ranked_df,
        chargers_df=chargers_df,
        focus_point=focus_point,
        centroid=centroid,
        dynamic_zoom=dynamic_zoom,
        tract_table_available=tract_table_available,
        live_lookup_enabled=sidebar_state.live_lookup_enabled,
        summary_iso_loads=summary_iso_loads,
        load_fetcher=fetch_real_time_grid_load,
        comparison_basket=comparison_basket,
        st_mod=st,
    )


if __name__ == "__main__":
    render_app()
