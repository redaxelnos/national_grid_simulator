"""Nationwide EV Grid Command & Corridor Reach Simulator (thin entrypoint)."""

from __future__ import annotations

import concurrent.futures
import hashlib
import logging
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
import psycopg2
import pydeck as pdk
import streamlit as st
from sqlalchemy.exc import SQLAlchemyError

from a11y_controls import (
    focus_map_on as focus_map_on,
)
from a11y_controls import (
    render_coordinate_boundary_form as render_coordinate_boundary_form,
)
from a11y_controls import (
    render_map_navigation_controls as render_map_navigation_controls,
)
from a11y_controls import (
    render_synced_selectbox as render_synced_selectbox,
)
from a11y_controls import (
    sync_selection_from_map as sync_selection_from_map,
)
from a11y_helpers import (
    CAPEX_STATUS_CHANNEL,
    RENDER_ALERT_CHANNEL,
    SHORTLIST_STATUS_CHANNEL,
    inject_a11y_styles,
    mount_and_flush_live_channels,
    mount_live_region,
    queue_channel_announcement,
    render_heading,
    render_semantic_list,
    render_viz_summary,
)
from custom_sites import (
    MAX_CUSTOM_UPLOAD_SITES,
    SAMPLE_CUSTOM_SITES_CSV,
    build_buffered_bounding_polygon,
    parse_uploaded_file,
    serialize_custom_points_payload,
    validate_custom_sites,
)
from grid_domain import (
    ACTIVE_DOSSIER_ASSUMPTIONS_STATE_KEY,
    CONTROL_CUSTOM_BOUNDARY,
    CONTROL_SELECT_REGION,
    CONTROL_UPLOAD_CUSTOM_SITES,
    DEFAULT_EIA_BATCH_DEADLINE_SECONDS,
    KPI_AVG_CHARGER_DISTANCE,
    KPI_AVG_STRESS_INDEX,
    MODE_STRESS_INDEX,
    TELEMETRY_FRESHNESS_STALE,
    build_map_legend_html,
    fetch_loads_for_iso_codes,
    format_distance,
    format_stress_index,
    get_iso_for_point,
    get_last_good_iso_load,
    get_or_fetch_iso_load,
    infer_telemetry_freshness,
    resolve_site_iso,
)
from grid_domain import (
    BASELINE_REGION_LOAD_PCT as BASELINE_REGION_LOAD_PCT,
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
    EIA_CACHE_TTL_SECONDS as EIA_CACHE_TTL_SECONDS,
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
    ISO_FOOTPRINTS as ISO_FOOTPRINTS,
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
    enrich_dataframe_with_financials,
    export_shortlist_csv,
    export_shortlist_geojson,
    make_site_key,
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
    OFFLINE_UNAVAILABLE_LABEL,
    PDK_STYLE_MAP,
    URL_WARNINGS_STATE_KEY,
    _build_site_index_cached,
    _compute_suitability_scores_cached,
    _dataset_frame_signature,
    _enrich_active_chargers_cached,
    _enrich_candidate_sites_cached,
    _extract_selected_table_rows,
    _get_secret,
    _render_comparison_panel,
    _resolve_dataset_isos_cached,
    build_share_query_params,
    build_viewport_deck_layers,
    canonicalize_polygon_geojson,
    clear_focus_state,
    compute_zoom_for_bounds,
    enrich_custom_sites_offline,
    extract_available_ev_networks,
    fetch_custom_sites_dataset,
    fetch_real_time_grid_load,
    fetch_regional_dataset,
    fetch_transmission_lines,
    filter_active_chargers,
    format_load_display,
    get_voltage_color,
    hydrate_session_from_query_params,
    normalize_ranking_weights_key,
    parse_map_selection,
    render_accessible_candidates_table,
    render_custom_boundary_selector,
    render_dossier_section,
    render_share_link_control,
    render_sidebar,
    render_sidebar_telemetry_status,
    render_telemetry_cold_start_poller,
    reset_db_connection,
    resolve_effective_render_mode,
    resolve_pending_url_selections,
    snapshot_iso_loads_key,
    sync_focus_state_for_scope,
    sync_state_to_query_params,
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
    MAP_LAYER_CACHE_MAX_ENTRIES as MAP_LAYER_CACHE_MAX_ENTRIES,
)
from simulator import (
    MAP_LAYER_CACHE_TTL as MAP_LAYER_CACHE_TTL,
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
    _build_comparison_card_html as _build_comparison_card_html,
)
from simulator import (
    _build_fallback_candidates_query as _build_fallback_candidates_query,
)
from simulator import (
    _build_static_viewport_base_layers_cached as _build_static_viewport_base_layers_cached,
)
from simulator import (
    _charger_column_flags as _charger_column_flags,
)
from simulator import (
    _determine_location_zoom as _determine_location_zoom,
)
from simulator import (
    _fetch_capped_chargers as _fetch_capped_chargers,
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
    _get_secret_with_source as _get_secret_with_source,
)
from simulator import (
    _iso_loads_from_key as _iso_loads_from_key,
)
from simulator import (
    _lookup_ranked_site as _lookup_ranked_site,
)
from simulator import (
    _merge_target_chargers as _merge_target_chargers,
)
from simulator import (
    _normalize_line_coords as _normalize_line_coords,
)
from simulator import (
    _project_layer_df as _project_layer_df,
)
from simulator import (
    _read_sql_with_tract_fallback as _read_sql_with_tract_fallback,
)
from simulator import (
    _redact_api_error as _redact_api_error,
)
from simulator import (
    _resolve_dataset_isos as _resolve_dataset_isos,
)
from simulator import (
    _run_with_db_reconnect as _run_with_db_reconnect,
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
    create_connection_pool as create_connection_pool,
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
    fetch_iso_full_dataset as fetch_iso_full_dataset,
)
from simulator import (
    format_ports_display as format_ports_display,
)
from simulator import (
    geocode_location as geocode_location,
)
from simulator import (
    get_db_connection as get_db_connection,
)
from simulator import (
    get_db_pool as get_db_pool,
)
from simulator import (
    get_eia_diagnostics as get_eia_diagnostics,
)
from simulator import (
    get_eia_telemetry_manager as get_eia_telemetry_manager,
)
from simulator import (
    get_ev_chargers_columns as get_ev_chargers_columns,
)
from simulator import (
    get_tract_eligibility_table as get_tract_eligibility_table,
)
from simulator import (
    get_voltage_width as get_voltage_width,
)
from simulator import (
    merge_simulator_target_chargers as merge_simulator_target_chargers,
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
    run_eia_diagnostic_probe as run_eia_diagnostic_probe,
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
    validate_custom_polygon,
)

try:
    from db_pool import (
        create_connection_pool as create_connection_pool,
    )
    from db_pool import (
        execute_regional_queries as execute_regional_queries,
    )
except ImportError:
    create_connection_pool = None
    execute_regional_queries = None

try:
    import a11y_controls as _a11y_controls
except ImportError:
    _a11y_controls = None

try:
    from ui_theme import DEFAULT_BASEMAP_STYLE, inject_accessible_theme
except ImportError:
    DEFAULT_BASEMAP_STYLE = "Dark Matter"
    inject_accessible_theme = None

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


def _safe_inject_theme() -> None:
    if callable(inject_accessible_theme):
        try:
            inject_accessible_theme(include_iso_badge=True)
        except TypeError:
            inject_accessible_theme()
    inject_a11y_styles(theme="dark")


def _safe_render_viz_summary(title: str, summary_text: str) -> None:
    render_viz_summary(title, summary_text)


def _build_pydeck_widget_key(
    *,
    scope_signature: str,
    render_mode: str,
    uncapped_all_points: bool,
    force_arcs: bool,
    show_arcs: bool,
    show_transmission: bool,
    j40_filter: bool,
    basemap_style: str,
    layer_focus: str,
    is_stress_mode: bool,
    nav_lat: float,
    nav_lon: float,
    nav_zoom: float,
    focus_point: tuple[float, float] | None,
    mount_nonce: int,
    selected_networks: tuple[str, ...] = (),
    min_ports: int = 0,
) -> str:
    """Force st.pydeck_chart to remount cleanly on structural toggles or camera jumps."""
    focus_sig = f"{focus_point[0]:.4f},{focus_point[1]:.4f}" if focus_point is not None else "iso"
    net_sig = ",".join(selected_networks)
    raw = (
        f"{mount_nonce}|{scope_signature}|{render_mode}|"
        f"{int(uncapped_all_points)}|{int(force_arcs)}|{int(show_arcs)}|"
        f"{int(show_transmission)}|{int(j40_filter)}|{basemap_style}|"
        f"{layer_focus}|{int(is_stress_mode)}|"
        f"{nav_lat:.4f},{nav_lon:.4f},{nav_zoom:.2f}|{focus_sig}|"
        f"{net_sig}|{int(min_ports)}"
    )
    digest = hashlib.md5(raw.encode("utf-8")).hexdigest()[:10]
    return f"national_map_{digest}"


def _load_bundled_offline_sample_sites() -> tuple[
    Any, str, pd.DataFrame, pd.DataFrame, pd.DataFrame, bool, list[str]
]:
    """Load and locally enrich the bundled 8-site sample for offline exploration."""
    parsed = parse_uploaded_file(
        SAMPLE_CUSTOM_SITES_CSV.encode("utf-8"),
        "sample_custom_sites.csv",
    )
    validated = validate_custom_sites(
        parsed,
        name_col="site_name",
        lat_col="lat",
        lon_col="lon",
    )
    sample_polygon = build_buffered_bounding_polygon(validated.valid_df)
    sample_points_json = serialize_custom_points_payload(validated.valid_df)
    sample_df, sample_chargers_df, sample_trans_df, sample_tract_ok, sample_trunc, _ = (
        enrich_custom_sites_offline(
            sample_points_json,
            candidate_cap=MAX_CUSTOM_UPLOAD_SITES,
        )
    )
    return (
        sample_polygon,
        sample_points_json,
        sample_df,
        sample_chargers_df,
        sample_trans_df,
        sample_tract_ok,
        sample_trunc,
    )


def _render_contract_provenance_banner() -> None:
    manifest_path = Path(__file__).resolve().parent / "data_manifest.json"
    try:
        from portfolio_data_contract.runtime import render_streamlit_provenance_banner

        render_streamlit_provenance_banner(st, manifest_path)
    except ImportError:
        pass


def render_app() -> None:
    """Render the Nationwide EV Grid Command & Corridor Reach Simulator."""
    st.set_page_config(layout="wide", page_title="National EV Grid Pro Terminal")
    _safe_inject_theme()
    _render_contract_provenance_banner()

    alert_live = mount_live_region("national-alert-status", politeness="assertive")
    render_alert_live = mount_live_region("national-render-alert-status", politeness="assertive")
    kpi_live = mount_live_region("national-kpi-status", politeness="polite")
    briefing_live = mount_live_region("national-briefing-status", politeness="polite")
    shortlist_live = mount_live_region("national-shortlist-status", politeness="polite")
    capex_live = mount_live_region("national-capex-status", politeness="polite")
    live_channels = mount_and_flush_live_channels(
        regions={
            CAPEX_STATUS_CHANNEL.channel_id: capex_live,
            SHORTLIST_STATUS_CHANNEL.channel_id: shortlist_live,
            RENDER_ALERT_CHANNEL.channel_id: render_alert_live,
        }
    )

    render_heading(
        "Nationwide EV Grid Command & Corridor Reach Simulator",
        level=1,
        emoji="⚡",
    )

    st.session_state.setdefault(COMPARISON_BASKET_STATE_KEY, [])
    st.session_state.setdefault(COMPARISON_WARNING_STATE_KEY, None)

    # Hydrate validated URL query parameters once on session load before widgets render
    query_params_proxy = getattr(st, "query_params", None)
    hydrate_session_from_query_params(query_params_proxy, st.session_state)

    # ---------------------------------------------------------
    # Sidebar Spatial & Visual Controls (always rendered)
    # ---------------------------------------------------------
    sidebar_state = render_sidebar(st_mod=st, live_channels=live_channels)
    active_polygon = sidebar_state.active_polygon
    input_mode = sidebar_state.input_mode
    selected_iso_key = sidebar_state.selected_iso_key
    selected_iso_info = sidebar_state.selected_iso_info
    custom_points_json = sidebar_state.custom_points_json
    custom_validation_result = sidebar_state.custom_validation_result
    custom_upload_filename = sidebar_state.custom_upload_filename

    # ---------------------------------------------------------
    # Interactive Folium Map (Custom Drawing Mode)
    # ---------------------------------------------------------
    if input_mode == CONTROL_CUSTOM_BOUNDARY:
        active_polygon = render_custom_boundary_selector(
            basemap_style=sidebar_state.basemap_style,
            map_center=sidebar_state.map_center,
            map_zoom=sidebar_state.map_zoom,
            active_polygon=active_polygon,
            live_channels=live_channels,
        )

    scope_polygon_str = canonicalize_polygon_geojson(active_polygon) if active_polygon else "none"
    scope_signature = f"{input_mode}:{selected_iso_key or 'custom'}:{scope_polygon_str}"
    sync_focus_state_for_scope(st.session_state, scope_signature)

    if not active_polygon:
        early_share_params = build_share_query_params(
            iso_key=selected_iso_key,
            visual_mode=sidebar_state.visual_mode,
            j40_filter=sidebar_state.j40_filter,
            weights=sidebar_state.shortlist_weights,
            focus_point=st.session_state.get("lod_focus_point"),
            selected_networks=sidebar_state.selected_networks,
            min_ports=sidebar_state.min_ports,
            include_iso=(input_mode == CONTROL_SELECT_REGION),
        )
        sync_state_to_query_params(query_params_proxy, early_share_params)
        render_share_link_control(early_share_params, input_mode=input_mode, st_mod=st)
        if input_mode == CONTROL_UPLOAD_CUSTOM_SITES:
            if custom_upload_filename is None:
                st.info(
                    "👆 Upload a CSV or GeoJSON file of candidate sites in the sidebar "
                    "(or download the sample CSV template) to enrich and rank your portfolio."
                )
            elif custom_validation_result is None:
                st.info(
                    f"📍 `{custom_upload_filename}` is ready for address geocoding. "
                    "Verify the address column mapping and click **Geocode Sites** in the sidebar."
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
        freshness_val = None
        try:
            load_val, is_live_val, source_val = primary_telemetry_future.result(timeout=remaining)
            freshness_val = infer_telemetry_freshness(is_live_val, source_val)
        except concurrent.futures.TimeoutError:
            primary_telemetry_future.cancel()
            cached_good = get_last_good_iso_load(primary_iso_code)
            if cached_good is not None:
                stale_pct, stale_source = cached_good
                load_val = float(stale_pct)
                is_live_val = False
                freshness_val = TELEMETRY_FRESHNESS_STALE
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
                freshness_val = infer_telemetry_freshness(is_live_val, source_val)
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
                is_live_val = False
                freshness_val = TELEMETRY_FRESHNESS_STALE
                source_val = (
                    f"Stale cache · {stale_source} "
                    f"(retry failed: worker error ({type(exc).__name__}))"
                )
            else:
                load_val = BASELINE_REGION_LOAD_PCT
                is_live_val = False
                source_val = f"Baseline Fallback ({primary_iso_code}, EIA-930 offline)"
                freshness_val = infer_telemetry_freshness(is_live_val, source_val)
        finally:
            primary_telemetry_executor.shutdown(wait=False, cancel_futures=True)

        if not primary_telemetry_rendered:
            primary_telemetry_rendered = True
            render_sidebar_telemetry_status(
                primary_iso_code=primary_iso_code,
                primary_load=load_val,
                primary_is_live=is_live_val,
                primary_load_source=source_val,
                primary_freshness=freshness_val,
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

    offline_mode = False
    offline_sample_active = False
    comp_filter_kwargs: dict[str, Any] = {}
    if sidebar_state.selected_networks or sidebar_state.min_ports > 0:
        comp_filter_kwargs = {
            "selected_networks": sidebar_state.selected_networks,
            "min_ports": sidebar_state.min_ports,
        }

    spinner_label = (
        "Enriching uploaded custom sites against EV chargers, transmission lines, and census tracts..."
        if input_mode == CONTROL_UPLOAD_CUSTOM_SITES
        else "Loading regional charging stations, candidate sites, and transmission corridors..."
    )
    with st.spinner(spinner_label):
        try:
            if input_mode == CONTROL_UPLOAD_CUSTOM_SITES and custom_points_json is not None:
                loaded_custom_with_trans: set[tuple[Any, ...]] = st.session_state.setdefault(
                    "_loaded_custom_with_trans", set()
                )
                loaded_custom_no_trans: set[tuple[Any, ...]] = st.session_state.setdefault(
                    "_loaded_custom_no_trans", set()
                )
                comp_cache_suffix: tuple[Any, ...] = (
                    (sidebar_state.selected_networks, sidebar_state.min_ports)
                    if comp_filter_kwargs
                    else ()
                )
                custom_trans_cache_key = (
                    custom_points_json,
                    polygon_str,
                    MAX_CUSTOM_UPLOAD_SITES,
                    chg_cap,
                    trans_cap,
                    *comp_cache_suffix,
                )
                custom_site_cache_key = (
                    custom_points_json,
                    polygon_str,
                    MAX_CUSTOM_UPLOAD_SITES,
                    chg_cap,
                    *comp_cache_suffix,
                )

                if sidebar_state.show_transmission:
                    if (
                        custom_site_cache_key in loaded_custom_no_trans
                        and custom_trans_cache_key not in loaded_custom_with_trans
                    ):
                        (
                            cached_df,
                            cached_chargers_df,
                            _,
                            tract_table_available,
                            site_trunc,
                            _,
                        ) = fetch_custom_sites_dataset(
                            custom_points_json,
                            polygon_str,
                            candidate_cap=MAX_CUSTOM_UPLOAD_SITES,
                            charger_cap=chg_cap,
                            transmission_cap=trans_cap,
                            show_transmission=False,
                            simplify_tolerance=DEFAULT_TRANSMISSION_SIMPLIFY_TOLERANCE,
                            **comp_filter_kwargs,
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
                        ) = fetch_custom_sites_dataset(
                            custom_points_json,
                            polygon_str,
                            candidate_cap=MAX_CUSTOM_UPLOAD_SITES,
                            charger_cap=chg_cap,
                            transmission_cap=trans_cap,
                            show_transmission=True,
                            simplify_tolerance=DEFAULT_TRANSMISSION_SIMPLIFY_TOLERANCE,
                            **comp_filter_kwargs,
                        )
                        loaded_custom_with_trans.add(custom_trans_cache_key)
                else:
                    if custom_trans_cache_key in loaded_custom_with_trans:
                        (
                            cached_df,
                            cached_chargers_df,
                            _,
                            tract_table_available,
                            site_trunc,
                            _,
                        ) = fetch_custom_sites_dataset(
                            custom_points_json,
                            polygon_str,
                            candidate_cap=MAX_CUSTOM_UPLOAD_SITES,
                            charger_cap=chg_cap,
                            transmission_cap=trans_cap,
                            show_transmission=True,
                            simplify_tolerance=DEFAULT_TRANSMISSION_SIMPLIFY_TOLERANCE,
                            **comp_filter_kwargs,
                        )
                    else:
                        (
                            cached_df,
                            cached_chargers_df,
                            _,
                            tract_table_available,
                            site_trunc,
                            _,
                        ) = fetch_custom_sites_dataset(
                            custom_points_json,
                            polygon_str,
                            candidate_cap=MAX_CUSTOM_UPLOAD_SITES,
                            charger_cap=chg_cap,
                            transmission_cap=trans_cap,
                            show_transmission=False,
                            simplify_tolerance=DEFAULT_TRANSMISSION_SIMPLIFY_TOLERANCE,
                            **comp_filter_kwargs,
                        )
                        loaded_custom_no_trans.add(custom_site_cache_key)
                    cached_trans_df = pd.DataFrame()
                    trans_trunc = []
            else:
                loaded_with_trans: set[tuple[Any, ...]] = st.session_state.setdefault(
                    "_loaded_regional_with_trans", set()
                )
                loaded_no_trans: set[tuple[Any, ...]] = st.session_state.setdefault(
                    "_loaded_regional_no_trans", set()
                )
                comp_cache_suffix = (
                    (sidebar_state.selected_networks, sidebar_state.min_ports)
                    if comp_filter_kwargs
                    else ()
                )
                trans_cache_key = (
                    polygon_str,
                    cand_cap,
                    chg_cap,
                    trans_cap,
                    *comp_cache_suffix,
                )
                site_cache_key = (
                    polygon_str,
                    cand_cap,
                    chg_cap,
                    *comp_cache_suffix,
                )

                if sidebar_state.show_transmission:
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
                            **comp_filter_kwargs,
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
                            **comp_filter_kwargs,
                        )
                        loaded_with_trans.add(trans_cache_key)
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
                            **comp_filter_kwargs,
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
                            **comp_filter_kwargs,
                        )
                        loaded_no_trans.add(site_cache_key)
                    cached_trans_df = pd.DataFrame()
                    trans_trunc = []

            df = cached_df
            chargers_df = cached_chargers_df
            truncated_layers.extend(site_trunc)

            if sidebar_state.show_transmission:
                if (
                    not cached_trans_df.empty
                    and "voltage" in cached_trans_df.columns
                    and sidebar_state.basemap_style != DEFAULT_BASEMAP_STYLE
                ):
                    trans_df = cached_trans_df.assign(
                        color=cached_trans_df["voltage"].apply(
                            lambda v: get_voltage_color(v, sidebar_state.basemap_style)
                        )
                    )
                else:
                    trans_df = cached_trans_df
                truncated_layers.extend(trans_trunc)
            else:
                trans_df = pd.DataFrame()

            if not df.empty and "data_mode" in df.columns and (df["data_mode"] == "offline").any():
                offline_mode = True
                st.warning(
                    "📡 **Offline Mode Active:** `DATABASE_URL` is not configured. Scoring uploaded "
                    "custom sites with bundled local federal datasets (tract eligibility, county cost "
                    "indices, and state commercial rates). PostGIS transmission lines and EV charger "
                    "proximity layers are unavailable offline."
                )
        except psycopg2.pool.PoolError:
            _finalize_primary_telemetry()
            alert_live.announce("Database connection pool is currently exhausted.")
            st.error("Database connection pool is currently exhausted. Please retry in a moment.")
            if st.button("Retry Connection", key="retry_db_connection"):
                reset_db_connection()
                st.session_state.pop("_loaded_regional_with_trans", None)
                st.session_state.pop("_loaded_regional_no_trans", None)
                st.session_state.pop("_loaded_custom_with_trans", None)
                st.session_state.pop("_loaded_custom_no_trans", None)
                st.cache_resource.clear()
                st.cache_data.clear()
                st.rerun()
            st.stop()
        except (psycopg2.Error, SQLAlchemyError, OSError, RuntimeError) as exc:
            _finalize_primary_telemetry()
            if isinstance(exc, RuntimeError) and str(exc) == "MISSING_DATABASE_URL":
                alert_live.announce("DATABASE_URL secret is not configured.")
                st.warning(
                    "📡 **Offline Mode Active:** `DATABASE_URL` is not configured in Streamlit "
                    "secrets. Loaded the bundled 8-site sample using local federal datasets "
                    "(`tract_eligibility.csv.gz`, `county_cost_indices.csv.gz`, "
                    "`state_commercial_rates.json`). Use **Upload Custom Sites** in the sidebar "
                    "to score your own CSV or GeoJSON sites offline."
                )
            else:
                logger.exception("Database query failed")
                alert_live.announce("Unable to load spatial grid data right now.")
                st.error("Unable to load spatial grid data right now. Please try again later.")
                st.info(
                    "📡 **Offline Mode Fallback:** Switched to bundled local federal datasets "
                    "while PostGIS is unreachable. PostGIS transmission lines and EV charger "
                    "proximity layers are unavailable offline."
                )
                if st.button("Retry Connection", key="retry_db_connection"):
                    reset_db_connection()
                    st.session_state.pop("_loaded_regional_with_trans", None)
                    st.session_state.pop("_loaded_regional_no_trans", None)
                    st.session_state.pop("_loaded_custom_with_trans", None)
                    st.session_state.pop("_loaded_custom_no_trans", None)
                    st.cache_resource.clear()
                    st.cache_data.clear()
                    st.rerun()

            offline_mode = True
            if input_mode == CONTROL_UPLOAD_CUSTOM_SITES and custom_points_json is not None:
                (
                    df,
                    chargers_df,
                    trans_df,
                    tract_table_available,
                    site_trunc,
                    _,
                ) = enrich_custom_sites_offline(
                    custom_points_json,
                    candidate_cap=MAX_CUSTOM_UPLOAD_SITES,
                )
                truncated_layers.extend(site_trunc)
            else:
                (
                    active_polygon,
                    custom_points_json,
                    df,
                    chargers_df,
                    trans_df,
                    tract_table_available,
                    site_trunc,
                ) = _load_bundled_offline_sample_sites()
                polygon_str = canonicalize_polygon_geojson(active_polygon)
                offline_sample_active = True
                truncated_layers.extend(site_trunc)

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
    is_custom_upload = (
        input_mode == CONTROL_UPLOAD_CUSTOM_SITES and custom_points_json is not None
    ) or offline_sample_active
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
        sidebar_state.basemap_style,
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
        basemap_style=sidebar_state.basemap_style,
    )
    for warning_msg in tract_warnings:
        st.warning(f"⚠️ **Census-Tract Verification Warning:** {warning_msg}")
    if sidebar_state.j40_filter and not tract_table_available and not tract_warnings:
        st.info(
            "Justice40 bulk tract lookup is unavailable for this dataset; showing all candidates "
            "and verifying individual tracts on-demand when selected."
        )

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
    unfiltered_chargers_df = _enrich_active_chargers_cached(
        chg_dataset_key,
        effective_cand_cap,
        chg_cap,
        iso_loads_key,
        chargers_df,
        basemap_style=sidebar_state.basemap_style,
    )
    if not offline_mode and not unfiltered_chargers_df.empty:
        available_networks, has_network_meta = extract_available_ev_networks(unfiltered_chargers_df)
        st.session_state["_available_ev_networks"] = available_networks
        st.session_state["_ev_network_column_available"] = has_network_meta
    chargers_df = filter_active_chargers(
        unfiltered_chargers_df,
        selected_networks=sidebar_state.selected_networks,
        min_ports=sidebar_state.min_ports,
    )

    resolve_pending_url_selections(st.session_state, ranked_df, chargers_df)
    comparison_basket = sync_basket_with_ranked_df(
        st.session_state.get(COMPARISON_BASKET_STATE_KEY, []),
        ranked_df,
    )
    st.session_state[COMPARISON_BASKET_STATE_KEY] = comparison_basket

    url_warnings = st.session_state.get(URL_WARNINGS_STATE_KEY) or []
    if url_warnings:
        warning_summary = " ".join(str(msg) for msg in url_warnings)
        st.warning(f"⚠️ **Shared URL Notice:** {warning_summary}")
        alert_live.announce(f"Shared URL notice: {warning_summary}")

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
    if offline_mode:
        col3.metric(
            "Existing Active EV Hubs",
            "N/A",
            delta=OFFLINE_UNAVAILABLE_LABEL,
            delta_color="off",
        )
    else:
        col3.metric("Existing Active EV Hubs", f"{len(chargers_df):,}")
    if is_stress_mode and not df.empty:
        col4.metric(
            KPI_AVG_STRESS_INDEX,
            format_stress_index(df["real_grid_stress"].mean()),
        )
    elif offline_mode:
        col4.metric(
            KPI_AVG_STRESS_INDEX if is_stress_mode else KPI_AVG_CHARGER_DISTANCE,
            "N/A",
            delta=OFFLINE_UNAVAILABLE_LABEL,
            delta_color="off",
        )
    else:
        col4.metric(
            KPI_AVG_STRESS_INDEX if is_stress_mode else KPI_AVG_CHARGER_DISTANCE,
            "N/A" if df.empty else f"{format_distance(df['dist_miles'].mean())} mi",
        )
    kpi_live.announce(
        f"Loaded {len(df):,} candidate sites; active EV hubs unavailable offline."
        if offline_mode
        else f"Loaded {len(df):,} candidate sites and {len(chargers_df):,} active EV hubs."
    )

    iso_summary_items = []
    summary_iso_loads = dict(resolved_iso_loads)
    for code, name in active_isos.items():
        load_val, is_live, load_source = get_or_fetch_iso_load(
            summary_iso_loads, code, fetch_real_time_grid_load
        )
        iso_summary_items.append(
            f"{name} ({code}: {format_load_display(load_val, is_live, code, load_source)})"
        )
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

    render_telemetry_cold_start_poller(
        [primary_iso_code, *active_isos.keys()],
        iso_loads=summary_iso_loads,
        st_mod=st,
    )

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
    effective_focus_point = focus_point
    if effective_zoom >= 8.5 and (
        effective_focus_point is None
        or abs(nav_lat - effective_focus_point[0]) > 0.25
        or abs(nav_lon - effective_focus_point[1]) > 0.25
    ):
        effective_focus_point = (float(nav_lat), float(nav_lon))

    effective_render_mode = resolve_effective_render_mode(
        render_mode=sidebar_state.render_mode,
        focus_point=effective_focus_point,
        focus_render_mode=st.session_state.get("lod_focus_render_mode"),
    )

    mount_nonce = int(st.session_state.get("national_map_mount_nonce", 0))
    map_widget_key = _build_pydeck_widget_key(
        scope_signature=scope_signature,
        render_mode=effective_render_mode,
        uncapped_all_points=sidebar_state.uncapped_all_points,
        force_arcs=sidebar_state.force_arcs,
        show_arcs=sidebar_state.show_arcs,
        show_transmission=sidebar_state.show_transmission,
        j40_filter=sidebar_state.j40_filter,
        basemap_style=sidebar_state.basemap_style,
        layer_focus=sidebar_state.layer_focus,
        is_stress_mode=is_stress_mode,
        nav_lat=nav_lat,
        nav_lon=nav_lon,
        nav_zoom=effective_zoom,
        focus_point=effective_focus_point,
        mount_nonce=mount_nonce,
        selected_networks=sidebar_state.selected_networks,
        min_ports=sidebar_state.min_ports,
    )
    prev_map_widget_key = st.session_state.get("_active_map_widget_key", "national_map")
    map_remounted = map_widget_key != prev_map_widget_key
    st.session_state["_active_map_widget_key"] = map_widget_key

    pre_map_selected_site, _pre_map_site_type = parse_map_selection(
        st.session_state.get(map_widget_key)
        or st.session_state.get(prev_map_widget_key)
        or st.session_state.get("national_map")
    )
    active_beacon_site = pre_map_selected_site or st.session_state.get(
        "active_selected_site_record"
    )

    map_base_layer_cache_key = (
        candidate_enrichment_key,
        normalized_weights,
        chg_dataset_key,
        tuple(sidebar_state.selected_networks),
        int(sidebar_state.min_ports),
        _dataset_frame_signature(trans_df),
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
        focus_point=effective_focus_point,
        pinned_sites=comparison_basket,
        basemap_style=sidebar_state.basemap_style,
        selected_site=active_beacon_site,
        base_layer_cache_key=map_base_layer_cache_key,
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

    caption_col, reset_col, reload_col = st.columns([4.2, 1.0, 1.0])
    with caption_col:
        st.caption(map_status_caption)
    with reset_col:
        if (focus_point or effective_focus_point) and st.button(
            "Reset ISO View", key="reset_iso_view_map_btn", width="stretch"
        ):
            clear_focus_state(st.session_state)
            st.session_state["national_map_view_lat"] = float(centroid.y)
            st.session_state["national_map_view_lon"] = float(centroid.x)
            st.session_state["national_map_view_zoom"] = float(dynamic_zoom)
            st.session_state["national_map_mount_nonce"] = mount_nonce + 1
            st.rerun()
    with reload_col:
        if st.button("Reload Map", key="reload_map_canvas_btn", width="stretch"):
            st.session_state["national_map_mount_nonce"] = mount_nonce + 1
            st.rerun()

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
        tooltip=build_deck_tooltip(effective_render_mode),
    )

    st.markdown(
        build_map_legend_html(
            is_stress_mode=is_stress_mode,
            show_arcs=sidebar_state.show_arcs and show_candidates and not lod_notes["arcs_guarded"],
            show_candidates=show_candidates,
            show_chargers=show_chargers,
            show_transmission=sidebar_state.show_transmission,
            render_mode=effective_render_mode,
            basemap_style=sidebar_state.basemap_style,
            pinned_count=len(comparison_basket),
        ),
        unsafe_allow_html=True,
    )

    if offline_mode:
        st.info(
            "🗺️ **Offline Map Layers:** Displaying candidate sites scored with bundled local "
            "federal datasets. PostGIS transmission lines and active EV charger proximity layers "
            "are unavailable offline."
        )

    map_selection = st.pydeck_chart(
        r,
        width="stretch",
        height=600,
        on_select="rerun",
        selection_mode="single-object",
        key=map_widget_key,
    )
    selection_feedback_slot = st.empty()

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
            f"Pin Selected Rows ({len(pre_selected_rows)})"
            if pre_selected_rows
            else "Pin Selected Rows"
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
            if limit_warning:
                queue_channel_announcement(
                    SHORTLIST_STATUS_CHANNEL,
                    f"{limit_warning} {len(updated_basket)} of {MAX_COMPARISON_SITES} finalists pinned.",
                )
            else:
                queue_channel_announcement(
                    SHORTLIST_STATUS_CHANNEL,
                    f"Pinned {len(selected_records)} site(s) to comparison basket. "
                    f"{len(updated_basket)} of {MAX_COMPARISON_SITES} finalists pinned.",
                )
            st.rerun()

    def _build_csv_payload() -> bytes:
        if ranked_df.empty:
            return b""
        active_assumptions = st.session_state.get(ACTIVE_DOSSIER_ASSUMPTIONS_STATE_KEY)
        if active_assumptions is not None:
            return export_shortlist_csv(
                enrich_dataframe_with_financials(ranked_df, assumptions=active_assumptions)
            )
        return export_shortlist_csv(ranked_df)

    def _build_geojson_payload() -> bytes:
        if ranked_df.empty:
            return b'{"type":"FeatureCollection","features":[]}'
        active_assumptions = st.session_state.get(ACTIVE_DOSSIER_ASSUMPTIONS_STATE_KEY)
        if active_assumptions is not None:
            return export_shortlist_geojson(
                enrich_dataframe_with_financials(ranked_df, assumptions=active_assumptions)
            )
        return export_shortlist_geojson(ranked_df)

    with csv_col:
        st.download_button(
            "Export Ranked CSV",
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
            "Export GeoJSON",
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
    if not ranked_df.empty or not chargers_df.empty:
        render_accessible_candidates_table(ranked_df, chargers_df=chargers_df)

    # ---------------------------------------------------------
    # Side-by-Side Site Comparison Basket & Curated Exports
    # ---------------------------------------------------------
    _render_comparison_panel(
        comparison_basket,
        primary_iso_code,
        render_mode=sidebar_state.render_mode,
    )

    # ---------------------------------------------------------
    # Site Due Diligence Dossier & Synced Keyboard Selector
    # ---------------------------------------------------------
    site_index = _build_site_index_cached(
        candidate_enrichment_key,
        normalized_weights,
        chg_dataset_key,
        iso_loads_key,
        ranked_df,
        chargers_df,
    )
    st.markdown('<div id="site-due-diligence-dossier"></div>', unsafe_allow_html=True)
    selected_site, site_type = parse_map_selection(map_selection)
    if (
        selected_site is None
        and map_remounted
        and st.session_state.get("national_site_source") != "selector"
    ):
        saved_site = st.session_state.get("active_selected_site_record")
        saved_type = st.session_state.get("active_selected_site_type")
        if saved_site is not None and saved_type in {"candidate", "charger"}:
            selected_site, site_type = saved_site, saved_type
    resolved_site, resolved_site_type = render_dossier_section(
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
        capex_live=capex_live,
        live_channels=live_channels,
        site_index=site_index,
        st_mod=st,
    )

    if resolved_site is not None and resolved_site_type in {"candidate", "charger"}:
        st.session_state["active_selected_site_record"] = {
            "site_title": resolved_site.get(
                "site_title", resolved_site.get("site_name", "Selected Site")
            ),
            "source_lat": resolved_site.get("source_lat", resolved_site.get("lat")),
            "source_lon": resolved_site.get("source_lon", resolved_site.get("lon")),
        }
        st.session_state["active_selected_site_type"] = resolved_site_type
        resolved_key = make_site_key(resolved_site)
        resolved_title = str(
            resolved_site.get("site_title", resolved_site.get("site_name", "Selected Site"))
        )
        type_badge = "Candidate Site" if resolved_site_type == "candidate" else "Active EV Hub"
        dist_txt = format_distance(resolved_site.get("dist_miles"))
        stress_txt = str(resolved_site.get("stress_display", "N/A"))
        iso_txt = str(resolved_site.get("site_iso_code", primary_iso_code))
        selection_feedback_slot.success(
            f"🎯 **Selected ({type_badge}):** {resolved_title} · "
            f"**Gap:** {dist_txt} mi · **Stress:** {stress_txt} · **ISO:** {iso_txt} — "
            "[Jump to Site Due Diligence Dossier ↓](#site-due-diligence-dossier)"
        )
        if st.session_state.get("last_toasted_site_key") != resolved_key:
            st.session_state["last_toasted_site_key"] = resolved_key
            if callable(getattr(st, "toast", None)):
                st.toast(f"Selected {resolved_title} — Dossier loaded below", icon="🎯")
    elif selected_site is not None and site_type == "hexagon":
        h_count = len(selected_site.get("points") or [])
        selection_feedback_slot.info(
            f"⬡ **Selected Hexagon Bin:** {h_count:,} aggregated sites — "
            "[Jump to Bin Summary & Zoom to Bin ↓](#site-due-diligence-dossier)"
        )

    # ---------------------------------------------------------
    # Stateless URL Query Parameter Sync & Copy Shareable Link
    # ---------------------------------------------------------
    active_site_key: str | None = None
    if resolved_site is not None and resolved_site_type in {"candidate", "charger"}:
        active_site_key = make_site_key(resolved_site)

    active_pin_keys = [make_site_key(item) for item in comparison_basket[:MAX_COMPARISON_SITES]]
    share_params = build_share_query_params(
        iso_key=selected_iso_key,
        visual_mode=sidebar_state.visual_mode,
        j40_filter=sidebar_state.j40_filter,
        weights=sidebar_state.shortlist_weights,
        focus_point=st.session_state.get("lod_focus_point"),
        selected_site_key=active_site_key,
        pinned_site_keys=active_pin_keys,
        selected_networks=sidebar_state.selected_networks,
        min_ports=sidebar_state.min_ports,
        include_iso=(input_mode == CONTROL_SELECT_REGION),
    )
    sync_state_to_query_params(query_params_proxy, share_params)
    st.markdown("---")
    render_share_link_control(share_params, input_mode=input_mode, st_mod=st)


if __name__ == "__main__":
    render_app()
