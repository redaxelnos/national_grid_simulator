"""Domain-ordered sidebar spatial, equity, ranking, display, and advanced controls."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable, MutableMapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from shapely.geometry import box

from a11y_helpers import (
    RENDER_ALERT_CHANNEL,
    SHORTLIST_STATUS_CHANNEL,
    announce_live_channel,
    queue_channel_announcement,
    render_accessible_table,
    render_heading,
    render_semantic_list,
)
from custom_sites import (
    ADDRESS_FORMAT_FULL_ADDRESS,
    ADDRESS_FORMAT_MULTI_COLUMN,
    AUTO_GENERATE_SITE_NAME,
    LOCATION_INPUT_ADDRESSES,
    LOCATION_INPUT_COORDINATES,
    MAX_CUSTOM_UPLOAD_BYTES,
    MAX_CUSTOM_UPLOAD_SITES,
    MAX_NOMINATIM_FALLBACK_ROWS,
    NO_COLUMN_SELECTED,
    SAMPLE_CUSTOM_SITES_CSV,
    GeocodeBatchResult,
    ParsedUpload,
    ValidationResult,
    build_buffered_bounding_polygon,
    build_geocoded_parsed_upload,
    compute_upload_fingerprint,
    detect_column_mapping,
    export_geocoded_sites_csv,
    export_validation_issues_csv,
    format_upload_size_limit_error,
    geocode_address_batch,
    parse_uploaded_file,
    serialize_custom_points_payload,
    validate_custom_sites,
)
from grid_domain import (
    CONTROL_CUSTOM_BOUNDARY,
    CONTROL_SELECT_REGION,
    CONTROL_SHOW_ARCS,
    CONTROL_SHOW_TRANSMISSION,
    CONTROL_UPLOAD_CUSTOM_SITES,
    ISO_FOOTPRINTS,
    SHARED_METHODOLOGY_SECTIONS,
    TELEMETRY_FRESHNESS_LIVE,
    TELEMETRY_FRESHNESS_REFRESHING,
    TELEMETRY_FRESHNESS_STALE,
    VISUAL_MODES,
    TelemetryFreshness,
    infer_telemetry_freshness,
    is_unmapped_iso,
)
from shortlist_utils import DEFAULT_WEIGHTS
from simulator.data_access import (
    CONUS_BOUNDS,
    HAS_TRACT_LOOKUP,
    _fetch_eia_cached,
    _get_secret,
    geocode_location,
    get_eia_diagnostics,
    get_eia_telemetry_manager,
    is_lookup_disabled_by_env,
    run_eia_diagnostic_probe,
)
from simulator.map_rendering import (
    DEFAULT_MAP_CENTER,
    DEFAULT_MAP_ZOOM,
    DEFAULT_TOP_N_ARCS,
    MAX_ARC_SPAN_MILES,
    MAX_FORCED_ARCS,
    MAX_SAFE_ARCS,
    RENDER_MODES,
    clear_focus_state,
    compute_zoom_for_bounds,
    resolve_effective_render_mode,
)

RENDER_MODE_LABELS: dict[str, str] = {
    "Bucketed LOD Columns (Fastest)": "3D Columns (Balanced, Fastest)",
    "Uncapped Scatter / Columns (All Points)": "All Sites Uncapped (High Detail)",
    "HexagonLayer (All Points)": "3D Density Hexagons (All Sites)",
    "HeatmapLayer (All Points)": "Density Heatmap (All Sites)",
}

CUSTOM_UPLOAD_PARSE_CACHE_KEY = "_custom_upload_parse_cache"
CUSTOM_UPLOAD_VALIDATION_CACHE_KEY = "_custom_upload_validation_cache"
CUSTOM_UPLOAD_GEOCODE_CACHE_KEY = "_custom_upload_geocode_cache"
_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_MANIFEST_PATH = _REPO_ROOT / "data_manifest.json"
DEFAULT_FEDERAL_METADATA_PATH = _REPO_ROOT / "data" / "federal_cost_metadata.json"
MANIFEST_STALE_DAYS = 14
MAX_MIN_PORTS_FILTER = 24
DEFAULT_EV_NETWORK_OPTIONS: tuple[str, ...] = (
    "Blink Network",
    "ChargePoint Network",
    "EVgo",
    "Electrify America",
    "FLO",
    "Francis Energy",
    "Non-Networked",
    "Rivian Adventure Network",
    "SHELL_RECHARGE",
    "Tesla",
)


def _clear_custom_upload_caches(session_state: MutableMapping[str, Any]) -> None:
    """Clear session-scoped custom upload parse, geocode, and validation caches."""
    session_state.pop(CUSTOM_UPLOAD_PARSE_CACHE_KEY, None)
    session_state.pop(CUSTOM_UPLOAD_VALIDATION_CACHE_KEY, None)
    session_state.pop(CUSTOM_UPLOAD_GEOCODE_CACHE_KEY, None)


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


def _get_or_parse_uploaded_file(
    uploaded_file: Any,
    session_state: MutableMapping[str, Any],
    max_bytes: int = MAX_CUSTOM_UPLOAD_BYTES,
) -> tuple[str | None, ParsedUpload, dict[str, str] | None]:
    """Parse an uploaded file once per session upload identity and cache in session_state."""
    reported_size = getattr(uploaded_file, "size", None)
    normalized_size = (
        reported_size
        if isinstance(reported_size, (int, float)) and not isinstance(reported_size, bool)
        else None
    )
    file_id = getattr(uploaded_file, "file_id", None)
    cached = session_state.get(CUSTOM_UPLOAD_PARSE_CACHE_KEY)

    if isinstance(file_id, str) and file_id:
        parse_cache_key: tuple[Any, ...] = (
            "file_id",
            file_id,
            getattr(uploaded_file, "name", ""),
            normalized_size,
            max_bytes,
        )
        if isinstance(cached, dict) and cached.get("key") == parse_cache_key:
            return (
                cached["upload_fp"],
                cached["parsed_upload"],
                cached["detected_mapping"],
            )

        file_bytes, parsed_upload = _read_and_parse_uploaded_file(
            uploaded_file, max_bytes=max_bytes
        )
        if parsed_upload.error or file_bytes is None:
            _clear_custom_upload_caches(session_state)
            return None, parsed_upload, None

        upload_fp = compute_upload_fingerprint(file_bytes, uploaded_file.name)
    else:
        if normalized_size is not None and normalized_size > max_bytes:
            _clear_custom_upload_caches(session_state)
            return (
                None,
                ParsedUpload(
                    df=pd.DataFrame(),
                    file_format="unknown",
                    total_rows=0,
                    error=format_upload_size_limit_error(normalized_size, max_bytes),
                ),
                None,
            )

        file_bytes = uploaded_file.getvalue()
        upload_fp = compute_upload_fingerprint(file_bytes, uploaded_file.name)
        parse_cache_key = ("fingerprint", upload_fp, max_bytes)
        if isinstance(cached, dict) and cached.get("key") == parse_cache_key:
            return (
                cached["upload_fp"],
                cached["parsed_upload"],
                cached["detected_mapping"],
            )

        parsed_upload = parse_uploaded_file(file_bytes, uploaded_file.name, max_bytes=max_bytes)
        if parsed_upload.error:
            _clear_custom_upload_caches(session_state)
            return None, parsed_upload, None

    available_cols = list(parsed_upload.df.columns)
    detected_mapping = detect_column_mapping(
        available_cols,
        preferred_lat=parsed_upload.preferred_lat_col,
        preferred_lon=parsed_upload.preferred_lon_col,
        include_address=True,
    )
    session_state[CUSTOM_UPLOAD_PARSE_CACHE_KEY] = {
        "key": parse_cache_key,
        "upload_fp": upload_fp,
        "parsed_upload": parsed_upload,
        "detected_mapping": detected_mapping,
    }
    return upload_fp, parsed_upload, detected_mapping


def _get_or_validate_custom_upload(
    upload_fp: str,
    parsed_upload: ParsedUpload,
    *,
    name_col: str,
    lat_col: str,
    lon_col: str,
    session_state: MutableMapping[str, Any],
    max_sites: int = MAX_CUSTOM_UPLOAD_SITES,
    conus_bounds: tuple[float, float, float, float] = CONUS_BOUNDS,
    address_col: str | None = None,
    cache_salt: Any = None,
) -> tuple[ValidationResult, Any, str | None]:
    """Validate parsed custom sites and build spatial/JSON payloads once per active mapping."""
    validation_cache_key = (
        upload_fp,
        name_col,
        lat_col,
        lon_col,
        max_sites,
        conus_bounds,
        address_col,
        cache_salt,
    )
    cached = session_state.get(CUSTOM_UPLOAD_VALIDATION_CACHE_KEY)
    if isinstance(cached, dict) and cached.get("key") == validation_cache_key:
        return (
            cached["validation_result"],
            cached["active_polygon"],
            cached["custom_points_json"],
        )

    validation_result = validate_custom_sites(
        parsed_upload,
        name_col=name_col,
        lat_col=lat_col,
        lon_col=lon_col,
        max_sites=max_sites,
        conus_bounds=conus_bounds,
        address_col=address_col,
    )
    if validation_result.valid_count > 0:
        active_polygon = build_buffered_bounding_polygon(
            validation_result.valid_df,
            conus_bounds=conus_bounds,
        )
        custom_points_json = serialize_custom_points_payload(validation_result.valid_df)
    else:
        active_polygon = None
        custom_points_json = None

    session_state[CUSTOM_UPLOAD_VALIDATION_CACHE_KEY] = {
        "key": validation_cache_key,
        "validation_result": validation_result,
        "active_polygon": active_polygon,
        "custom_points_json": custom_points_json,
    }
    return validation_result, active_polygon, custom_points_json


@dataclass
class SidebarState:
    """Resolved sidebar control values for a single render cycle."""

    input_mode: str
    active_polygon: Any
    selected_iso_key: str | None
    selected_iso_info: dict[str, Any] | None
    custom_points_json: str | None
    custom_validation_result: ValidationResult | None
    custom_upload_filename: str | None
    map_center: list[float]
    map_zoom: float
    full_iso_mode: bool
    render_mode: str
    hex_radius_m: int
    hex_elevation_scale: float
    top_n_arcs: int
    uncapped_all_points: bool
    force_arcs: bool
    layer_focus: str
    show_transmission: bool
    basemap_style: str
    visual_mode: str
    live_lookup_enabled: bool
    j40_filter: bool
    shortlist_weights: dict[str, float]
    show_arcs: bool
    camera_pitch: int
    camera_bearing: int
    selected_networks: tuple[str, ...] = ()
    min_ports: int = 0


def reset_drawn_boundary_state(state: MutableMapping[str, Any]) -> None:
    """Reset drawn polygon & search viewport state while preserving unrelated UI preferences."""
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
    for key in list(state.keys()):
        if str(key).startswith("interactive_map_") or key in drawing_exact_keys:
            del state[key]
    clear_focus_state(state)
    state["draw_reset_nonce"] = int(state.get("draw_reset_nonce", 0)) + 1
    state["draw_map_reset_counter"] = int(state.get("draw_map_reset_counter", 0)) + 1


reset_drawn_boundary = reset_drawn_boundary_state


def render_sidebar(st_mod: Any = None, live_channels: Any = None) -> SidebarState:
    """Render domain-ordered sidebar controls with conditional disclosure."""
    s = st if st_mod is None else st_mod
    s.session_state.setdefault("draw_map_center", list(DEFAULT_MAP_CENTER))
    s.session_state.setdefault("draw_map_zoom", DEFAULT_MAP_ZOOM)
    s.session_state.setdefault("draw_search_label", None)
    s.session_state.setdefault("draw_reset_nonce", 0)

    # 1. Study Area
    render_heading(
        "Study Area",
        level=2,
        visual_level=3,
        emoji="🎯",
        container=s.sidebar,
    )
    input_mode = s.sidebar.radio(
        "Selection Mode",
        [CONTROL_SELECT_REGION, CONTROL_CUSTOM_BOUNDARY, CONTROL_UPLOAD_CUSTOM_SITES],
        key="selection_mode_radio",
    )

    active_polygon: Any = None
    selected_iso_key: str | None = None
    selected_iso_info: dict[str, Any] | None = None
    custom_points_json: str | None = None
    custom_validation_result: ValidationResult | None = None
    custom_upload_filename: str | None = None
    map_center = list(DEFAULT_MAP_CENTER)
    map_zoom: float = DEFAULT_MAP_ZOOM

    if input_mode != CONTROL_UPLOAD_CUSTOM_SITES:
        _clear_custom_upload_caches(s.session_state)

    if input_mode == CONTROL_SELECT_REGION:
        selected_iso_key = s.sidebar.selectbox(
            "Select Regional Balancing Authority",
            list(ISO_FOOTPRINTS.keys()),
            format_func=lambda x: ISO_FOOTPRINTS[x]["name"],
            key="selected_iso_key",
        )
        selected_iso_info = ISO_FOOTPRINTS[selected_iso_key]
        if "polygon" in selected_iso_info and selected_iso_info["polygon"] is not None:
            active_polygon = selected_iso_info["polygon"]
        else:
            active_polygon = box(*selected_iso_info["bounds"])
        map_center = list(selected_iso_info["center"])
        map_zoom = 6
        s.sidebar.success(f"⚡ Scope locked to **{selected_iso_info['name']}**.")
    elif input_mode == CONTROL_CUSTOM_BOUNDARY:
        s.sidebar.markdown(
            "Draw a polygon or rectangle anywhere in the U.S. on the interactive map below."
        )
        with s.sidebar.form("location_search_form"):
            location_query = s.text_input(
                "Search Address, City, or ZIP",
                placeholder="e.g., Pittsburgh, PA or 15206",
            )
            search_submitted = s.form_submit_button("Go to Location", width="stretch")

        if search_submitted:
            if not location_query.strip():
                warning_text = "Enter an address, city, or ZIP code to search."
                s.sidebar.warning(warning_text)
                announce_live_channel(
                    RENDER_ALERT_CHANNEL,
                    warning_text,
                    registry=live_channels,
                    deduplicate=False,
                )
            else:
                location_result = geocode_location(location_query)
                if location_result:
                    s.session_state["draw_map_center"] = [
                        location_result["lat"],
                        location_result["lon"],
                    ]
                    s.session_state["draw_map_zoom"] = location_result["zoom"]
                    s.session_state["draw_search_label"] = location_result["label"]
                    announce_live_channel(
                        SHORTLIST_STATUS_CHANNEL,
                        f"Map centered on {location_result['label']}.",
                        registry=live_channels,
                        deduplicate=False,
                    )
                else:
                    not_found_text = (
                        "No matching U.S. location found. Try another address, city, or ZIP code."
                    )
                    s.sidebar.warning(not_found_text)
                    announce_live_channel(
                        RENDER_ALERT_CHANNEL,
                        not_found_text,
                        registry=live_channels,
                        deduplicate=False,
                    )

        if s.session_state.get("draw_search_label"):
            s.sidebar.caption(f"Centered on: {s.session_state['draw_search_label']}")

        map_center = list(s.session_state["draw_map_center"])
        map_zoom = s.session_state["draw_map_zoom"]

        if s.sidebar.button("Reset / Clear Drawn Boundary", width="stretch"):
            reset_drawn_boundary_state(s.session_state)
            queue_channel_announcement(
                SHORTLIST_STATUS_CHANNEL,
                "Drawn boundary cleared.",
            )
            s.rerun()
    else:
        uploaded_file = s.sidebar.file_uploader(
            "Upload Candidate Sites (CSV or GeoJSON)",
            type=["csv", "geojson", "json"],
            key="custom_sites_uploader",
            help=(
                f"Upload up to {MAX_CUSTOM_UPLOAD_SITES:,} candidate sites (max 10 MB). "
                "Points are enriched read-only in PostGIS and never persisted."
            ),
        )
        s.sidebar.download_button(
            "Download Sample CSV",
            data=SAMPLE_CUSTOM_SITES_CSV.encode("utf-8"),
            file_name="sample_custom_sites.csv",
            mime="text/csv",
            key="download_sample_custom_sites_csv",
            width="stretch",
        )

        if uploaded_file is None:
            _clear_custom_upload_caches(s.session_state)
        else:
            custom_upload_filename = uploaded_file.name
            upload_fp, parsed_upload, detected = _get_or_parse_uploaded_file(
                uploaded_file, s.session_state
            )

            if parsed_upload.error or upload_fp is None or detected is None:
                err_msg = parsed_upload.error or format_upload_size_limit_error(
                    MAX_CUSTOM_UPLOAD_BYTES + 1
                )
                s.sidebar.error(err_msg)
                announce_live_channel(
                    RENDER_ALERT_CHANNEL,
                    f"Upload error for {uploaded_file.name}: {err_msg}",
                    registry=live_channels,
                )
            else:
                s.sidebar.caption(
                    f"📄 **{uploaded_file.name}** ({parsed_upload.total_rows:,} rows)"
                )

                available_cols = list(parsed_upload.df.columns)

                location_input_options = [LOCATION_INPUT_COORDINATES, LOCATION_INPUT_ADDRESSES]
                default_loc_mode = (
                    LOCATION_INPUT_ADDRESSES
                    if (
                        parsed_upload.file_format != "geojson"
                        and detected.get("input_mode") == LOCATION_INPUT_ADDRESSES
                    )
                    else LOCATION_INPUT_COORDINATES
                )
                if hasattr(s.sidebar, "segmented_control"):
                    raw_loc_mode = s.sidebar.segmented_control(
                        "Location Input",
                        location_input_options,
                        default=default_loc_mode,
                        key=f"custom_location_input_mode_{upload_fp}",
                    )
                    location_input_mode = (
                        raw_loc_mode if raw_loc_mode in location_input_options else default_loc_mode
                    )
                else:
                    location_input_mode = s.sidebar.selectbox(
                        "Location Input",
                        location_input_options,
                        index=location_input_options.index(default_loc_mode),
                        key=f"custom_location_input_mode_{upload_fp}",
                    )

                name_options = [AUTO_GENERATE_SITE_NAME, *available_cols]
                default_name_idx = (
                    name_options.index(detected["site_name"])
                    if detected["site_name"] in name_options
                    else 0
                )
                selected_name_col = s.sidebar.selectbox(
                    "Site Name Column",
                    name_options,
                    index=default_name_idx,
                    key=f"custom_site_name_col_{upload_fp}",
                )

                active_geocode_result: GeocodeBatchResult | None = None

                if location_input_mode == LOCATION_INPUT_COORDINATES:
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
                    lat_col_ui, lon_col_ui = s.sidebar.columns(2)
                    with lat_col_ui:
                        selected_lat_col = s.selectbox(
                            "Latitude Column",
                            available_cols,
                            index=lat_idx,
                            key=f"custom_lat_col_{upload_fp}",
                        )
                    with lon_col_ui:
                        selected_lon_col = s.selectbox(
                            "Longitude Column",
                            available_cols,
                            index=lon_idx,
                            key=f"custom_lon_col_{upload_fp}",
                        )

                    (
                        custom_validation_result,
                        active_polygon,
                        custom_points_json,
                    ) = _get_or_validate_custom_upload(
                        upload_fp,
                        parsed_upload,
                        name_col=selected_name_col,
                        lat_col=selected_lat_col,
                        lon_col=selected_lon_col,
                        session_state=s.session_state,
                        max_sites=MAX_CUSTOM_UPLOAD_SITES,
                        conus_bounds=CONUS_BOUNDS,
                    )
                else:
                    addr_format_options = [
                        ADDRESS_FORMAT_MULTI_COLUMN,
                        ADDRESS_FORMAT_FULL_ADDRESS,
                    ]
                    default_addr_fmt = (
                        ADDRESS_FORMAT_FULL_ADDRESS
                        if detected.get("address_format") == ADDRESS_FORMAT_FULL_ADDRESS
                        else ADDRESS_FORMAT_MULTI_COLUMN
                    )
                    if hasattr(s.sidebar, "segmented_control"):
                        raw_addr_fmt = s.sidebar.segmented_control(
                            "Address Format",
                            addr_format_options,
                            default=default_addr_fmt,
                            key=f"custom_address_format_{upload_fp}",
                        )
                        address_format = (
                            raw_addr_fmt
                            if raw_addr_fmt in addr_format_options
                            else default_addr_fmt
                        )
                    else:
                        address_format = s.sidebar.selectbox(
                            "Address Format",
                            addr_format_options,
                            index=addr_format_options.index(default_addr_fmt),
                            key=f"custom_address_format_{upload_fp}",
                        )

                    optional_cols = [NO_COLUMN_SELECTED, *available_cols]
                    selected_street_col: str | None = None
                    selected_city_col: str | None = None
                    selected_state_col: str | None = None
                    selected_zip_col: str | None = None
                    selected_full_address_col: str | None = None

                    if address_format == ADDRESS_FORMAT_MULTI_COLUMN:
                        street_idx = (
                            available_cols.index(detected["street"])
                            if detected.get("street") in available_cols
                            else 0
                        )
                        selected_street_col = s.sidebar.selectbox(
                            "Street Address",
                            available_cols,
                            index=street_idx,
                            key=f"custom_street_col_{upload_fp}",
                        )
                        city_idx = (
                            optional_cols.index(detected["city"])
                            if detected.get("city") in optional_cols
                            else 0
                        )
                        state_idx = (
                            optional_cols.index(detected["state"])
                            if detected.get("state") in optional_cols
                            else 0
                        )
                        zip_idx = (
                            optional_cols.index(detected["zip"])
                            if detected.get("zip") in optional_cols
                            else 0
                        )
                        city_col_ui, state_col_ui = s.sidebar.columns(2)
                        with city_col_ui:
                            selected_city_col = s.selectbox(
                                "City",
                                optional_cols,
                                index=city_idx,
                                key=f"custom_city_col_{upload_fp}",
                            )
                        with state_col_ui:
                            selected_state_col = s.selectbox(
                                "State",
                                optional_cols,
                                index=state_idx,
                                key=f"custom_state_col_{upload_fp}",
                            )
                        selected_zip_col = s.sidebar.selectbox(
                            "ZIP Code",
                            optional_cols,
                            index=zip_idx,
                            key=f"custom_zip_col_{upload_fp}",
                        )
                    else:
                        full_default = detected.get("full_address") or detected.get("street") or ""
                        full_idx = (
                            available_cols.index(full_default)
                            if full_default in available_cols
                            else 0
                        )
                        selected_full_address_col = s.sidebar.selectbox(
                            "Full Address",
                            available_cols,
                            index=full_idx,
                            key=f"custom_full_address_col_{upload_fp}",
                        )

                    use_nominatim_fallback = s.sidebar.checkbox(
                        f"Retry up to {MAX_NOMINATIM_FALLBACK_ROWS} unmatched rows via Nominatim",
                        value=False,
                        key=f"custom_nominatim_fallback_{upload_fp}",
                        help=(
                            "Optional rate-limited fallback via OpenStreetMap Nominatim for rows "
                            "unmatched by the U.S. Census Batch Geocoder."
                        ),
                    )

                    geocode_cache_key = (
                        upload_fp,
                        address_format,
                        selected_street_col,
                        selected_city_col,
                        selected_state_col,
                        selected_zip_col,
                        selected_full_address_col,
                        bool(use_nominatim_fallback),
                    )

                    geocode_clicked = s.sidebar.button(
                        "Geocode Sites",
                        type="primary",
                        width="stretch",
                        key=f"geocode_custom_sites_btn_{upload_fp}",
                    )

                    if geocode_clicked:
                        progress_widget = (
                            s.sidebar.progress(0, text="Preparing address batch...")
                            if hasattr(s.sidebar, "progress")
                            else None
                        )

                        def _update_geocode_progress(
                            completed: int, total: int, message: str
                        ) -> None:
                            if progress_widget is None:
                                return
                            pct = int((completed / max(total, 1)) * 100)
                            progress_widget.progress(min(max(pct, 0), 100), text=message)

                        geocode_result = geocode_address_batch(
                            parsed_upload,
                            address_format=address_format,
                            street_col=selected_street_col,
                            city_col=selected_city_col,
                            state_col=selected_state_col,
                            zip_col=selected_zip_col,
                            full_address_col=selected_full_address_col,
                            use_nominatim_fallback=bool(use_nominatim_fallback),
                            nominatim_geocoder=geocode_location,
                            progress_callback=_update_geocode_progress,
                        )
                        if progress_widget is not None and hasattr(progress_widget, "empty"):
                            progress_widget.empty()

                        s.session_state[CUSTOM_UPLOAD_GEOCODE_CACHE_KEY] = {
                            "key": geocode_cache_key,
                            "result": geocode_result,
                        }
                        if geocode_result.chunk_errors:
                            announce_live_channel(
                                RENDER_ALERT_CHANNEL,
                                (
                                    f"Geocoding for {uploaded_file.name} completed with chunk errors: "
                                    f"{geocode_result.matched_count:,} matched, "
                                    f"{geocode_result.unmatched_count:,} unmatched."
                                ),
                                registry=live_channels,
                                deduplicate=False,
                            )
                        else:
                            announce_live_channel(
                                SHORTLIST_STATUS_CHANNEL,
                                (
                                    f"Geocoding complete for {uploaded_file.name}: "
                                    f"{geocode_result.matched_count:,} matched, "
                                    f"{geocode_result.unmatched_count:,} unmatched."
                                ),
                                registry=live_channels,
                                deduplicate=False,
                            )

                    cached_geo = s.session_state.get(CUSTOM_UPLOAD_GEOCODE_CACHE_KEY)
                    if isinstance(cached_geo, dict) and cached_geo.get("key") == geocode_cache_key:
                        active_geocode_result = cached_geo["result"]

                    if active_geocode_result is not None:
                        for chunk_err in active_geocode_result.chunk_errors:
                            s.sidebar.error(chunk_err)
                        for geo_warn in active_geocode_result.warnings:
                            s.sidebar.warning(geo_warn)

                        geocoded_parsed = build_geocoded_parsed_upload(
                            parsed_upload,
                            active_geocode_result,
                            name_col=selected_name_col,
                        )
                        (
                            custom_validation_result,
                            active_polygon,
                            custom_points_json,
                        ) = _get_or_validate_custom_upload(
                            upload_fp,
                            geocoded_parsed,
                            name_col=selected_name_col,
                            lat_col="_geocoded_lat",
                            lon_col="_geocoded_lon",
                            session_state=s.session_state,
                            max_sites=MAX_CUSTOM_UPLOAD_SITES,
                            conus_bounds=CONUS_BOUNDS,
                            address_col="_submitted_address",
                            cache_salt=geocode_cache_key,
                        )
                    else:
                        if hasattr(s.sidebar, "info"):
                            s.sidebar.info(
                                "Verify your address columns and click **Geocode Sites** "
                                "to resolve coordinates in memory."
                            )

                if custom_validation_result is not None:
                    for warn_msg in custom_validation_result.warnings:
                        s.sidebar.warning(warn_msg)

                    if custom_validation_result.valid_count > 0:
                        if custom_validation_result.skipped_count > 0:
                            status_summary = (
                                f"{custom_validation_result.valid_count:,} valid sites ready, "
                                f"{custom_validation_result.skipped_count:,} row(s) skipped."
                            )
                            s.sidebar.success(
                                f"{custom_validation_result.valid_count:,} valid sites ready · "
                                f"{custom_validation_result.skipped_count:,} row(s) skipped"
                            )
                        else:
                            status_summary = (
                                f"{custom_validation_result.valid_count:,} valid sites ready."
                            )
                            s.sidebar.success(
                                f"{custom_validation_result.valid_count:,} valid sites ready"
                            )
                        announce_live_channel(
                            SHORTLIST_STATUS_CHANNEL,
                            f"Custom upload {uploaded_file.name}: {status_summary}",
                            registry=live_channels,
                        )
                        if active_polygon is not None:
                            map_center = [active_polygon.centroid.y, active_polygon.centroid.x]
                            map_zoom = compute_zoom_for_bounds(active_polygon.bounds)
                    else:
                        zero_valid_msg = (
                            f"0 valid continental U.S. sites found "
                            f"({custom_validation_result.skipped_count:,} row(s) skipped). "
                            "Adjust column mapping or inspect skipped rows below."
                        )
                        s.sidebar.error(zero_valid_msg)
                        announce_live_channel(
                            RENDER_ALERT_CHANNEL,
                            f"Upload validation failed for {uploaded_file.name}: {zero_valid_msg}",
                            registry=live_channels,
                        )

                    if (
                        location_input_mode == LOCATION_INPUT_ADDRESSES
                        and active_geocode_result is not None
                        and custom_validation_result.valid_count > 0
                    ):
                        valid_geocoded_df = custom_validation_result.valid_df
                        geo_result_ref = active_geocode_result

                        def _build_geocoded_sites_csv() -> bytes:
                            return export_geocoded_sites_csv(valid_geocoded_df, geo_result_ref)

                        stem = Path(uploaded_file.name).stem or "custom_sites"
                        s.sidebar.download_button(
                            "Download Geocoded Sites (CSV)",
                            data=_build_geocoded_sites_csv,
                            file_name=f"{stem}_geocoded.csv",
                            mime="text/csv",
                            on_click="ignore",
                            key=f"download_geocoded_sites_{upload_fp}",
                            width="stretch",
                        )

                    if custom_validation_result.skipped_count > 0:
                        issues_df = custom_validation_result.issues_df

                        def _build_validation_issues_csv() -> bytes:
                            return export_validation_issues_csv(issues_df)

                        with s.sidebar.expander(
                            f"View issues ({custom_validation_result.skipped_count:,} skipped)",
                            expanded=False,
                        ):
                            s.dataframe(
                                issues_df,
                                hide_index=True,
                                width="stretch",
                            )
                            render_accessible_table(
                                custom_validation_result.issues_df,
                                caption="Skipped Custom Site Rows",
                                key_prefix=f"custom_issues_a11y_table_{upload_fp}",
                                region_label="Skipped Custom Site Validation Issues",
                                container=s,
                            )
                            s.download_button(
                                "Download Validation Report (CSV)",
                                data=_build_validation_issues_csv,
                                file_name="custom_sites_validation_issues.csv",
                                mime="text/csv",
                                on_click="ignore",
                                key=f"download_custom_issues_{upload_fp}",
                                width="stretch",
                            )

    if input_mode != CONTROL_UPLOAD_CUSTOM_SITES:
        full_iso_mode = s.sidebar.checkbox(
            "Full ISO / Power-Pool Dataset (Ranking & Export)",
            value=True,
            help="Fetch all regional ISO records for ranking, filtering, and export.",
        )
    else:
        full_iso_mode = True

    # 2. Equity & Policy Filters
    s.sidebar.markdown("---")
    render_heading(
        "Equity & Policy Filters",
        level=2,
        visual_level=3,
        emoji="⚖️",
        container=s.sidebar,
    )
    env_lookup_disabled = is_lookup_disabled_by_env() if HAS_TRACT_LOOKUP else True
    live_lookup_enabled = s.sidebar.checkbox(
        "Enable On-Demand Census/ArcGIS Tract Lookup",
        value=not env_lookup_disabled,
        disabled=env_lookup_disabled,
    )
    if "j40_filter" in s.session_state:
        s.session_state["j40_filter"] = bool(s.session_state["j40_filter"])
    j40_kwargs: dict[str, Any] = {} if "j40_filter" in s.session_state else {"value": False}
    j40_filter = s.sidebar.checkbox(
        "Isolate Justice40 Disadvantaged Community Sites",
        key="j40_filter",
        **j40_kwargs,
    )

    # 3. Suitability Ranking Weights
    s.sidebar.markdown("---")
    render_heading(
        "Suitability Ranking Weights",
        level=2,
        visual_level=3,
        emoji="🏆",
        container=s.sidebar,
    )
    for _w_key, _w_default in (
        ("weight_ev_desert", int(DEFAULT_WEIGHTS["ev_desert"])),
        ("weight_grid_proximity", int(DEFAULT_WEIGHTS["grid_proximity"])),
        ("weight_justice40", int(DEFAULT_WEIGHTS["justice40"])),
    ):
        if _w_key in s.session_state:
            try:
                s.session_state[_w_key] = max(0, min(100, round(float(s.session_state[_w_key]))))
            except (TypeError, ValueError):
                s.session_state[_w_key] = _w_default

    w_ev_desert_kwargs: dict[str, Any] = (
        {}
        if "weight_ev_desert" in s.session_state
        else {"value": int(DEFAULT_WEIGHTS["ev_desert"])}
    )
    w_ev_desert = s.sidebar.slider(
        "EV Desert Distance Weight",
        min_value=0,
        max_value=100,
        step=5,
        key="weight_ev_desert",
        **w_ev_desert_kwargs,
    )
    w_grid_proximity_kwargs: dict[str, Any] = (
        {}
        if "weight_grid_proximity" in s.session_state
        else {"value": int(DEFAULT_WEIGHTS["grid_proximity"])}
    )
    w_grid_proximity = s.sidebar.slider(
        "Grid Proximity & Low Stress Weight",
        min_value=0,
        max_value=100,
        step=5,
        key="weight_grid_proximity",
        **w_grid_proximity_kwargs,
    )
    w_justice40_kwargs: dict[str, Any] = (
        {}
        if "weight_justice40" in s.session_state
        else {"value": int(DEFAULT_WEIGHTS["justice40"])}
    )
    w_justice40 = s.sidebar.slider(
        "Justice40 DAC Equity Weight",
        min_value=0,
        max_value=100,
        step=5,
        key="weight_justice40",
        **w_justice40_kwargs,
    )
    shortlist_weights = {
        "ev_desert": float(w_ev_desert),
        "grid_proximity": float(w_grid_proximity),
        "justice40": float(w_justice40),
    }

    # 4. Map Display
    s.sidebar.markdown("---")
    render_heading(
        "Map Display",
        level=2,
        visual_level=3,
        emoji="🗺️",
        container=s.sidebar,
    )
    basemap_style = s.sidebar.selectbox(
        "Basemap Style",
        ["Dark Matter", "Voyager", "Positron"],
        index=0,
        key="basemap_style_selector",
    )
    visual_mode = s.sidebar.radio(
        "3D Map Visualization Mode",
        VISUAL_MODES,
        key="visual_engine_mode",
    )
    layer_focus = s.sidebar.radio(
        "Comparative View Mode",
        [
            "Comparative (Both Layers)",
            "Candidate Gas Station Retrofits Only",
            "Existing EV Charging Hubs Only",
        ],
        key="comparative_view_mode",
    )
    show_transmission = s.sidebar.checkbox(
        CONTROL_SHOW_TRANSMISSION,
        value=True,
        key="show_transmission",
    )
    show_arcs = s.sidebar.checkbox(CONTROL_SHOW_ARCS, value=True)
    candidates_enabled = layer_focus != "Existing EV Charging Hubs Only"
    if show_arcs and candidates_enabled:
        top_n_arcs = s.sidebar.slider(
            "Top-N Impact Arcs",
            min_value=50,
            max_value=MAX_FORCED_ARCS,
            value=DEFAULT_TOP_N_ARCS,
            step=100,
            help=(f"Draws the highest-priority corridors first (up to {MAX_FORCED_ARCS:,} arcs)."),
        )
        force_arcs = s.sidebar.checkbox(
            f"Force Arcs Above {MAX_SAFE_ARCS:,} Candidates",
            value=False,
            help=(
                f"Draw up to {MAX_FORCED_ARCS:,} top-priority impact arcs even when "
                f"more than {MAX_SAFE_ARCS:,} candidates are loaded."
            ),
        )
    else:
        top_n_arcs = DEFAULT_TOP_N_ARCS
        force_arcs = False

    expander_ui = s if (hasattr(s, "slider") and hasattr(s, "radio")) else s.sidebar

    s.sidebar.markdown("---")
    with s.sidebar.expander("Competition Filters", expanded=False):
        network_col_available = s.session_state.get("_ev_network_column_available", True)
        has_multiselect = hasattr(expander_ui, "multiselect")
        if network_col_available is False:
            s.session_state["competition_ev_networks"] = []
            if has_multiselect:
                selected_networks_list = expander_ui.multiselect(
                    "EV Network",
                    options=[],
                    key="competition_ev_networks",
                    disabled=True,
                    help="EV network metadata is unavailable for the active dataset (Unspecified Network).",
                )
            else:
                selected_networks_list = []
            expander_ui.caption(
                "EV network metadata is absent or unreported for this dataset; "
                "falling back to Unspecified Network."
            )
        else:
            raw_available = s.session_state.get("_available_ev_networks")
            base_network_options = (
                [str(n).strip() for n in raw_available if str(n).strip()]
                if isinstance(raw_available, (list, tuple)) and raw_available
                else list(DEFAULT_EV_NETWORK_OPTIONS)
            )
            existing_selected_raw = s.session_state.get("competition_ev_networks")
            existing_selected = (
                [str(n).strip() for n in existing_selected_raw if str(n).strip()]
                if isinstance(existing_selected_raw, (list, tuple))
                else []
            )
            if "competition_ev_networks" in s.session_state:
                s.session_state["competition_ev_networks"] = existing_selected
            network_options = sorted(set(base_network_options) | set(existing_selected))
            if has_multiselect:
                selected_networks_list = expander_ui.multiselect(
                    "EV Network",
                    options=network_options,
                    key="competition_ev_networks",
                    placeholder="All EV networks",
                    help=(
                        "Filter active DC fast-charging hubs and candidate 5-mi / 10-mi catchment "
                        "totals to selected networks. Leave empty to include all networks."
                    ),
                )
            else:
                selected_networks_list = list(existing_selected)

        if "competition_min_ports" in s.session_state:
            try:
                s.session_state["competition_min_ports"] = max(
                    0,
                    min(
                        MAX_MIN_PORTS_FILTER,
                        round(float(s.session_state["competition_min_ports"])),
                    ),
                )
            except (TypeError, ValueError):
                s.session_state["competition_min_ports"] = 0
        min_ports_kwargs: dict[str, Any] = (
            {} if "competition_min_ports" in s.session_state else {"value": 0}
        )
        min_ports = expander_ui.slider(
            "Minimum Fast-Charging Ports",
            min_value=0,
            max_value=MAX_MIN_PORTS_FILTER,
            step=1,
            key="competition_min_ports",
            help=(
                "Isolate larger DC fast-charging hubs by minimum port count "
                "(0 includes all hubs, including unreported port counts)."
            ),
            **min_ports_kwargs,
        )

    with s.sidebar.expander("Advanced Map & Performance", expanded=False):
        render_mode = expander_ui.radio(
            "Layer Mode",
            RENDER_MODES,
            index=0,
            format_func=lambda mode: RENDER_MODE_LABELS.get(mode, mode),
            key="render_mode_radio",
            help=(
                "Balanced 3D Columns keeps candidate pillars, active hub markers, "
                "and impact arcs responsive on load."
            ),
        )
        effective_render_mode = resolve_effective_render_mode(
            render_mode=render_mode,
            focus_point=s.session_state.get("lod_focus_point"),
            focus_render_mode=s.session_state.get("lod_focus_render_mode"),
        )
        uncapped_all_points = effective_render_mode == "Uncapped Scatter / Columns (All Points)"

        if effective_render_mode == "HexagonLayer (All Points)":
            hex_radius_m = expander_ui.slider(
                "Hexagon Bin Radius (m)",
                min_value=350,
                max_value=5000,
                value=1800,
                step=150,
            )
            hex_elevation_scale = expander_ui.slider(
                "Hexagon Elevation Scale",
                min_value=1.0,
                max_value=25.0,
                value=8.0,
                step=1.0,
            )
        else:
            hex_radius_m = 1800
            hex_elevation_scale = 8.0
            if render_mode == "HexagonLayer (All Points)":
                expander_ui.caption(
                    "Zoom-to-Bin focus is temporarily showing individual clickable sites. "
                    "Reset ISO View to adjust hexagon bin settings."
                )

        if uncapped_all_points and force_arcs:
            expander_ui.caption(
                "High-density safety guard active: uncapped views cap transmission "
                "polylines and impact arcs automatically to prevent browser canvas loss."
            )

        camera_pitch = expander_ui.slider("Camera Pitch", 30, 60, 52, step=1)
        camera_bearing = expander_ui.slider("Camera Rotation", -180, 180, -22, step=2)

    with s.sidebar.expander("Methodology & Critical Context", expanded=False):
        for heading, bullets in SHARED_METHODOLOGY_SECTIONS:
            render_heading(heading, level=3, visual_level="compact", container=s)
            render_semantic_list(bullets, container=s)
        render_heading(
            "EV Desert Pillars, Hubs & Impact Arcs",
            level=3,
            visual_level="compact",
            container=s,
        )
        render_semantic_list(
            [
                "Default `3D Columns (Balanced, Fastest)` keeps candidate pillars, active DCFC hubs, and top-N impact arcs distinct while preserving 100% of fetched ISO rows in the shortlist table and exports.",
                f"Arcs are filtered for finite non-zero endpoints within {MAX_ARC_SPAN_MILES:.0f} mi and kept non-pickable so mobile taps hit pillars and hubs cleanly.",
            ],
            container=s,
        )

    return SidebarState(
        input_mode=input_mode,
        active_polygon=active_polygon,
        selected_iso_key=selected_iso_key,
        selected_iso_info=selected_iso_info,
        custom_points_json=custom_points_json,
        custom_validation_result=custom_validation_result,
        custom_upload_filename=custom_upload_filename,
        map_center=map_center,
        map_zoom=map_zoom,
        full_iso_mode=full_iso_mode,
        render_mode=render_mode,
        hex_radius_m=hex_radius_m,
        hex_elevation_scale=hex_elevation_scale,
        top_n_arcs=top_n_arcs,
        uncapped_all_points=uncapped_all_points,
        force_arcs=force_arcs,
        layer_focus=layer_focus,
        show_transmission=show_transmission,
        basemap_style=basemap_style,
        visual_mode=visual_mode,
        live_lookup_enabled=live_lookup_enabled,
        j40_filter=j40_filter,
        shortlist_weights=shortlist_weights,
        show_arcs=show_arcs,
        camera_pitch=camera_pitch,
        camera_bearing=camera_bearing,
        selected_networks=tuple(str(n).strip() for n in selected_networks_list if str(n).strip()),
        min_ports=int(min_ports),
    )


def _format_manifest_timestamp(raw_ts: Any) -> str:
    """Format an ISO-8601 or UTC timestamp string concisely for sidebar display."""
    text = str(raw_ts or "").strip()
    if not text:
        return "Unknown"
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")
    except ValueError:
        return text


def _extract_latest_ppi_period(bls_ppi: Any) -> str:
    """Extract the most recent YYYY-MM period across BLS PPI series entries."""
    if not isinstance(bls_ppi, dict):
        return "Unavailable"
    periods = [
        str(entry.get("latest_period") or "").strip()
        for entry in bls_ppi.values()
        if isinstance(entry, dict) and str(entry.get("latest_period") or "").strip()
    ]
    return max(periods) if periods else "Unavailable"


def load_dataset_freshness_summary(
    manifest_path: Path | str | None = None,
    metadata_path: Path | str | None = None,
) -> dict[str, Any]:
    """Safely load data_manifest.json and data/federal_cost_metadata.json for sidebar display.

    Never raises on missing, unreadable, or malformed JSON files.
    """
    m_path = Path(manifest_path) if manifest_path is not None else DEFAULT_DATA_MANIFEST_PATH
    f_path = Path(metadata_path) if metadata_path is not None else DEFAULT_FEDERAL_METADATA_PATH

    summary: dict[str, Any] = {
        "manifest_status": "missing",
        "manifest_health_label": "Unavailable",
        "manifest_generated_at": "Unavailable",
        "manifest_error": None,
        "sources_healthy": 0,
        "sources_checked": 0,
        "sources_waf_blocked": 0,
        "datasets": [],
        "metadata_status": "missing",
        "metadata_generated_at": "Unavailable",
        "qcew_period": "Unavailable",
        "ppi_period": "Unavailable",
        "eia_period": "Unavailable",
        "eia_refresh_status": None,
        "eia_fallback_reason": None,
        "county_count": 0,
        "eia_state_count": 0,
    }

    if m_path.is_file():
        try:
            raw_manifest = json.loads(m_path.read_text(encoding="utf-8"))
            if not isinstance(raw_manifest, dict):
                raise ValueError("Manifest root must be a JSON object")
            datasets_raw = raw_manifest.get("datasets")
            datasets = (
                [d for d in datasets_raw if isinstance(d, dict)]
                if isinstance(datasets_raw, list)
                else []
            )
            checked_raw = raw_manifest.get("sources_checked")
            healthy_raw = raw_manifest.get("sources_healthy")
            checked = (
                int(checked_raw)
                if isinstance(checked_raw, int) and not isinstance(checked_raw, bool)
                else len(datasets)
            )
            healthy = (
                int(healthy_raw)
                if isinstance(healthy_raw, int) and not isinstance(healthy_raw, bool)
                else sum(1 for d in datasets if d.get("status") == "ok")
            )
            waf_blocked = sum(1 for d in datasets if d.get("status") == "waf_blocked")

            gen_raw = raw_manifest.get("generated_at")
            is_stale = False
            if isinstance(gen_raw, str) and gen_raw.strip():
                try:
                    parsed_dt = datetime.fromisoformat(gen_raw.strip().replace("Z", "+00:00"))
                    if parsed_dt.tzinfo is None:
                        parsed_dt = parsed_dt.replace(tzinfo=UTC)
                    age_days = (
                        datetime.now(UTC) - parsed_dt.astimezone(UTC)
                    ).total_seconds() / 86400.0
                    is_stale = age_days > MANIFEST_STALE_DAYS
                except ValueError:
                    is_stale = False

            if checked > 0 and healthy == checked and not is_stale:
                health_label = "Healthy"
                m_status = "ok"
            elif is_stale:
                health_label = "Stale"
                m_status = "stale"
            elif checked > 0 and healthy < checked:
                health_label = "Degraded"
                m_status = "degraded"
            else:
                health_label = "Unknown"
                m_status = "degraded"

            summary.update(
                {
                    "manifest_status": m_status,
                    "manifest_health_label": health_label,
                    "manifest_generated_at": _format_manifest_timestamp(gen_raw),
                    "sources_healthy": healthy,
                    "sources_checked": checked,
                    "sources_waf_blocked": waf_blocked,
                    "datasets": datasets,
                }
            )
        except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
            summary["manifest_status"] = "malformed"
            summary["manifest_health_label"] = "Malformed"
            summary["manifest_error"] = f"Unable to parse data_manifest.json ({type(exc).__name__})"

    if f_path.is_file():
        try:
            raw_meta = json.loads(f_path.read_text(encoding="utf-8"))
            if not isinstance(raw_meta, dict):
                raise ValueError("Metadata root must be a JSON object")
            summary.update(
                {
                    "metadata_status": "ok",
                    "metadata_generated_at": _format_manifest_timestamp(
                        raw_meta.get("generated_at")
                    ),
                    "qcew_period": str(raw_meta.get("qcew_period") or "Unavailable"),
                    "ppi_period": _extract_latest_ppi_period(raw_meta.get("bls_ppi")),
                    "eia_period": str(raw_meta.get("eia_period") or "Unavailable"),
                    "eia_refresh_status": raw_meta.get("eia_refresh_status"),
                    "eia_fallback_reason": raw_meta.get("eia_fallback_reason"),
                    "county_count": int(raw_meta.get("county_count") or 0),
                    "eia_state_count": int(raw_meta.get("eia_state_count") or 0),
                }
            )
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            summary["metadata_status"] = "malformed"

    return summary


def render_sidebar_manifest_freshness(
    st_mod: Any = None,
    *,
    manifest_path: Path | str | None = None,
    metadata_path: Path | str | None = None,
) -> dict[str, Any]:
    """Render dataset freshness and upstream health summary in the sidebar."""
    s = st if st_mod is None else st_mod
    summary = load_dataset_freshness_summary(
        manifest_path=manifest_path,
        metadata_path=metadata_path,
    )

    health_label = summary["manifest_health_label"]
    healthy = summary["sources_healthy"]
    checked = summary["sources_checked"]
    gen_at = summary["manifest_generated_at"]

    if summary["manifest_status"] in {"missing", "malformed"}:
        badge_cls = "fallback-badge"
        headline = f"MANIFEST: {health_label.upper()}"
    elif summary["manifest_status"] == "ok":
        badge_cls = "live-badge"
        headline = f"MANIFEST: {healthy}/{checked} HEALTHY"
    else:
        badge_cls = "fallback-badge"
        headline = f"MANIFEST ({health_label.upper()}): {healthy}/{checked} HEALTHY"

    s.sidebar.markdown(
        f"<span class='{badge_cls}'>{headline}</span>",
        unsafe_allow_html=True,
    )
    s.sidebar.caption(
        f"Manifest checked: {gen_at} · BLS QCEW {summary['qcew_period']} · "
        f"PPI {summary['ppi_period']} · EIA Rates {summary['eia_period']}"
    )

    with s.sidebar.expander("Dataset Freshness & Health", expanded=False):
        if summary["manifest_error"]:
            s.caption(summary["manifest_error"])
        elif summary["manifest_status"] == "missing":
            s.caption("`data_manifest.json` not found in workspace.")
        else:
            waf_note = (
                f" ({summary['sources_waf_blocked']} WAF-blocked)"
                if summary["sources_waf_blocked"] > 0
                else ""
            )
            s.markdown(
                f"**Upstream Manifest ({health_label}):** `{healthy}/{checked}` sources healthy{waf_note}  \n"
                f"**Generated:** `{gen_at}`"
            )
            source_bullets: list[str] = []
            for item in summary["datasets"]:
                src_name = str(item.get("source") or "unknown")
                src_status = str(item.get("status") or "unknown")
                if src_status == "ok":
                    status_tag = "Healthy"
                elif src_status == "waf_blocked":
                    status_tag = "WAF Blocked"
                elif src_status.startswith("skipped"):
                    status_tag = "Degraded / Skipped"
                else:
                    status_tag = "Degraded / Error"
                source_bullets.append(f"`{src_name}`: **{status_tag}** (`{src_status}`)")
            if source_bullets:
                render_semantic_list(source_bullets, container=s)

        s.markdown(
            "**Bundled Federal Benchmarks:**  \n"
            f"- **BLS QCEW:** `{summary['qcew_period']}` ({summary['county_count']:,} counties)  \n"
            f"- **BLS PPI:** `{summary['ppi_period']}`  \n"
            f"- **EIA Commercial Rates:** `{summary['eia_period']}` ({summary['eia_state_count']} states/DC)"
        )
        if summary.get("eia_fallback_reason"):
            s.caption(f"EIA rate fallback note: {summary['eia_fallback_reason']}")

    return summary


TELEMETRY_POLL_INTERVAL_SECONDS: float = 3.0
TELEMETRY_POLL_MAX_SECONDS: float = 15.0
TELEMETRY_POLL_STATE_KEY: str = "_eia_cold_start_poll_state"


def get_pending_telemetry_isos(
    iso_codes: Iterable[str],
    *,
    iso_loads: dict[str, tuple[float, bool, str]] | None = None,
    manager: Any = None,
) -> tuple[str, ...]:
    """Return sorted unique mapped ISO codes that are currently refreshing or in-flight."""
    mgr = get_eia_telemetry_manager() if manager is None else manager
    loads = iso_loads or {}
    pending: list[str] = []
    seen: set[str] = set()
    for raw_code in iso_codes:
        code = str(raw_code or "").strip().upper()
        if not code or is_unmapped_iso(code) or code in seen:
            continue
        seen.add(code)
        in_flight = bool(mgr.is_in_flight(code)) if hasattr(mgr, "is_in_flight") else False
        is_refreshing = False
        if code in loads:
            _load_val, is_live, source = loads[code]
            is_refreshing = (
                infer_telemetry_freshness(is_live, source) == TELEMETRY_FRESHNESS_REFRESHING
            )
        if in_flight or is_refreshing:
            pending.append(code)
    return tuple(sorted(pending))


def evaluate_telemetry_poll_tick(
    pending_isos: tuple[str, ...],
    *,
    session_state: MutableMapping[str, Any],
    manager: Any = None,
    clock: Callable[[], float] = time.monotonic,
    max_duration: float = TELEMETRY_POLL_MAX_SECONDS,
) -> tuple[bool, bool]:
    """Evaluate one cold-start poll tick and return ``(should_rerun_app, should_stop_polling)``."""
    if not pending_isos:
        session_state.pop(TELEMETRY_POLL_STATE_KEY, None)
        return (False, True)

    mgr = get_eia_telemetry_manager() if manager is None else manager
    now = float(clock())
    state = session_state.get(TELEMETRY_POLL_STATE_KEY)
    if not isinstance(state, dict) or state.get("scope") != pending_isos:
        state = {
            "scope": pending_isos,
            "started_at": now,
            "exhausted": False,
            "polls": 0,
        }
        session_state[TELEMETRY_POLL_STATE_KEY] = state

    if state.get("exhausted"):
        return (False, True)

    still_in_flight = [
        code
        for code in pending_isos
        if hasattr(mgr, "is_in_flight") and bool(mgr.is_in_flight(code))
    ]
    elapsed = max(0.0, now - float(state["started_at"]))
    prior_polls = int(state.get("polls", 0))
    state["polls"] = prior_polls + 1

    if not still_in_flight:
        has_completed_probe = any(
            isinstance(mgr.get_diagnostics(code), dict)
            and mgr.get_diagnostics(code).get("last_probe_utc") is not None
            for code in pending_isos
            if hasattr(mgr, "get_diagnostics")
        )
        if prior_polls > 0 or has_completed_probe:
            session_state.pop(TELEMETRY_POLL_STATE_KEY, None)
            return (True, True)
        state["exhausted"] = True
        return (False, True)

    if elapsed >= max(0.0, float(max_duration)):
        state["exhausted"] = True
        return (True, True)

    return (False, False)


def render_telemetry_cold_start_poller(
    active_iso_codes: Iterable[str],
    *,
    iso_loads: dict[str, tuple[float, bool, str]] | None = None,
    st_mod: Any = None,
    manager: Any = None,
    clock: Callable[[], float] = time.monotonic,
    poll_interval: float = TELEMETRY_POLL_INTERVAL_SECONDS,
    max_duration: float = TELEMETRY_POLL_MAX_SECONDS,
) -> bool:
    """Mount a bounded ``@st.fragment(run_every=...)`` poller while active ISOs are refreshing.

    Returns ``True`` when the polling fragment is mounted, ``False`` when no active ISO
    needs polling or when the poll budget has already been exhausted.
    """
    s = st if st_mod is None else st_mod
    mgr = get_eia_telemetry_manager() if manager is None else manager
    session_state = getattr(s, "session_state", None)
    if not isinstance(session_state, MutableMapping):
        return False

    pending_isos = get_pending_telemetry_isos(
        active_iso_codes,
        iso_loads=iso_loads,
        manager=mgr,
    )
    if not pending_isos:
        session_state.pop(TELEMETRY_POLL_STATE_KEY, None)
        return False

    existing_state = session_state.get(TELEMETRY_POLL_STATE_KEY)
    if (
        isinstance(existing_state, dict)
        and existing_state.get("scope") == pending_isos
        and existing_state.get("exhausted")
    ):
        return False

    if not isinstance(existing_state, dict) or existing_state.get("scope") != pending_isos:
        session_state[TELEMETRY_POLL_STATE_KEY] = {
            "scope": pending_isos,
            "started_at": float(clock()),
            "exhausted": False,
            "polls": 0,
        }

    fragment_decorator = getattr(s, "fragment", None)
    if not callable(fragment_decorator):
        return False

    @fragment_decorator(run_every=poll_interval)
    def _cold_start_telemetry_poller() -> None:
        should_rerun, _should_stop = evaluate_telemetry_poll_tick(
            pending_isos,
            session_state=session_state,
            manager=mgr,
            clock=clock,
            max_duration=max_duration,
        )
        if should_rerun:
            try:
                s.rerun(scope="app")
            except TypeError:
                s.rerun()

    _cold_start_telemetry_poller()
    return True


def render_sidebar_telemetry_status(
    primary_iso_code: str,
    primary_load: float,
    primary_is_live: bool,
    primary_load_source: str,
    st_mod: Any = None,
    *,
    primary_freshness: TelemetryFreshness | None = None,
) -> None:
    """Render EIA-930 telemetry freshness badge, manual refresh button, and optional diagnostics."""
    s = st if st_mod is None else st_mod
    freshness = infer_telemetry_freshness(primary_is_live, primary_load_source, primary_freshness)

    if freshness == TELEMETRY_FRESHNESS_LIVE:
        badge_html = (
            f"<span class='live-badge'>LIVE EIA-930 LOAD ({primary_iso_code}): "
            f"{primary_load:.1f}%</span>"
        )
    elif freshness == TELEMETRY_FRESHNESS_STALE:
        badge_html = (
            f"<span class='stale-badge'>STALE CACHE ({primary_iso_code}): "
            f"{primary_load:.1f}%</span>"
        )
    elif freshness == TELEMETRY_FRESHNESS_REFRESHING:
        badge_html = (
            f"<span class='refreshing-badge'>REFRESHING EIA-930 ({primary_iso_code}): "
            f"{primary_load:.1f}%</span>"
        )
    else:
        badge_html = f"<span class='fallback-badge'>FALLBACK LOAD: {primary_load:.1f}%</span>"

    s.sidebar.markdown(badge_html, unsafe_allow_html=True)
    s.sidebar.caption(primary_load_source)

    if (
        s.sidebar.button(
            "Refresh Telemetry",
            key="refresh_eia_cache_btn",
            width="stretch",
        )
        is True
    ):
        _fetch_eia_cached.clear()
        session_state = getattr(s, "session_state", None)
        if isinstance(session_state, MutableMapping):
            session_state.pop(TELEMETRY_POLL_STATE_KEY, None)
        s.rerun()

    show_eia_debug = str(_get_secret("EIA_DEBUG", "false")).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if show_eia_debug:
        with s.sidebar.expander("EIA-930 Diagnostics", expanded=False):
            if s.button(
                "🩺 Run On-Demand Diagnostic Probe",
                key="run_eia_probe_btn",
                width="stretch",
            ):
                probe_res = run_eia_diagnostic_probe(primary_iso_code)
            else:
                probe_res = get_eia_diagnostics(primary_iso_code)
            s.json(probe_res)

    render_sidebar_manifest_freshness(st_mod=s)
