"""Compatibility shim delegating ``a11y_controls`` to ``ev_grid_shared.a11y_controls``
while enforcing centralized ``spatial_validation`` guardrails on custom boundaries.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, KeysView, Mapping, Sequence
from collections.abc import Set as AbstractSet
from typing import Any

from ev_grid_shared import a11y_controls as _impl
from shapely.geometry import box

from a11y_helpers import (
    RENDER_ALERT_CHANNEL,
    SHORTLIST_STATUS_CHANNEL,
    announce_live_channel,
    queue_channel_announcement,
    render_viz_summary,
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

st = _impl.st


def _reject_non_finite_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant '{token}' is not allowed.")


def build_bounding_box_polygon(
    north: float,
    south: float,
    east: float,
    west: float,
) -> tuple[Any | None, str | None]:
    """Validate latitude/longitude bounds and build a Shapely bounding-box polygon."""
    if any(isinstance(val, bool) for val in (north, south, east, west)):
        return None, "All bounding-box coordinates must be valid numbers."
    try:
        n = float(north)
        s = float(south)
        e = float(east)
        w = float(west)
    except (TypeError, ValueError):
        return None, "All bounding-box coordinates must be valid numbers."

    if not all(math.isfinite(val) for val in (n, s, e, w)):
        return None, "All bounding-box coordinates must be finite numbers."
    if not (-90.0 <= s <= 90.0 and -90.0 <= n <= 90.0):
        return None, "Latitude values must be between -90.0 and 90.0."
    if not (-180.0 <= w <= 180.0 and -180.0 <= e <= 180.0):
        return None, "Longitude values must be between -180.0 and 180.0."
    if s >= n:
        return None, "North Latitude must be greater than South Latitude."
    if w >= e:
        return None, "East Longitude must be greater than West Longitude."

    poly = box(w, s, e, n)
    return validate_custom_polygon(poly.__geo_interface__)


def parse_geojson_polygon(geojson_text: str) -> tuple[Any | None, str | None]:
    """Parse and validate a GeoJSON Polygon/MultiPolygon, Feature, or FeatureCollection."""
    if not isinstance(geojson_text, str) or not geojson_text.strip():
        return None, "GeoJSON input is empty."

    if len(geojson_text.encode("utf-8")) > MAX_GEOJSON_TEXT_BYTES:
        return (
            None,
            f"GeoJSON input exceeds maximum allowed size ({MAX_GEOJSON_TEXT_BYTES // 1024} KiB).",
        )

    try:
        payload = json.loads(geojson_text, parse_constant=_reject_non_finite_json_constant)
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON syntax: {exc.msg}."
    except ValueError as exc:
        return None, f"Invalid GeoJSON payload: {exc}"

    if not isinstance(payload, dict):
        return None, "GeoJSON must be a JSON object."

    geom_obj = payload
    geo_type = payload.get("type")
    if geo_type == "Feature":
        geom_obj = payload.get("geometry")
    elif geo_type == "FeatureCollection":
        features = payload.get("features") or []
        if not isinstance(features, list) or not features or not isinstance(features[0], dict):
            return None, "GeoJSON FeatureCollection must contain at least one Feature."
        geom_obj = features[0].get("geometry")

    if not isinstance(geom_obj, dict) or geom_obj.get("type") not in {"Polygon", "MultiPolygon"}:
        return None, "GeoJSON geometry must be a Polygon or MultiPolygon."

    return validate_custom_polygon(geom_obj)


def render_coordinate_boundary_form(
    state_key: str = "custom_boundary_geojson",
    source_key: str = "custom_boundary_source",
    map_key_prefix: str | None = None,
    live_channels: Any = None,
) -> Any | None:
    """Render a keyboard-operable coordinate & GeoJSON boundary form.

    Returns the active Shapely polygon stored in session state (or None).
    """
    preset_corridors = _impl.PRESET_CORRIDORS
    defaults = preset_corridors["Pittsburgh / Allegheny Metro (I-79 / I-376)"]
    for coord_name, default_val in defaults.items():
        field_key = f"{state_key}_input_{coord_name}"
        if field_key not in st.session_state:
            st.session_state[field_key] = float(default_val)

    preset_key = f"{state_key}_preset"
    geojson_key = f"{state_key}_geojson_text"
    if geojson_key not in st.session_state:
        st.session_state[geojson_key] = ""

    def _on_preset_change() -> None:
        chosen = st.session_state.get(preset_key)
        bounds = preset_corridors.get(chosen)
        if bounds:
            for coord_name, val in bounds.items():
                st.session_state[f"{state_key}_input_{coord_name}"] = float(val)
            st.session_state[geojson_key] = ""

    with st.expander("Keyboard & Coordinate Boundary Input (No Dragging Required)", expanded=True):
        st.markdown(
            "Select a preset corridor, enter bounding-box coordinates, or paste a GeoJSON Polygon, then activate **Apply Boundary**."
        )
        st.selectbox(
            "Preset Corridor (Optional)",
            options=list(preset_corridors.keys()),
            key=preset_key,
            on_change=_on_preset_change,
            help="Pre-fills the North, South, East, and West coordinates for a major U.S. corridor.",
        )

        c1, c2, c3, c4 = st.columns(4)
        north = c1.number_input(
            "North Latitude",
            min_value=-90.0,
            max_value=90.0,
            step=0.05,
            format="%.4f",
            key=f"{state_key}_input_north",
        )
        south = c2.number_input(
            "South Latitude",
            min_value=-90.0,
            max_value=90.0,
            step=0.05,
            format="%.4f",
            key=f"{state_key}_input_south",
        )
        west = c3.number_input(
            "West Longitude",
            min_value=-180.0,
            max_value=180.0,
            step=0.05,
            format="%.4f",
            key=f"{state_key}_input_west",
        )
        east = c4.number_input(
            "East Longitude",
            min_value=-180.0,
            max_value=180.0,
            step=0.05,
            format="%.4f",
            key=f"{state_key}_input_east",
        )

        geojson_text = st.text_area(
            "Optional GeoJSON Polygon (Overrides Bounding Box when provided)",
            key=geojson_key,
            height=90,
            placeholder='{"type": "Polygon", "coordinates": [[[-80.3, 40.2], [-79.7, 40.2], [-79.7, 40.6], [-80.3, 40.6], [-80.3, 40.2]]]}',
        )

        btn_apply, btn_clear = st.columns([1, 1])
        if btn_apply.button("Apply Boundary", key=f"{state_key}_apply_btn", width="stretch"):
            if geojson_text and geojson_text.strip():
                poly, err = parse_geojson_polygon(geojson_text)
            else:
                poly, err = build_bounding_box_polygon(
                    north=north, south=south, east=east, west=west
                )

            if err:
                st.error(err)
                announce_live_channel(
                    RENDER_ALERT_CHANNEL,
                    f"Boundary validation error: {err}",
                    registry=live_channels,
                    deduplicate=False,
                )
            elif poly is not None:
                st.session_state[state_key] = poly.__geo_interface__
                st.session_state[source_key] = "form"
                if map_key_prefix:
                    centroid = poly.centroid
                    _impl.focus_map_on(map_key_prefix, centroid.y, centroid.x, min_zoom=8.0)
                queue_channel_announcement(
                    SHORTLIST_STATUS_CHANNEL,
                    "Custom coordinate boundary applied.",
                )
                st.rerun()

        if btn_clear.button("Clear Boundary", key=f"{state_key}_clear_btn", width="stretch"):
            st.session_state[state_key] = None
            st.session_state[source_key] = None
            st.session_state[geojson_key] = ""
            queue_channel_announcement(
                SHORTLIST_STATUS_CHANNEL,
                "Custom boundary cleared.",
            )
            st.rerun()

    stored_geojson = st.session_state.get(state_key)
    if stored_geojson:
        geom, err = validate_custom_polygon(stored_geojson)
        if err is None and geom is not None:
            return geom
        return None
    return None


def build_folium_iframe_a11y_script(accessible_name: str) -> str:
    """Build a minimal client-side script that assigns accessible title/aria-label to st_folium iframes."""
    safe_name_json = json.dumps(str(accessible_name))
    return (
        "<script>\n"
        "(function() {\n"
        f"  var label = {safe_name_json};\n"
        "  function patchFoliumIframes() {\n"
        "    try {\n"
        "      var doc = window.parent && window.parent.document;\n"
        "      if (!doc) return;\n"
        "      var iframes = doc.querySelectorAll(\n"
        '        \'iframe[title="streamlit_folium.st_folium"], iframe[data-a11y-folium-map="true"]\'\n'
        "      );\n"
        "      iframes.forEach(function(frame) {\n"
        '        frame.setAttribute("data-a11y-folium-map", "true");\n'
        '        frame.setAttribute("title", label);\n'
        '        frame.setAttribute("aria-label", label);\n'
        "      });\n"
        "    } catch (e) {}\n"
        "  }\n"
        "  patchFoliumIframes();\n"
        "  setTimeout(patchFoliumIframes, 250);\n"
        "})();\n"
        "</script>"
    )


def render_accessible_folium_map(
    folium_map: Any,
    *,
    accessible_name: str = "Interactive 2D Custom Boundary Drawing Map",
    summary_title: str = "2D Custom Boundary Drawing Map Summary",
    summary_text: str = "",
    region_label: str | None = None,
    width: int | str = "100%",
    height: int = 400,
    center: tuple[float, float] | None = None,
    zoom: float | None = None,
    key: str | None = None,
    **kwargs: Any,
) -> Any:
    """Render st_folium with a descriptive iframe accessible name and companion text summary.

    Implements WCAG 2.2 SC 1.1.1 (G95, G74), SC 1.3.1 (ARIA20), and SC 4.1.2 (ARIA14, G108).
    """
    import streamlit_folium

    draw_output = streamlit_folium.st_folium(
        folium_map,
        width=width,
        height=height,
        center=center,
        zoom=zoom,
        key=key,
        **kwargs,
    )
    try:
        import streamlit.components.v1 as components

        if callable(getattr(components, "html", None)):
            components.html(build_folium_iframe_a11y_script(accessible_name), height=0)
    except (ImportError, AttributeError):
        pass

    resolved_summary = summary_text or (
        f"{accessible_name}. Use the Keyboard & Coordinate Boundary Input form above "
        "as a full keyboard alternative to drawing polygons on the map."
    )
    render_viz_summary(
        summary_title,
        resolved_summary,
        region_label=region_label or accessible_name,
    )
    return draw_output


def _as_o1_membership(valid_ids: Iterable[Any]) -> AbstractSet[Any] | Mapping[Any, Any]:
    """Return an O(1) membership container without copying existing sets, mappings, or dict_keys."""
    if isinstance(valid_ids, (AbstractSet, Mapping, KeysView)):
        return valid_ids
    return set(valid_ids)


def sync_selection_from_map(
    state_prefix: str,
    selector_key: str,
    map_selected_id: str | None,
    valid_ids: Iterable[str],
    allow_none: bool = True,
) -> str | None:
    """Synchronize a map selection event into session state without rerun loops.

    Reuses ``valid_ids`` directly when it is already an O(1) container
    (``AbstractSet``, ``Mapping``, or ``dict_keys``) instead of copying into a new ``set``.
    """
    selected_key = f"{state_prefix}_selected_id"
    last_map_key = f"{state_prefix}_last_map_id"
    source_key = f"{state_prefix}_source"

    valid_lookup = _as_o1_membership(valid_ids)
    if selected_key not in st.session_state:
        st.session_state[selected_key] = None
    if last_map_key not in st.session_state:
        st.session_state[last_map_key] = None

    # Only react when the map emits a genuinely new selection event.
    if map_selected_id is not None and map_selected_id != st.session_state[last_map_key]:
        st.session_state[last_map_key] = map_selected_id
        if map_selected_id in valid_lookup:
            st.session_state[selected_key] = map_selected_id
            st.session_state[source_key] = "map"
            st.session_state[selector_key] = map_selected_id

    # If filters removed the currently selected item, clear or preserve safely.
    current_id = st.session_state.get(selected_key)
    if current_id is not None and current_id not in valid_lookup and allow_none:
        st.session_state[selected_key] = None
        st.session_state[selector_key] = None

    return st.session_state.get(selected_key)


def render_synced_selectbox(
    label: str,
    options: Sequence[Any],
    format_func: Callable[[Any], str],
    state_prefix: str,
    selector_key: str,
    placeholder: str = "Choose an option...",
    help_text: str | None = None,
    center_lookup: Mapping[Any, tuple[float, float]] | None = None,
    map_key_prefix: str | None = None,
    focus_min_zoom: float | None = None,
    external_state_key: str | None = None,
    valid_ids: Iterable[Any] | None = None,
) -> Any:
    """Render a searchable st.selectbox synced with map state and optional auto-center.

    Accepts an optional O(1) ``valid_ids`` membership container (set, mapping, or ``dict_keys``)
    for validating ``current_val`` and avoids copying ``list(options)`` when ``options`` is
    already a ``list`` or ``tuple``.
    """
    selected_key = f"{state_prefix}_selected_id"
    source_key = f"{state_prefix}_source"

    membership_lookup: Any = _as_o1_membership(valid_ids) if valid_ids is not None else options
    current_val = (
        st.session_state.get(external_state_key)
        if external_state_key
        else st.session_state.get(selected_key)
    )
    if current_val in membership_lookup:
        st.session_state[selector_key] = current_val
    elif (
        selector_key not in st.session_state
        or st.session_state.get(selector_key) not in membership_lookup
    ):
        st.session_state[selector_key] = None

    def _on_selector_change() -> None:
        new_val = st.session_state.get(selector_key)
        st.session_state[selected_key] = new_val
        st.session_state[source_key] = "selector"
        if external_state_key and new_val is not None:
            st.session_state[external_state_key] = new_val
        if new_val is not None and center_lookup and map_key_prefix and new_val in center_lookup:
            target_lat, target_lon = center_lookup[new_val]
            _impl.focus_map_on(
                key_prefix=map_key_prefix,
                lat=target_lat,
                lon=target_lon,
                min_zoom=focus_min_zoom,
            )

    selectbox_options = options if isinstance(options, (list, tuple)) else list(options)
    selected = st.selectbox(
        label,
        options=selectbox_options,
        index=None,
        format_func=format_func,
        placeholder=placeholder,
        help=help_text,
        key=selector_key,
        on_change=_on_selector_change,
    )
    return selected


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_impl)))
