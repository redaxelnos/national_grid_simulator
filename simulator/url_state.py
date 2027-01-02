"""Stateless URL query parameter synchronization, validation, and shareable link helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlencode

import pandas as pd
import streamlit as st

from grid_domain import (
    CONTROL_CUSTOM_BOUNDARY,
    CONTROL_SELECT_REGION,
    CONTROL_UPLOAD_CUSTOM_SITES,
    ISO_FOOTPRINTS,
    VISUAL_MODES,
)
from shortlist_utils import (
    COMPARISON_BASKET_STATE_KEY,
    DEFAULT_WEIGHTS,
    MAX_COMPARISON_SITES,
    lookup_ranked_rows_by_keys,
    lookup_row_with_index_by_key,
    pin_site_to_basket,
)
from simulator.data_access import _safe_float, normalize_text_field

MAX_SHARE_URL_LENGTH = 2000
MAX_SITE_KEY_LENGTH = 250

URL_PARAM_ISO = "iso"
URL_PARAM_VISUAL_MODE = "vm"
URL_PARAM_J40 = "j40"
URL_PARAM_W_EV = "w_ev"
URL_PARAM_W_GRID = "w_gr"
URL_PARAM_W_J40 = "w_j40"
URL_PARAM_FOCUS = "focus"
URL_PARAM_SITE = "site"
URL_PARAM_PINS = "pins"
URL_PARAM_NETWORKS = "net"
URL_PARAM_MIN_PORTS = "min_ports"

MAX_URL_NETWORKS = 20
MAX_URL_NETWORK_LENGTH = 100
MAX_URL_MIN_PORTS = 24

MANAGED_URL_PARAMS: tuple[str, ...] = (
    URL_PARAM_ISO,
    URL_PARAM_VISUAL_MODE,
    URL_PARAM_J40,
    URL_PARAM_W_EV,
    URL_PARAM_W_GRID,
    URL_PARAM_W_J40,
    URL_PARAM_FOCUS,
    URL_PARAM_SITE,
    URL_PARAM_PINS,
    URL_PARAM_NETWORKS,
    URL_PARAM_MIN_PORTS,
)

URL_HYDRATED_STATE_KEY = "_url_query_params_hydrated"
URL_WARNINGS_STATE_KEY = "url_sync_warnings"
PENDING_URL_SITE_STATE_KEY = "_pending_url_site_key"
PENDING_URL_PINS_STATE_KEY = "_pending_url_pin_keys"

_DEFAULT_ISO_KEY = next(iter(ISO_FOOTPRINTS.keys()))
_ISO_KEY_LOOKUP: dict[str, str] = {}
for _iso_key, _iso_meta in ISO_FOOTPRINTS.items():
    _ISO_KEY_LOOKUP[_iso_key.upper()] = _iso_key
    _code = str(_iso_meta.get("code") or "").strip().upper()
    if _code and _code not in _ISO_KEY_LOOKUP:
        _ISO_KEY_LOOKUP[_code] = _iso_key

_VISUAL_MODE_TO_TOKEN: dict[str, str] = {
    VISUAL_MODES[0]: "dist",
    VISUAL_MODES[1]: "stress",
}
_TOKEN_TO_VISUAL_MODE: dict[str, str] = {
    "dist": VISUAL_MODES[0],
    "distance": VISUAL_MODES[0],
    VISUAL_MODES[0].lower(): VISUAL_MODES[0],
    "stress": VISUAL_MODES[1],
    VISUAL_MODES[1].lower(): VISUAL_MODES[1],
}

_TRUE_TOKENS = frozenset({"1", "true", "yes", "on"})
_FALSE_TOKENS = frozenset({"0", "false", "no", "off"})


@dataclass
class ParsedUrlState:
    """Validated state parsed from incoming URL query parameters."""

    iso_key: str = _DEFAULT_ISO_KEY
    iso_explicit: bool = False
    visual_mode: str = VISUAL_MODES[0]
    visual_mode_explicit: bool = False
    j40_filter: bool = False
    j40_explicit: bool = False
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    weights_explicit: set[str] = field(default_factory=set)
    focus_point: tuple[float, float] | None = None
    selected_site_key: str | None = None
    pinned_site_keys: list[str] = field(default_factory=list)
    selected_networks: list[str] = field(default_factory=list)
    networks_explicit: bool = False
    min_ports: int = 0
    min_ports_explicit: bool = False
    warnings: list[str] = field(default_factory=list)


def _extract_single_param(raw_params: Mapping[str, Any], key: str) -> str | None:
    """Extract a single stripped string parameter from st.query_params or a plain dict."""
    if key not in raw_params:
        return None
    raw_val = raw_params[key]
    if isinstance(raw_val, (list, tuple)):
        if not raw_val:
            return None
        raw_val = raw_val[0]
    if raw_val is None:
        return None
    text = str(raw_val).strip()
    return text if text else None


def _extract_semicolon_list(raw_params: Mapping[str, Any], key: str) -> list[str]:
    """Extract raw tokens from a semicolon-delimited or multi-value query parameter."""
    if key not in raw_params:
        return []
    raw_val = raw_params.get_all(key) if hasattr(raw_params, "get_all") else raw_params[key]
    chunks: list[str] = []
    if isinstance(raw_val, str):
        chunks = [raw_val]
    elif isinstance(raw_val, Sequence):
        chunks = [str(item) for item in raw_val if item is not None]
    else:
        chunks = [str(raw_val)]

    tokens: list[str] = []
    for chunk in chunks:
        for part in chunk.split(";"):
            cleaned = part.strip()
            if cleaned:
                tokens.append(cleaned)
    return tokens


def _extract_pin_list(raw_params: Mapping[str, Any]) -> list[str]:
    """Extract raw pin key tokens from ``pins`` (semicolon-delimited or multi-value)."""
    return _extract_semicolon_list(raw_params, URL_PARAM_PINS)


def _is_valid_site_key(key: str) -> bool:
    """Validate deterministic site key structure ``title|lat|lon``."""
    if not key or len(key) > MAX_SITE_KEY_LENGTH:
        return False
    parts = key.split("|")
    if len(parts) != 3:
        return False
    title, lat_str, lon_str = parts
    if not title.strip():
        return False
    try:
        lat = float(lat_str)
        lon = float(lon_str)
    except ValueError:
        return False
    return (
        math.isfinite(lat)
        and math.isfinite(lon)
        and -90.0 <= lat <= 90.0
        and -180.0 <= lon <= 180.0
    )


def parse_url_query_params(raw_params: Mapping[str, Any] | None) -> ParsedUrlState:
    """Validate incoming URL query parameters and fall back safely to defaults with warnings."""
    parsed = ParsedUrlState()
    if not raw_params:
        return parsed

    # 1. Regional balancing authority (iso)
    raw_iso = _extract_single_param(raw_params, URL_PARAM_ISO)
    if raw_iso is not None:
        resolved_iso = _ISO_KEY_LOOKUP.get(raw_iso.upper())
        if resolved_iso is not None:
            parsed.iso_key = resolved_iso
            parsed.iso_explicit = True
        else:
            parsed.warnings.append(
                f"Unknown region parameter `iso={raw_iso}` ignored; using default ({_DEFAULT_ISO_KEY})."
            )

    # 2. Visual mode (vm)
    raw_vm = _extract_single_param(raw_params, URL_PARAM_VISUAL_MODE)
    if raw_vm is not None:
        resolved_vm = _TOKEN_TO_VISUAL_MODE.get(raw_vm.lower())
        if resolved_vm is not None:
            parsed.visual_mode = resolved_vm
            parsed.visual_mode_explicit = True
        else:
            parsed.warnings.append(
                f"Invalid visual mode `vm={raw_vm}` ignored; using default ({VISUAL_MODES[0]})."
            )

    # 3. Justice40 filter (j40)
    raw_j40 = _extract_single_param(raw_params, URL_PARAM_J40)
    if raw_j40 is not None:
        lower_j40 = raw_j40.lower()
        if lower_j40 in _TRUE_TOKENS:
            parsed.j40_filter = True
            parsed.j40_explicit = True
        elif lower_j40 in _FALSE_TOKENS:
            parsed.j40_filter = False
            parsed.j40_explicit = True
        else:
            parsed.warnings.append(
                f"Invalid Justice40 filter `j40={raw_j40}` ignored; using default (off)."
            )

    # 4. Suitability weights (w_ev, w_gr, w_j40)
    weight_specs: tuple[tuple[str, str], ...] = (
        (URL_PARAM_W_EV, "ev_desert"),
        (URL_PARAM_W_GRID, "grid_proximity"),
        (URL_PARAM_W_J40, "justice40"),
    )
    for param_name, weight_key in weight_specs:
        raw_weight = _extract_single_param(raw_params, param_name)
        if raw_weight is None:
            continue
        try:
            num = float(raw_weight)
        except ValueError:
            parsed.warnings.append(
                f"Malformed weight `{param_name}={raw_weight}` ignored; using default "
                f"({int(DEFAULT_WEIGHTS[weight_key])})."
            )
            continue
        if not math.isfinite(num) or num < 0.0 or num > 100.0:
            parsed.warnings.append(
                f"Out-of-range weight `{param_name}={raw_weight}` (expected 0-100) ignored; "
                f"using default ({int(DEFAULT_WEIGHTS[weight_key])})."
            )
            continue
        parsed.weights[weight_key] = float(round(num))
        parsed.weights_explicit.add(weight_key)

    # 5. Focus coordinates (focus=lat,lon)
    raw_focus = _extract_single_param(raw_params, URL_PARAM_FOCUS)
    if raw_focus is not None:
        coords = raw_focus.split(",")
        if len(coords) != 2:
            parsed.warnings.append(
                f"Malformed focus coordinates `focus={raw_focus}` ignored (expected `lat,lon`)."
            )
        else:
            try:
                lat = float(coords[0].strip())
                lon = float(coords[1].strip())
            except ValueError:
                parsed.warnings.append(
                    f"Non-numeric focus coordinates `focus={raw_focus}` ignored."
                )
            else:
                if (
                    math.isfinite(lat)
                    and math.isfinite(lon)
                    and -90.0 <= lat <= 90.0
                    and -180.0 <= lon <= 180.0
                ):
                    parsed.focus_point = (round(lat, 5), round(lon, 5))
                else:
                    parsed.warnings.append(
                        f"Out-of-range focus coordinates `focus={raw_focus}` ignored."
                    )

    # 6. Selected site key (site)
    raw_site = _extract_single_param(raw_params, URL_PARAM_SITE)
    if raw_site is not None:
        if _is_valid_site_key(raw_site):
            parsed.selected_site_key = raw_site
        else:
            parsed.warnings.append(
                "Malformed selected site parameter `site` ignored; no site pre-selected."
            )

    # 7. Pinned finalist keys (pins, max 5)
    raw_pins = _extract_pin_list(raw_params)
    if raw_pins:
        deduped_pins: list[str] = []
        invalid_count = 0
        for token in raw_pins:
            if not _is_valid_site_key(token):
                invalid_count += 1
                continue
            if token not in deduped_pins:
                deduped_pins.append(token)
        if invalid_count > 0:
            parsed.warnings.append(
                f"Ignored {invalid_count} malformed pinned finalist key(s) in URL."
            )
        if len(deduped_pins) > MAX_COMPARISON_SITES:
            parsed.warnings.append(
                f"URL contained {len(deduped_pins)} pinned finalists; loaded the first "
                f"{MAX_COMPARISON_SITES}."
            )
            deduped_pins = deduped_pins[:MAX_COMPARISON_SITES]
        parsed.pinned_site_keys = deduped_pins

    # 8. Competition filter: EV networks (net)
    raw_networks = _extract_semicolon_list(raw_params, URL_PARAM_NETWORKS)
    if raw_networks:
        deduped_nets: list[str] = []
        seen_nets: set[str] = set()
        for token in raw_networks:
            if len(token) > MAX_URL_NETWORK_LENGTH:
                parsed.warnings.append("Ignored overly long EV network filter value in URL.")
                continue
            key = token.lower()
            if key not in seen_nets:
                seen_nets.add(key)
                deduped_nets.append(token)
        if len(deduped_nets) > MAX_URL_NETWORKS:
            parsed.warnings.append(
                f"URL contained {len(deduped_nets)} EV networks; loaded the first {MAX_URL_NETWORKS}."
            )
            deduped_nets = deduped_nets[:MAX_URL_NETWORKS]
        if deduped_nets:
            parsed.selected_networks = deduped_nets
            parsed.networks_explicit = True

    # 9. Competition filter: minimum fast-charging ports (min_ports)
    raw_min_ports = _extract_single_param(raw_params, URL_PARAM_MIN_PORTS)
    if raw_min_ports is not None:
        try:
            mp_val = float(raw_min_ports)
        except ValueError:
            parsed.warnings.append(
                f"Malformed minimum ports `min_ports={raw_min_ports}` ignored; using default (0)."
            )
        else:
            if not math.isfinite(mp_val) or mp_val < 0 or mp_val > MAX_URL_MIN_PORTS:
                parsed.warnings.append(
                    f"Out-of-range minimum ports `min_ports={raw_min_ports}` "
                    f"(expected 0-{MAX_URL_MIN_PORTS}) ignored; using default (0)."
                )
            else:
                parsed.min_ports = round(mp_val)
                parsed.min_ports_explicit = True

    return parsed


def build_share_query_params(
    *,
    iso_key: str | None,
    visual_mode: str,
    j40_filter: bool,
    weights: Mapping[str, float],
    focus_point: tuple[float, float] | None = None,
    selected_site_key: str | None = None,
    pinned_site_keys: Sequence[str] | None = None,
    selected_networks: Sequence[str] | None = None,
    min_ports: int = 0,
    include_iso: bool = True,
) -> dict[str, str]:
    """Serialize active analysis controls into compact URL query parameters."""
    params: dict[str, str] = {}

    if include_iso and iso_key and iso_key in ISO_FOOTPRINTS:
        params[URL_PARAM_ISO] = iso_key

    vm_token = _VISUAL_MODE_TO_TOKEN.get(visual_mode, "dist")
    params[URL_PARAM_VISUAL_MODE] = vm_token
    params[URL_PARAM_J40] = "1" if j40_filter else "0"

    params[URL_PARAM_W_EV] = str(
        round(_safe_float(weights.get("ev_desert"), DEFAULT_WEIGHTS["ev_desert"]))
    )
    params[URL_PARAM_W_GRID] = str(
        round(_safe_float(weights.get("grid_proximity"), DEFAULT_WEIGHTS["grid_proximity"]))
    )
    params[URL_PARAM_W_J40] = str(
        round(_safe_float(weights.get("justice40"), DEFAULT_WEIGHTS["justice40"]))
    )

    if focus_point is not None and len(focus_point) == 2:
        try:
            f_lat = float(focus_point[0])
            f_lon = float(focus_point[1])
            if (
                math.isfinite(f_lat)
                and math.isfinite(f_lon)
                and -90.0 <= f_lat <= 90.0
                and -180.0 <= f_lon <= 180.0
            ):
                params[URL_PARAM_FOCUS] = f"{f_lat:.5f},{f_lon:.5f}"
        except (TypeError, ValueError):
            pass

    if selected_site_key and _is_valid_site_key(selected_site_key):
        params[URL_PARAM_SITE] = selected_site_key

    if pinned_site_keys:
        clean_pins: list[str] = []
        for pin in pinned_site_keys:
            if _is_valid_site_key(pin) and pin not in clean_pins:
                clean_pins.append(pin)
            if len(clean_pins) >= MAX_COMPARISON_SITES:
                break
        if clean_pins:
            params[URL_PARAM_PINS] = ";".join(clean_pins)

    if selected_networks:
        clean_nets: list[str] = []
        seen_nets: set[str] = set()
        for net in selected_networks:
            text = str(net or "").strip()
            if not text or len(text) > MAX_URL_NETWORK_LENGTH:
                continue
            key = text.lower()
            if key not in seen_nets:
                seen_nets.add(key)
                clean_nets.append(text)
            if len(clean_nets) >= MAX_URL_NETWORKS:
                break
        if clean_nets:
            params[URL_PARAM_NETWORKS] = ";".join(clean_nets)

    safe_min_ports = max(0, min(MAX_URL_MIN_PORTS, round(_safe_float(min_ports, 0.0))))
    if safe_min_ports > 0:
        params[URL_PARAM_MIN_PORTS] = str(safe_min_ports)

    return _enforce_url_length_budget(params)


def _enforce_url_length_budget(
    params: dict[str, str],
    *,
    base_url: str = "",
    max_length: int = MAX_SHARE_URL_LENGTH,
) -> dict[str, str]:
    """Ensure encoded URL stays strictly under ``max_length`` characters."""
    trimmed = dict(params)

    def _encoded_len(p: Mapping[str, str]) -> int:
        query = urlencode(p)
        prefix = f"{base_url}?" if base_url else "?"
        return len(prefix) + len(query) if query else len(base_url)

    while _encoded_len(trimmed) > max_length and URL_PARAM_PINS in trimmed:
        pins = [p for p in trimmed[URL_PARAM_PINS].split(";") if p]
        if len(pins) <= 1:
            trimmed.pop(URL_PARAM_PINS, None)
        else:
            trimmed[URL_PARAM_PINS] = ";".join(pins[:-1])

    if _encoded_len(trimmed) > max_length and URL_PARAM_SITE in trimmed:
        trimmed.pop(URL_PARAM_SITE, None)

    return trimmed


def build_share_url(
    params: Mapping[str, str],
    *,
    base_url: str = "",
    max_length: int = MAX_SHARE_URL_LENGTH,
) -> str:
    """Encode query parameters into a shareable URL string under ``max_length`` chars."""
    bounded = _enforce_url_length_budget(dict(params), base_url=base_url, max_length=max_length)
    query = urlencode(bounded)
    if not query:
        return base_url
    clean_base = base_url.rstrip("?")
    return f"{clean_base}?{query}" if clean_base else f"?{query}"


def hydrate_session_from_query_params(
    query_params: Mapping[str, Any] | None,
    session_state: MutableMapping[str, Any],
) -> ParsedUrlState | None:
    """Hydrate Streamlit session_state from URL query parameters once on initial session load."""
    if session_state.get(URL_HYDRATED_STATE_KEY):
        return None
    session_state[URL_HYDRATED_STATE_KEY] = True

    if not query_params:
        session_state[URL_WARNINGS_STATE_KEY] = []
        return None

    has_managed = any(k in query_params for k in MANAGED_URL_PARAMS)
    if not has_managed:
        session_state[URL_WARNINGS_STATE_KEY] = []
        return None

    parsed = parse_url_query_params(query_params)
    if parsed.iso_explicit:
        session_state["selection_mode_radio"] = CONTROL_SELECT_REGION
        session_state["selected_iso_key"] = parsed.iso_key
    if parsed.visual_mode_explicit:
        session_state["visual_engine_mode"] = parsed.visual_mode
    if parsed.j40_explicit:
        session_state["j40_filter"] = parsed.j40_filter
    if "ev_desert" in parsed.weights_explicit:
        session_state["weight_ev_desert"] = round(parsed.weights["ev_desert"])
    if "grid_proximity" in parsed.weights_explicit:
        session_state["weight_grid_proximity"] = round(parsed.weights["grid_proximity"])
    if "justice40" in parsed.weights_explicit:
        session_state["weight_justice40"] = round(parsed.weights["justice40"])
    if parsed.focus_point is not None:
        session_state["lod_focus_point"] = parsed.focus_point
    if parsed.selected_site_key is not None:
        session_state[PENDING_URL_SITE_STATE_KEY] = parsed.selected_site_key
    if parsed.pinned_site_keys:
        session_state[PENDING_URL_PINS_STATE_KEY] = list(parsed.pinned_site_keys)
    if parsed.networks_explicit:
        session_state["competition_ev_networks"] = list(parsed.selected_networks)
    if parsed.min_ports_explicit:
        session_state["competition_min_ports"] = int(parsed.min_ports)

    session_state[URL_WARNINGS_STATE_KEY] = list(parsed.warnings)
    return parsed


def _first_present(primary: Any, secondary: Any) -> Any:
    """Return ``primary`` when non-empty and non-NA, otherwise ``secondary``."""
    if primary is None or primary == "":
        return secondary
    try:
        if pd.isna(primary):
            return secondary
    except TypeError:
        pass
    try:
        return primary if primary else secondary
    except TypeError:
        return secondary


def resolve_pending_url_selections(
    session_state: MutableMapping[str, Any],
    ranked_df: pd.DataFrame | None,
    chargers_df: pd.DataFrame | None,
) -> list[str]:
    """Resolve pending URL ``site`` and ``pins`` keys against loaded regional DataFrames."""
    warnings: list[str] = []

    pending_pins = session_state.pop(PENDING_URL_PINS_STATE_KEY, None)
    if pending_pins:
        candidate_lookup = lookup_ranked_rows_by_keys(ranked_df, pending_pins, keep="last")

        basket = list(session_state.get(COMPARISON_BASKET_STATE_KEY, []))
        missing_pins = 0
        for pin_key in pending_pins:
            matched = candidate_lookup.get(pin_key)
            if matched is None:
                missing_pins += 1
                continue
            basket, _status, _warn = pin_site_to_basket(
                basket, matched, max_sites=MAX_COMPARISON_SITES
            )
        session_state[COMPARISON_BASKET_STATE_KEY] = basket
        if missing_pins > 0:
            warnings.append(
                f"{missing_pins} pinned finalist(s) from the shared URL were not found in the active region."
            )

    pending_site = session_state.pop(PENDING_URL_SITE_STATE_KEY, None)
    if pending_site:
        matched_catalog_id: str | None = None
        matched_candidate = lookup_row_with_index_by_key(ranked_df, pending_site)
        if matched_candidate is not None:
            idx, row_dict = matched_candidate
            s_title = normalize_text_field(
                _first_present(row_dict.get("site_title"), row_dict.get("site_name")),
                f"Candidate Site #{idx}",
            )
            s_lat = _safe_float(row_dict.get("source_lat"), 0.0)
            s_lon = _safe_float(row_dict.get("source_lon"), 0.0)
            matched_catalog_id = f"candidate:{s_title}:{s_lat:.5f}:{s_lon:.5f}"

        if matched_catalog_id is None:
            matched_charger = lookup_row_with_index_by_key(chargers_df, pending_site)
            if matched_charger is not None:
                idx, row_dict = matched_charger
                c_title = normalize_text_field(
                    _first_present(row_dict.get("site_title"), row_dict.get("station_name")),
                    f"Active Hub #{idx}",
                )
                c_lat = _safe_float(row_dict.get("lat"), 0.0)
                c_lon = _safe_float(row_dict.get("lon"), 0.0)
                matched_catalog_id = f"charger:{c_title}:{c_lat:.5f}:{c_lon:.5f}"

        if matched_catalog_id is not None:
            session_state["nat_keyboard_site_selector"] = matched_catalog_id
            session_state["national_site_selected_id"] = matched_catalog_id
            session_state["national_site_source"] = "selector"
        else:
            warnings.append(
                "Selected site from the shared URL was not found in the active region; showing regional overview."
            )

    if warnings:
        existing = list(session_state.get(URL_WARNINGS_STATE_KEY, []))
        existing.extend(warnings)
        session_state[URL_WARNINGS_STATE_KEY] = existing
    return warnings


def sync_state_to_query_params(
    query_params: MutableMapping[str, Any] | None,
    params: Mapping[str, str],
) -> None:
    """Update Streamlit ``st.query_params`` in-place for managed keys without redundant writes."""
    if query_params is None:
        return

    current_managed = {
        key: _extract_single_param(query_params, key)
        for key in MANAGED_URL_PARAMS
        if key in query_params
    }
    target = {k: str(v) for k, v in params.items() if k in MANAGED_URL_PARAMS}
    if current_managed == target:
        return

    for key in MANAGED_URL_PARAMS:
        if key in target:
            if current_managed.get(key) != target[key]:
                query_params[key] = target[key]
        elif key in query_params:
            del query_params[key]


def render_share_link_control(
    params: Mapping[str, str],
    *,
    input_mode: str,
    st_mod: Any = None,
) -> str:
    """Render a keyboard-accessible Copy Shareable Link control in the main workflow."""
    s = st if st_mod is None else st_mod
    share_url = build_share_url(params)
    is_custom_boundary = input_mode == CONTROL_CUSTOM_BOUNDARY
    is_custom_upload = input_mode == CONTROL_UPLOAD_CUSTOM_SITES

    popover_fn = getattr(s, "popover", None)
    container = (
        popover_fn("🔗 Copy Shareable Link", width="stretch")
        if callable(popover_fn)
        else s.expander("🔗 Copy Shareable Link", expanded=False)
    )
    with container:
        s.markdown("**Shareable Analysis Link** *(append to this app's URL)*")
        code_fn = getattr(s, "code", None)
        if callable(code_fn):
            code_fn(share_url, language=None)
        else:
            s.markdown(f"`{share_url}`")

        if is_custom_boundary or is_custom_upload:
            s.warning(
                "Custom drawn polygons and uploaded CSV/GeoJSON files cannot fit in a URL and are "
                "excluded from this link. Active suitability weights, Justice40 filter, and visual "
                "mode are still included."
            )
        else:
            s.caption(
                f"Includes regional scope, visual mode, Justice40 filter, suitability weights, "
                f"focus coordinates, selected site, and pinned finalists ({len(share_url):,} / "
                f"{MAX_SHARE_URL_LENGTH:,} chars)."
            )

    return share_url
