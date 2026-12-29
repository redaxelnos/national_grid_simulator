"""Site Due Diligence Dossier catalog, keyboard selector, and accessible companion table."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd
import streamlit as st

from a11y_helpers import render_accessible_table, render_heading
from grid_domain import render_site_dossier
from simulator.data_access import (
    HAS_TRACT_LOOKUP,
    _safe_float,
    format_30c_status,
    format_j40_status,
    normalize_text_field,
    verify_site_tract,
)
from simulator.map_rendering import clear_focus_state

try:
    import a11y_controls as _a11y_controls
except ImportError:
    _a11y_controls = None


def build_site_catalog(
    ranked_df: pd.DataFrame,
    chargers_df: pd.DataFrame,
) -> tuple[
    dict[str, tuple[dict[str, Any], str]],
    dict[str, str],
    dict[str, tuple[float, float]],
]:
    """Build a unified catalog of candidate sites and active EV hubs for keyboard selection."""
    site_catalog: dict[str, tuple[dict[str, Any], str]] = {}
    site_labels: dict[str, str] = {}
    site_centers: dict[str, tuple[float, float]] = {}

    if not ranked_df.empty:
        for idx, row in ranked_df.iterrows():
            row_dict = row.to_dict()
            s_title = normalize_text_field(
                row_dict.get("site_title") or row_dict.get("site_name"),
                f"Candidate Site #{idx}",
            )
            s_lat = _safe_float(row_dict.get("source_lat"), 0.0)
            s_lon = _safe_float(row_dict.get("source_lon"), 0.0)
            status_txt = normalize_text_field(row_dict.get("status"), "Candidate")
            site_id = f"candidate:{s_title}:{s_lat:.5f}:{s_lon:.5f}"
            if site_id not in site_catalog:
                site_catalog[site_id] = (row_dict, "candidate")
                site_labels[site_id] = f"{s_title} — {status_txt}"
                site_centers[site_id] = (s_lat, s_lon)

    if not chargers_df.empty:
        for idx, row in chargers_df.iterrows():
            row_dict = row.to_dict()
            c_title = normalize_text_field(
                row_dict.get("site_title") or row_dict.get("station_name"),
                f"Active Hub #{idx}",
            )
            c_lat = _safe_float(row_dict.get("lat"), 0.0)
            c_lon = _safe_float(row_dict.get("lon"), 0.0)
            net_txt = normalize_text_field(row_dict.get("ev_network"), "Unspecified Network")
            ports_txt = normalize_text_field(row_dict.get("ports_display"), "Active Hub")
            site_id = f"charger:{c_title}:{c_lat:.5f}:{c_lon:.5f}"
            if site_id not in site_catalog:
                site_catalog[site_id] = (row_dict, "charger")
                site_labels[site_id] = f"{c_title} — {net_txt} ({ports_txt})"
                site_centers[site_id] = (c_lat, c_lon)

    return site_catalog, site_labels, site_centers


def render_accessible_candidates_table(ranked_df: pd.DataFrame) -> None:
    """Render an accessible semantic HTML companion table for screen readers."""
    if ranked_df.empty:
        return
    with st.expander("♿ Accessible Site Summary Table (Screen-Reader View)", expanded=False):
        render_accessible_table(
            ranked_df,
            caption="National Candidate Sites",
            columns=["site_title", "status", "insight"],
            column_labels={
                "site_title": "Site Name",
                "status": "Classification",
                "insight": "Executive Insight",
            },
            key_prefix="national_a11y_candidates",
        )


def render_dossier_section(
    *,
    selected_site: dict[str, Any] | None,
    site_type: str | None,
    table_selection: Any,
    ranked_df: pd.DataFrame,
    chargers_df: pd.DataFrame,
    focus_point: tuple[float, float] | None,
    centroid: Any,
    dynamic_zoom: float,
    tract_table_available: bool,
    live_lookup_enabled: bool,
    summary_iso_loads: dict[str, tuple[float, bool, str]],
    load_fetcher: Callable[[str], tuple[float, bool, str]],
    st_mod: Any = None,
) -> None:
    """Render the Site Due Diligence Dossier and synchronized keyboard selector."""
    s = st if st_mod is None else st_mod
    s.markdown("---")
    dossier_title_col, dossier_selector_col = s.columns([1.4, 2.0])
    with dossier_title_col:
        render_heading("Site Due Diligence Dossier", level=2, visual_level=3, emoji="📋")

    site_catalog, site_labels, site_centers = build_site_catalog(ranked_df, chargers_df)

    if selected_site is None and table_selection and getattr(table_selection, "selection", None):
        rows = table_selection.selection.get("rows", [])
        if rows and 0 <= rows[0] < len(ranked_df):
            selected_site = ranked_df.iloc[rows[0]].to_dict()
            site_type = "candidate"

    pointer_selected_id: str | None = None
    if selected_site is not None and site_type in {"candidate", "charger"}:
        p_title = normalize_text_field(
            selected_site.get("site_title")
            or selected_site.get("site_name")
            or selected_site.get("station_name"),
            "",
        )
        p_lat = _safe_float(selected_site.get("source_lat", selected_site.get("lat")), 0.0)
        p_lon = _safe_float(selected_site.get("source_lon", selected_site.get("lon")), 0.0)
        candidate_id = f"{site_type}:{p_title}:{p_lat:.5f}:{p_lon:.5f}"
        if candidate_id in site_catalog:
            pointer_selected_id = candidate_id

    sync_map_fn = getattr(_a11y_controls, "sync_selection_from_map", None)
    synced_select_fn = getattr(_a11y_controls, "render_synced_selectbox", None)
    focus_map_fn = getattr(_a11y_controls, "focus_map_on", None)

    if callable(sync_map_fn) and site_catalog:
        sync_map_fn(
            state_prefix="national_site",
            selector_key="nat_keyboard_site_selector",
            map_selected_id=pointer_selected_id,
            valid_ids=site_catalog.keys(),
        )

    keyboard_selected_id: str | None = None
    with dossier_selector_col:
        if callable(synced_select_fn) and site_catalog:
            keyboard_selected_id = synced_select_fn(
                label="Site Selector (Keyboard & Screen Reader Alternative)",
                options=list(site_catalog.keys()),
                format_func=lambda sid: site_labels.get(sid, str(sid)),
                state_prefix="national_site",
                selector_key="nat_keyboard_site_selector",
                placeholder="Select a candidate site or active EV hub...",
                help_text="Keyboard-accessible alternative to clicking 3D map markers.",
                center_lookup=site_centers,
                map_key_prefix="national_map_view",
                focus_min_zoom=10.5,
            )

    if selected_site is None and keyboard_selected_id and keyboard_selected_id in site_catalog:
        selected_site, site_type = site_catalog[keyboard_selected_id]
    elif (
        s.session_state.get("national_site_source") == "selector"
        and keyboard_selected_id
        and keyboard_selected_id in site_catalog
        and pointer_selected_id != keyboard_selected_id
    ):
        selected_site, site_type = site_catalog[keyboard_selected_id]

    def _on_dossier_zoom(target_lat: float, target_lon: float) -> None:
        if callable(focus_map_fn):
            focus_map_fn("national_map_view", target_lat, target_lon, min_zoom=10.5)

    def _on_dossier_reset() -> None:
        clear_focus_state(s.session_state)
        s.session_state["national_map_view_lat"] = float(centroid.y)
        s.session_state["national_map_view_lon"] = float(centroid.x)
        s.session_state["national_map_view_zoom"] = float(dynamic_zoom)

    render_heading("Selected Site Briefing & Financial Model", level=3, visual_level=4)
    render_heading("Interconnection & Credit Summary", level=4, visual_level="compact")

    render_site_dossier(
        selected_site=selected_site,
        site_type=site_type,
        focus_point=focus_point,
        tract_table_available=tract_table_available,
        live_lookup_enabled=live_lookup_enabled,
        verify_tract_fn=verify_site_tract if HAS_TRACT_LOOKUP else None,
        format_j40_fn=format_j40_status if HAS_TRACT_LOOKUP else None,
        format_30c_fn=format_30c_status if HAS_TRACT_LOOKUP else None,
        iso_loads=summary_iso_loads,
        load_fetcher=load_fetcher,
        ranked_df=ranked_df,
        on_zoom_to_point=_on_dossier_zoom,
        on_reset_view=_on_dossier_reset,
    )
