"""Site Due Diligence Dossier catalog, keyboard selector, and accessible companion table."""

from __future__ import annotations

import html
import math
from collections.abc import Callable, Mapping
from typing import Any

import pandas as pd
import streamlit as st

from a11y_helpers import (
    SHORTLIST_STATUS_CHANNEL,
    queue_channel_announcement,
    render_accessible_table,
    render_heading,
)
from grid_domain import (
    ACTIVE_DOSSIER_ASSUMPTIONS_STATE_KEY,
    render_comparison_brief_html,
    render_site_dossier,
)
from shortlist_utils import (
    COMPARISON_BASKET_STATE_KEY,
    COMPARISON_WARNING_STATE_KEY,
    MAX_COMPARISON_SITES,
    basket_to_dataframe,
    compute_comparison_best_flags,
    enrich_dataframe_with_financials,
    export_shortlist_csv,
    export_shortlist_geojson,
    format_coordinates,
    is_site_pinned,
    make_site_key,
    pin_site_to_basket,
    unpin_site_from_basket,
)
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


def render_accessible_candidates_table(
    ranked_df: pd.DataFrame,
    chargers_df: pd.DataFrame | None = None,
) -> None:
    """Render accessible semantic HTML companion tables for candidate sites and active EV hubs."""
    has_candidates = ranked_df is not None and not ranked_df.empty
    has_chargers = chargers_df is not None and not chargers_df.empty
    if not has_candidates and not has_chargers:
        return

    with st.expander("Accessible Site Summary Table (Screen-Reader View)", expanded=False):
        if has_candidates:
            desired_cols = [
                col
                for col in ("rank", "site_title", "suitability_score", "status", "insight")
                if col in ranked_df.columns
            ]
            render_accessible_table(
                ranked_df,
                caption="National Candidate Sites",
                columns=desired_cols,
                column_labels={
                    "rank": "Rank",
                    "site_title": "Site Name",
                    "suitability_score": "Suitability Score",
                    "status": "Classification",
                    "insight": "Executive Insight",
                },
                key_prefix="national_shortlist_a11y_table",
            )
        if has_chargers and chargers_df is not None:
            charger_cols: list[str] = []
            if "site_title" in chargers_df.columns:
                charger_cols.append("site_title")
            elif "station_name" in chargers_df.columns:
                charger_cols.append("station_name")
            if "ev_network" in chargers_df.columns:
                charger_cols.append("ev_network")
            if "ports_display" in chargers_df.columns:
                charger_cols.append("ports_display")
            elif "ports" in chargers_df.columns:
                charger_cols.append("ports")
            charger_cols.extend(
                extra_col
                for extra_col in ("lat", "lon", "insight")
                if extra_col in chargers_df.columns
            )
            render_accessible_table(
                chargers_df,
                caption="Active EV Charging Hubs",
                columns=charger_cols or None,
                column_labels={
                    "site_title": "Hub Name",
                    "station_name": "Hub Name",
                    "ev_network": "EV Network",
                    "ports_display": "Active Ports",
                    "ports": "Active Ports",
                    "lat": "Latitude",
                    "lon": "Longitude",
                    "insight": "Executive Insight",
                },
                key_prefix="national_chargers_a11y_table",
            )


def _extract_selected_table_rows(selection_obj: Any) -> list[int]:
    """Extract selected row indices from a Streamlit dataframe selection state."""
    if selection_obj is None:
        return []
    selection = (
        selection_obj.get("selection")
        if isinstance(selection_obj, Mapping)
        else getattr(selection_obj, "selection", None)
    )
    if not isinstance(selection, Mapping):
        return []
    raw_rows = selection.get("rows", [])
    rows: list[int] = []
    for item in raw_rows:
        try:
            rows.append(int(item))
        except (TypeError, ValueError):
            continue
    return rows


def _lookup_ranked_site(
    site: Mapping[str, Any],
    ranked_df: pd.DataFrame | None,
) -> dict[str, Any]:
    """Enrich a clicked map candidate site with its current ranked_df metrics if available."""
    base = dict(site)
    if ranked_df is None or ranked_df.empty:
        return base
    target_key = make_site_key(base)
    for record in ranked_df.to_dict(orient="records"):
        if make_site_key(record) == target_key:
            merged = dict(base)
            merged.update(record)
            return merged
    return base


def _format_metric_number(value: Any, decimals: int = 1, suffix: str = "") -> str:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not math.isfinite(num):
        return "N/A"
    return f"{num:.{decimals}f}{suffix}"


def _build_comparison_card_html(
    site: Mapping[str, Any],
    best_flags: Mapping[str, set[str]],
    fallback_rank: int,
) -> str:
    """Build accessible WCAG 2.2 AA HTML for a single pinned finalist comparison card."""
    site_key = make_site_key(site)
    raw_rank = site.get("rank")
    try:
        rank_label = (
            f"#{int(raw_rank)}"
            if raw_rank is not None and pd.notna(raw_rank)
            else f"#{fallback_rank}"
        )
    except (TypeError, ValueError):
        rank_label = f"#{fallback_rank}"

    site_title = html.escape(str(site.get("site_title", "Unknown Site")))
    status_text = html.escape(str(site.get("status", "N/A")))
    j40_text = html.escape(str(site.get("j40_status", "No")))
    nearest_hub = html.escape(normalize_text_field(site.get("nearest_charger"), "Unknown Charger"))
    coords_text = html.escape(
        format_coordinates(
            site.get("source_lat", site.get("lat")),
            site.get("source_lon", site.get("lon")),
        )
    )

    suitability_str = _format_metric_number(site.get("suitability_score"), decimals=1)
    dist_str = _format_metric_number(site.get("dist_miles"), decimals=2, suffix=" mi")
    trans_str = _format_metric_number(site.get("trans_dist_miles"), decimals=2, suffix=" mi")
    stress_str = _format_metric_number(site.get("real_grid_stress"), decimals=1)

    rows: list[tuple[str, str, bool]] = [
        (
            "Suitability Score",
            suitability_str,
            site_key in best_flags.get("suitability_score", set()),
        ),
        ("Classification", status_text, False),
        ("EV Desert / Nearest DCFC", dist_str, site_key in best_flags.get("dist_miles", set())),
        ("Transmission Gap", trans_str, site_key in best_flags.get("trans_dist_miles", set())),
        ("Grid Stress Index", stress_str, site_key in best_flags.get("real_grid_stress", set())),
        ("Justice40 DAC", j40_text, site_key in best_flags.get("is_j40_dac", set())),
        ("Nearest DCFC Hub", nearest_hub, False),
        ("Coordinates", coords_text, False),
    ]

    row_html_parts: list[str] = []
    for label, value, is_best in rows:
        value_cls = (
            "comparison-metric-value comparison-metric-best"
            if is_best
            else "comparison-metric-value"
        )
        best_marker = " ★" if is_best else ""
        row_html_parts.append(
            "<div class='comparison-metric-row'>"
            f"<span class='comparison-metric-label'>{html.escape(label)}</span>"
            f"<span class='{value_cls}'>{value}{best_marker}</span>"
            "</div>"
        )

    return (
        "<div class='comparison-card' role='region' "
        f"aria-label='Comparison card for {site_title}'>"
        "<div class='comparison-card-header'>"
        f"<span class='comparison-rank-badge'>{html.escape(rank_label)}</span>"
        f"<span class='comparison-site-title'>{site_title}</span>"
        "</div>" + "".join(row_html_parts) + "</div>"
    )


def _render_comparison_panel(
    basket: list[dict[str, Any]],
    primary_iso_code: str,
) -> None:
    """Render the Side-by-Side Site Comparison matrix and curated export toolbar."""
    st.markdown("---")
    count = len(basket)
    basket_df = basket_to_dataframe(basket)
    best_flags = compute_comparison_best_flags(basket)
    active_assumptions = st.session_state.get(ACTIVE_DOSSIER_ASSUMPTIONS_STATE_KEY)

    def _build_cmp_csv_payload() -> bytes:
        if basket_df.empty:
            return b""
        enriched = enrich_dataframe_with_financials(basket_df, assumptions=active_assumptions)
        return export_shortlist_csv(enriched)

    def _build_cmp_geojson_payload() -> bytes:
        if basket_df.empty:
            return b'{"type":"FeatureCollection","features":[]}'
        enriched = enrich_dataframe_with_financials(basket_df, assumptions=active_assumptions)
        return export_shortlist_geojson(enriched)

    def _build_cmp_html_brief_payload() -> bytes:
        if not basket:
            return b""
        return render_comparison_brief_html(
            basket,
            assumptions=active_assumptions,
            primary_iso_code=primary_iso_code,
            best_flags=best_flags,
            site_key_fn=make_site_key,
        ).encode("utf-8")

    title_col, csv_col, geo_col, html_col, clear_col = st.columns([2.6, 1.15, 1.25, 1.35, 0.85])
    with title_col:
        render_heading(
            f"Side-by-Side Site Comparison ({count}/{MAX_COMPARISON_SITES} pinned)",
            level=2,
            visual_level=3,
            emoji="⚖️",
            badge_text=f"{count} of {MAX_COMPARISON_SITES} finalists pinned",
            badge_class="comparison-count-pill",
        )
    with csv_col:
        st.download_button(
            "Export Comparison CSV",
            data=_build_cmp_csv_payload,
            file_name=f"site_comparison_{primary_iso_code.lower()}.csv",
            mime="text/csv",
            on_click="ignore",
            disabled=basket_df.empty,
            width="stretch",
            type="primary" if not basket_df.empty else "secondary",
            key="comparison_download_csv",
        )
    with geo_col:
        st.download_button(
            "Export Comparison GeoJSON",
            data=_build_cmp_geojson_payload,
            file_name=f"site_comparison_{primary_iso_code.lower()}.geojson",
            mime="application/geo+json",
            on_click="ignore",
            disabled=basket_df.empty,
            width="stretch",
            key="comparison_download_geojson",
        )
    with html_col:
        st.download_button(
            "📄 Export Comparison Brief (HTML)",
            data=_build_cmp_html_brief_payload,
            file_name=f"site_comparison_brief_{primary_iso_code.lower()}.html",
            mime="text/html",
            on_click="ignore",
            disabled=count == 0,
            width="stretch",
            key="comparison_download_html_brief",
            help="Download a print-ready HTML financial comparison brief for pinned finalists.",
        )
    with clear_col:
        if st.button(
            "Clear All",
            disabled=count == 0,
            width="stretch",
            key="comparison_clear_all",
        ):
            st.session_state[COMPARISON_BASKET_STATE_KEY] = []
            st.session_state[COMPARISON_WARNING_STATE_KEY] = None
            queue_channel_announcement(
                SHORTLIST_STATUS_CHANNEL,
                f"Cleared comparison basket. 0 of {MAX_COMPARISON_SITES} finalists pinned.",
            )
            st.rerun()

    warning_msg = st.session_state.get(COMPARISON_WARNING_STATE_KEY)
    if warning_msg:
        st.warning(f"⚠️ {warning_msg}")

    if count == 0:
        st.info(
            "Pin 2 to 5 candidate sites using **Pin Selected Rows** above or **Pin to Compare** "
            "in the Site Due Diligence Dossier to compare finalists side by side and export curated packets."
        )
        return

    if count == 1:
        st.caption(
            "1 finalist pinned - pin at least 1 more site (2-5 finalists) to highlight best-in-row metrics side by side."
        )
    else:
        st.caption(
            "Best-performing value in each metric row is highlighted in emerald with ★ "
            "(highest Suitability Score & EV Desert distance, lowest Transmission Gap & Grid Stress, Justice40 DAC eligible)."
        )

    card_cols = st.columns(count)
    for idx, (col, site) in enumerate(zip(card_cols, basket, strict=True)):
        site_key = make_site_key(site)
        site_label = normalize_text_field(
            site.get("site_title") or site.get("site_name"),
            f"Finalist #{idx + 1}",
        )
        s_lat = site.get("source_lat", site.get("lat"))
        s_lon = site.get("source_lon", site.get("lon"))
        with col:
            st.markdown(
                _build_comparison_card_html(site, best_flags, fallback_rank=idx + 1),
                unsafe_allow_html=True,
            )
            if count >= 4:
                zoom_container = col
                rm_container = col
            else:
                zoom_container, rm_container = st.columns(2)

            if zoom_container.button(
                f"Zoom to {site_label}",
                key=f"cmp_zoom_{idx}",
                width="stretch",
            ):
                try:
                    st.session_state["lod_focus_point"] = (float(s_lat), float(s_lon))
                except (TypeError, ValueError):
                    pass
                queue_channel_announcement(
                    SHORTLIST_STATUS_CHANNEL,
                    f"Zoomed map to {site_label}.",
                )
                st.rerun()
            if rm_container.button(
                f"Remove {site_label}",
                key=f"cmp_remove_{idx}",
                width="stretch",
            ):
                updated_basket = unpin_site_from_basket(basket, site_key)
                st.session_state[COMPARISON_BASKET_STATE_KEY] = updated_basket
                st.session_state[COMPARISON_WARNING_STATE_KEY] = None
                queue_channel_announcement(
                    SHORTLIST_STATUS_CHANNEL,
                    f"Removed {site_label} from comparison basket. "
                    f"{len(updated_basket)} of {MAX_COMPARISON_SITES} finalists pinned.",
                )
                st.rerun()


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
    comparison_basket: list[dict[str, Any]] | None = None,
    capex_live: Any = None,
    live_channels: Any = None,
    st_mod: Any = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Render the Site Due Diligence Dossier and synchronized keyboard selector."""
    s = st if st_mod is None else st_mod
    s.markdown("---")
    dossier_title_col, dossier_selector_col = s.columns([1.4, 2.0])
    with dossier_title_col:
        render_heading("Site Due Diligence Dossier", level=2, visual_level=3, emoji="📋")

    site_catalog, site_labels, site_centers = build_site_catalog(ranked_df, chargers_df)

    if selected_site is None:
        rows = [
            idx
            for idx in _extract_selected_table_rows(table_selection)
            if 0 <= idx < len(ranked_df)
        ]
        if rows:
            selected_site = ranked_df.iloc[rows[-1]].to_dict()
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

    if selected_site is not None and site_type == "candidate" and comparison_basket is not None:
        enriched_selected = _lookup_ranked_site(selected_site, ranked_df)
        active_key = make_site_key(enriched_selected)
        selected_label = normalize_text_field(
            enriched_selected.get("site_title") or enriched_selected.get("site_name"),
            "Selected Site",
        )
        currently_pinned = is_site_pinned(comparison_basket, enriched_selected)
        basket_count = len(comparison_basket)
        toggle_label = (
            f"Unpin from Compare ({basket_count}/{MAX_COMPARISON_SITES})"
            if currently_pinned
            else f"Pin to Compare ({basket_count}/{MAX_COMPARISON_SITES})"
        )
        pin_toggle_col, _ = s.columns([1.8, 4.2])
        with pin_toggle_col:
            if s.button(
                toggle_label,
                key="dossier_pin_toggle_btn",
                width="stretch",
                type="secondary" if currently_pinned else "primary",
            ):
                if currently_pinned:
                    updated_basket = unpin_site_from_basket(comparison_basket, active_key)
                    s.session_state[COMPARISON_BASKET_STATE_KEY] = updated_basket
                    s.session_state[COMPARISON_WARNING_STATE_KEY] = None
                    queue_channel_announcement(
                        SHORTLIST_STATUS_CHANNEL,
                        f"Unpinned {selected_label} from comparison basket. "
                        f"{len(updated_basket)} of {MAX_COMPARISON_SITES} finalists pinned.",
                    )
                else:
                    updated_basket, _status, limit_warning = pin_site_to_basket(
                        comparison_basket,
                        enriched_selected,
                        max_sites=MAX_COMPARISON_SITES,
                    )
                    s.session_state[COMPARISON_BASKET_STATE_KEY] = updated_basket
                    s.session_state[COMPARISON_WARNING_STATE_KEY] = limit_warning
                    if limit_warning:
                        queue_channel_announcement(
                            SHORTLIST_STATUS_CHANNEL,
                            f"{limit_warning} {len(updated_basket)} of {MAX_COMPARISON_SITES} finalists pinned.",
                        )
                    else:
                        queue_channel_announcement(
                            SHORTLIST_STATUS_CHANNEL,
                            f"Pinned {selected_label} to comparison basket. "
                            f"{len(updated_basket)} of {MAX_COMPARISON_SITES} finalists pinned.",
                        )
                s.rerun()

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
        capex_live=capex_live,
        live_channels=live_channels,
    )
    return selected_site, site_type
