"""Site Due Diligence Dossier catalog, keyboard selector, and accessible companion table."""

from __future__ import annotations

import html
import math
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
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
from grid_domain.payback import compute_site_financial_summary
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
    lookup_ranked_rows_by_keys,
    make_site_key,
    pin_site_to_basket,
    unpin_site_from_basket,
)
from simulator.data_access import (
    HAS_TRACT_LOOKUP,
    RANKING_CACHE_MAX_ENTRIES,
    RANKING_CACHE_TTL,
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

try:
    from grid_domain import federal_benchmarks as _federal_benchmarks
except ImportError:
    _federal_benchmarks = None


@st.cache_resource(show_spinner=False)
def _get_federal_http_session() -> Any:
    if _federal_benchmarks is None:
        return None
    return _federal_benchmarks.create_federal_http_session(
        pool_size=_federal_benchmarks.DEFAULT_FEDERAL_BATCH_MAX_WORKERS
    )


@dataclass(frozen=True)
class SiteIndex:
    """Immutable lightweight columnar index of candidate sites and active EV hubs."""

    site_ids: tuple[str, ...]
    site_positions: Mapping[str, tuple[str, int]]
    site_labels: Mapping[str, str]
    site_centers: Mapping[str, tuple[float, float]]

    def __len__(self) -> int:
        return len(self.site_ids)

    def __bool__(self) -> bool:
        return bool(self.site_ids)


_SITE_INDEX_STORE_LOCK = threading.Lock()
_SITE_INDEX_STORE: OrderedDict[str, SiteIndex] = OrderedDict()


def _column_values(df: pd.DataFrame, column: str) -> list[Any]:
    """Return column values as a Python list, or a list of None if the column is absent."""
    if column in df.columns:
        return df[column].tolist()
    return [None] * len(df)


def _first_present(primary: Any, secondary: Any) -> Any:
    """Match ``primary or secondary`` semantics while safely handling pandas NA scalars."""
    if primary is None or primary == "":
        return secondary
    try:
        return primary if primary else secondary
    except TypeError:
        return secondary


def build_site_index(
    ranked_df: pd.DataFrame | None,
    chargers_df: pd.DataFrame | None,
) -> SiteIndex:
    """Build a lightweight columnar site index without iterrows() or eager row.to_dict()."""
    site_ids: list[str] = []
    site_positions: dict[str, tuple[str, int]] = {}
    site_labels: dict[str, str] = {}
    site_centers: dict[str, tuple[float, float]] = {}

    if ranked_df is not None and not ranked_df.empty:
        index_vals = ranked_df.index.tolist()
        site_titles = _column_values(ranked_df, "site_title")
        site_names = _column_values(ranked_df, "site_name")
        source_lats = _column_values(ranked_df, "source_lat")
        source_lons = _column_values(ranked_df, "source_lon")
        statuses = _column_values(ranked_df, "status")

        for pos, (idx, raw_title, raw_name, raw_lat, raw_lon, raw_status) in enumerate(
            zip(
                index_vals,
                site_titles,
                site_names,
                source_lats,
                source_lons,
                statuses,
                strict=True,
            )
        ):
            s_title = normalize_text_field(
                _first_present(raw_title, raw_name),
                f"Candidate Site #{idx}",
            )
            s_lat = _safe_float(raw_lat, 0.0)
            s_lon = _safe_float(raw_lon, 0.0)
            status_txt = normalize_text_field(raw_status, "Candidate")
            site_id = f"candidate:{s_title}:{s_lat:.5f}:{s_lon:.5f}"
            if site_id not in site_positions:
                site_ids.append(site_id)
                site_positions[site_id] = ("candidate", pos)
                site_labels[site_id] = f"{s_title} — {status_txt}"
                site_centers[site_id] = (s_lat, s_lon)

    if chargers_df is not None and not chargers_df.empty:
        index_vals = chargers_df.index.tolist()
        site_titles = _column_values(chargers_df, "site_title")
        station_names = _column_values(chargers_df, "station_name")
        lats = _column_values(chargers_df, "lat")
        lons = _column_values(chargers_df, "lon")
        ev_networks = _column_values(chargers_df, "ev_network")
        ports_displays = _column_values(chargers_df, "ports_display")

        for pos, (idx, raw_title, raw_station, raw_lat, raw_lon, raw_net, raw_ports) in enumerate(
            zip(
                index_vals,
                site_titles,
                station_names,
                lats,
                lons,
                ev_networks,
                ports_displays,
                strict=True,
            )
        ):
            c_title = normalize_text_field(
                _first_present(raw_title, raw_station),
                f"Active Hub #{idx}",
            )
            c_lat = _safe_float(raw_lat, 0.0)
            c_lon = _safe_float(raw_lon, 0.0)
            net_txt = normalize_text_field(raw_net, "Unspecified Network")
            ports_txt = normalize_text_field(raw_ports, "Active Hub")
            site_id = f"charger:{c_title}:{c_lat:.5f}:{c_lon:.5f}"
            if site_id not in site_positions:
                site_ids.append(site_id)
                site_positions[site_id] = ("charger", pos)
                site_labels[site_id] = f"{c_title} — {net_txt} ({ports_txt})"
                site_centers[site_id] = (c_lat, c_lon)

    return SiteIndex(
        site_ids=tuple(site_ids),
        site_positions=MappingProxyType(site_positions),
        site_labels=MappingProxyType(site_labels),
        site_centers=MappingProxyType(site_centers),
    )


def _store_site_index(site_index: SiteIndex) -> str:
    token = uuid.uuid4().hex
    with _SITE_INDEX_STORE_LOCK:
        _SITE_INDEX_STORE[token] = site_index
        _SITE_INDEX_STORE.move_to_end(token)
        while len(_SITE_INDEX_STORE) > RANKING_CACHE_MAX_ENTRIES:
            _SITE_INDEX_STORE.popitem(last=False)
    return token


@st.cache_data(
    ttl=RANKING_CACHE_TTL,
    max_entries=RANKING_CACHE_MAX_ENTRIES,
    show_spinner=False,
)
def _build_site_index_token_cached(
    candidate_enrichment_key: tuple[Any, ...],
    normalized_weights: tuple[float, float, float],
    chg_dataset_key: str,
    iso_loads_key: tuple[tuple[str, float, bool, str], ...],
    _ranked_df: pd.DataFrame,
    _chargers_df: pd.DataFrame,
) -> str:
    """Build and register a deeply immutable SiteIndex under a cache_data-managed token."""
    return _store_site_index(build_site_index(_ranked_df, _chargers_df))


def _clear_site_index_cache() -> None:
    _build_site_index_token_cached.clear()
    with _SITE_INDEX_STORE_LOCK:
        _SITE_INDEX_STORE.clear()


def _build_site_index_cached(
    candidate_enrichment_key: tuple[Any, ...],
    normalized_weights: tuple[float, float, float],
    chg_dataset_key: str,
    iso_loads_key: tuple[tuple[str, float, bool, str], ...],
    _ranked_df: pd.DataFrame,
    _chargers_df: pd.DataFrame,
) -> SiteIndex:
    """Return a cached immutable SiteIndex keyed on enrichment, weights, chargers, and ISO loads."""
    token = _build_site_index_token_cached(
        candidate_enrichment_key,
        normalized_weights,
        chg_dataset_key,
        iso_loads_key,
        _ranked_df,
        _chargers_df,
    )
    with _SITE_INDEX_STORE_LOCK:
        cached = _SITE_INDEX_STORE.get(token)
        if cached is not None:
            _SITE_INDEX_STORE.move_to_end(token)
            return cached

    rebuilt = build_site_index(_ranked_df, _chargers_df)
    with _SITE_INDEX_STORE_LOCK:
        _SITE_INDEX_STORE[token] = rebuilt
        _SITE_INDEX_STORE.move_to_end(token)
        while len(_SITE_INDEX_STORE) > RANKING_CACHE_MAX_ENTRIES:
            _SITE_INDEX_STORE.popitem(last=False)
    return rebuilt


_build_site_index_cached.clear = _clear_site_index_cache  # type: ignore[attr-defined]


def resolve_site_from_index(
    site_index: SiteIndex,
    site_id: str | None,
    ranked_df: pd.DataFrame | None,
    chargers_df: pd.DataFrame | None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Lazily materialize a single selected site row dictionary via iloc."""
    if not site_id:
        return None, None
    entry = site_index.site_positions.get(site_id)
    if entry is None:
        return None, None
    source_kind, pos = entry
    if source_kind == "candidate":
        if ranked_df is not None and 0 <= pos < len(ranked_df):
            return ranked_df.iloc[pos].to_dict(), "candidate"
        return None, None
    if source_kind == "charger":
        if chargers_df is not None and 0 <= pos < len(chargers_df):
            return chargers_df.iloc[pos].to_dict(), "charger"
        return None, None
    return None, None


def build_site_catalog(
    ranked_df: pd.DataFrame,
    chargers_df: pd.DataFrame,
) -> tuple[
    dict[str, tuple[dict[str, Any], str]],
    dict[str, str],
    dict[str, tuple[float, float]],
]:
    """Build a unified catalog of candidate sites and active EV hubs (compatibility wrapper)."""
    site_index = build_site_index(ranked_df, chargers_df)
    site_catalog: dict[str, tuple[dict[str, Any], str]] = {}
    for site_id in site_index.site_ids:
        row_dict, source_kind = resolve_site_from_index(site_index, site_id, ranked_df, chargers_df)
        if row_dict is not None and source_kind is not None:
            site_catalog[site_id] = (row_dict, source_kind)
    return site_catalog, dict(site_index.site_labels), dict(site_index.site_centers)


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
    matched = lookup_ranked_rows_by_keys(ranked_df, (target_key,), keep="first")
    record = matched.get(target_key)
    if record is not None:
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


def _fmt_currency_compact(value: Any) -> str:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not math.isfinite(num):
        return "N/A"
    return f"-${abs(round(num)):,}" if num < 0 else f"${round(num):,}"


def _format_rank_badge(raw_rank: Any, fallback_rank: int) -> str:
    try:
        if raw_rank is not None and pd.notna(raw_rank):
            return f"#{int(raw_rank)}"
    except (TypeError, ValueError):
        pass
    return f"#{fallback_rank}"


def _compute_financial_best_flags(
    sites: list[dict[str, Any]],
    fin_list: list[dict[str, Any]],
) -> tuple[dict[str, set[str]], float | None, float | None]:
    """Identify best-performing site_keys across financial columns plus leader benchmarks."""
    fin_best: dict[str, set[str]] = {
        "net_capex": set(),
        "annual_noi": set(),
        "simple_payback_years": set(),
        "five_year_roi_pct": set(),
    }
    top_suitability: float | None = None
    min_net_capex: float | None = None

    suit_vals = [_safe_float(s.get("suitability_score"), math.nan) for s in sites]
    finite_suit = [v for v in suit_vals if math.isfinite(v)]
    if finite_suit:
        top_suitability = max(finite_suit)

    net_pairs: list[tuple[str, float]] = []
    noi_pairs: list[tuple[str, float]] = []
    pb_pairs: list[tuple[str, float]] = []
    roi_pairs: list[tuple[str, float]] = []

    for site, fin in zip(sites, fin_list, strict=True):
        key = make_site_key(site)
        net_val = _safe_float(fin.get("net_capex"), math.nan)
        if math.isfinite(net_val):
            net_pairs.append((key, net_val))
        noi_val = _safe_float(fin.get("annual_noi"), math.nan)
        if math.isfinite(noi_val):
            noi_pairs.append((key, noi_val))
        raw_pb = fin.get("simple_payback_years")
        if fin.get("is_viable", True) and raw_pb is not None:
            pb_val = _safe_float(raw_pb, math.nan)
            if math.isfinite(pb_val):
                pb_pairs.append((key, pb_val))
        raw_roi = fin.get("five_year_roi_pct")
        if raw_roi is not None:
            roi_val = _safe_float(raw_roi, math.nan)
            if math.isfinite(roi_val):
                roi_pairs.append((key, roi_val))

    if net_pairs:
        min_net_capex = min(v for _, v in net_pairs)
    if len(sites) >= 2:
        if net_pairs and min_net_capex is not None:
            fin_best["net_capex"] = {
                k
                for k, v in net_pairs
                if math.isclose(v, min_net_capex, rel_tol=1e-9, abs_tol=1e-2)
            }
        if noi_pairs:
            max_noi = max(v for _, v in noi_pairs)
            fin_best["annual_noi"] = {
                k for k, v in noi_pairs if math.isclose(v, max_noi, rel_tol=1e-9, abs_tol=1e-2)
            }
        if pb_pairs:
            min_pb = min(v for _, v in pb_pairs)
            fin_best["simple_payback_years"] = {
                k for k, v in pb_pairs if math.isclose(v, min_pb, rel_tol=1e-9, abs_tol=1e-3)
            }
        if roi_pairs:
            max_roi = max(v for _, v in roi_pairs)
            fin_best["five_year_roi_pct"] = {
                k for k, v in roi_pairs if math.isclose(v, max_roi, rel_tol=1e-9, abs_tol=1e-2)
            }

    return fin_best, top_suitability, min_net_capex


def _build_comparison_card_html(
    site: Mapping[str, Any],
    best_flags: Mapping[str, set[str]],
    fallback_rank: int,
    *,
    financials: Mapping[str, Any] | None = None,
    fin_best_flags: Mapping[str, set[str]] | None = None,
    top_suitability: float | None = None,
    min_net_capex: float | None = None,
) -> str:
    """Build accessible WCAG 2.2 AA HTML for a data-rich pinned finalist comparison card."""
    site_key = make_site_key(site)
    rank_label = _format_rank_badge(site.get("rank"), fallback_rank)

    site_title = html.escape(str(site.get("site_title", "Unknown Site")))
    status_text = html.escape(str(site.get("status", "N/A")))
    j40_text = html.escape(str(site.get("j40_status", "No")))
    sec_30c_text = html.escape(normalize_text_field(site.get("section_30c_status"), "Unverified"))
    iso_code = html.escape(normalize_text_field(site.get("site_iso_code"), "N/A"))
    load_disp = html.escape(normalize_text_field(site.get("site_load_display"), "Baseline"))
    nearest_hub = html.escape(normalize_text_field(site.get("nearest_charger"), "Unknown Charger"))
    coords_text = html.escape(
        format_coordinates(
            site.get("source_lat", site.get("lat")),
            site.get("source_lon", site.get("lon")),
        )
    )

    suitability_str = _format_metric_number(site.get("suitability_score"), decimals=1)
    if top_suitability is not None and suitability_str != "N/A":
        s_num = _safe_float(site.get("suitability_score"), math.nan)
        if math.isfinite(s_num):
            s_diff = s_num - top_suitability
            if abs(s_diff) >= 0.05:
                suitability_str = f"{suitability_str} ({s_diff:+.1f})"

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
        ("Balancing Auth. / Load", f"{iso_code} · {load_disp}", False),
        ("Justice40 DAC", j40_text, site_key in best_flags.get("is_j40_dac", set())),
        ("IRS Section 30C", sec_30c_text, False),
    ]

    if financials is not None:
        fb = fin_best_flags or {}
        net_val = _safe_float(financials.get("net_capex"), math.nan)
        net_str = _fmt_currency_compact(net_val)
        if min_net_capex is not None and math.isfinite(net_val):
            n_diff = net_val - min_net_capex
            if abs(n_diff) >= 1.0:
                net_str = f"{net_str} (+${round(n_diff):,})"
        mr_mult = _safe_float(financials.get("make_ready_multiplier"), 1.0)
        raw_pb = financials.get("simple_payback_years")
        pb_str = (
            f"{float(raw_pb):.2f} yrs"
            if financials.get("is_viable", True)
            and raw_pb is not None
            and math.isfinite(_safe_float(raw_pb, math.nan))
            else "Not viable"
        )
        raw_roi = financials.get("five_year_roi_pct")
        roi_str = (
            f"{float(raw_roi):+.1f}%"
            if raw_roi is not None and math.isfinite(_safe_float(raw_roi, math.nan))
            else "N/A"
        )
        rows.extend(
            [
                (
                    "Gross CAPEX (MR Mult.)",
                    f"{_fmt_currency_compact(financials.get('gross_capex'))} ({mr_mult:.2f}x)",
                    False,
                ),
                (
                    "Section 30C Credit",
                    _fmt_currency_compact(financials.get("section_30c_credit")),
                    False,
                ),
                ("Net CAPEX", net_str, site_key in fb.get("net_capex", set())),
                (
                    "Annual NOI",
                    f"{_fmt_currency_compact(financials.get('annual_noi'))}/yr",
                    site_key in fb.get("annual_noi", set()),
                ),
                ("Simple Payback", pb_str, site_key in fb.get("simple_payback_years", set())),
                ("5-Year ROI", roi_str, site_key in fb.get("five_year_roi_pct", set())),
            ]
        )

    rows.extend(
        [
            ("Nearest DCFC Hub", nearest_hub, False),
            ("Coordinates", coords_text, False),
        ]
    )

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


def _parse_finite_coordinates(raw_lat: Any, raw_lon: Any) -> tuple[float, float] | None:
    """Parse candidate latitude/longitude into finite floats, returning None when invalid."""
    if isinstance(raw_lat, bool) or isinstance(raw_lon, bool):
        return None
    try:
        lat = float(raw_lat)
        lon = float(raw_lon)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return None
    return (lat, lon)


def _build_comparative_analysis_dataframes(
    basket: list[dict[str, Any]],
    fin_list: list[dict[str, Any]],
    top_suitability: float | None,
    min_net_capex: float | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build dense Financial and Grid/Policy comparative DataFrames with a Portfolio summary row."""
    fin_rows: list[dict[str, Any]] = []
    grid_rows: list[dict[str, Any]] = []

    tot_hw = tot_civ = tot_mr = tot_gross = tot_cred = tot_net = 0.0
    tot_kwh = tot_rev = tot_opex = tot_noi = 0.0
    suit_acc: list[float] = []
    dist_acc: list[float] = []
    trans_acc: list[float] = []
    stress_acc: list[float] = []
    mr_mult_acc: list[float] = []
    util_acc: list[float] = []
    j40_cnt = 0

    for idx, (site, fin) in enumerate(zip(basket, fin_list, strict=True), start=1):
        title = normalize_text_field(
            site.get("site_title") or site.get("site_name"), f"Site #{idx}"
        )
        rank_lbl = _format_rank_badge(site.get("rank"), idx)

        hw = _safe_float(fin.get("hardware_cost"), 0.0)
        civ = _safe_float(fin.get("civil_cost"), 0.0)
        mr = _safe_float(fin.get("make_ready_cost"), 0.0)
        mr_mult = _safe_float(fin.get("make_ready_multiplier"), 1.0)
        gross = _safe_float(fin.get("gross_capex"), 0.0)
        cred = _safe_float(fin.get("section_30c_credit"), 0.0)
        net = _safe_float(fin.get("net_capex"), 0.0)
        kwh = _safe_float(fin.get("annual_kwh"), 0.0)
        rev = _safe_float(fin.get("annual_revenue"), 0.0)
        opex = _safe_float(fin.get("annual_operating_cost"), 0.0)
        noi = _safe_float(fin.get("annual_noi"), 0.0)
        util = _safe_float(fin.get("utilization_pct"), 15.0)
        retail = _safe_float(fin.get("retail_price_kwh"), 0.45)
        utility = _safe_float(fin.get("utility_cost_kwh"), 0.15)
        profit_5y = _safe_float(fin.get("five_year_net_profit"), (5.0 * noi) - net)

        raw_pb = fin.get("simple_payback_years")
        pb_str = (
            f"{float(raw_pb):.2f} yrs"
            if fin.get("is_viable", True)
            and raw_pb is not None
            and math.isfinite(_safe_float(raw_pb, math.nan))
            else "Not viable"
        )
        raw_roi = fin.get("five_year_roi_pct")
        roi_str = (
            f"{float(raw_roi):+.1f}%"
            if raw_roi is not None and math.isfinite(_safe_float(raw_roi, math.nan))
            else "N/A"
        )
        net_delta_str = (
            "Lowest"
            if (min_net_capex is not None and abs(net - min_net_capex) < 1.0)
            else (f"+${round(net - min_net_capex):,}" if min_net_capex is not None else "—")
        )

        tot_hw += hw
        tot_civ += civ
        tot_mr += mr
        tot_gross += gross
        tot_cred += cred
        tot_net += net
        tot_kwh += kwh
        tot_rev += rev
        tot_opex += opex
        tot_noi += noi
        mr_mult_acc.append(mr_mult)
        util_acc.append(util)

        tariff_src = str(fin.get("tariff_source") or "ISO Commercial Preset").strip()
        tariff_vint = str(fin.get("tariff_vintage") or "").strip()
        tariff_src_display = f"{tariff_src} ({tariff_vint})" if tariff_vint else tariff_src

        fin_rows.append(
            {
                "Rank": rank_lbl,
                "Site Name": title,
                "Config": f"{int(fin.get('ports', 4))}x{int(fin.get('power_kw', 150))}kW",
                "Hardware ($)": _fmt_currency_compact(hw),
                "Civil ($)": _fmt_currency_compact(civ),
                "Make-Ready ($)": _fmt_currency_compact(mr),
                "Gross CAPEX": _fmt_currency_compact(gross),
                "30C Credit": _fmt_currency_compact(cred),
                "Net CAPEX": _fmt_currency_compact(net),
                "Δ vs Lowest CAPEX": net_delta_str,
                "Util. %": f"{util:.1f}%",
                "Tariff (Ret/Util)": f"${retail:.2f}/${utility:.4f}",
                "Tariff Source": tariff_src_display,
                "Annual kWh": f"{round(kwh):,}",
                "Annual Rev.": _fmt_currency_compact(rev),
                "Annual OpEx": _fmt_currency_compact(opex),
                "Annual NOI": _fmt_currency_compact(noi),
                "Simple Payback": pb_str,
                "5-Yr Net Profit": _fmt_currency_compact(profit_5y),
                "5-Yr ROI": roi_str,
            }
        )

        suit_num = _safe_float(site.get("suitability_score"), math.nan)
        dist_num = _safe_float(site.get("dist_miles"), math.nan)
        trans_num = _safe_float(site.get("trans_dist_miles"), math.nan)
        stress_num = _safe_float(site.get("real_grid_stress"), math.nan)
        if math.isfinite(suit_num):
            suit_acc.append(suit_num)
        if math.isfinite(dist_num):
            dist_acc.append(dist_num)
        if math.isfinite(trans_num):
            trans_acc.append(trans_num)
        if math.isfinite(stress_num):
            stress_acc.append(stress_num)
        if bool(site.get("is_j40_dac")):
            j40_cnt += 1

        suit_delta = (
            "Leader"
            if (
                top_suitability is not None
                and math.isfinite(suit_num)
                and abs(suit_num - top_suitability) < 0.05
            )
            else (
                f"{suit_num - top_suitability:+.1f}"
                if (top_suitability is not None and math.isfinite(suit_num))
                else "—"
            )
        )

        grid_rows.append(
            {
                "Rank": rank_lbl,
                "Site Name": title,
                "Suitability": f"{suit_num:.1f}" if math.isfinite(suit_num) else "N/A",
                "Δ vs Leader": suit_delta,
                "Classification": normalize_text_field(site.get("status"), "N/A"),
                "EV Desert (mi)": f"{dist_num:.2f}" if math.isfinite(dist_num) else "N/A",
                "Nearest Active DCFC": normalize_text_field(site.get("nearest_charger"), "Unknown"),
                "Trans. Gap (mi)": f"{trans_num:.2f}" if math.isfinite(trans_num) else "N/A",
                "Grid Stress": f"{stress_num:.1f}" if math.isfinite(stress_num) else "N/A",
                "MR Mult.": f"{mr_mult:.2f}x",
                "ISO": normalize_text_field(
                    site.get("site_iso_code") or fin.get("iso_code"), "N/A"
                ),
                "Regional Load": normalize_text_field(site.get("site_load_display"), "Baseline"),
                "Justice40 DAC": normalize_text_field(site.get("j40_status"), "No"),
                "IRS 30C": normalize_text_field(site.get("section_30c_status"), "Unverified"),
                "Tract GEOID": normalize_text_field(site.get("tract_geoid"), "Unverified"),
                "Coordinates": format_coordinates(
                    site.get("source_lat", site.get("lat")),
                    site.get("source_lon", site.get("lon")),
                ),
            }
        )

    if len(basket) >= 2:
        port_5y_profit = (5.0 * tot_noi) - tot_net
        port_pb = f"{(tot_net / tot_noi):.2f} yrs" if tot_noi > 0 and tot_net >= 0 else "Not viable"
        port_roi = f"{((port_5y_profit / tot_net) * 100.0):+.1f}%" if tot_net > 0 else "N/A"
        fin_rows.append(
            {
                "Rank": "SUM",
                "Site Name": f"Portfolio Total / Blended ({len(basket)} sites)",
                "Config": "Blended",
                "Hardware ($)": _fmt_currency_compact(tot_hw),
                "Civil ($)": _fmt_currency_compact(tot_civ),
                "Make-Ready ($)": _fmt_currency_compact(tot_mr),
                "Gross CAPEX": _fmt_currency_compact(tot_gross),
                "30C Credit": _fmt_currency_compact(tot_cred),
                "Net CAPEX": _fmt_currency_compact(tot_net),
                "Δ vs Lowest CAPEX": "—",
                "Util. %": f"{(sum(util_acc) / len(util_acc)):.1f}% avg" if util_acc else "—",
                "Tariff (Ret/Util)": "—",
                "Tariff Source": "—",
                "Annual kWh": f"{round(tot_kwh):,}",
                "Annual Rev.": _fmt_currency_compact(tot_rev),
                "Annual OpEx": _fmt_currency_compact(tot_opex),
                "Annual NOI": _fmt_currency_compact(tot_noi),
                "Simple Payback": port_pb,
                "5-Yr Net Profit": _fmt_currency_compact(port_5y_profit),
                "5-Yr ROI": port_roi,
            }
        )
        grid_rows.append(
            {
                "Rank": "AVG",
                "Site Name": f"Portfolio Average ({len(basket)} sites)",
                "Suitability": f"{(sum(suit_acc) / len(suit_acc)):.1f}" if suit_acc else "N/A",
                "Δ vs Leader": "—",
                "Classification": "—",
                "EV Desert (mi)": f"{(sum(dist_acc) / len(dist_acc)):.2f}" if dist_acc else "N/A",
                "Nearest Active DCFC": "—",
                "Trans. Gap (mi)": f"{(sum(trans_acc) / len(trans_acc)):.2f}"
                if trans_acc
                else "N/A",
                "Grid Stress": f"{(sum(stress_acc) / len(stress_acc)):.1f}"
                if stress_acc
                else "N/A",
                "MR Mult.": f"{(sum(mr_mult_acc) / len(mr_mult_acc)):.2f}x"
                if mr_mult_acc
                else "1.00x",
                "ISO": "—",
                "Regional Load": "—",
                "Justice40 DAC": f"{j40_cnt}/{len(basket)} DAC",
                "IRS 30C": "—",
                "Tract GEOID": "—",
                "Coordinates": "—",
            }
        )

    return pd.DataFrame(fin_rows), pd.DataFrame(grid_rows)


def _build_rfp_benchmark_dataframes(
    basket: list[dict[str, Any]],
    rfp_intel_by_key: Mapping[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Build Federal Cost/Competitive Matrix, Provenance Audit Table, and RFP highlights."""
    rows: list[dict[str, Any]] = []
    prov_rows: list[dict[str, str]] = []
    seen_prov: set[tuple[str, str, str]] = set()
    highlights: list[str] = []

    for idx, site in enumerate(basket, start=1):
        s_key = make_site_key(site)
        intel = rfp_intel_by_key.get(s_key)
        if intel is None:
            continue
        data = intel.to_dict() if hasattr(intel, "to_dict") else dict(intel)
        title = normalize_text_field(
            site.get("site_title") or site.get("site_name"), f"Site #{idx}"
        )
        cost = data.get("cost_index") or {}
        tariff = data.get("tariff") or {}
        comp = data.get("competition") or {}
        demo = data.get("demographics") or {}
        adj = data.get("adjusted_capex") or {}

        wage_r = _safe_float(cost.get("electrical_wage_ratio"), math.nan)
        e_rate = _safe_float(tariff.get("energy_rate_kwh"), math.nan)
        d_rate = _safe_float(tariff.get("demand_charge_kw"), math.nan)
        hhi_v = _safe_float(comp.get("network_hhi"), math.nan)
        open_v = _safe_float(comp.get("open_network_port_share_pct"), math.nan)
        mhi_v = _safe_float(demo.get("median_household_income"), math.nan)
        mu_v = _safe_float(demo.get("multi_unit_10plus_share_pct"), math.nan)

        tariff_str = (
            f"${e_rate:.4f}/kWh" + (f" + ${d_rate:.2f}/kW" if math.isfinite(d_rate) else "")
            if math.isfinite(e_rate)
            else "ISO Preset"
        )
        rows.append(
            {
                "Site Name": title,
                "County FIPS": str(data.get("county_fips") or "Unresolved"),
                "QCEW Level": str(cost.get("resolution_level") or "unverified"),
                "Elec. Wage Ratio": f"{wage_r:.2f}x" if math.isfinite(wage_r) else "Unverified",
                "PPI-Adj. Gross CAPEX": _fmt_currency_compact(adj.get("adjusted_gross_capex"))
                if adj.get("applied")
                else "Unadjusted",
                "PPI-Adj. Net CAPEX": _fmt_currency_compact(adj.get("adjusted_net_capex"))
                if adj.get("applied")
                else "Unadjusted",
                "CAPEX Δ vs Base": f"{float(adj.get('capex_delta_pct', 0.0)):+.1f}%"
                if adj.get("applied")
                else "0.0%",
                "Verified Tariff": tariff_str,
                "Tariff Source": str(tariff.get("source") or "Unverified"),
                "Active DCFC (5/15/25 mi)": (
                    f"{int(comp.get('active_dcfc_ports_5mi', 0))} / "
                    f"{int(comp.get('active_dcfc_ports_15mi', 0))} / "
                    f"{int(comp.get('active_dcfc_ports_25mi', 0))} ports"
                    if comp.get("status") == "VERIFIED"
                    else "Click Fetch Live"
                ),
                "Planned Pipeline (15/25 mi)": (
                    f"{int(comp.get('planned_stations_15mi', 0))} / {int(comp.get('planned_stations_25mi', 0))} stn"
                    if comp.get("status") == "VERIFIED"
                    else "Click Fetch Live"
                ),
                "Market HHI / Open-Net %": (
                    f"{hhi_v:.0f} / {open_v:.0f}%"
                    if (
                        comp.get("status") == "VERIFIED"
                        and math.isfinite(hhi_v)
                        and math.isfinite(open_v)
                    )
                    else "N/A"
                ),
                "County MHI / 10+ Unit %": (
                    f"${round(mhi_v):,} / {mu_v:.1f}%"
                    if (
                        demo.get("status") == "VERIFIED"
                        and math.isfinite(mhi_v)
                        and math.isfinite(mu_v)
                    )
                    else "Click Fetch Live"
                ),
            }
        )
        highlights.extend(
            f"**{title}:** {b}" for b in list(data.get("justification_bullets") or [])[:3]
        )
        for p in data.get("provenance") or []:
            if isinstance(p, Mapping):
                sig = (
                    str(p.get("domain", "")),
                    str(p.get("identifier", "")),
                    str(p.get("vintage", "")),
                )
                if sig not in seen_prov:
                    seen_prov.add(sig)
                    prov_rows.append(
                        {
                            "Domain": str(p.get("domain", "")),
                            "Agency": str(p.get("agency", "")),
                            "Dataset / Series": str(p.get("dataset", "")),
                            "Identifier": str(p.get("identifier", "")),
                            "Vintage": str(p.get("vintage", "")),
                            "Status": str(p.get("status", "")),
                        }
                    )

    return pd.DataFrame(rows), pd.DataFrame(prov_rows), highlights


def _render_dataframe_with_accessible_table(
    df: pd.DataFrame,
    *,
    caption: str,
    region_label: str,
    key_prefix: str,
    expander_label: str | None = None,
) -> None:
    """Render a Streamlit dataframe paired with a semantic HTML companion table."""
    st.dataframe(df, width="stretch", hide_index=True)
    expander_fn = getattr(st, "expander", None) if expander_label is not None else None
    if callable(expander_fn):
        with expander_fn(expander_label, expanded=False):
            render_accessible_table(
                df,
                caption=caption,
                region_label=region_label,
                key_prefix=key_prefix,
            )
    else:
        render_accessible_table(
            df,
            caption=caption,
            region_label=region_label,
            key_prefix=key_prefix,
        )


def _render_comparison_panel(
    basket: list[dict[str, Any]],
    primary_iso_code: str,
    render_mode: str = "Bucketed LOD Columns (Fastest)",
) -> None:
    """Render the data-heavy Side-by-Side Site Comparison matrix and executive export toolbar."""
    st.markdown("---")
    count = len(basket)
    basket_df = basket_to_dataframe(basket)
    best_flags = compute_comparison_best_flags(basket)
    active_assumptions = st.session_state.get(ACTIVE_DOSSIER_ASSUMPTIONS_STATE_KEY)

    rfp_cache: dict[str, Any] = st.session_state.get("comparison_rfp_intel_cache") or {}
    rfp_intel_by_key: dict[str, Any] = {}
    if _federal_benchmarks is not None and basket:
        for site in basket:
            s_key = make_site_key(site)
            if s_key in rfp_cache:
                rfp_intel_by_key[s_key] = rfp_cache[s_key]
            else:
                # Zero-latency read from cached local federal artifacts (no live HTTP on passive reruns)
                rfp_intel_by_key[s_key] = _federal_benchmarks.evaluate_site_federal_intelligence(
                    site, allow_live_api=False
                )

    fin_list = (
        [
            compute_site_financial_summary(
                site,
                assumptions=active_assumptions,
                federal_intel=rfp_intel_by_key.get(make_site_key(site)),
            )
            for site in basket
        ]
        if basket
        else []
    )

    if _federal_benchmarks is not None and basket:
        for site, fin in zip(basket, fin_list, strict=True):
            s_key = make_site_key(site)
            if s_key not in rfp_cache:
                rfp_intel_by_key[s_key] = _federal_benchmarks.evaluate_site_federal_intelligence(
                    site, financials=fin, allow_live_api=False
                )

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
        try:
            html_out = render_comparison_brief_html(
                basket,
                financials_list=fin_list,
                assumptions=active_assumptions,
                primary_iso_code=primary_iso_code,
                best_flags=best_flags,
                site_key_fn=make_site_key,
                rfp_intel_by_key=rfp_intel_by_key or None,
            )
        except TypeError:
            html_out = render_comparison_brief_html(
                basket,
                financials_list=fin_list,
                assumptions=active_assumptions,
                primary_iso_code=primary_iso_code,
                best_flags=best_flags,
                site_key_fn=make_site_key,
            )
        return html_out.encode("utf-8")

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
            "📄 Export Executive Brief (HTML)",
            data=_build_cmp_html_brief_payload,
            file_name=f"site_comparison_brief_{primary_iso_code.lower()}.html",
            mime="text/html",
            on_click="ignore",
            disabled=count == 0,
            width="stretch",
            key="comparison_download_html_brief",
            help="Download a print-ready executive investment committee HTML brief with SVG charts and full pro-forma tables.",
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
            "in the Site Due Diligence Dossier to compare finalists side by side and export executive packets."
        )
        return

    fin_best_flags, top_suitability, min_net_capex = _compute_financial_best_flags(basket, fin_list)

    # Portfolio Rollup KPI Strip
    tot_gross = sum(_safe_float(f.get("gross_capex"), 0.0) for f in fin_list)
    tot_credit = sum(_safe_float(f.get("section_30c_credit"), 0.0) for f in fin_list)
    tot_net = sum(_safe_float(f.get("net_capex"), 0.0) for f in fin_list)
    tot_noi = sum(_safe_float(f.get("annual_noi"), 0.0) for f in fin_list)
    port_5y_profit = (5.0 * tot_noi) - tot_net
    port_pb = f"{(tot_net / tot_noi):.2f} yrs" if tot_noi > 0 and tot_net >= 0 else "Not viable"
    port_roi = f"{((port_5y_profit / tot_net) * 100.0):+.1f}% 5-Yr ROI" if tot_net > 0 else "N/A"
    lead_site = max(
        basket,
        key=lambda s: _safe_float(s.get("suitability_score"), -1.0),
    )
    lead_name = normalize_text_field(
        lead_site.get("site_title") or lead_site.get("site_name"), "Finalist #1"
    )
    lead_score = _format_metric_number(lead_site.get("suitability_score"), decimals=1)

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric(
        "Portfolio Net CAPEX",
        _fmt_currency_compact(tot_net),
        delta=f"Gross {_fmt_currency_compact(tot_gross)} · 30C -{_fmt_currency_compact(tot_credit)}",
        delta_color="off",
    )
    kpi2.metric(
        "Combined Annual NOI",
        f"{_fmt_currency_compact(tot_noi)}/yr",
        delta=f"5-Yr Profit {_fmt_currency_compact(port_5y_profit)}",
        delta_color="off",
    )
    kpi3.metric(
        "Blended Payback",
        port_pb,
        delta=port_roi,
        delta_color="off",
    )
    kpi4.metric(
        "Lead Finalist",
        f"Score {lead_score}",
        delta=lead_name[:32],
        delta_color="off",
    )

    if count == 1:
        st.caption(
            "1 finalist pinned — pin at least 1 more site (2-5 finalists) to unlock side-by-side winner highlights and leader deltas."
        )
    else:
        st.caption(
            "Best-performing value in each metric row is highlighted in emerald with ★ "
            "(highest Suitability, EV Desert gap, Annual NOI & 5-Yr ROI; lowest Transmission Gap, Grid Stress, Net CAPEX & Payback)."
        )

    card_cols = st.columns(count)
    for idx, (col, site, fin) in enumerate(zip(card_cols, basket, fin_list, strict=True)):
        site_key = make_site_key(site)
        site_label = normalize_text_field(
            site.get("site_title") or site.get("site_name"),
            f"Finalist #{idx + 1}",
        )
        s_lat = site.get("source_lat", site.get("lat"))
        s_lon = site.get("source_lon", site.get("lon"))
        with col:
            st.markdown(
                _build_comparison_card_html(
                    site,
                    best_flags,
                    fallback_rank=idx + 1,
                    financials=fin,
                    fin_best_flags=fin_best_flags,
                    top_suitability=top_suitability,
                    min_net_capex=min_net_capex,
                ),
                unsafe_allow_html=True,
            )
            if count >= 4:
                zoom_container = col
                rm_container = col
            else:
                zoom_container, rm_container = st.columns(2)

            with zoom_container:
                if st.button(
                    f"Zoom to {site_label}",
                    key=f"cmp_zoom_{idx}",
                    width="stretch",
                ):
                    coords = _parse_finite_coordinates(s_lat, s_lon)
                    if coords is not None:
                        lat, lon = coords
                        site_title = normalize_text_field(
                            site.get("site_title") or site.get("site_name"),
                            f"Candidate Site #{idx + 1}",
                        )
                        st.session_state["lod_focus_point"] = (lat, lon)
                        st.session_state["active_selected_site_record"] = {
                            "site_title": site_title,
                            "source_lat": lat,
                            "source_lon": lon,
                        }
                        st.session_state["active_selected_site_type"] = "candidate"
                        candidate_sid = f"candidate:{site_title}:{lat:.5f}:{lon:.5f}"
                        st.session_state["national_site_selected_id"] = candidate_sid
                        st.session_state["nat_keyboard_site_selector"] = candidate_sid
                        st.session_state["national_site_source"] = "selector"
                        if render_mode == "HexagonLayer (All Points)":
                            st.session_state["lod_focus_render_mode"] = (
                                "Bucketed LOD Columns (Fastest)"
                            )
                        else:
                            st.session_state.pop("lod_focus_render_mode", None)
                        focus_map_fn = getattr(_a11y_controls, "focus_map_on", None)
                        if callable(focus_map_fn):
                            focus_map_fn("national_map_view", lat, lon, min_zoom=10.5)
                        queue_channel_announcement(
                            SHORTLIST_STATUS_CHANNEL,
                            f"Focused map on {site_label} at {lat:.4f}, {lon:.4f}.",
                        )
                        st.rerun()
            with rm_container:
                if st.button(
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

    # Data-Heavy Comparative Decision Matrices (Financial Stack + Grid/Policy Telemetry)
    fin_matrix_df, grid_matrix_df = _build_comparative_analysis_dataframes(
        basket, fin_list, top_suitability=top_suitability, min_net_capex=min_net_capex
    )
    tabs_fn = getattr(st, "tabs", None)
    if callable(tabs_fn):
        fin_tab, grid_tab, rfp_tab = tabs_fn(
            [
                "💵 Full CAPEX & 5-Year Pro-Forma Matrix",
                "⚡ Spatial, Grid Telemetry & Policy Matrix",
                "🏛️ Federal Cost Index, Tariffs & Competitive RFP",
            ]
        )
        with fin_tab:
            _render_dataframe_with_accessible_table(
                fin_matrix_df,
                caption="Full CAPEX and 5-Year Pro-Forma Comparison Matrix",
                region_label="Full CAPEX and 5-Year Pro-Forma Comparison Table",
                key_prefix="comparison_fin_matrix_a11y_table",
                expander_label="Accessible CAPEX & 5-Year Pro-Forma Table (Screen-Reader View)",
            )
        with grid_tab:
            _render_dataframe_with_accessible_table(
                grid_matrix_df,
                caption="Spatial, Grid Telemetry, and Policy Comparison Matrix",
                region_label="Spatial, Grid Telemetry, and Policy Comparison Table",
                key_prefix="comparison_grid_matrix_a11y_table",
                expander_label="Accessible Grid Telemetry & Policy Table (Screen-Reader View)",
            )
        with rfp_tab:
            if _federal_benchmarks is None:
                st.info(
                    "Upload `grid_domain/federal_benchmarks.py` and run `scripts/refresh_federal_benchmarks.py` "
                    "to enable county BLS QCEW/PPI cost indices, live OpenEI/EIA tariffs, and NLR AFDC competitive analysis."
                )
            else:
                fetch_col, info_col = st.columns([1.6, 3.4])
                with fetch_col:
                    if st.button(
                        "Fetch Live Federal & Competitive Data",
                        key="comparison_fetch_live_rfp_btn",
                        width="stretch",
                        help="Queries Census Geocoder, BLS QCEW/PPI, OpenEI URDB / EIA v2, NLR AFDC (Active + Planned DCFC), and Census ACS 5-Year for pinned finalists.",
                    ):
                        with st.spinner(
                            "Fetching live federal cost indices, tariffs, and AFDC competitive landscape..."
                        ):
                            rfp_cache = st.session_state.setdefault(
                                "comparison_rfp_intel_cache", {}
                            )
                            batch_results = _federal_benchmarks.evaluate_sites_federal_intelligence(
                                basket,
                                financials_list=fin_list,
                                allow_live_api=True,
                                session=_get_federal_http_session(),
                            )
                            for site, intel in zip(basket, batch_results, strict=True):
                                rfp_cache[make_site_key(site)] = intel
                        st.rerun()
                with info_col:
                    st.caption(
                        "County BLS QCEW & EIA state tables load instantly from `data/` artifacts when present. "
                        "Click **Fetch Live Federal & Competitive Data** to pull live OpenEI URDB tariffs, NLR AFDC active/planned DCFC competitors, and Census ACS demographics—also included in the Executive HTML Brief export."
                    )

                rfp_df, prov_df, rfp_highlights = _build_rfp_benchmark_dataframes(
                    basket, rfp_intel_by_key
                )
                if not rfp_df.empty:
                    _render_dataframe_with_accessible_table(
                        rfp_df,
                        caption="Federal Cost Index, Tariffs, and Competitive RFP Comparison",
                        region_label="Federal Cost Index, Tariffs, and Competitive RFP Table",
                        key_prefix="comparison_rfp_a11y_table",
                        expander_label="Accessible Federal Cost & RFP Table (Screen-Reader View)",
                    )
                if rfp_highlights:
                    st.markdown("**Traceable RFP Justification Points**")
                    for item in rfp_highlights:
                        st.markdown(f"- {item}")
                if not prov_df.empty:
                    with st.expander(
                        "Data Provenance & Audit Trail (Federal / State Sources)", expanded=False
                    ):
                        _render_dataframe_with_accessible_table(
                            prov_df,
                            caption="Comparison Data Provenance and Audit Trail",
                            region_label="Comparison Data Provenance and Audit Trail Table",
                            key_prefix="comparison_prov_a11y_table",
                        )
    else:
        _render_dataframe_with_accessible_table(
            fin_matrix_df,
            caption="Full CAPEX and 5-Year Pro-Forma Comparison Matrix",
            region_label="Full CAPEX and 5-Year Pro-Forma Comparison Table",
            key_prefix="comparison_fin_matrix_a11y_table",
            expander_label="Accessible CAPEX & 5-Year Pro-Forma Table (Screen-Reader View)",
        )
        _render_dataframe_with_accessible_table(
            grid_matrix_df,
            caption="Spatial, Grid Telemetry, and Policy Comparison Matrix",
            region_label="Spatial, Grid Telemetry, and Policy Comparison Table",
            key_prefix="comparison_grid_matrix_a11y_table",
            expander_label="Accessible Grid Telemetry & Policy Table (Screen-Reader View)",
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
    comparison_basket: list[dict[str, Any]] | None = None,
    capex_live: Any = None,
    live_channels: Any = None,
    site_index: SiteIndex | None = None,
    st_mod: Any = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Render the Site Due Diligence Dossier and synchronized keyboard selector."""
    s = st if st_mod is None else st_mod
    s.markdown("---")
    dossier_title_col, dossier_selector_col = s.columns([1.4, 2.0])
    with dossier_title_col:
        render_heading("Site Due Diligence Dossier", level=2, visual_level=3, emoji="📋")

    active_index = (
        site_index if site_index is not None else build_site_index(ranked_df, chargers_df)
    )
    site_ids = active_index.site_ids
    site_positions = active_index.site_positions
    site_labels = active_index.site_labels
    site_centers = active_index.site_centers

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
        if candidate_id in site_positions:
            pointer_selected_id = candidate_id

    sync_map_fn = getattr(_a11y_controls, "sync_selection_from_map", None)
    synced_select_fn = getattr(_a11y_controls, "render_synced_selectbox", None)
    focus_map_fn = getattr(_a11y_controls, "focus_map_on", None)

    if callable(sync_map_fn) and site_positions:
        sync_map_fn(
            state_prefix="national_site",
            selector_key="nat_keyboard_site_selector",
            map_selected_id=pointer_selected_id,
            valid_ids=site_positions,
        )

    keyboard_selected_id: str | None = None
    with dossier_selector_col:
        if callable(synced_select_fn) and site_positions:
            keyboard_selected_id = synced_select_fn(
                label="Site Selector (Keyboard & Screen Reader Alternative)",
                options=site_ids,
                format_func=lambda sid: site_labels.get(sid, str(sid)),
                state_prefix="national_site",
                selector_key="nat_keyboard_site_selector",
                placeholder="Select a candidate site or active EV hub...",
                help_text="Keyboard-accessible alternative to clicking 3D map markers.",
                center_lookup=site_centers,
                map_key_prefix="national_map_view",
                focus_min_zoom=10.5,
                valid_ids=site_positions,
            )

    if selected_site is None and keyboard_selected_id and keyboard_selected_id in site_positions:
        selected_site, site_type = resolve_site_from_index(
            active_index, keyboard_selected_id, ranked_df, chargers_df
        )
    elif (
        s.session_state.get("national_site_source") == "selector"
        and keyboard_selected_id
        and keyboard_selected_id in site_positions
        and pointer_selected_id != keyboard_selected_id
    ):
        selected_site, site_type = resolve_site_from_index(
            active_index, keyboard_selected_id, ranked_df, chargers_df
        )
    elif pointer_selected_id and pointer_selected_id in site_positions:
        hydrated_site, hydrated_type = resolve_site_from_index(
            active_index, pointer_selected_id, ranked_df, chargers_df
        )
        if hydrated_site is not None:
            if (
                hydrated_type == "charger"
                and selected_site is not None
                and selected_site.get("ports") is not None
                and not selected_site.get("ports_display")
            ):
                hydrated_site.pop("ports_display", None)
            selected_site, site_type = hydrated_site, hydrated_type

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
        chargers_df=chargers_df,
        on_zoom_to_point=_on_dossier_zoom,
        on_reset_view=_on_dossier_reset,
        capex_live=capex_live,
        live_channels=live_channels,
    )
    return selected_site, site_type
