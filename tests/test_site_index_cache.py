"""Unit and regression tests for cached columnar SiteIndex and lazy row lookup."""

from __future__ import annotations

import ast
import sys
from collections.abc import Mapping
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from simulator.data_access import _safe_float, normalize_text_field  # noqa: E402
from simulator.site_dossier import (  # noqa: E402
    SiteIndex,
    _build_site_index_cached,
    build_site_catalog,
    build_site_index,
    render_dossier_section,
    resolve_site_from_index,
)


def _legacy_build_site_catalog(
    ranked_df: pd.DataFrame,
    chargers_df: pd.DataFrame,
) -> tuple[dict[str, tuple[dict, str]], dict[str, str], dict[str, tuple[float, float]]]:
    """Reference implementation matching the original iterrows() + row.to_dict() behavior."""
    site_catalog: dict[str, tuple[dict, str]] = {}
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


def test_columnar_site_index_matches_legacy_catalog_with_non_contiguous_indices_and_duplicates():
    ranked_df = pd.DataFrame(
        [
            {
                "site_title": "Alpha Retrofit",
                "site_name": "Alpha Raw",
                "source_lat": 40.44061,
                "source_lon": -79.99589,
                "status": "Critical Grid Stress",
                "suitability_score": 91.2,
            },
            # Duplicate of row 0 — first occurrence must win
            {
                "site_title": "Alpha Retrofit",
                "site_name": "Alpha Duplicate",
                "source_lat": 40.44061,
                "source_lon": -79.99589,
                "status": "Prime Corridor",
                "suitability_score": 55.0,
            },
            # Empty site_title falls back to site_name
            {
                "site_title": "",
                "site_name": "Beta Fuel Stop",
                "source_lat": 37.2,
                "source_lon": -119.5,
                "status": None,
                "suitability_score": 78.5,
            },
            # Both title and name blank -> fallback uses original non-contiguous index label
            {
                "site_title": None,
                "site_name": "   ",
                "source_lat": float("nan"),
                "source_lon": "not-a-number",
                "status": "EV Desert",
                "suitability_score": 64.0,
            },
        ],
        index=[105, 200, 42, 999],
    )
    chargers_df = pd.DataFrame(
        [
            {
                "site_title": "",
                "station_name": "Fresno DCFC",
                "lat": 37.25,
                "lon": -119.6,
                "ev_network": "Electrify America",
                "ports_display": "6 DCFC",
                "ports": 6,
            },
            # Duplicate charger — first occurrence must win
            {
                "site_title": "Fresno DCFC",
                "station_name": "Fresno DCFC",
                "lat": 37.25,
                "lon": -119.6,
                "ev_network": "Other Network",
                "ports_display": "2 DCFC",
                "ports": 2,
            },
            # Missing title & station_name -> fallback uses non-default index label
            {
                "site_title": None,
                "station_name": None,
                "lat": float("inf"),
                "lon": None,
                "ev_network": "",
                "ports_display": None,
                "ports": 4,
            },
        ],
        index=[301, 302, 777],
    )

    expected_catalog, expected_labels, expected_centers = _legacy_build_site_catalog(
        ranked_df, chargers_df
    )
    site_index = build_site_index(ranked_df, chargers_df)

    assert isinstance(site_index, SiteIndex)
    assert site_index.site_ids == tuple(expected_catalog.keys())
    assert dict(site_index.site_labels) == expected_labels
    assert dict(site_index.site_centers) == expected_centers

    # Fallback titles preserve non-contiguous DataFrame index labels
    assert "candidate:Candidate Site #999:0.00000:0.00000" in site_index.site_positions
    assert "charger:Active Hub #777:0.00000:0.00000" in site_index.site_positions

    # Lazy iloc lookup materializes exact row dict matching legacy catalog
    for sid, (expected_row, expected_kind) in expected_catalog.items():
        actual_row, actual_kind = resolve_site_from_index(site_index, sid, ranked_df, chargers_df)
        assert actual_kind == expected_kind
        assert actual_row is not None
        assert actual_row.keys() == expected_row.keys()
        for k in expected_row:
            ev = expected_row[k]
            av = actual_row[k]
            if isinstance(ev, float) and np.isnan(ev):
                assert isinstance(av, float) and np.isnan(av)
            else:
                assert av == ev

    # Backwards-compatible build_site_catalog wrapper matches too
    compat_catalog, compat_labels, compat_centers = build_site_catalog(ranked_df, chargers_df)
    assert list(compat_catalog.keys()) == list(expected_catalog.keys())
    assert compat_labels == expected_labels
    assert compat_centers == expected_centers


def test_build_site_index_handles_missing_optional_columns_safely():
    ranked_df = pd.DataFrame({"unrelated_col": [1, 2]}, index=[10, 20])
    chargers_df = pd.DataFrame({"other_col": ["x"]}, index=["hub-a"])

    site_index = build_site_index(ranked_df, chargers_df)

    assert site_index.site_ids == (
        "candidate:Candidate Site #10:0.00000:0.00000",
        "candidate:Candidate Site #20:0.00000:0.00000",
        "charger:Active Hub #hub-a:0.00000:0.00000",
    )
    assert site_index.site_labels["candidate:Candidate Site #10:0.00000:0.00000"] == (
        "Candidate Site #10 — Candidate"
    )
    assert site_index.site_labels["charger:Active Hub #hub-a:0.00000:0.00000"] == (
        "Active Hub #hub-a — Unspecified Network (Active Hub)"
    )

    row, kind = resolve_site_from_index(
        site_index, "candidate:Candidate Site #20:0.00000:0.00000", ranked_df, chargers_df
    )
    assert kind == "candidate"
    assert row == {"unrelated_col": 2}

    assert resolve_site_from_index(site_index, "missing-id", ranked_df, chargers_df) == (None, None)
    assert resolve_site_from_index(site_index, None, ranked_df, chargers_df) == (None, None)


def test_build_site_index_cached_reuses_and_invalidates_on_keys():
    ranked_df = pd.DataFrame(
        [{"site_title": "Site A", "source_lat": 40.0, "source_lon": -80.0, "status": "Prime"}]
    )
    chargers_df = pd.DataFrame(
        [
            {
                "station_name": "Hub A",
                "lat": 40.1,
                "lon": -80.1,
                "ev_network": "Tesla",
                "ports_display": "8",
            }
        ]
    )

    _build_site_index_cached.clear()
    st.cache_data.clear()

    cand_key = ("poly1|cand:1", 5000, 5000, True, False, True, (("PJM", 72.0, True, "EIA"),))
    weights = (0.4, 0.4, 0.2)
    chg_key = "poly1|chg:1"
    iso_key = (("PJM", 72.0, True, "EIA"),)

    with patch("simulator.site_dossier.build_site_index", wraps=build_site_index) as build_spy:
        idx1 = _build_site_index_cached(cand_key, weights, chg_key, iso_key, ranked_df, chargers_df)
        idx2 = _build_site_index_cached(cand_key, weights, chg_key, iso_key, ranked_df, chargers_df)
        assert build_spy.call_count == 1
        assert idx1 is idx2

        # Immutability check
        with pytest.raises(FrozenInstanceError):
            idx1.site_ids = ()  # type: ignore[misc]
        with pytest.raises(TypeError):
            idx1.site_positions["x"] = ("candidate", 0)  # type: ignore[index]
        with pytest.raises(TypeError):
            idx1.site_labels["x"] = "label"  # type: ignore[index]
        with pytest.raises(TypeError):
            idx1.site_centers["x"] = (0.0, 0.0)  # type: ignore[index]

        # Weight change invalidates cache
        _build_site_index_cached(
            cand_key, (0.5, 0.3, 0.2), chg_key, iso_key, ranked_df, chargers_df
        )
        assert build_spy.call_count == 2

        # Candidate enrichment key (e.g. J40 filter) change invalidates cache
        cand_key_j40 = (
            "poly1|cand:1",
            5000,
            5000,
            True,
            True,
            True,
            (("PJM", 72.0, True, "EIA"),),
        )
        _build_site_index_cached(cand_key_j40, weights, chg_key, iso_key, ranked_df, chargers_df)
        assert build_spy.call_count == 3

        # Charger dataset key change invalidates cache
        _build_site_index_cached(cand_key, weights, "poly1|chg:2", iso_key, ranked_df, chargers_df)
        assert build_spy.call_count == 4

        # ISO load key change invalidates cache
        _build_site_index_cached(
            cand_key, weights, chg_key, (("PJM", 85.0, True, "EIA"),), ranked_df, chargers_df
        )
        assert build_spy.call_count == 5

        # st.cache_data.clear() invalidates cache
        st.cache_data.clear()
        _build_site_index_cached(cand_key, weights, chg_key, iso_key, ranked_df, chargers_df)
        assert build_spy.call_count == 6


def test_site_dossier_has_no_iterrows_calls():
    source = (REPO_ROOT / "simulator" / "site_dossier.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    iterrows_calls = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and node.attr == "iterrows"
    ]
    assert iterrows_calls == [], f"Found iterrows() calls at lines: {iterrows_calls}"


def test_render_dossier_section_passes_o1_valid_ids_and_lazily_resolves_selected_site():
    ranked_df = pd.DataFrame(
        [
            {
                "site_title": "Alpha Station",
                "source_lat": 40.4406,
                "source_lon": -79.9959,
                "status": "Critical Grid Stress",
                "suitability_score": 92.5,
            }
        ],
        index=[55],
    )
    chargers_df = pd.DataFrame(
        [
            {
                "station_name": "Fresno DCFC",
                "lat": 37.25,
                "lon": -119.6,
                "ev_network": "Electrify America",
                "ports_display": "6",
                "ports": 6,
            }
        ],
        index=[88],
    )
    site_index = build_site_index(ranked_df, chargers_df)
    target_charger_id = "charger:Fresno DCFC:37.25000:-119.60000"

    class _DummyCol:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    fake_st = SimpleNamespace(
        session_state={"national_site_source": "selector"},
        markdown=lambda *a, **kw: None,
        columns=lambda spec: [_DummyCol() for _ in range(len(spec))],
    )

    captured_sync: dict[str, object] = {}
    captured_select: dict[str, object] = {}
    captured_dossier: dict[str, object] = {}

    def _fake_sync(**kwargs):
        captured_sync.update(kwargs)
        return target_charger_id

    def _fake_select(**kwargs):
        captured_select.update(kwargs)
        return target_charger_id

    def _fake_render_site_dossier(**kwargs):
        captured_dossier.update(kwargs)

    fake_a11y = SimpleNamespace(
        sync_selection_from_map=_fake_sync,
        render_synced_selectbox=_fake_select,
        focus_map_on=lambda *a, **kw: None,
    )

    with (
        patch("simulator.site_dossier._a11y_controls", fake_a11y),
        patch("simulator.site_dossier.render_heading"),
        patch("simulator.site_dossier.render_site_dossier", side_effect=_fake_render_site_dossier),
    ):
        render_dossier_section(
            selected_site=None,
            site_type=None,
            table_selection=None,
            ranked_df=ranked_df,
            chargers_df=chargers_df,
            focus_point=None,
            centroid=SimpleNamespace(x=-98.5, y=39.8),
            dynamic_zoom=5.0,
            tract_table_available=False,
            live_lookup_enabled=False,
            summary_iso_loads={},
            load_fetcher=lambda code: (70.0, False, "Baseline"),
            site_index=site_index,
            st_mod=fake_st,
        )

    assert isinstance(captured_sync["valid_ids"], Mapping)
    assert captured_sync["valid_ids"] is site_index.site_positions
    assert captured_select["options"] is site_index.site_ids
    assert captured_select["valid_ids"] is site_index.site_positions
    assert captured_dossier["site_type"] == "charger"
    assert captured_dossier["selected_site"]["station_name"] == "Fresno DCFC"
    assert captured_dossier["selected_site"]["ports"] == 6
