"""Unit, regression, and AppTest coverage for cached static PyDeck base layers and dynamic overlays."""

from __future__ import annotations

import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import national_grid_simulator as ngs
from simulator import map_rendering as mr


@pytest.fixture(autouse=True)
def _clear_caches():
    st.cache_data.clear()
    st.cache_resource.clear()
    yield
    st.cache_data.clear()
    st.cache_resource.clear()


def _make_candidates_df(count: int = 12) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "site_name": f"Station {i}",
                "site_title": f"Station {i}",
                "source_lon": -97.9 + i * 0.12,
                "source_lat": 30.1 + i * 0.09,
                "target_lon": -97.85 + i * 0.12,
                "target_lat": 30.15 + i * 0.09,
                "nearest_charger": f"Hub {i}",
                "dist_miles": 1.2 + i * 0.35,
                "trans_dist_miles": 0.4 + i * 0.1,
                "real_grid_stress": 95.0 - i * 3.0,
                "suitability_score": 96.0 - i * 4.0,
                "elevation": 800.0 - i * 25.0,
                "status": "Critical Transmission Constraint",
                "dist_miles_str": f"{1.2 + i * 0.35:.2f}",
                "trans_dist_miles_str": f"{0.4 + i * 0.1:.2f}",
                "stress_display": f"{95.0 - i * 3.0:.1f} / 100",
                "site_iso_name": "ERCOT (Texas)",
                "site_iso_code": "ERCO",
                "site_load_display": "74.2% (Live EIA-930)",
                "pillar_color": [255, 107, 158, 255],
                "arc_color": [255, 107, 158, 210],
                "arc_target_color": [86, 227, 159, 210],
            }
            for i in range(count)
        ]
    )


def _make_chargers_df(count: int = 12) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "station_name": f"Hub {i}",
                "site_title": f"Hub {i}",
                "lon": -97.85 + i * 0.12,
                "lat": 30.15 + i * 0.09,
                "ports": 8,
                "ev_network": "Tesla",
                "status": "Active DC Fast-Charging Hub",
                "dist_miles": 0.0,
                "dist_miles_str": "0.00",
                "trans_dist_miles_str": "0.00",
                "stress_display": "Active Hub",
                "site_iso_name": "ERCOT (Texas)",
                "site_iso_code": "ERCO",
                "site_load_display": "74.2% (Live EIA-930)",
                "color_core": [86, 227, 159, 255],
                "color_halo": [86, 227, 159, 180],
            }
            for i in range(count)
        ]
    )


def _make_transmission_df() -> pd.DataFrame:
    rows = [
        (
            500,
            json.dumps(
                {
                    "type": "LineString",
                    "coordinates": [[-97.9, 30.1], [-97.1, 30.9]],
                }
            ),
        ),
        (
            138,
            json.dumps(
                {
                    "type": "LineString",
                    "coordinates": [[-97.8, 30.0], [-97.2, 30.7]],
                }
            ),
        ),
    ]
    return ngs.extract_transmission_paths(rows)


def test_map_layer_cache_constants_are_bounded() -> None:
    assert mr.MAP_LAYER_CACHE_TTL > 0
    assert mr.MAP_LAYER_CACHE_MAX_ENTRIES > 0
    assert ngs.MAP_LAYER_CACHE_TTL == mr.MAP_LAYER_CACHE_TTL
    assert ngs.MAP_LAYER_CACHE_MAX_ENTRIES == mr.MAP_LAYER_CACHE_MAX_ENTRIES


def test_vectorized_rgba_normalization_handles_uniform_rgb_rgba_arrays_and_fallback() -> None:
    fallback = [10, 20, 30, 200]
    uniform = [86, 227, 159, 255]
    s_uniform = pd.Series([uniform] * 5)
    assert mr._normalize_rgba_series(s_uniform, fallback) == [uniform] * 5

    s_rgb = pd.Series([[1, 2, 3], [4, 5, 6]])
    assert mr._normalize_rgba_series(s_rgb, fallback) == [[1, 2, 3, 200], [4, 5, 6, 200]]

    s_rgba_np = pd.Series([np.array([10, 20, 30, 40]), (50, 60, 70, 80)])
    assert mr._normalize_rgba_series(s_rgba_np, fallback) == [[10, 20, 30, 40], [50, 60, 70, 80]]

    s_mixed = pd.Series([[1, 2, 3], [4, 5, 6, 7], None, "bad", [9, 10]])
    assert mr._normalize_rgba_series(s_mixed, fallback) == [
        [1, 2, 3, 200],
        [4, 5, 6, 7],
        [10, 20, 30, 200],
        [10, 20, 30, 200],
        [10, 20, 30, 200],
    ]


def test_vectorized_coord_matching_handles_rounding_and_non_finite() -> None:
    lats = pd.Series([30.123454, 30.5, float("nan"), None, float("inf")])
    lons = pd.Series([-97.654321, -97.5, -97.1, -97.2, -97.3])
    targets = mr._coord_tuples_to_keys({(30.12345, -97.65432)})
    mask = mr._match_coord_keys(lats, lons, targets)
    assert mask.tolist() == [True, False, False, False, False]


@pytest.mark.parametrize("render_mode", mr.RENDER_MODES)
def test_cache_reuses_base_layers_across_selection_pin_and_same_bucket_zoom(
    render_mode: str,
) -> None:
    cand_df = _make_candidates_df(10)
    chg_df = _make_chargers_df(10)
    trans_df = _make_transmission_df()
    cache_key = ("region_ercot_v1",)

    counts = {"bucket": 0, "density": 0, "arc_filter": 0}
    orig_bucket = mr._bucket_points_for_lod
    orig_density = mr._build_all_points_density_df
    orig_arc_filter = mr._filter_valid_arc_endpoints

    def _count_bucket(*args, **kwargs):
        counts["bucket"] += 1
        return orig_bucket(*args, **kwargs)

    def _count_density(*args, **kwargs):
        counts["density"] += 1
        return orig_density(*args, **kwargs)

    def _count_arc_filter(*args, **kwargs):
        counts["arc_filter"] += 1
        return orig_arc_filter(*args, **kwargs)

    with (
        patch.object(mr, "_bucket_points_for_lod", side_effect=_count_bucket),
        patch.object(mr, "_build_all_points_density_df", side_effect=_count_density),
        patch.object(mr, "_filter_valid_arc_endpoints", side_effect=_count_arc_filter),
    ):
        # Cold miss
        layers_1, notes_1 = mr.build_viewport_deck_layers(
            trans_df=trans_df,
            candidates_df=cand_df,
            chargers_df=chg_df,
            show_transmission=True,
            show_arcs=True,
            show_candidates=True,
            show_chargers=True,
            zoom=5.2,
            render_mode=render_mode,
            is_stress_mode=True,
            base_layer_cache_key=cache_key,
        )
        cold_counts = dict(counts)
        assert notes_1["selected_rendered"] == 0
        assert notes_1["pinned_rendered"] == 0
        assert len(layers_1) >= 2

        # Rerun 1: click a site (selected_site changes) -> 0 base recomputations
        layers_2, notes_2 = mr.build_viewport_deck_layers(
            trans_df=trans_df,
            candidates_df=cand_df,
            chargers_df=chg_df,
            show_transmission=True,
            show_arcs=True,
            show_candidates=True,
            show_chargers=True,
            zoom=5.2,
            render_mode=render_mode,
            is_stress_mode=True,
            selected_site=cand_df.iloc[0].to_dict(),
            base_layer_cache_key=cache_key,
        )
        assert counts == cold_counts
        assert notes_2["selected_rendered"] == 1
        assert layers_2[-1].id == "active_selected_site"

        # Rerun 2: pin finalists + nudge raw zoom inside same <6.5 bucket -> 0 base recomputations
        layers_3, notes_3 = mr.build_viewport_deck_layers(
            trans_df=trans_df,
            candidates_df=cand_df,
            chargers_df=chg_df,
            show_transmission=True,
            show_arcs=True,
            show_candidates=True,
            show_chargers=True,
            zoom=6.1,
            render_mode=render_mode,
            is_stress_mode=True,
            selected_site=cand_df.iloc[1].to_dict(),
            pinned_sites=[cand_df.iloc[0].to_dict(), cand_df.iloc[2].to_dict()],
            base_layer_cache_key=cache_key,
        )
        assert counts == cold_counts
        assert notes_3["selected_rendered"] == 1
        assert notes_3["pinned_rendered"] == 2
        assert [layer.id for layer in layers_3[-2:]] == [
            "pinned_comparison_sites",
            "active_selected_site",
        ]


def test_cache_invalidates_on_zoom_threshold_mode_basemap_focus_and_dataset_key() -> None:
    cand_df = _make_candidates_df(8)
    chg_df = _make_chargers_df(8)
    trans_df = _make_transmission_df()

    arc_filter_calls = 0
    orig_arc_filter = mr._filter_valid_arc_endpoints

    def _count_arc_filter(*args, **kwargs):
        nonlocal arc_filter_calls
        arc_filter_calls += 1
        return orig_arc_filter(*args, **kwargs)

    common = {
        "trans_df": trans_df,
        "candidates_df": cand_df,
        "chargers_df": chg_df,
        "show_transmission": True,
        "show_arcs": True,
        "show_candidates": True,
        "show_chargers": True,
        "is_stress_mode": True,
    }

    with patch.object(mr, "_filter_valid_arc_endpoints", side_effect=_count_arc_filter):
        # 1. Cold build at zoom 6.0 (< 6.5 -> backbone transmission only)
        _, n1 = mr.build_viewport_deck_layers(
            **common,
            zoom=6.0,
            render_mode="Bucketed LOD Columns (Fastest)",
            basemap_style="Positron",
            focus_point=None,
            base_layer_cache_key=("ds_v1",),
        )
        assert arc_filter_calls == 1
        assert n1["transmission_rendered"] == 1

        # 2. Cross transmission zoom threshold (6.0 -> 6.6) -> cache miss
        _, n2 = mr.build_viewport_deck_layers(
            **common,
            zoom=6.6,
            render_mode="Bucketed LOD Columns (Fastest)",
            basemap_style="Positron",
            focus_point=None,
            base_layer_cache_key=("ds_v1",),
        )
        assert arc_filter_calls == 2
        assert n2["transmission_rendered"] == 2

        # 3. Change basemap style -> cache miss
        mr.build_viewport_deck_layers(
            **common,
            zoom=6.6,
            render_mode="Bucketed LOD Columns (Fastest)",
            basemap_style="Dark Matter",
            focus_point=None,
            base_layer_cache_key=("ds_v1",),
        )
        assert arc_filter_calls == 3

        # 4. Change focus_point -> cache miss
        mr.build_viewport_deck_layers(
            **common,
            zoom=6.6,
            render_mode="Bucketed LOD Columns (Fastest)",
            basemap_style="Dark Matter",
            focus_point=(30.2, -97.7),
            base_layer_cache_key=("ds_v1",),
        )
        assert arc_filter_calls == 4

        # 5. Change dataset signature -> cache miss
        mr.build_viewport_deck_layers(
            **common,
            zoom=6.6,
            render_mode="Bucketed LOD Columns (Fastest)",
            basemap_style="Dark Matter",
            focus_point=(30.2, -97.7),
            base_layer_cache_key=("ds_v2",),
        )
        assert arc_filter_calls == 5

        # 6. HexagonLayer zoom threshold crossing (6.8 -> 7.2) -> radius shrinks and cache misses
        hex_coarse, _ = mr.build_viewport_deck_layers(
            **common,
            zoom=6.8,
            render_mode="HexagonLayer (All Points)",
            hex_radius_m=2000,
            base_layer_cache_key=("ds_v2",),
        )
        assert arc_filter_calls == 6
        hex_fine, _ = mr.build_viewport_deck_layers(
            **common,
            zoom=7.2,
            render_mode="HexagonLayer (All Points)",
            hex_radius_m=2000,
            base_layer_cache_key=("ds_v2",),
        )
        assert arc_filter_calls == 7
        coarse_layer = next(layer for layer in hex_coarse if layer.id == "all_points_hexagon")
        fine_layer = next(layer for layer in hex_fine if layer.id == "all_points_hexagon")
        assert coarse_layer.radius == 2000
        assert fine_layer.radius == 900


def test_dynamic_restoration_recovers_lod_dropped_candidate_arc_and_charger_without_mutating_cache() -> (
    None
):
    cand_df = _make_candidates_df(10)
    chg_df = _make_chargers_df(10)
    trans_df = _make_transmission_df()

    cand_before = cand_df.copy(deep=True)
    chg_before = chg_df.copy(deep=True)
    trans_before = trans_df.copy(deep=True)

    # Low-priority candidate #9 will be dropped when LOD cap is 3
    dropped_site = cand_df.iloc[9].to_dict()
    cache_key = ("lod_restore_test",)

    with (
        patch.object(mr, "LOD_CANDIDATE_RENDER_CAP", 3),
        patch.object(mr, "LOD_CHARGER_RENDER_CAP", 3),
    ):
        # 1. Populate static cache with no selection
        base_layers, base_notes = mr.build_viewport_deck_layers(
            trans_df=trans_df,
            candidates_df=cand_df,
            chargers_df=chg_df,
            show_transmission=False,
            show_arcs=True,
            show_candidates=True,
            show_chargers=True,
            zoom=8.0,
            render_mode="Bucketed LOD Columns (Fastest)",
            is_stress_mode=True,
            top_n_arcs=2,
            base_layer_cache_key=cache_key,
        )
        assert base_notes["bucketed"] is True
        assert base_notes["candidates_rendered"] == 3
        base_cand_titles = {
            row["site_title"]
            for row in next(layer for layer in base_layers if layer.id == "candidate_sites").data
        }
        assert "Station 9" not in base_cand_titles

        # 2. Select the LOD-dropped site -> candidate, arc, and target charger must be restored
        sel_layers, sel_notes = mr.build_viewport_deck_layers(
            trans_df=trans_df,
            candidates_df=cand_df,
            chargers_df=chg_df,
            show_transmission=False,
            show_arcs=True,
            show_candidates=True,
            show_chargers=True,
            zoom=8.0,
            render_mode="Bucketed LOD Columns (Fastest)",
            is_stress_mode=True,
            top_n_arcs=2,
            selected_site=dropped_site,
            base_layer_cache_key=cache_key,
        )
        sel_by_id = {layer.id: layer for layer in sel_layers}
        assert sel_notes["candidates_rendered"] == 4
        assert sel_notes["selected_rendered"] == 1
        assert "Station 9" in {row["site_title"] for row in sel_by_id["candidate_sites"].data}
        # Promoted priority arc must be present in charger_distance_arcs
        arc_sources = {
            (round(row["source_lat"], 5), round(row["source_lon"], 5))
            for row in sel_by_id["charger_distance_arcs"].data
        }
        assert (
            round(dropped_site["source_lat"], 5),
            round(dropped_site["source_lon"], 5),
        ) in arc_sources
        # Target charger Hub 9 must be restored into charger_core
        assert "Hub 9" in {row["site_title"] for row in sel_by_id["charger_core"].data}

        # 3. Call again with no selection -> cached base payload must be completely unmutated
        after_layers, after_notes = mr.build_viewport_deck_layers(
            trans_df=trans_df,
            candidates_df=cand_df,
            chargers_df=chg_df,
            show_transmission=False,
            show_arcs=True,
            show_candidates=True,
            show_chargers=True,
            zoom=8.0,
            render_mode="Bucketed LOD Columns (Fastest)",
            is_stress_mode=True,
            top_n_arcs=2,
            base_layer_cache_key=cache_key,
        )
        assert after_notes["candidates_rendered"] == 3
        after_cand_titles = {
            row["site_title"]
            for row in next(layer for layer in after_layers if layer.id == "candidate_sites").data
        }
        assert "Station 9" not in after_cand_titles

    pd.testing.assert_frame_equal(cand_df, cand_before)
    pd.testing.assert_frame_equal(chg_df, chg_before)
    pd.testing.assert_frame_equal(trans_df, trans_before)


def _run_app_entrypoint() -> None:
    import national_grid_simulator as app_mod

    app_mod.render_app()


def test_apptest_interactive_reruns_reuse_cached_pydeck_base_layers() -> None:
    """Interactive view reruns in render_app reuse cached base layers; mode/basemap changes invalidate."""
    from tests.test_staged_enrichment_ranking_cache import (
        _find_radio,
        _find_slider,
        _instrumented_app_env,
    )

    eia_box: list[tuple[float | None, str | None]] = [(88.0, None)]
    arc_filter_calls = 0
    orig_arc_filter = mr._filter_valid_arc_endpoints

    def _count_arc_filter(*args, **kwargs):
        nonlocal arc_filter_calls
        arc_filter_calls += 1
        return orig_arc_filter(*args, **kwargs)

    with (
        _instrumented_app_env(eia_box),
        patch.object(mr, "_filter_valid_arc_endpoints", side_effect=_count_arc_filter),
    ):
        at = AppTest.from_function(_run_app_entrypoint, default_timeout=30)
        at.secrets["DATABASE_URL"] = "postgresql://fake/db"
        at.secrets["EIA_API_KEY"] = "fake-key"
        at.run()
        assert not at.exception
        assert arc_filter_calls == 1

        # Camera pitch & rotation reruns hit the static PyDeck base layer cache
        _find_slider(at, "Camera Pitch").set_value(45).run()
        assert not at.exception
        _find_slider(at, "Camera Rotation").set_value(20).run()
        assert not at.exception
        assert arc_filter_calls == 1

        # Changing basemap style invalidates the static base layer cache
        basemap_selector = at.sidebar.selectbox(key="basemap_style_selector")
        next_basemap = "Positron" if basemap_selector.value != "Positron" else "Dark Matter"
        basemap_selector.select(next_basemap).run()
        assert not at.exception
        assert arc_filter_calls == 2

        # Changing Layer Mode invalidates the static base layer cache
        _find_radio(at, "Layer Mode").set_value("HexagonLayer (All Points)").run()
        assert not at.exception
        assert arc_filter_calls == 3
