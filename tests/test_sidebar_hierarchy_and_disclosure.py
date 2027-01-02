"""Tests for domain-first sidebar hierarchy, conditional disclosure, and unified uncapped guards."""

from __future__ import annotations

import html
import re

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from grid_domain import CONTROL_SHOW_ARCS, CONTROL_UPLOAD_CUSTOM_SITES
from simulator.map_rendering import (
    DEFAULT_TOP_N_ARCS,
    MAX_SAFE_ARCS,
    RENDER_MODES,
    build_viewport_deck_layers,
)
from simulator.sidebar import RENDER_MODE_LABELS


def _sidebar_apptest_script() -> None:
    import streamlit as st

    from simulator.sidebar import render_sidebar

    state = render_sidebar(st_mod=st)
    st.session_state["_sidebar_state"] = {
        "input_mode": state.input_mode,
        "full_iso_mode": state.full_iso_mode,
        "render_mode": state.render_mode,
        "hex_radius_m": state.hex_radius_m,
        "hex_elevation_scale": state.hex_elevation_scale,
        "top_n_arcs": state.top_n_arcs,
        "uncapped_all_points": state.uncapped_all_points,
        "force_arcs": state.force_arcs,
        "layer_focus": state.layer_focus,
        "show_arcs": state.show_arcs,
        "camera_pitch": state.camera_pitch,
        "camera_bearing": state.camera_bearing,
    }


def _find_widget(widgets, label: str):
    for widget in widgets:
        if widget.label == label:
            return widget
    return None


def test_sidebar_default_load_shows_four_primary_sections_in_domain_order() -> None:
    at = AppTest.from_function(_sidebar_apptest_script)
    at.run()
    assert not at.exception

    h2_headings: list[str] = []
    for md in at.sidebar.markdown:
        match = re.search(r"<h2[^>]*>(.*?)</h2>", md.value, flags=re.DOTALL)
        if match:
            clean = html.unescape(re.sub(r"<[^>]+>", "", match.group(1))).strip()
            h2_headings.append(clean)

    assert len(h2_headings) == 4
    assert "Study Area" in h2_headings[0]
    assert "Equity & Policy Filters" in h2_headings[1]
    assert "Suitability Ranking Weights" in h2_headings[2]
    assert "Map Display" in h2_headings[3]

    # Duplicate uncapped checkbox is removed
    checkbox_labels = [cb.label for cb in at.sidebar.checkbox]
    assert not any("Uncapped All-Points" in label for label in checkbox_labels)
    assert not any("Bypass LOD Bucketing" in label for label in checkbox_labels)

    # Hexagon sliders are hidden in default mode
    slider_labels = [sl.label for sl in at.sidebar.slider]
    assert "Hexagon Bin Radius (m)" not in slider_labels
    assert "Hexagon Elevation Scale" not in slider_labels

    # SidebarState preserves safe fallback values
    state = at.session_state["_sidebar_state"]
    assert state["hex_radius_m"] == 1800
    assert state["hex_elevation_scale"] == 8.0
    assert state["uncapped_all_points"] is False
    assert state["full_iso_mode"] is True


def test_render_mode_labels_are_plain_english_while_preserving_internal_ids() -> None:
    assert set(RENDER_MODE_LABELS.keys()) == set(RENDER_MODES)
    for internal_id, display_label in RENDER_MODE_LABELS.items():
        assert internal_id in RENDER_MODES
        assert "LOD" not in display_label
        assert "HexagonLayer" not in display_label
        assert "HeatmapLayer" not in display_label
        assert "Bypass" not in display_label


@pytest.mark.parametrize(
    "mode",
    [
        "Bucketed LOD Columns (Fastest)",
        "Uncapped Scatter / Columns (All Points)",
        "HeatmapLayer (All Points)",
    ],
)
def test_hexagon_sliders_hidden_outside_hexagon_mode(mode: str) -> None:
    at = AppTest.from_function(_sidebar_apptest_script)
    at.run()
    assert not at.exception

    layer_radio = _find_widget(at.sidebar.radio, "Layer Mode")
    assert layer_radio is not None
    layer_radio.set_value(mode).run()
    assert not at.exception

    slider_labels = [sl.label for sl in at.sidebar.slider]
    assert "Hexagon Bin Radius (m)" not in slider_labels
    assert "Hexagon Elevation Scale" not in slider_labels

    state = at.session_state["_sidebar_state"]
    assert state["hex_radius_m"] == 1800
    assert state["hex_elevation_scale"] == 8.0


def test_hexagon_sliders_visible_only_in_active_hexagon_mode_and_hidden_on_zoom_to_bin() -> None:
    at = AppTest.from_function(_sidebar_apptest_script)
    at.run()
    assert not at.exception

    layer_radio = _find_widget(at.sidebar.radio, "Layer Mode")
    assert layer_radio is not None
    layer_radio.set_value("HexagonLayer (All Points)").run()
    assert not at.exception

    slider_labels = [sl.label for sl in at.sidebar.slider]
    assert "Hexagon Bin Radius (m)" in slider_labels
    assert "Hexagon Elevation Scale" in slider_labels

    # Simulate Zoom-to-Bin focus overriding HexagonLayer
    at.session_state["lod_focus_point"] = (40.44, -79.99)
    at.session_state["lod_focus_render_mode"] = "Bucketed LOD Columns (Fastest)"
    at.run()
    assert not at.exception

    slider_labels_zoomed = [sl.label for sl in at.sidebar.slider]
    assert "Hexagon Bin Radius (m)" not in slider_labels_zoomed
    assert "Hexagon Elevation Scale" not in slider_labels_zoomed
    captions = [cap.value for cap in at.sidebar.caption]
    assert any("Zoom-to-Bin focus" in cap for cap in captions)
    assert at.session_state["_sidebar_state"]["hex_radius_m"] == 1800
    assert at.session_state["_sidebar_state"]["hex_elevation_scale"] == 8.0


def test_uncapped_radio_sets_uncapped_flag_and_shows_safety_caption_with_force_arcs() -> None:
    at = AppTest.from_function(_sidebar_apptest_script)
    at.run()
    assert not at.exception

    force_cb = _find_widget(at.sidebar.checkbox, f"Force Arcs Above {MAX_SAFE_ARCS:,} Candidates")
    assert force_cb is not None
    force_cb.set_value(True).run()
    assert not at.exception

    layer_radio = _find_widget(at.sidebar.radio, "Layer Mode")
    assert layer_radio is not None
    layer_radio.set_value("Uncapped Scatter / Columns (All Points)").run()
    assert not at.exception

    state = at.session_state["_sidebar_state"]
    assert state["uncapped_all_points"] is True
    assert state["force_arcs"] is True
    captions = [cap.value for cap in at.sidebar.caption]
    assert any("safety guard active" in cap.lower() for cap in captions)


def test_unchecking_show_arcs_or_hubs_only_hides_arc_tuning_controls() -> None:
    at = AppTest.from_function(_sidebar_apptest_script)
    at.run()
    assert not at.exception

    force_label = f"Force Arcs Above {MAX_SAFE_ARCS:,} Candidates"
    assert _find_widget(at.sidebar.slider, "Top-N Impact Arcs") is not None
    assert _find_widget(at.sidebar.checkbox, force_label) is not None

    # Uncheck Show Impact Arcs
    show_arcs_cb = _find_widget(at.sidebar.checkbox, CONTROL_SHOW_ARCS)
    assert show_arcs_cb is not None
    show_arcs_cb.set_value(False).run()
    assert not at.exception

    assert _find_widget(at.sidebar.slider, "Top-N Impact Arcs") is None
    assert _find_widget(at.sidebar.checkbox, force_label) is None
    assert at.session_state["_sidebar_state"]["top_n_arcs"] == DEFAULT_TOP_N_ARCS
    assert at.session_state["_sidebar_state"]["force_arcs"] is False

    # Re-enable Show Impact Arcs, then switch Comparative View Mode to Hubs Only
    show_arcs_cb = _find_widget(at.sidebar.checkbox, CONTROL_SHOW_ARCS)
    assert show_arcs_cb is not None
    show_arcs_cb.set_value(True).run()
    assert not at.exception
    assert _find_widget(at.sidebar.slider, "Top-N Impact Arcs") is not None

    layer_focus_radio = _find_widget(at.sidebar.radio, "Comparative View Mode")
    assert layer_focus_radio is not None
    layer_focus_radio.set_value("Existing EV Charging Hubs Only").run()
    assert not at.exception

    assert _find_widget(at.sidebar.slider, "Top-N Impact Arcs") is None
    assert _find_widget(at.sidebar.checkbox, force_label) is None
    assert at.session_state["_sidebar_state"]["top_n_arcs"] == DEFAULT_TOP_N_ARCS
    assert at.session_state["_sidebar_state"]["force_arcs"] is False


def test_upload_custom_sites_hides_full_iso_checkbox_and_preserves_default() -> None:
    at = AppTest.from_function(_sidebar_apptest_script)
    at.run()
    assert not at.exception

    full_iso_label = "Full ISO / Power-Pool Dataset (Ranking & Export)"
    assert _find_widget(at.sidebar.checkbox, full_iso_label) is not None

    mode_radio = _find_widget(at.sidebar.radio, "Selection Mode")
    assert mode_radio is not None
    mode_radio.set_value(CONTROL_UPLOAD_CUSTOM_SITES).run()
    assert not at.exception

    assert _find_widget(at.sidebar.checkbox, full_iso_label) is None
    assert at.session_state["_sidebar_state"]["full_iso_mode"] is True


def test_unified_uncapped_guard_applies_via_render_mode_alone() -> None:
    """Selecting Uncapped Scatter / Columns (All Points) applies transmission & 350-arc guards even when uncapped_all_points=False."""
    trans_df = pd.DataFrame(
        [
            {
                "path": [[-80.0, 40.0], [-79.9, 40.1]],
                "color": [0, 200, 255, 200],
                "width": 2,
                "voltage": 345,
            },
            {
                "path": [[-80.1, 40.0], [-80.0, 40.1]],
                "color": [0, 200, 255, 200],
                "width": 1,
                "voltage": 115,
            },
        ]
    )
    n_cands = 5100
    candidates_df = pd.DataFrame(
        {
            "source_lon": [-80.0 + (i % 100) * 0.001 for i in range(n_cands)],
            "source_lat": [40.0 + (i // 100) * 0.001 for i in range(n_cands)],
            "target_lon": [-79.95] * n_cands,
            "target_lat": [40.05] * n_cands,
            "pillar_color": [[255, 45, 85, 230]] * n_cands,
            "elevation": [100.0] * n_cands,
            "arc_color": [[255, 45, 85, 200]] * n_cands,
            "arc_target_color": [[0, 255, 136, 220]] * n_cands,
            "suitability_score": [float(i) for i in range(n_cands)],
            "dist_miles": [3.0] * n_cands,
            "site_title": [f"Site {i}" for i in range(n_cands)],
            "status": ["EV Desert"] * n_cands,
            "dist_miles_str": ["3.0 mi"] * n_cands,
            "trans_dist_miles_str": ["0.5 mi"] * n_cands,
            "stress_display": ["80%"] * n_cands,
            "site_iso_name": ["PJM"] * n_cands,
            "site_iso_code": ["PJM"] * n_cands,
            "site_load_display": ["80%"] * n_cands,
            "nearest_charger": ["Hub A"] * n_cands,
        }
    )
    chargers_df = pd.DataFrame()

    # In bucketed LOD mode at zoom < 6.5, transmission filters to >=230kV backbone only (1 row)
    _, lod_notes = build_viewport_deck_layers(
        trans_df=trans_df,
        candidates_df=candidates_df,
        chargers_df=chargers_df,
        show_transmission=True,
        show_arcs=True,
        show_candidates=True,
        show_chargers=False,
        zoom=5.0,
        render_mode="Bucketed LOD Columns (Fastest)",
        is_stress_mode=False,
        top_n_arcs=1000,
        uncapped_all_points=False,
        force_arcs=False,
    )
    assert lod_notes["transmission_rendered"] == 1
    assert lod_notes["bucketed"] is True

    # In Uncapped Scatter / Columns (All Points) with uncapped_all_points=False:
    # 1) transmission backbone filter is bypassed (all 2 rows rendered),
    # 2) point bucketing is bypassed (all 5100 candidates rendered),
    # 3) high-density 350-arc cap is applied automatically.
    _, uncapped_notes = build_viewport_deck_layers(
        trans_df=trans_df,
        candidates_df=candidates_df,
        chargers_df=chargers_df,
        show_transmission=True,
        show_arcs=True,
        show_candidates=True,
        show_chargers=False,
        zoom=5.0,
        render_mode="Uncapped Scatter / Columns (All Points)",
        is_stress_mode=False,
        top_n_arcs=1000,
        uncapped_all_points=False,
        force_arcs=False,
    )
    assert uncapped_notes["transmission_rendered"] == 2
    assert uncapped_notes["bucketed"] is False
    assert uncapped_notes["candidates_rendered"] == n_cands
    assert uncapped_notes["arcs_rendered"] == 350
