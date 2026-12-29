"""Unit tests for map focus reset, Zoom to Bin, HexagonLayer tooltips, ranked arcs, and dynamic legend."""

from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd

import national_grid_simulator as ngs
from grid_domain import build_map_legend_html
from shortlist_utils import compute_suitability_scores

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = REPO_ROOT / "national_grid_simulator.py"


def _sample_candidates_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "site_title": "Desert Site A",
                "site_name": "Desert Site A",
                "source_lon": -80.01,
                "source_lat": 40.44,
                "target_lon": -79.99,
                "target_lat": 40.45,
                "nearest_charger": "Hub 1",
                "dist_miles": 4.8,
                "trans_dist_miles": 2.4,
                "real_grid_stress": 92.0,
                "is_j40_dac": False,
                "elevation": 420.0,
                "pillar_color": [255, 107, 158, 255],
                "arc_color": [255, 107, 158, 210],
                "arc_target_color": [86, 227, 159, 210],
            },
            {
                "site_title": "Equity Site B",
                "site_name": "Equity Site B",
                "source_lon": -80.05,
                "source_lat": 40.46,
                "target_lon": -80.02,
                "target_lat": 40.47,
                "nearest_charger": "Hub 2",
                "dist_miles": 0.6,
                "trans_dist_miles": 0.4,
                "real_grid_stress": 48.0,
                "is_j40_dac": True,
                "elevation": 160.0,
                "pillar_color": [86, 180, 233, 235],
                "arc_color": [86, 180, 233, 200],
                "arc_target_color": [86, 227, 159, 210],
            },
            {
                "site_title": "Mid Site C",
                "site_name": "Mid Site C",
                "source_lon": -80.09,
                "source_lat": 40.48,
                "target_lon": -80.07,
                "target_lat": 40.49,
                "nearest_charger": "Hub 3",
                "dist_miles": 1.8,
                "trans_dist_miles": 1.2,
                "real_grid_stress": 70.0,
                "is_j40_dac": False,
                "elevation": 260.0,
                "pillar_color": [245, 166, 35, 245],
                "arc_color": [245, 166, 35, 205],
                "arc_target_color": [86, 227, 159, 210],
            },
        ]
    )


def _sample_chargers_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "site_title": "Hub 1",
                "lon": -79.99,
                "lat": 40.45,
                "color_core": [86, 227, 159, 255],
                "color_halo": [86, 227, 159, 180],
            }
        ]
    )


def test_sync_focus_state_clears_focus_on_region_and_boundary_changes():
    state: dict[str, object] = {
        "active_scope_signature": "region:PJM:poly_pjm",
        "lod_focus_point": (40.44, -79.99),
        "lod_focus_render_mode": ngs.RENDER_MODES[0],
    }

    # Same scope preserves local focus
    changed = ngs.sync_focus_state_for_scope(state, "region:PJM:poly_pjm")
    assert changed is False
    assert state["lod_focus_point"] == (40.44, -79.99)
    assert state["lod_focus_render_mode"] == ngs.RENDER_MODES[0]

    # Switching Regional Balancing Authority clears focus
    changed = ngs.sync_focus_state_for_scope(state, "region:MISO:poly_miso")
    assert changed is True
    assert "lod_focus_point" not in state
    assert "lod_focus_render_mode" not in state
    assert state["active_scope_signature"] == "region:MISO:poly_miso"

    # Drawing a new Custom Boundary polygon clears focus
    state["lod_focus_point"] = (41.88, -87.63)
    state["lod_focus_render_mode"] = ngs.RENDER_MODES[0]
    changed = ngs.sync_focus_state_for_scope(state, "custom:custom:poly_custom_1")
    assert changed is True
    assert "lod_focus_point" not in state
    assert "lod_focus_render_mode" not in state


def test_reset_drawn_boundary_state_clears_focus_and_scope():
    state: dict[str, object] = {
        "drawn_polygon_geojson": {"type": "Polygon", "coordinates": []},
        "interactive_map_Positron_0": {"last_active_drawing": {}},
        "lod_focus_point": (40.44, -79.99),
        "lod_focus_render_mode": ngs.RENDER_MODES[0],
        "active_scope_signature": "custom:custom:poly_1",
        "draw_reset_nonce": 2,
    }

    ngs.reset_drawn_boundary_state(state)

    assert "drawn_polygon_geojson" not in state
    assert "interactive_map_Positron_0" not in state
    assert "lod_focus_point" not in state
    assert "lod_focus_render_mode" not in state
    assert "active_scope_signature" not in state
    assert state["draw_reset_nonce"] == 3


def test_zoom_to_bin_switches_effective_render_mode_to_clickable_columns():
    hex_mode = "HexagonLayer (All Points)"
    lod_mode = "Bucketed LOD Columns (Fastest)"

    # Before Zoom to Bin, stays in HexagonLayer
    assert ngs.resolve_effective_render_mode(hex_mode, None, None) == hex_mode

    # After Zoom to Bin, switches to Bucketed LOD Columns
    effective = ngs.resolve_effective_render_mode(hex_mode, (40.44, -79.99), lod_mode)
    assert effective == lod_mode

    # Build layers in effective mode and verify clickable ColumnLayer is rendered instead of HexagonLayer
    ranked_df = compute_suitability_scores(_sample_candidates_df())
    layers, _ = ngs.build_viewport_deck_layers(
        trans_df=pd.DataFrame(),
        candidates_df=ranked_df,
        chargers_df=_sample_chargers_df(),
        show_transmission=False,
        show_arcs=True,
        show_candidates=True,
        show_chargers=True,
        zoom=10.5,
        render_mode=effective,
        is_stress_mode=True,
        focus_point=(40.44, -79.99),
    )
    layer_types = {layer.type for layer in layers}
    assert "ColumnLayer" in layer_types
    assert "HexagonLayer" not in layer_types

    # User switching sidebar mode to HeatmapLayer is respected even while zoomed
    assert (
        ngs.resolve_effective_render_mode("HeatmapLayer (All Points)", (40.44, -79.99), lod_mode)
        == "HeatmapLayer (All Points)"
    )


def test_hexagon_tooltip_ignores_active_non_pickable_arcs():
    ranked_df = compute_suitability_scores(_sample_candidates_df())
    layers, lod_notes = ngs.build_viewport_deck_layers(
        trans_df=pd.DataFrame(),
        candidates_df=ranked_df,
        chargers_df=_sample_chargers_df(),
        show_transmission=False,
        show_arcs=True,
        show_candidates=True,
        show_chargers=True,
        zoom=6.0,
        render_mode="HexagonLayer (All Points)",
        is_stress_mode=True,
    )

    assert lod_notes["arcs_rendered"] > 0
    arc_layers = [layer for layer in layers if layer.type == "ArcLayer"]
    assert len(arc_layers) == 1
    assert arc_layers[0].pickable is False

    hex_tooltip = ngs.build_deck_tooltip("HexagonLayer (All Points)")
    assert "Aggregated Density Bin" in hex_tooltip["html"]
    assert "{elevationValue}" in hex_tooltip["html"]
    assert "{colorValue}" in hex_tooltip["html"]
    assert "{site_title}" not in hex_tooltip["html"]
    assert "{status}" not in hex_tooltip["html"]
    assert "{dist_miles_str}" not in hex_tooltip["html"]
    assert "{site_iso_name}" not in hex_tooltip["html"]

    col_tooltip = ngs.build_deck_tooltip("Bucketed LOD Columns (Fastest)")
    assert "{site_title}" in col_tooltip["html"]


def test_suitability_ranking_weights_control_top_n_impact_arcs():
    base_df = _sample_candidates_df()
    chargers_df = _sample_chargers_df()

    ev_desert_ranked = compute_suitability_scores(
        base_df,
        {"ev_desert": 100.0, "grid_proximity": 0.0, "justice40": 0.0},
    )
    equity_ranked = compute_suitability_scores(
        base_df,
        {"ev_desert": 0.0, "grid_proximity": 0.0, "justice40": 100.0},
    )

    ev_layers, _ = ngs.build_viewport_deck_layers(
        trans_df=pd.DataFrame(),
        candidates_df=ev_desert_ranked,
        chargers_df=chargers_df,
        show_transmission=False,
        show_arcs=True,
        show_candidates=True,
        show_chargers=True,
        zoom=6.0,
        render_mode="Bucketed LOD Columns (Fastest)",
        is_stress_mode=True,
        top_n_arcs=1,
    )
    equity_layers, _ = ngs.build_viewport_deck_layers(
        trans_df=pd.DataFrame(),
        candidates_df=equity_ranked,
        chargers_df=chargers_df,
        show_transmission=False,
        show_arcs=True,
        show_candidates=True,
        show_chargers=True,
        zoom=6.0,
        render_mode="Bucketed LOD Columns (Fastest)",
        is_stress_mode=True,
        top_n_arcs=1,
    )

    ev_arc_data = next(layer for layer in ev_layers if layer.type == "ArcLayer").data
    equity_arc_data = next(layer for layer in equity_layers if layer.type == "ArcLayer").data

    assert [(row["source_lon"], row["source_lat"]) for row in ev_arc_data] == [(-80.01, 40.44)]
    assert [(row["source_lon"], row["source_lat"]) for row in equity_arc_data] == [(-80.05, 40.46)]


def test_dynamic_legend_hides_disabled_layers_and_supports_density_modes():
    # Backward-compatible default two-argument call
    default_html = build_map_legend_html(is_stress_mode=True, show_arcs=True)
    assert 'role="region"' in default_html
    assert 'aria-label="Map Legend"' in default_html
    assert "Critical Transmission Constraint" in default_html
    assert "Active DC Fast-Charging Hub" in default_html
    assert "Transmission Line Voltages" in default_html
    assert "Charger Distance Connection" in default_html
    assert "rem" in default_html

    # Hide transmission lines
    no_trans_html = build_map_legend_html(
        is_stress_mode=True,
        show_arcs=True,
        show_candidates=True,
        show_chargers=True,
        show_transmission=False,
    )
    assert "Transmission Line Voltages" not in no_trans_html
    assert "500 kV" not in no_trans_html
    assert "Critical Transmission Constraint" in no_trans_html
    assert "Active DC Fast-Charging Hub" in no_trans_html

    # Existing EV Charging Hubs Only (no candidates, no arcs)
    hubs_only_html = build_map_legend_html(
        is_stress_mode=False,
        show_arcs=True,
        show_candidates=False,
        show_chargers=True,
        show_transmission=False,
    )
    assert "Active DC Fast-Charging Hub" in hubs_only_html
    assert "EV Charging Desert" not in hubs_only_html
    assert "Charger Distance Connection" not in hubs_only_html
    assert "Transmission Line Voltages" not in hubs_only_html

    # Candidate Retrofits Only (no hub marker, arcs still shown)
    candidates_only_html = build_map_legend_html(
        is_stress_mode=False,
        show_arcs=True,
        show_candidates=True,
        show_chargers=False,
        show_transmission=False,
    )
    assert "EV Charging Desert" in candidates_only_html
    assert "Charger Distance Connection" in candidates_only_html
    assert "Active DC Fast-Charging Hub" not in candidates_only_html

    # HexagonLayer mode
    hex_html = build_map_legend_html(
        is_stress_mode=True,
        show_arcs=True,
        show_candidates=True,
        show_chargers=True,
        show_transmission=True,
        render_mode="HexagonLayer (All Points)",
    )
    assert "Aggregated Hexagon Bins" in hex_html
    assert "elevationValue" in hex_html
    assert "colorValue" in hex_html
    assert "Zoom to Bin" in hex_html
    assert "Tall column" not in hex_html
    assert "flat green marker" not in hex_html
    assert "Transmission Line Voltages" in hex_html

    # HeatmapLayer mode
    heat_html = build_map_legend_html(
        is_stress_mode=False,
        show_arcs=False,
        show_candidates=True,
        show_chargers=False,
        show_transmission=False,
        render_mode="HeatmapLayer (All Points)",
    )
    assert "Continuous Spatial Heatmap" in heat_html
    assert "Candidate Sites Only" in heat_html
    assert "Tall column" not in heat_html
    assert "Transmission Line Voltages" not in heat_html
    assert "Charger Distance Connection" not in heat_html


def test_render_app_wires_ranked_df_reset_button_and_dynamic_legend():
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)

    # build_viewport_deck_layers receives ranked_df, not unranked df
    assert "candidates_df=ranked_df" in source
    assert "candidates_df=df," not in source

    # Reset ISO View is rendered when focus_point is active outside if selected_site:
    reset_button_lines = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "button"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "🌐 Reset ISO View"
    ]
    assert reset_button_lines
    selected_site_line = (
        source[
            : source.index("selected_site, site_type = parse_map_selection(map_selection)")
        ].count("\n")
        + 1
    )
    assert min(reset_button_lines) < selected_site_line

    # build_map_legend_html call passes show_candidates, show_chargers, show_transmission, render_mode
    legend_call_found = False
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "build_map_legend_html"
        ):
            kw_names = {kw.arg for kw in node.keywords}
            if {
                "is_stress_mode",
                "show_arcs",
                "show_candidates",
                "show_chargers",
                "show_transmission",
                "render_mode",
            }.issubset(kw_names):
                legend_call_found = True
    assert legend_call_found
