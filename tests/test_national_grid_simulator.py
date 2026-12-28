"""Tests for map controls, charger selection, basemap persistence, equity removal, and layout."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pydeck as pdk
import pytest
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = REPO_ROOT / "national_grid_simulator.py"


def _sample_candidates_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "site_name": "Liberty Ave Fuel Stop",
                "source_lon": -79.9959,
                "source_lat": 40.4406,
                "nearest_charger": "Pittsburgh Supercharger",
                "nearest_ev_network": "Tesla",
                "nearest_ports": 8,
                "target_lon": -79.9800,
                "target_lat": 40.4450,
                "dist_miles": 2.4,
                "trans_dist_miles": 1.2,
            }
        ]
    )


def _sample_chargers_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "station_name": "Pittsburgh Supercharger",
                "ev_network": "Tesla",
                "ports": 8,
                "lon": -79.9800,
                "lat": 40.4450,
            },
            {
                "station_name": "Null Network Hub",
                "ev_network": None,
                "ports": 4,
                "lon": -79.9500,
                "lat": 40.4500,
            },
        ]
    )


def _make_mock_conn():
    conn = MagicMock()
    cursor = MagicMock()
    cursor.fetchall.return_value = []
    conn.cursor.return_value = cursor
    return conn


def _mock_read_sql(query: str, conn, params=None):
    if "FROM fuel_stations" in query:
        return _sample_candidates_df()
    if "FROM ev_chargers" in query:
        return _sample_chargers_df()
    return pd.DataFrame()


def test_source_removes_synthetic_j40_and_briefing_and_sets_collapsed_expander() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)

    assert "7654321" not in source
    assert "is_j40_dac" not in source
    assert "j40_filter" not in source
    assert "j40_status" not in source
    assert "Dynamic Telemetry & Kinetic Reach Briefing" not in source
    assert "Active Filter Telemetry Actions" not in source
    assert 'map_style="dark"' not in source
    assert 'id="charger_core"' in source
    assert "ev_chargers.ev_network" in source

    # Verify methodology expander has expanded=False
    expander_expanded_values = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "expander"
        ):
            for kw in node.keywords:
                if kw.arg == "expanded" and isinstance(kw.value, ast.Constant):
                    expander_expanded_values.append(kw.value.value)
    assert expander_expanded_values == [False]


def test_iso_preset_mode_skips_2d_map_and_switches_3d_basemap() -> None:
    captured_decks: list[pdk.Deck] = []
    folium_calls: list[dict] = []

    def fake_pydeck_chart(deck, *args, **kwargs):
        captured_decks.append(deck)
        return None

    def fake_st_folium(*args, **kwargs):
        folium_calls.append(kwargs)
        return {}

    with (
        patch("psycopg2.connect", return_value=_make_mock_conn()),
        patch("pandas.read_sql", side_effect=_mock_read_sql),
        patch("streamlit.pydeck_chart", side_effect=fake_pydeck_chart),
        patch("streamlit_folium.st_folium", side_effect=fake_st_folium),
    ):
        at = AppTest.from_file(str(APP_PATH), default_timeout=30)
        at.secrets["DATABASE_URL"] = "postgresql://mock"
        at.secrets["EIA_API_KEY"] = "mock"
        at.run()

        assert not at.exception, f"Unexpected exception: {at.exception}"
        # 2D Folium map must not render in ISO preset mode
        assert folium_calls == []
        # 7-bullet st.info briefing must be removed (only bottom dossier prompt remains)
        assert not any("Active Filter Telemetry Actions" in info.value for info in at.info)

        # Verify default Voyager basemap and charger_core layer ID
        assert len(captured_decks) == 1
        assert "voyager-gl-style" in captured_decks[-1].map_style
        layer_ids = [layer.id for layer in captured_decks[-1].layers]
        assert "charger_core" in layer_ids

        # Switch basemap to Dark Matter and verify 3D PyDeck updates
        at.sidebar.selectbox(key="basemap_style_selector").select("Dark Matter").run()
        assert not at.exception
        assert "dark-matter-gl-style" in captured_decks[-1].map_style

        # Switch basemap to Positron and verify 3D PyDeck updates
        at.sidebar.selectbox(key="basemap_style_selector").select("Positron").run()
        assert not at.exception
        assert "positron-gl-style" in captured_decks[-1].map_style


def test_charger_click_populates_dossier_with_real_network() -> None:
    fake_selection = SimpleNamespace(
        selection={
            "objects": {
                "charger_core": [
                    {
                        "site_title": "Pittsburgh Supercharger",
                        "ev_network": "Tesla",
                        "lon": -79.9800,
                        "lat": 40.4450,
                        "ports": 8,
                    }
                ]
            }
        }
    )

    with (
        patch("psycopg2.connect", return_value=_make_mock_conn()),
        patch("pandas.read_sql", side_effect=_mock_read_sql),
        patch("streamlit.pydeck_chart", return_value=fake_selection),
    ):
        at = AppTest.from_file(str(APP_PATH), default_timeout=30)
        at.secrets["DATABASE_URL"] = "postgresql://mock"
        at.secrets["EIA_API_KEY"] = "mock"
        at.run()

        assert not at.exception, f"Unexpected exception: {at.exception}"
        all_markdown = "\n".join(m.value for m in at.markdown)
        assert "Pittsburgh Supercharger" in all_markdown
        assert "`Tesla`" in all_markdown
        assert "`8`" in all_markdown
        assert "PJM Interconnection" in all_markdown


def test_custom_draw_preserves_polygon_across_basemap_switch_and_scoped_reset() -> None:
    sample_geojson = {
        "type": "Polygon",
        "coordinates": [
            [
                [-80.1, 40.3],
                [-79.8, 40.3],
                [-79.8, 40.6],
                [-80.1, 40.6],
                [-80.1, 40.3],
            ]
        ],
    }
    folium_keys: list[str] = []
    return_drawing = True

    def fake_st_folium(*args, **kwargs):
        folium_keys.append(kwargs.get("key", ""))
        if return_drawing:
            return {"last_active_drawing": {"geometry": sample_geojson}}
        return {}

    captured_decks: list[pdk.Deck] = []

    with (
        patch("psycopg2.connect", return_value=_make_mock_conn()),
        patch("pandas.read_sql", side_effect=_mock_read_sql),
        patch("streamlit.pydeck_chart", side_effect=lambda d, *a, **kw: captured_decks.append(d)),
        patch("streamlit_folium.st_folium", side_effect=fake_st_folium),
    ):
        at = AppTest.from_file(str(APP_PATH), default_timeout=30)
        at.secrets["DATABASE_URL"] = "postgresql://mock"
        at.secrets["EIA_API_KEY"] = "mock"
        at.run()

        # Switch to Draw Custom Boundary mode
        at.sidebar.radio[0].set_value("Draw Custom Boundary (Manual Seam)").run()
        assert not at.exception
        assert at.session_state["drawn_polygon_geojson"] == sample_geojson
        first_key = folium_keys[-1]
        assert "Voyager" not in first_key

        # Now simulate st_folium returning no new drawing on basemap switch
        return_drawing = False
        at.sidebar.selectbox(key="basemap_style_selector").select("Dark Matter").run()
        assert not at.exception
        # Drawn polygon is still active and widget key stayed stable
        assert at.session_state["drawn_polygon_geojson"] == sample_geojson
        assert folium_keys[-1] == first_key
        assert "dark-matter-gl-style" in captured_decks[-1].map_style

        # Click Reset button: clears drawn polygon but preserves basemap_style_selector
        reset_btn = next(b for b in at.sidebar.button if "Reset" in b.label)
        reset_btn.click().run()
        assert not at.exception
        assert "drawn_polygon_geojson" not in at.session_state
        assert at.session_state["basemap_style_selector"] == "Dark Matter"
