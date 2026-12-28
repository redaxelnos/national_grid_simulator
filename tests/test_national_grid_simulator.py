"""Tests for national_grid_simulator map controls, layout, onboarding manifests, and UI fallback states."""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pydeck as pdk
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = REPO_ROOT / "national_grid_simulator.py"


@pytest.fixture(autouse=True)
def _clear_streamlit_caches():
    st.cache_resource.clear()
    st.cache_data.clear()
    yield
    st.cache_resource.clear()
    st.cache_data.clear()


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


def test_requirements_txt_pins_all_packages_and_includes_numpy() -> None:
    lines = [
        line.strip()
        for line in (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert lines, "requirements.txt must not be empty"
    for line in lines:
        assert "==" in line, f"Unpinned dependency found: {line}"
    pkg_names = {line.split("==", 1)[0].lower() for line in lines}
    assert "numpy" in pkg_names, "numpy must be declared in requirements.txt"


def test_streamlit_config_declares_dark_theme_and_server_limit() -> None:
    config = tomllib.loads((REPO_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert config.get("server", {}).get("maxMessageSize") == 500
    theme = config.get("theme", {})
    assert theme.get("base") == "dark"
    assert theme.get("backgroundColor") == "#0d1117"
    assert theme.get("secondaryBackgroundColor") == "#161b22"
    assert theme.get("textColor") == "#c9d1d9"
    assert theme.get("primaryColor") == "#58a6ff"


def test_secrets_example_documents_required_keys() -> None:
    secrets_example = tomllib.loads(
        (REPO_ROOT / ".streamlit" / "secrets.toml.example").read_text(encoding="utf-8")
    )
    assert "DATABASE_URL" in secrets_example
    assert "EIA_API_KEY" in secrets_example
    assert "NREL_API_KEY" in secrets_example


def test_missing_secrets_renders_eia_fallback_badge_and_db_setup_banner(monkeypatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("EIA_API_KEY", raising=False)

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()

    assert not at.exception
    # Visible EIA fallback status badge and warning
    sidebar_md = "\n".join(m.value for m in at.sidebar.markdown)
    assert "FALLBACK LOAD ESTIMATE: 85.0%" in sidebar_md
    assert any("EIA-930 Live Telemetry Fallback Active" in w.value for w in at.warning)

    # Plain-language DB setup banner instead of raw exception
    errors = [e.value for e in at.error]
    assert any("PostGIS Database Configuration Required" in e for e in errors)
    assert any(".streamlit/secrets.toml.example" in e for e in errors)
    assert not any("KeyError" in e or "Traceback" in e for e in errors)

    # Retry button present
    assert any(b.label == "Retry Connection" for b in at.button)
