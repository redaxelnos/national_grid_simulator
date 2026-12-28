"""Tests for national_grid_simulator integration with ev_grid_shared, manifests, and UI fallback states."""

from __future__ import annotations

import ast
import json
import re
import tomllib
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from ev_grid_shared import (
    build_pydeck_layers,
    calculate_capex,
    extract_transmission_paths,
    parse_map_selection,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = REPO_ROOT / "national_grid_simulator.py"
SCRIPT_PATH = str(APP_PATH)
VCS_COMMIT_PIN_RE = re.compile(r"^[A-Za-z0-9_.-]+\s*@\s*git\+https://.+@[0-9a-f]{40}(#.*)?$")


@pytest.fixture(autouse=True)
def _clear_streamlit_caches():
    st.cache_resource.clear()
    st.cache_data.clear()
    yield
    st.cache_resource.clear()
    st.cache_data.clear()


def test_national_grid_simulator_delegates_to_ev_grid_shared():
    source = APP_PATH.read_text(encoding="utf-8")
    ast.parse(source)

    assert "from ev_grid_shared import" in source
    assert "inject_accessible_theme(" in source
    assert "extract_transmission_paths(" in source
    assert "build_pydeck_layers(" in source
    assert "parse_map_selection(" in source
    assert "calculate_capex(" in source
    # Ensure duplicated base CSS and voltage color helpers were removed
    assert 'div[data-testid="stMetricValue"]' not in source
    assert 'div[data-testid="stMetricLabel"]' not in source
    assert ".iso-badge" not in source
    assert "def get_voltage_color" not in source


def test_shared_layers_fix_charger_core_id_and_selection_parsing():
    trans_rows = [
        (500, json.dumps({"type": "LineString", "coordinates": [[-80.0, 40.4], [-79.9, 40.5]]}))
    ]
    trans_df = extract_transmission_paths(trans_rows)
    candidates_df = pd.DataFrame(
        [
            {
                "source_lon": -80.0,
                "source_lat": 40.44,
                "target_lon": -79.99,
                "target_lat": 40.45,
                "elevation": 300.0,
                "pillar_color": [255, 45, 85, 230],
                "arc_color": [255, 45, 85, 180],
                "arc_target_color": [0, 255, 136, 250],
            }
        ]
    )
    chargers_df = pd.DataFrame(
        [
            {
                "lon": -79.99,
                "lat": 40.45,
                "color_core": [0, 255, 136, 255],
                "color_halo": [0, 255, 136, 60],
            }
        ]
    )

    layers = build_pydeck_layers(
        trans_df=trans_df,
        candidates_df=candidates_df,
        chargers_df=chargers_df,
        charger_core_elevation=40,
        charger_halo_stroked=False,
    )
    layer_ids = [layer.id for layer in layers]
    assert "charger_core" in layer_ids
    assert "candidate_sites" in layer_ids

    site, site_type = parse_map_selection(
        {"selection": {"objects": {"charger_core": [{"site_title": "Anchor Hub"}]}}}
    )
    assert site == {"site_title": "Anchor Hub"}
    assert site_type == "charger"


def test_national_capex_parity():
    # 4 ports @ 150kW, prefabricated skid, stress=95.0 (high threshold 95.0 -> 1.85x)
    res = calculate_capex(
        ports=4,
        power="150kW",
        stress_score=95.0,
        prefabricated=True,
        high_stress_threshold=95.0,
        moderate_stress_threshold=80.0,
    )
    assert res.total_mw == 0.6
    assert res.hardware_cost == 4 * 55000 * 0.65
    assert res.civil_cost == (25000 + 4 * 10500) * 0.40
    assert res.make_ready_multiplier == 1.85
    assert res.make_ready_cost == (35000 + 600 * 110) * 1.85
    assert res.total_capex == res.hardware_cost + res.civil_cost + res.make_ready_cost


def test_national_app_starts_cleanly_with_mocked_services():
    candidates_df = pd.DataFrame(
        [
            {
                "site_name": "PJM Candidate A",
                "source_lon": -79.99,
                "source_lat": 40.44,
                "nearest_charger": "Downtown DCFC",
                "target_lon": -79.98,
                "target_lat": 40.45,
                "dist_miles": 2.4,
                "trans_dist_miles": 1.2,
            }
        ]
    )
    chargers_df = pd.DataFrame(
        [
            {
                "station_name": "Downtown DCFC",
                "ports": 4,
                "lon": -79.98,
                "lat": 40.45,
            }
        ]
    )
    trans_rows = [
        (500, json.dumps({"type": "LineString", "coordinates": [[-80.0, 40.4], [-79.9, 40.5]]}))
    ]

    fake_cursor = MagicMock()
    fake_cursor.fetchall.return_value = trans_rows
    fake_conn = MagicMock()
    fake_conn.cursor.return_value = fake_cursor

    def fake_read_sql(query, conn, params=None):
        if "regional_candidates" in query:
            return candidates_df.copy()
        return chargers_df.copy()

    with (
        patch("psycopg2.connect", return_value=fake_conn),
        patch("pandas.read_sql", side_effect=fake_read_sql),
        patch("streamlit_folium.st_folium", return_value={}),
        patch("requests.get", side_effect=RuntimeError("offline EIA")),
    ):
        at = AppTest.from_file(str(APP_PATH), default_timeout=30)
        at.secrets["DATABASE_URL"] = "postgresql://mock"
        at.secrets["EIA_API_KEY"] = "mock-key"
        at.run()

    assert not at.exception, f"App raised unexpected exception: {at.exception}"
    metric_labels = [m.label for m in at.metric]
    assert "Selected Brownfield Sites" in metric_labels
    assert "Existing Active EV Hubs" in metric_labels


def test_requirements_txt_pins_all_packages_and_includes_numpy() -> None:
    lines = [
        line.strip()
        for line in (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert lines, "requirements.txt must not be empty"
    pkg_names: set[str] = set()
    for line in lines:
        if "==" in line:
            pkg_names.add(line.split("==", 1)[0].strip().lower())
        elif VCS_COMMIT_PIN_RE.match(line):
            pkg_names.add(line.split("@", 1)[0].strip().lower())
        else:
            raise AssertionError(f"Unpinned dependency found: {line}")
    assert "numpy" in pkg_names, "numpy must be declared in requirements.txt"
    assert "ev-grid-shared" in pkg_names, "ev-grid-shared must be declared in requirements.txt"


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

    at = AppTest.from_file(SCRIPT_PATH, default_timeout=30)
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
