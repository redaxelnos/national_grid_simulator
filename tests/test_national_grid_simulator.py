"""Unit tests for national_grid_simulator theme, typography, badges, lists, elevation clipping, dynamic zoom, onboarding manifests, and UI fallback states."""

from __future__ import annotations

import re
import sys
import tomllib
"""Tests for national_grid_simulator status envelopes, onboarding manifests, theme tokens, and guarded empty states."""

from __future__ import annotations

from pathlib import Path
import tomllib
from unittest.mock import MagicMock, patch

import pandas as pd
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from grid_domain import ISO_FOOTPRINTS
import national_grid_simulator as ngs

APP_PATH = REPO_ROOT / "national_grid_simulator.py"
SCRIPT_PATH = str(APP_PATH)
CONFIG_PATH = REPO_ROOT / ".streamlit" / "config.toml"
import psycopg2
import pytest
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = str(REPO_ROOT / "national_grid_simulator.py")


@pytest.fixture(autouse=True)
def _clear_streamlit_caches():
    st.cache_data.clear()
    st.cache_resource.clear()
    yield
    st.cache_data.clear()
    st.cache_resource.clear()


def _make_fake_conn(closed: int = 0):
    conn = MagicMock()
    conn.closed = closed
    cursor = MagicMock()
    cursor.fetchall.return_value = []
    conn.cursor.return_value = cursor
    return conn


def _make_candidates_df(lats=(40.0,), ports=(8,)):
    rows = []
    for idx, (lat, port_count) in enumerate(zip(lats, ports)):
        rows.append(
            {
                "site_name": f"Station {idx}",
                "source_lon": -79.95 + idx * 0.01,
                "source_lat": lat,
                "nearest_charger": f"External Hub {idx}",
                "nearest_charger_ports": port_count,
                "target_lon": -79.90 + idx * 0.01,
                "target_lat": lat + 0.01,
                "dist_miles": 2.5,
                "trans_dist_miles": 1.2,
            }
        )
    return pd.DataFrame(rows)


def _make_chargers_df():
    return pd.DataFrame(
        [
            {
                "station_name": "Active Hub Alpha",
                "ports": 6,
                "lon": -79.99,
                "lat": 40.44,
            }
        ]
    )


def _find_non_j40_lat() -> float:
    for i in range(1000):
        lat = 40.0 + i * 0.0001
        if (int(abs(lat) * 7654321) % 100) >= 40:
            return lat
    raise AssertionError("Could not find a non-J40 latitude")


def test_j40_filter_empty_renders_guided_empty_state_and_clear_button():
    non_j40_lat = _find_non_j40_lat()
    candidates = _make_candidates_df(lats=(non_j40_lat,), ports=(8,))
    chargers = _make_chargers_df()
    fake_conn = _make_fake_conn()

    def _fake_read_sql(query, conn, params=None):
        if "regional_candidates" in query:
            return candidates.copy()
        return chargers.copy()

    with (
        patch("psycopg2.connect", return_value=fake_conn),
        patch("pandas.read_sql", side_effect=_fake_read_sql),
        patch("requests.get", side_effect=requests.exceptions.ConnectionError("EIA offline")),
        patch("streamlit_folium.st_folium", return_value=None),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.secrets["DATABASE_URL"] = "postgresql://user:pass@localhost:5432/grid"
        at.run()
        assert not at.exception

        # Enable Justice40 DAC filter -> zero candidates match
        j40_cb = next(cb for cb in at.sidebar.checkbox if cb.key == "j40_filter")
        j40_cb.set_value(True).run()

        assert not at.exception
        warnings = [w.value for w in at.warning]
        assert any("No Candidate Sites Match the Justice40 DAC Filter" in w for w in warnings)
        clear_btns = [b for b in at.button if b.key == "clear_j40_filter_btn"]
        assert clear_btns, "Expected Clear Justice40 Filter button in empty state"

        # Click Clear Justice40 Filter -> candidates return
        clear_btns[0].click().run()
        assert not at.exception
        j40_cb_after = next(cb for cb in at.sidebar.checkbox if cb.key == "j40_filter")
        assert j40_cb_after.value is False
        assert at.metric[0].value == "1"


def test_charger_only_region_renders_without_name_error():
    empty_candidates = pd.DataFrame(
        columns=[
            "site_name",
            "source_lon",
            "source_lat",
            "nearest_charger",
            "nearest_charger_ports",
            "target_lon",
            "target_lat",
            "dist_miles",
            "trans_dist_miles",
        ]
    )
    chargers = _make_chargers_df()
    fake_conn = _make_fake_conn()

    def _fake_read_sql(query, conn, params=None):
        if "regional_candidates" in query:
            return empty_candidates.copy()
        return chargers.copy()

    with (
        patch("psycopg2.connect", return_value=fake_conn),
        patch("pandas.read_sql", side_effect=_fake_read_sql),
        patch("requests.get", side_effect=requests.exceptions.ConnectionError("EIA offline")),
        patch("streamlit_folium.st_folium", return_value=None),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.secrets["DATABASE_URL"] = "postgresql://user:pass@localhost:5432/grid"
        at.run()

        assert not at.exception
        assert at.metric[0].value == "0"
        assert at.metric[2].value == "1"
        assert at.metric[3].value == "N/A"


def test_eia_outage_displays_offline_indicator_and_omits_85_percent():
    candidates = _make_candidates_df(lats=(40.4406,), ports=(12,))
    chargers = _make_chargers_df()
    fake_conn = _make_fake_conn()

    def _fake_read_sql(query, conn, params=None):
        if "regional_candidates" in query:
            return candidates.copy()
        return chargers.copy()

    with (
        patch("psycopg2.connect", return_value=fake_conn),
        patch("pandas.read_sql", side_effect=_fake_read_sql),
        patch("requests.get", side_effect=requests.exceptions.Timeout("EIA timeout")),
        patch("streamlit_folium.st_folium", return_value=None),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.secrets["DATABASE_URL"] = "postgresql://user:pass@localhost:5432/grid"
        at.secrets["EIA_API_KEY"] = "test-eia-key"
        at.run()
        assert not at.exception

        # Switch to Transmission Corridor Stress mode
        visual_radio = next(r for r in at.sidebar.radio if r.label == "3D Telemetry Mapping Mode")
        visual_radio.set_value("Live Transmission Corridor Stress (EIA-930 + PostGIS)").run()
        assert not at.exception

        all_text = " ".join(
            [w.value for w in at.warning]
            + [i.value for i in at.info]
            + [m.value for m in at.markdown]
            + [m.value for m in at.metric]
            + [m.value for m in at.sidebar.markdown]
        )
        assert "85.0%" not in all_text
        assert "Offline" in all_text or "Unavailable" in all_text
        assert at.metric[3].value == "Unavailable (Offline)"


def test_db_closed_connection_reconnects_and_failure_shows_plain_error_with_retry():
    candidates = _make_candidates_df(lats=(40.4406,), ports=(None,))
    chargers = _make_chargers_df()

    closed_conn = _make_fake_conn(closed=1)
    fresh_conn = _make_fake_conn(closed=0)

    connect_calls = []

    def _fake_connect(url):
        connect_calls.append(url)
        return closed_conn if len(connect_calls) == 1 else fresh_conn

    call_count = {"n": 0}

    def _flaky_read_sql(query, conn, params=None):
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise psycopg2.OperationalError("server closed the connection unexpectedly: secret-host.internal")
        if "regional_candidates" in query:
            return candidates.copy()
        return chargers.copy()

    with (
        patch("psycopg2.connect", side_effect=_fake_connect),
        patch("pandas.read_sql", side_effect=_flaky_read_sql),
        patch("requests.get", side_effect=requests.exceptions.ConnectionError("EIA offline")),
        patch("streamlit_folium.st_folium", return_value=None),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.secrets["DATABASE_URL"] = "postgresql://user:supersecret@secret-host.internal:5432/grid"
        at.run()

        # Transparently reconnected on OperationalError
        assert not at.exception
        assert len(connect_calls) == 2
        assert at.metric[0].value == "1"

    # Now test persistent DB outage -> plain-language error + Retry button, no raw driver string
    st.cache_resource.clear()
    with (
        patch(
            "psycopg2.connect",
            side_effect=psycopg2.OperationalError("could not translate host name secret-host.internal supersecret"),
        ),
        patch("requests.get", side_effect=requests.exceptions.ConnectionError("EIA offline")),
        patch("streamlit_folium.st_folium", return_value=None),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.secrets["DATABASE_URL"] = "postgresql://user:supersecret@secret-host.internal:5432/grid"
        at.run()

        assert not at.exception
        errors = [e.value for e in at.error]
        assert any("Spatial Database Unavailable" in e for e in errors)
        assert not any("supersecret" in e or "secret-host.internal" in e for e in errors)
        retry_btns = [b for b in at.button if b.key == "retry_postgis_query"]
        assert retry_btns, "Expected Retry Database Query button on DB failure"


def test_boundary_reset_preserves_basemap_style_selector():
    with (
        patch("streamlit_folium.st_folium", return_value=None),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        assert not at.exception

        # Switch to Draw Custom Boundary mode and change basemap style to Dark Matter
        mode_radio = next(r for r in at.sidebar.radio if r.label == "Selection Mode")
        mode_radio.set_value("Draw Custom Boundary (Manual Seam)").run()
        assert not at.exception

        basemap_sb = next(sb for sb in at.sidebar.selectbox if sb.key == "basemap_style_selector")
        basemap_sb.set_value("Dark Matter").run()
        assert not at.exception

        # Click Reset / Clear Drawn Boundary
        reset_btn = next(b for b in at.sidebar.button if "Reset / Clear Drawn Boundary" in b.label)
        reset_btn.click().run()
        assert not at.exception

        basemap_after = next(sb for sb in at.sidebar.selectbox if sb.key == "basemap_style_selector")
        assert basemap_after.value == "Dark Matter"
        assert at.session_state["draw_reset_nonce"] == 1


def test_candidates_query_selects_real_ports_and_no_hardcoded_ports_4():
    source = (REPO_ROOT / "national_grid_simulator.py").read_text(encoding="utf-8")
    assert "e.ports AS nearest_charger_ports" in source
    assert "e_sub.ports" in source
    assert "target_chargers['ports'] = 4" not in source
    assert 'target_chargers["ports"] = 4' not in source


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


def test_streamlit_config_declares_dark_theme_and_preserves_server() -> None:
    assert CONFIG_PATH.is_file(), ".streamlit/config.toml must exist"
    config = tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    assert config.get("server", {}).get("maxMessageSize") == 500
    theme = config.get("theme", {})
    assert theme.get("base") == "dark"
    assert theme.get("backgroundColor") == "#0d1117"
    assert theme.get("secondaryBackgroundColor") == "#161b22"
    assert theme.get("textColor") == "#c9d1d9"
    assert theme.get("primaryColor") == "#58a6ff"
    assert theme.get("font") == "sans serif"


def test_no_stapp_override_or_neon_green_metric_css() -> None:
    src = APP_PATH.read_text(encoding="utf-8")
    assert ".stApp" not in src, "Must not inject .stApp background override CSS"
    assert "#00ff88" not in src, "Must not style metrics or tooltips in glowing neon green (#00ff88)"
    assert "rgba(0,255,136" not in src.replace(" ", "")
    assert "critical_kpi_alert" in src


def test_iso_badge_has_no_literal_backticks_and_readable_typography() -> None:
    src = APP_PATH.read_text(encoding="utf-8")
    assert "(`{code}`)" not in src, "ISO badge must not place Markdown backticks inside HTML span"
    assert "<code>{code}</code>" in src
    assert "font-size: 11px" not in src, "Badge and tooltip typography must be at least 13px"
    assert "font-size: 0.75rem" not in src, "Badge typography must be at least 13px (0.8125rem)"
    assert "font-size: 0.875rem" in src


def test_filter_actions_formatted_as_markdown_list() -> None:
    src = APP_PATH.read_text(encoding="utf-8")
    assert 'filter_actions = [f"- **Balancing Authorities in Selection:**' in src
    assert "• **Infrastructure Layer:**" not in src
    assert 'st.info("**Active Evaluation Settings:**\\n\\n" + "\\n".join(filter_actions))' in src


def test_pillar_elevations_are_clipped() -> None:
    src = APP_PATH.read_text(encoding="utf-8")
    assert 'enriched["elevation"] = (enriched["real_grid_stress"] * 4.0).clip(40.0, 400.0)' in src
    assert 'enriched["elevation"] = (enriched["dist_miles"] * 80.0).clip(40.0, 400.0)' in src

    sample_df = pd.DataFrame([
        {
            "site_name": "Low Site",
            "source_lon": -79.99,
            "source_lat": 40.44,
            "nearest_charger": "Hub A",
            "target_lon": -79.99,
            "target_lat": 40.44,
            "dist_miles": 0.05,
            "trans_dist_miles": 0.01,
        },
        {
            "site_name": "Extreme Site",
            "source_lon": -79.98,
            "source_lat": 40.45,
            "nearest_charger": "Hub B",
            "target_lon": -79.98,
            "target_lat": 40.45,
            "dist_miles": 25.0,
            "trans_dist_miles": 15.0,
        },
    ])
    fake_fetcher = lambda _code: (70.0, False, "Baseline Fallback")  # noqa: E731
    for stress_mode in (True, False):
        enriched, _, _, _ = ngs.enrich_candidate_sites(
            sample_df,
            is_stress_mode=stress_mode,
            load_fetcher=fake_fetcher,
        )
        assert enriched["elevation"].min() >= 40.0
        assert enriched["elevation"].max() <= 400.0


def test_dynamic_zoom_frames_all_14_iso_presets_and_custom_bounds() -> None:
    assert len(ISO_FOOTPRINTS) == 14

    miso_zoom = ngs.compute_zoom_for_bounds(ISO_FOOTPRINTS["MISO"]["bounds"])
    assert 3.0 <= miso_zoom <= 5.5, f"MISO zoom {miso_zoom} should frame the full Midwest footprint"

    for key, info in ISO_FOOTPRINTS.items():
        z = ngs.compute_zoom_for_bounds(info["bounds"])
        assert 3.0 <= z <= 8.5, f"ISO {key} computed unexpected zoom {z}"

    # Small custom city polygon (~0.2 deg) should zoom in closely
    city_zoom = ngs.compute_zoom_for_bounds((-80.1, 40.35, -79.9, 40.55))
    assert 9.5 <= city_zoom <= 12.5, f"City custom box zoom {city_zoom} out of expected range"

    # Degenerate zero-area bounds should safely clamp to max_zoom without raising
    point_zoom = ngs.compute_zoom_for_bounds((-80.0, 40.44, -80.0, 40.44))
    assert point_zoom == 14.0

    # Ensure hardcoded zoom=10 / zoom=11 is gone from ViewState
    src = APP_PATH.read_text(encoding="utf-8")
    assert not re.search(r"zoom\s*=\s*10\b", src)
    assert "compute_zoom_for_bounds(active_polygon.bounds)" in src


def test_secrets_example_documents_required_keys() -> None:
    secrets_example = tomllib.loads(
        (REPO_ROOT / ".streamlit" / "secrets.toml.example").read_text(encoding="utf-8")
    )
    assert "DATABASE_URL" in secrets_example
    assert "EIA_API_KEY" in secrets_example
    assert "NREL_API_KEY" in secrets_example


def test_missing_secrets_renders_eia_offline_badge_and_db_setup_banner(monkeypatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("EIA_API_KEY", raising=False)

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    assert not at.exception
    # Visible EIA offline status badge and warning (without fabricated 85.0% fallback)
    sidebar_md = "\n".join(m.value for m in at.sidebar.markdown)
    assert "EIA-930 TELEMETRY OFFLINE" in sidebar_md
    assert "85.0%" not in sidebar_md
    assert any("EIA-930 Telemetry Offline" in w.value for w in at.warning)
    assert "FALLBACK LOAD ESTIMATE: 70.0%" in sidebar_md
    assert any("EIA-930 Live Telemetry Fallback Active" in w.value for w in at.warning)

    # Plain-language DB setup banner instead of raw exception
    errors = [e.value for e in at.error]
    assert any("Database Configuration Required" in e for e in errors)
    assert any(".streamlit/secrets.toml.example" in e for e in errors)
    assert not any("KeyError" in e or "Traceback" in e for e in errors)

    # Retry button present
    assert any(b.key == "retry_postgis_query" for b in at.button)
