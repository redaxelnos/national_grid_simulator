"""Smoke and integration tests for national_grid_simulator, sidebar controls, and secrets."""

from __future__ import annotations

import ast
import compileall
import json
import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pydeck as pdk
import pytest
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

import national_grid_simulator as ngs
from grid_domain import CONTROL_CUSTOM_BOUNDARY, ISO_FOOTPRINTS, clear_last_good_iso_loads
from scripts import refresh_data

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = REPO_ROOT / "national_grid_simulator.py"
CONFIG_PATH = REPO_ROOT / ".streamlit" / "config.toml"
SIMULATOR_DIR = REPO_ROOT / "simulator"


@pytest.fixture(autouse=True)
def _clear_streamlit_caches():
    st.cache_resource.clear()
    st.cache_data.clear()
    clear_last_good_iso_loads()
    yield
    ngs.get_eia_telemetry_manager().shutdown(wait=True, timeout=5.0)
    st.cache_resource.clear()
    st.cache_data.clear()
    clear_last_good_iso_loads()


def _sample_candidates_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "site_name": "Liberty Ave Fuel Stop",
                "source_lon": -79.9959,
                "source_lat": 40.4406,
                "nearest_charger": "Pittsburgh Supercharger",
                "nearest_charger_network": "Tesla",
                "nearest_charger_ports": 8,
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
    conn.closed = 0
    cursor = MagicMock()
    cursor.fetchall.return_value = []
    cursor.__enter__.return_value = cursor
    cursor.__exit__.return_value = False
    conn.cursor.return_value = cursor
    return conn


def _mock_read_sql(query: str, conn, params=None):
    if "FROM fuel_stations" in query or "regional_candidates" in query:
        return _sample_candidates_df()
    if "FROM ev_chargers" in query:
        return _sample_chargers_df()
    return pd.DataFrame()


def test_all_python_files_compile_cleanly() -> None:
    assert compileall.compile_dir(str(REPO_ROOT), quiet=1, force=False)


def test_single_entrypoint_page_config_render_app_and_st_folium() -> None:
    app_tree = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    render_app_defs = [
        node
        for node in ast.walk(app_tree)
        if isinstance(node, ast.FunctionDef) and node.name == "render_app"
    ]
    assert len(render_app_defs) == 1

    all_sim_files = [APP_PATH, *sorted(SIMULATOR_DIR.glob("*.py"))]
    set_page_config_calls = 0
    st_folium_calls = 0
    for py_file in all_sim_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and node.func.attr == "set_page_config":
                    set_page_config_calls += 1
                if (isinstance(node.func, ast.Name) and node.func.id == "st_folium") or (
                    isinstance(node.func, ast.Attribute) and node.func.attr == "st_folium"
                ):
                    st_folium_calls += 1

    assert set_page_config_calls == 1
    assert st_folium_calls == 1


@pytest.mark.parametrize("is_live_grid_load", [True, False])
def test_sidebar_controls_render_under_live_and_fallback_telemetry(
    is_live_grid_load: bool,
) -> None:
    mock_probe = (
        {
            "respondent": "PJM",
            "key_source": "st.secrets",
            "key_present": True,
            "key_len": 8,
            "http_status": 200,
            "row_count": 2,
            "paired_periods": 1,
            "latest_period": "2026-12-29T00",
            "computed_load_pct": 82.5,
            "error": None,
        }
        if is_live_grid_load
        else {
            "respondent": "PJM",
            "key_source": "missing",
            "key_present": False,
            "key_len": 0,
            "http_status": None,
            "row_count": 0,
            "paired_periods": 0,
            "latest_period": None,
            "computed_load_pct": None,
            "error": "EIA_API_KEY missing or placeholder",
        }
    )

    with (
        patch("psycopg2.connect", return_value=_make_mock_conn()),
        patch("pandas.read_sql", side_effect=_mock_read_sql),
        patch("simulator.data_access.probe_eia_endpoint", return_value=mock_probe),
        patch("streamlit_folium.st_folium", return_value={}),
        patch("streamlit.pydeck_chart", return_value=None),
    ):
        at = AppTest.from_file(str(APP_PATH), default_timeout=30)
        at.secrets["DATABASE_URL"] = "postgresql://mock"
        at.secrets["EIA_API_KEY"] = "mock-key"
        at.run()
        assert ngs.get_eia_telemetry_manager().wait_for_idle(timeout=5.0)
        at.run()

    assert not at.exception, f"Unexpected exception: {at.exception}"

    radio_labels = {r.label for r in at.sidebar.radio}
    checkbox_keys = {cb.key for cb in at.sidebar.checkbox}
    selectbox_keys = {sb.key for sb in at.sidebar.selectbox}

    assert "Selection Mode" in radio_labels
    assert "Comparative View Mode" in radio_labels
    assert "3D Map Visualization Mode" in radio_labels
    assert "show_transmission" in checkbox_keys
    assert "j40_filter" in checkbox_keys
    assert "basemap_style_selector" in selectbox_keys

    sidebar_md = "\n".join(m.value for m in at.sidebar.markdown)
    if is_live_grid_load:
        assert "LIVE EIA-930" in sidebar_md
    else:
        assert "FALLBACK LOAD" in sidebar_md


def test_missing_secrets_renders_degraded_notices_without_crashing(monkeypatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("EIA_API_KEY", raising=False)

    with (
        patch("streamlit_folium.st_folium", return_value={}),
        patch("streamlit.pydeck_chart", return_value=None),
    ):
        at = AppTest.from_file(str(APP_PATH), default_timeout=30)
        at.run()

    assert not at.exception, f"App crashed without secrets: {at.exception}"
    warnings_text = "\n".join(w.value for w in at.warning)
    assert "EIA-930" in warnings_text
    assert "DATABASE_URL" in warnings_text
    assert any(sb.key == "basemap_style_selector" for sb in at.sidebar.selectbox)
    assert any(r.label == "Comparative View Mode" for r in at.sidebar.radio)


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
        patch("requests.get", side_effect=requests.exceptions.ConnectionError("offline")),
    ):
        at = AppTest.from_file(str(APP_PATH), default_timeout=30)
        at.secrets["DATABASE_URL"] = "postgresql://mock"
        at.run()

        assert not at.exception, f"Unexpected exception: {at.exception}"
        assert folium_calls == []
        assert len(captured_decks) == 1
        assert "dark-matter-gl-style" in captured_decks[-1].map_style
        layer_ids = [layer.id for layer in captured_decks[-1].layers]
        assert "charger_core" in layer_ids

        at.sidebar.selectbox(key="basemap_style_selector").select("Voyager").run()
        assert not at.exception
        assert "voyager-gl-style" in captured_decks[-1].map_style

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
        patch("requests.get", side_effect=requests.exceptions.ConnectionError("offline")),
    ):
        at = AppTest.from_file(str(APP_PATH), default_timeout=30)
        at.secrets["DATABASE_URL"] = "postgresql://mock"
        at.run()

    assert not at.exception, f"Unexpected exception: {at.exception}"
    all_markdown = "\n".join(m.value for m in at.markdown)
    assert "Pittsburgh Supercharger" in all_markdown
    assert "`Tesla`" in all_markdown
    assert "`8 DCFC ports`" in all_markdown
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
        patch("requests.get", side_effect=requests.exceptions.ConnectionError("offline")),
    ):
        at = AppTest.from_file(str(APP_PATH), default_timeout=30)
        at.secrets["DATABASE_URL"] = "postgresql://mock"
        at.run()

        at.sidebar.radio(key="selection_mode_radio").set_value(CONTROL_CUSTOM_BOUNDARY).run()
        assert not at.exception
        assert at.session_state["drawn_polygon_geojson"] == sample_geojson
        first_key = folium_keys[-1]
        assert "Voyager" not in first_key

        return_drawing = False
        at.sidebar.selectbox(key="basemap_style_selector").select("Dark Matter").run()
        assert not at.exception
        assert at.session_state["drawn_polygon_geojson"] == sample_geojson
        assert folium_keys[-1] == first_key
        assert "dark-matter-gl-style" in captured_decks[-1].map_style

        reset_btn = next(b for b in at.sidebar.button if "Reset" in b.label)
        reset_btn.click().run()
        assert not at.exception
        assert "drawn_polygon_geojson" not in at.session_state
        assert at.session_state["basemap_style_selector"] == "Dark Matter"


def test_pillar_elevations_are_clipped() -> None:
    sample_df = pd.DataFrame(
        [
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
        ]
    )

    def fake_fetcher(_code: str) -> tuple[float, bool, str]:
        return (70.0, False, "Baseline Fallback")

    for stress_mode in (True, False):
        enriched, _, _, _, _ = ngs.enrich_candidate_sites(
            sample_df,
            is_stress_mode=stress_mode,
            load_fetcher=fake_fetcher,
        )
        assert enriched["elevation"].min() >= 50.0
        assert enriched["elevation"].max() <= 1800.0


def test_dynamic_zoom_frames_all_14_iso_presets() -> None:
    assert len(ISO_FOOTPRINTS) == 14
    for info in ISO_FOOTPRINTS.values():
        zoom = ngs.compute_zoom_for_bounds(info["bounds"])
        assert 3.0 <= zoom <= 14.0


def test_streamlit_config_is_valid_dark_theme_with_bounded_message_size() -> None:
    assert CONFIG_PATH.is_file()
    config = tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    assert 10 <= config["server"]["maxMessageSize"] <= 50
    assert config["theme"]["base"] == "dark"


def test_refresh_data_reports_fallback_without_secrets_and_healthy_with_secrets(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(refresh_data, "REPO_ROOT", tmp_path)
    monkeypatch.delenv("EIA_API_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("NREL_API_KEY", raising=False)
    monkeypatch.delenv("AFDC_API_KEY", raising=False)
    monkeypatch.delenv("DATA_GOV_API_KEY", raising=False)

    carto_resp = MagicMock(status_code=200, ok=True)
    with patch("scripts.refresh_data.requests.head", return_value=carto_resp):
        rc = refresh_data.main(["--allow-partial"])

    assert rc == 0
    manifest = json.loads((tmp_path / "data_manifest.json").read_text(encoding="utf-8"))
    assert manifest["sources_checked"] == 6
    assert manifest["sources_healthy"] == 1
    by_source = {d["source"]: d for d in manifest["datasets"]}
    assert by_source["eia_930_hourly_grid_load"]["status"] == "skipped_missing_secret"
    assert (
        by_source["eia_commercial_retail_electricity_rates"]["status"] == "skipped_missing_secret"
    )
    assert by_source["nlr_afdc_alt_fuel_stations_v1"]["status"] == "skipped_missing_secret"
    assert (
        by_source["federal_county_cost_benchmarks_artifact"]["status"] == "skipped_missing_artifact"
    )
    assert by_source["supabase_postgis_transmission_lines"]["status"] == "skipped_missing_secret"

    monkeypatch.setenv("EIA_API_KEY", "unit-test-eia-key")
    monkeypatch.setenv("DATABASE_URL", "postgresql://unit-test-host/grid")

    eia_resp = MagicMock(status_code=200, ok=True)
    eia_resp.raise_for_status.return_value = None
    eia_resp.json.return_value = {
        "response": {"data": [{"value": 1000, "type": "D", "period": "2026-01"}]}
    }

    fake_cur = MagicMock()
    fake_cur.fetchone.return_value = (42,)
    fake_cur.__enter__.return_value = fake_cur
    fake_cur.__exit__.return_value = False
    fake_conn = MagicMock()
    fake_conn.cursor.return_value = fake_cur

    with (
        patch("scripts.refresh_data.requests.head", return_value=carto_resp),
        patch("scripts.refresh_data.requests.get", return_value=eia_resp),
        patch("scripts.refresh_data.psycopg2.connect", return_value=fake_conn),
    ):
        rc_live = refresh_data.main(["--allow-partial"])

    assert rc_live == 0
    manifest_live = json.loads((tmp_path / "data_manifest.json").read_text(encoding="utf-8"))
    assert manifest_live["sources_healthy"] == 4
    assert "unit-test-eia-key" not in json.dumps(manifest_live)
    assert "unit-test-host" not in json.dumps(manifest_live)


def test_eia_debug_gates_uncached_probe_and_does_not_block_postgis_loading() -> None:
    """EIA_DEBUG must not invoke probe_eia_endpoint on normal reruns until clicked, and PostGIS starts first."""
    import threading
    import time

    probe_calls: list[str] = []
    postgis_started = threading.Event()
    timeline: dict[str, float] = {}

    def _mock_probe(respondent: str, **_kwargs):
        probe_calls.append(respondent)
        return {
            "respondent": respondent,
            "key_source": "st.secrets",
            "key_present": True,
            "key_len": 8,
            "http_status": 200,
            "attempts": 1,
            "row_count": 2,
            "paired_periods": 1,
            "latest_period": "2026-12-30T12",
            "computed_load_pct": 81.2,
            "error": None,
            "elapsed_seconds": 0.01,
        }

    def _slow_primary_load(respondent: str) -> tuple[float, bool, str]:
        # Wait until PostGIS has already begun (proving PostGIS is not blocked on primary telemetry)
        postgis_started.wait(timeout=2.0)
        timeline["telemetry_done"] = time.monotonic()
        return (81.2, True, f"EIA-930 {respondent} (2026-12-30T12)")

    def _fast_postgis(*_args, **_kwargs):
        timeline["postgis_start"] = time.monotonic()
        postgis_started.set()
        return (
            _sample_candidates_df(),
            _sample_chargers_df(),
            pd.DataFrame(),
            False,
            [],
            [],
        )

    def _run_app_entrypoint() -> None:
        import national_grid_simulator as app_mod

        app_mod.render_app()

    with (
        patch("simulator.data_access.probe_eia_endpoint", side_effect=_mock_probe),
        patch.object(ngs, "probe_eia_endpoint", side_effect=_mock_probe),
        patch.object(ngs, "fetch_real_time_grid_load", side_effect=_slow_primary_load),
        patch.object(ngs, "fetch_regional_dataset", side_effect=_fast_postgis),
        patch("streamlit_folium.st_folium", return_value={}),
        patch("streamlit.pydeck_chart", return_value=None),
    ):
        at = AppTest.from_function(_run_app_entrypoint, default_timeout=30)
        at.secrets["DATABASE_URL"] = "postgresql://mock"
        at.secrets["EIA_API_KEY"] = "mock-key"
        at.secrets["EIA_DEBUG"] = "true"
        at.run()

        assert not at.exception, f"Unexpected exception: {at.exception}"
        # PostGIS started before slow primary telemetry completed
        assert "postgis_start" in timeline and "telemetry_done" in timeline
        assert timeline["postgis_start"] <= timeline["telemetry_done"]
        # Zero uncached debug probes ran on initial render
        assert probe_calls == []

        # Normal rerun still triggers zero uncached debug probes
        at.run()
        assert not at.exception
        assert probe_calls == []

        # Clicking the explicit probe button runs probe_eia_endpoint exactly once
        probe_btn = next(b for b in at.button if b.key == "run_eia_probe_btn")
        probe_btn.click().run()
        assert not at.exception
        assert probe_calls == ["PJM"]

        # Subsequent normal rerun without clicking keeps probe_calls unchanged
        at.run()
        assert not at.exception
        assert probe_calls == ["PJM"]


def test_core_modules_pass_py_compile() -> None:
    import py_compile

    for rel_path in (
        "db_pool.py",
        "national_grid_simulator.py",
        "simulator/map_rendering.py",
        "grid_domain/legends.py",
        "ui_theme.py",
    ):
        py_compile.compile(str(REPO_ROOT / rel_path), doraise=True)


def test_render_app_has_no_bare_show_transmission_or_basemap_style_and_wires_basemap() -> None:
    tree = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    render_app_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "render_app"
    )

    bare_loads = {
        node.id
        for node in ast.walk(render_app_node)
        if isinstance(node, ast.Name)
        and isinstance(node.ctx, ast.Load)
        and node.id in {"show_transmission", "basemap_style"}
    }
    assert not bare_loads, f"render_app() has undefined bare references: {sorted(bare_loads)}"

    wired_calls: dict[str, bool] = {
        "_enrich_candidate_sites_cached": False,
        "_enrich_active_chargers_cached": False,
        "build_viewport_deck_layers": False,
        "build_map_legend_html": False,
    }
    for node in ast.walk(render_app_node):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in wired_calls
        ):
            kw_names = {kw.arg for kw in node.keywords}
            if "basemap_style" in kw_names:
                wired_calls[node.func.id] = True

    assert all(wired_calls.values()), f"Missing basemap_style wiring in render_app(): {wired_calls}"


@pytest.mark.parametrize("basemap_style", ["Dark Matter", "Voyager", "Positron"])
@pytest.mark.parametrize("show_transmission", [True, False])
def test_render_app_loads_without_name_error_across_basemaps_and_transmission_toggle(
    basemap_style: str,
    show_transmission: bool,
) -> None:
    from ui_theme import get_basemap_palette

    class _Cursor:
        def __init__(self):
            self.description = None
            self._rows = []

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            return False

        def execute(self, query, params=None):
            if "information_schema.columns" in query:
                self.description = [("column_name",)]
                self._rows = [("ports",), ("ev_network",)]
            elif "FROM fuel_stations" in query:
                self.description = [
                    ("site_name",),
                    ("source_lon",),
                    ("source_lat",),
                    ("nearest_charger",),
                    ("nearest_charger_ports",),
                    ("nearest_charger_network",),
                    ("target_lon",),
                    ("target_lat",),
                    ("dist_miles",),
                    ("trans_dist_miles",),
                ]
                self._rows = [
                    (
                        "Liberty Ave Fuel Stop",
                        -79.9959,
                        40.4406,
                        "Pittsburgh Supercharger",
                        8,
                        "Tesla",
                        -79.9800,
                        40.4450,
                        2.4,
                        1.2,
                    )
                ]
            elif "FROM ev_chargers" in query:
                self.description = [
                    ("station_name",),
                    ("ports",),
                    ("ev_network",),
                    ("lon",),
                    ("lat",),
                ]
                self._rows = [("Pittsburgh Supercharger", 8, "Tesla", -79.9800, 40.4450)]
            elif "FROM transmission_lines" in query:
                self.description = [("voltage",), ("geojson",)]
                self._rows = [
                    (
                        500,
                        json.dumps(
                            {
                                "type": "LineString",
                                "coordinates": [[-79.99, 40.44], [-79.95, 40.46]],
                            }
                        ),
                    )
                ]
            else:
                self.description = []
                self._rows = []

        def fetchall(self):
            return list(self._rows)

    class _Conn:
        def __init__(self, *args, **kwargs):
            self.closed = 0
            self.autocommit = True

        def cursor(self):
            return _Cursor()

        def rollback(self):
            pass

        def close(self):
            self.closed = 1

    captured_decks: list[pdk.Deck] = []

    with (
        patch("psycopg2.connect", side_effect=lambda *a, **kw: _Conn()),
        patch("streamlit.pydeck_chart", side_effect=lambda d, *a, **kw: captured_decks.append(d)),
        patch("streamlit_folium.st_folium", return_value={}),
        patch("requests.Session.get", side_effect=requests.RequestException("offline")),
    ):
        at = AppTest.from_file(str(APP_PATH), default_timeout=30)
        at.secrets["DATABASE_URL"] = "postgresql://mock"
        at.run()
        assert not at.exception

        if basemap_style != "Dark Matter":
            at.sidebar.selectbox(key="basemap_style_selector").select(basemap_style).run()
            assert not at.exception

        if not show_transmission:
            at.sidebar.checkbox(key="show_transmission").set_value(False).run()
            assert not at.exception

        assert captured_decks, "Expected PyDeck chart to render"
        palette = get_basemap_palette(basemap_style)
        all_markdown = "\n".join(m.value for m in at.markdown)
        assert f"background:{palette['legend_bg_hex']}" in all_markdown
        assert str(palette["critical_hex"]) in all_markdown

        if show_transmission:
            trans_layer = next(
                layer
                for layer in captured_decks[-1].layers
                if layer.id == "transmission_lines_layer"
            )
            assert list(trans_layer.data[0]["color"]) == list(palette["voltage_high_rgba"])


def test_data_access_import_and_default_basemap_palette_resolution() -> None:
    import simulator.data_access as data_access
    from ui_theme import DEFAULT_BASEMAP_STYLE, get_basemap_palette

    assert data_access.DEFAULT_BASEMAP_STYLE == DEFAULT_BASEMAP_STYLE
    assert data_access.get_basemap_palette is get_basemap_palette
    for unused_symbol in ("ARC_TARGET_RGBA", "HUB_CORE_RGBA", "HUB_HALO_RGBA"):
        assert not hasattr(data_access, unused_symbol)

    default_palette = get_basemap_palette(DEFAULT_BASEMAP_STYLE)
    unknown_style = "NonExistent Basemap"

    # Default and unknown basemap resolution in get_voltage_color
    assert data_access.get_voltage_color(500) == list(default_palette["voltage_high_rgba"])
    assert data_access.get_voltage_color(230) == list(default_palette["voltage_mid_rgba"])
    assert data_access.get_voltage_color(115) == list(default_palette["voltage_low_rgba"])
    assert data_access.get_voltage_color(500, unknown_style) == list(
        default_palette["voltage_high_rgba"]
    )
    assert data_access.get_voltage_color(230, unknown_style) == list(
        default_palette["voltage_mid_rgba"]
    )
    assert data_access.get_voltage_color(115, unknown_style) == list(
        default_palette["voltage_low_rgba"]
    )

    def _stub_load_fetcher(_iso_code: str) -> tuple[float, bool, str]:
        return (72.0, False, "Baseline Fallback")

    # Default and unknown basemap resolution in enrich_candidate_sites (stress & distance modes)
    for is_stress_mode in (True, False):
        default_enriched, iso_loads, _, _, _ = data_access.enrich_candidate_sites(
            _sample_candidates_df(),
            is_stress_mode=is_stress_mode,
            load_fetcher=_stub_load_fetcher,
        )
        fallback_enriched, _, _, _, _ = data_access.enrich_candidate_sites(
            _sample_candidates_df(),
            is_stress_mode=is_stress_mode,
            load_fetcher=_stub_load_fetcher,
            basemap_style=unknown_style,
        )

        assert list(default_enriched.iloc[0]["arc_target_color"]) == list(
            default_palette["arc_target_rgba"]
        )
        assert list(fallback_enriched.iloc[0]["arc_target_color"]) == list(
            default_palette["arc_target_rgba"]
        )
        assert list(fallback_enriched.iloc[0]["pillar_color"]) == list(
            default_enriched.iloc[0]["pillar_color"]
        )
        assert list(fallback_enriched.iloc[0]["arc_color"]) == list(
            default_enriched.iloc[0]["arc_color"]
        )

    # Default and unknown basemap resolution in enrich_active_chargers
    default_chargers = data_access.enrich_active_chargers(
        _sample_chargers_df(),
        dict(iso_loads),
        load_fetcher=_stub_load_fetcher,
    )
    fallback_chargers = data_access.enrich_active_chargers(
        _sample_chargers_df(),
        dict(iso_loads),
        load_fetcher=_stub_load_fetcher,
        basemap_style=unknown_style,
    )
    for df in (default_chargers, fallback_chargers):
        assert list(df.iloc[0]["color_core"]) == list(default_palette["hub_rgba"])
        assert list(df.iloc[0]["color_halo"]) == list(default_palette["hub_halo_rgba"])
