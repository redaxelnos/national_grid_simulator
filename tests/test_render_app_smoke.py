"""Mocked smoke tests for national_grid_simulator.render_app().

Verifies regional preset, custom boundary, and custom upload workflows,
basemap-aware transmission line recoloring, single-pass transmission loading,
and narrowed database error handling without requiring a live PostGIS server.
"""

from __future__ import annotations

import contextlib
import json
import logging
from typing import Any
from unittest.mock import MagicMock, patch

import pandas as pd
import psycopg2
import pytest
from shapely.geometry import box

import national_grid_simulator as ngs
from grid_domain import (
    CONTROL_CUSTOM_BOUNDARY,
    CONTROL_SELECT_REGION,
    CONTROL_UPLOAD_CUSTOM_SITES,
    ISO_FOOTPRINTS,
    MODE_STRESS_INDEX,
)
from shortlist_utils import DEFAULT_WEIGHTS
from simulator.sidebar import SidebarState

GENERIC_DB_ERROR = "Unable to load spatial grid data right now. Please try again later."


class _StopExecution(Exception):
    """Sentinel raised by stub st.stop() to mimic Streamlit execution stop."""


class _RerunExecution(Exception):
    """Sentinel raised by stub st.rerun() to mimic Streamlit rerun."""


class _LiveRegionStub:
    def __init__(self, region_id: str, announcements: list[tuple[str, str]]) -> None:
        self.region_id = region_id
        self._announcements = announcements

    def announce(self, message: str) -> None:
        self._announcements.append((self.region_id, message))


class _ColumnStub:
    def __init__(self, owner: _StreamlitStub) -> None:
        self._owner = owner

    def __enter__(self) -> _ColumnStub:
        return self

    def __exit__(self, *args: object) -> bool:
        return False

    def metric(self, *args: Any, **kwargs: Any) -> None:
        self._owner.metrics.append((args, kwargs))


class _CacheStub:
    def __init__(self) -> None:
        self.cleared = 0

    def clear(self) -> None:
        self.cleared += 1


class _StreamlitStub:
    """Minimal Streamlit surface for exercising render_app() end-to-end."""

    def __init__(self, *, retry_clicked: bool = False) -> None:
        self.session_state: dict[str, Any] = {}
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.infos: list[str] = []
        self.buttons: list[tuple[str, str | None]] = []
        self.metrics: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self.pydeck_charts: list[Any] = []
        self.dataframes: list[pd.DataFrame] = []
        self.cache_resource = _CacheStub()
        self.cache_data = _CacheStub()
        self._retry_clicked = retry_clicked

    def set_page_config(self, *args: Any, **kwargs: Any) -> None:
        pass

    def title(self, *args: Any, **kwargs: Any) -> None:
        pass

    def info(self, message: str, *args: Any, **kwargs: Any) -> None:
        self.infos.append(str(message))

    def warning(self, message: str, *args: Any, **kwargs: Any) -> None:
        self.warnings.append(str(message))

    def error(self, message: str, *args: Any, **kwargs: Any) -> None:
        self.errors.append(str(message))

    def caption(self, *args: Any, **kwargs: Any) -> None:
        pass

    def markdown(self, *args: Any, **kwargs: Any) -> None:
        pass

    def metric(self, *args: Any, **kwargs: Any) -> None:
        self.metrics.append((args, kwargs))

    def columns(self, spec: int | list[float], *args: Any, **kwargs: Any) -> list[_ColumnStub]:
        count = spec if isinstance(spec, int) else len(spec)
        return [_ColumnStub(self) for _ in range(count)]

    def empty(self) -> _ColumnStub:
        return _ColumnStub(self)

    @contextlib.contextmanager
    def container(self, *args: Any, **kwargs: Any):
        yield self

    @contextlib.contextmanager
    def expander(self, *args: Any, **kwargs: Any):
        yield self

    @contextlib.contextmanager
    def popover(self, *args: Any, **kwargs: Any):
        yield self

    @contextlib.contextmanager
    def spinner(self, *args: Any, **kwargs: Any):
        yield self

    def code(self, *args: Any, **kwargs: Any) -> None:
        pass

    def text_input(self, label: str, value: str = "", *args: Any, **kwargs: Any) -> str:
        return value

    def button(self, label: str, *args: Any, **kwargs: Any) -> bool:
        key = kwargs.get("key")
        self.buttons.append((label, key))
        return self._retry_clicked and key == "retry_db_connection"

    def download_button(self, *args: Any, **kwargs: Any) -> bool:
        return False

    def pydeck_chart(self, deck: Any, *args: Any, **kwargs: Any) -> None:
        self.pydeck_charts.append(deck)
        return None

    def dataframe(self, df: pd.DataFrame, *args: Any, **kwargs: Any) -> None:
        self.dataframes.append(df)
        return None

    def stop(self) -> None:
        raise _StopExecution()

    def rerun(self) -> None:
        raise _RerunExecution()


def _sample_candidates_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "site_name": "Alpha Station",
                "source_lon": -79.9959,
                "source_lat": 40.4406,
                "dist_miles": 2.45,
                "trans_dist_miles": 0.41,
                "nearest_charger": "Hub Pittsburgh",
                "target_lon": -80.01,
                "target_lat": 40.45,
                "is_j40_dac": True,
                "j40_status": "Qualified Disadvantaged Community (CEJST)",
                "is_30c_eligible": True,
                "section_30c_status": "Eligible (LIC)",
                "tract_geoid": "42003020100",
            }
        ]
    )


def _sample_chargers_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "station_name": "Hub Pittsburgh",
                "lon": -80.01,
                "lat": 40.45,
                "ports": 8,
                "ev_network": "Electrify America",
            }
        ]
    )


def _sample_transmission_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "path": [[-80.1, 40.4], [-79.9, 40.5]],
                "voltage": 500.0,
                "color": ngs.get_voltage_color(500.0, ngs.DEFAULT_BASEMAP_STYLE),
                "width": 6.0,
            },
            {
                "path": [[-80.05, 40.42], [-79.95, 40.48]],
                "voltage": 230.0,
                "color": ngs.get_voltage_color(230.0, ngs.DEFAULT_BASEMAP_STYLE),
                "width": 4.0,
            },
        ]
    )


def _make_sidebar_state(
    *,
    input_mode: str = CONTROL_SELECT_REGION,
    show_transmission: bool = True,
    basemap_style: str = ngs.DEFAULT_BASEMAP_STYLE,
) -> SidebarState:
    polygon = box(-80.5, 40.0, -79.5, 40.8)
    iso_key = next(iter(ISO_FOOTPRINTS))
    iso_info = ISO_FOOTPRINTS[iso_key]

    if input_mode == CONTROL_SELECT_REGION:
        selected_iso_key: str | None = iso_key
        selected_iso_info: dict[str, Any] | None = iso_info
        custom_points_json: str | None = None
        custom_upload_filename: str | None = None
    elif input_mode == CONTROL_CUSTOM_BOUNDARY:
        selected_iso_key = None
        selected_iso_info = None
        custom_points_json = None
        custom_upload_filename = None
    else:
        selected_iso_key = None
        selected_iso_info = None
        custom_points_json = json.dumps(
            [{"site_name": "Alpha Station", "lat": 40.4406, "lon": -79.9959}]
        )
        custom_upload_filename = "custom_sites.csv"

    return SidebarState(
        input_mode=input_mode,
        active_polygon=polygon,
        selected_iso_key=selected_iso_key,
        selected_iso_info=selected_iso_info,
        custom_points_json=custom_points_json,
        custom_validation_result=None,
        custom_upload_filename=custom_upload_filename,
        map_center=[40.44, -80.0],
        map_zoom=9.0,
        full_iso_mode=False,
        render_mode="Bucketed LOD (Default)",
        hex_radius_m=5000,
        hex_elevation_scale=25.0,
        top_n_arcs=100,
        uncapped_all_points=False,
        force_arcs=False,
        layer_focus="Comparative (Both Layers)",
        show_transmission=show_transmission,
        basemap_style=basemap_style,
        visual_mode=MODE_STRESS_INDEX,
        live_lookup_enabled=False,
        j40_filter=False,
        shortlist_weights=dict(DEFAULT_WEIGHTS),
        show_arcs=True,
        camera_pitch=35,
        camera_bearing=0,
    )


def _run_render_app(
    sidebar_state: SidebarState,
    *,
    regional_return: Any = None,
    regional_side_effect: Any = None,
    custom_return: Any = None,
    custom_side_effect: Any = None,
    trans_return: Any = None,
    retry_clicked: bool = False,
    initial_session_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    st_stub = _StreamlitStub(retry_clicked=retry_clicked)
    if initial_session_state:
        st_stub.session_state.update(initial_session_state)

    announcements: list[tuple[str, str]] = []
    captured_layers_kwargs: dict[str, Any] = {}

    if regional_return is None:
        regional_return = (
            _sample_candidates_df(),
            _sample_chargers_df(),
            _sample_transmission_df(),
            True,
            ["Candidate Sites"],
            ["Transmission Lines"],
        )
    if custom_return is None:
        custom_return = (
            _sample_candidates_df(),
            _sample_chargers_df(),
            _sample_transmission_df(),
            True,
            ["Candidate Sites"],
            ["Transmission Lines"],
        )
    if trans_return is None:
        trans_return = (_sample_transmission_df(), ["Transmission Lines"])

    def _capture_layers(**kwargs: Any):
        captured_layers_kwargs.update(kwargs)
        return [], {
            "arcs_guarded": False,
            "arcs_sampled": 0,
            "halos_guarded": False,
            "bucketed": False,
            "candidates_rendered": len(kwargs["candidates_df"]),
            "chargers_rendered": len(kwargs["chargers_df"]),
        }

    mock_regional = MagicMock(return_value=regional_return, side_effect=regional_side_effect)
    mock_custom = MagicMock(return_value=custom_return, side_effect=custom_side_effect)
    mock_trans = MagicMock(return_value=trans_return)
    mock_reset_db = MagicMock()

    patches = [
        patch.object(ngs, "st", st_stub),
        patch.object(ngs, "_safe_inject_theme"),
        patch.object(
            ngs,
            "mount_live_region",
            side_effect=lambda region_id, **kw: _LiveRegionStub(region_id, announcements),
        ),
        patch.object(
            ngs,
            "mount_and_flush_live_channels",
            side_effect=lambda regions=None, **_kw: regions or {},
        ),
        patch.object(ngs, "render_sidebar", return_value=sidebar_state),
        patch.object(
            ngs,
            "render_custom_boundary_selector",
            side_effect=lambda **kw: kw["active_polygon"],
        ),
        patch.object(
            ngs,
            "validate_custom_polygon",
            side_effect=lambda _geo: (sidebar_state.active_polygon, None),
        ),
        patch.object(ngs, "fetch_real_time_grid_load", return_value=(64.0, True, "EIA-930")),
        patch.object(ngs, "render_sidebar_telemetry_status"),
        patch.object(ngs, "_get_secret", return_value="dummy-key"),
        patch.object(ngs, "fetch_regional_dataset", mock_regional),
        patch.object(ngs, "fetch_custom_sites_dataset", mock_custom),
        patch.object(ngs, "fetch_transmission_lines", mock_trans),
        patch.object(ngs, "reset_db_connection", mock_reset_db),
        patch.object(ngs, "build_viewport_deck_layers", side_effect=_capture_layers),
        patch.object(ngs, "render_semantic_list"),
        patch.object(ngs, "render_heading"),
        patch.object(ngs, "render_accessible_candidates_table"),
        patch.object(ngs, "_render_comparison_panel"),
        patch.object(ngs, "render_dossier_section", return_value=(None, None)),
        patch.object(ngs, "_safe_render_viz_summary"),
        patch.object(ngs, "_a11y_controls", MagicMock(render_map_navigation_controls=None)),
    ]

    with contextlib.ExitStack() as stack:
        for ctx in patches:
            stack.enter_context(ctx)
        stopped = False
        reran = False
        try:
            ngs.render_app()
        except _StopExecution:
            stopped = True
        except _RerunExecution:
            reran = True

    return {
        "st": st_stub,
        "announcements": announcements,
        "layers_kwargs": captured_layers_kwargs,
        "mock_regional": mock_regional,
        "mock_custom": mock_custom,
        "mock_trans": mock_trans,
        "mock_reset_db": mock_reset_db,
        "stopped": stopped,
        "reran": reran,
    }


@pytest.mark.parametrize(
    "input_mode",
    [CONTROL_SELECT_REGION, CONTROL_CUSTOM_BOUNDARY, CONTROL_UPLOAD_CUSTOM_SITES],
)
@pytest.mark.parametrize("show_transmission", [True, False])
def test_render_app_workflows_load_without_name_error(
    input_mode: str, show_transmission: bool
) -> None:
    sidebar_state = _make_sidebar_state(
        input_mode=input_mode,
        show_transmission=show_transmission,
        basemap_style=ngs.DEFAULT_BASEMAP_STYLE,
    )
    result = _run_render_app(sidebar_state)

    assert not result["stopped"]
    assert not result["st"].errors
    assert len(result["st"].pydeck_charts) == 1

    if input_mode == CONTROL_UPLOAD_CUSTOM_SITES:
        result["mock_custom"].assert_called_once()
        assert result["mock_custom"].call_args.kwargs["show_transmission"] is show_transmission
        result["mock_regional"].assert_not_called()
    else:
        result["mock_regional"].assert_called_once()
        assert result["mock_regional"].call_args.kwargs["show_transmission"] is show_transmission
        result["mock_custom"].assert_not_called()
    assert result["mock_trans"].call_count == 0

    trans_df = result["layers_kwargs"]["trans_df"]
    if show_transmission:
        assert len(trans_df) == 2
    else:
        assert trans_df.empty

    # Verify truncation warnings are not duplicated by the removed merge tail.
    trunc_warnings = [w for w in result["st"].warnings if "Hit safety ceiling (truncated):" in w]
    assert len(trunc_warnings) == 1
    assert trunc_warnings[0].count("Candidate Sites") == 1
    if show_transmission:
        assert trunc_warnings[0].count("Transmission Lines") == 1
    else:
        assert "Transmission Lines" not in trunc_warnings[0]


@pytest.mark.parametrize(
    "input_mode",
    [CONTROL_SELECT_REGION, CONTROL_UPLOAD_CUSTOM_SITES],
)
def test_render_app_recolors_transmission_for_non_default_basemap(input_mode: str) -> None:
    basemap_style = "Voyager"
    assert basemap_style != ngs.DEFAULT_BASEMAP_STYLE

    sidebar_state = _make_sidebar_state(
        input_mode=input_mode,
        show_transmission=True,
        basemap_style=basemap_style,
    )
    result = _run_render_app(sidebar_state)

    assert not result["stopped"]
    assert not result["st"].errors
    assert result["mock_trans"].call_count <= 1

    trans_df = result["layers_kwargs"]["trans_df"]
    expected_colors = [ngs.get_voltage_color(v, basemap_style) for v in trans_df["voltage"]]
    default_colors = [
        ngs.get_voltage_color(v, ngs.DEFAULT_BASEMAP_STYLE) for v in trans_df["voltage"]
    ]
    assert trans_df["color"].tolist() == expected_colors
    assert expected_colors != default_colors


def test_render_app_sanitizes_operational_error_and_supports_retry(caplog) -> None:
    dsn_error = psycopg2.OperationalError(
        "could not connect to server at 10.42.0.99:5432 user=secret_admin db=prod_grid"
    )
    sidebar_state = _make_sidebar_state(input_mode=CONTROL_SELECT_REGION, show_transmission=True)

    with caplog.at_level(logging.ERROR):
        result = _run_render_app(sidebar_state, regional_side_effect=dsn_error)

    assert not result["stopped"]
    assert result["st"].errors == [GENERIC_DB_ERROR]
    assert all(
        token not in result["st"].errors[0]
        for token in ("10.42.0.99", "5432", "secret_admin", "prod_grid")
    )
    assert ("national-alert-status", "Unable to load spatial grid data right now.") in result[
        "announcements"
    ]
    assert any(key == "retry_db_connection" for _, key in result["st"].buttons)
    assert any(
        "Database query failed" in rec.getMessage() and rec.exc_info for rec in caplog.records
    )
    assert len(result["layers_kwargs"]["candidates_df"]) == 8

    # Clicking Retry Connection clears regional session cache keys, resets DB, and reruns.
    retry_result = _run_render_app(
        sidebar_state,
        regional_side_effect=dsn_error,
        retry_clicked=True,
        initial_session_state={
            "_loaded_regional_with_trans": {("poly", 1, 1, 1)},
            "_loaded_regional_no_trans": {("poly", 1, 1)},
        },
    )
    assert retry_result["reran"]
    retry_result["mock_reset_db"].assert_called_once()
    assert "_loaded_regional_with_trans" not in retry_result["st"].session_state
    assert "_loaded_regional_no_trans" not in retry_result["st"].session_state
    assert retry_result["st"].cache_resource.cleared == 1
    assert retry_result["st"].cache_data.cleared == 1


def test_render_app_handles_missing_database_url_as_degraded_mode() -> None:
    sidebar_state = _make_sidebar_state(input_mode=CONTROL_SELECT_REGION, show_transmission=True)
    result = _run_render_app(
        sidebar_state,
        regional_side_effect=RuntimeError("MISSING_DATABASE_URL"),
    )

    assert not result["stopped"]
    assert not result["st"].errors
    assert any("DATABASE_URL" in msg for msg in result["st"].warnings)
    assert any("Offline Mode" in msg for msg in result["st"].warnings)
    assert ("national-alert-status", "DATABASE_URL secret is not configured.") in result[
        "announcements"
    ]
    assert len(result["layers_kwargs"]["candidates_df"]) == 8


@pytest.mark.parametrize(
    "exc",
    [
        NameError("name 'show_transmission' is not defined"),
        AttributeError("'SidebarState' object has no attribute 'missing_field'"),
        TypeError("unexpected keyword argument"),
        KeyError("missing_col"),
        ValueError("unexpected value error"),
    ],
)
def test_render_app_propagates_programming_errors_instead_of_fake_db_outage(
    exc: Exception,
) -> None:
    sidebar_state = _make_sidebar_state(input_mode=CONTROL_SELECT_REGION, show_transmission=True)

    with pytest.raises(type(exc)):
        _run_render_app(sidebar_state, regional_side_effect=exc)


def test_render_app_regional_cache_upgrade_fetches_transmission_once_with_basemap_colors() -> None:
    basemap_style = "Voyager"
    sidebar_state = _make_sidebar_state(
        input_mode=CONTROL_SELECT_REGION,
        show_transmission=True,
        basemap_style=basemap_style,
    )
    polygon_str = ngs.canonicalize_polygon_geojson(sidebar_state.active_polygon)
    site_cache_key = (polygon_str, ngs.MAX_CANDIDATE_ROWS, ngs.MAX_CHARGER_ROWS)

    result = _run_render_app(
        sidebar_state,
        initial_session_state={"_loaded_regional_no_trans": {site_cache_key}},
    )

    assert not result["stopped"]
    assert not result["st"].errors
    result["mock_regional"].assert_called_once()
    result["mock_trans"].assert_called_once()

    trans_df = result["layers_kwargs"]["trans_df"]
    expected_colors = [ngs.get_voltage_color(v, basemap_style) for v in trans_df["voltage"]]
    assert trans_df["color"].tolist() == expected_colors

    trunc_warnings = [w for w in result["st"].warnings if "Hit safety ceiling (truncated):" in w]
    assert len(trunc_warnings) == 1
    assert trunc_warnings[0].count("Candidate Sites") == 1
    assert trunc_warnings[0].count("Transmission Lines") == 1
