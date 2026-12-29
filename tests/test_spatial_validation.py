"""Regression tests for centralized spatial polygon validation across all boundary paths."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from unittest.mock import patch

from shapely.geometry import Polygon
from streamlit.testing.v1 import AppTest

import a11y_controls
import spatial_validation
from grid_domain.copy import CONTROL_CUSTOM_BOUNDARY

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = REPO_ROOT / "national_grid_simulator.py"
A11Y_CONTROLS_PATH = REPO_ROOT / "a11y_controls.py"


def _make_high_vertex_polygon(num_vertices: int = 600) -> dict:
    cx, cy, r = -80.0, 40.4, 0.1
    ring = [
        [
            cx + r * math.cos(2 * math.pi * i / num_vertices),
            cy + r * math.sin(2 * math.pi * i / num_vertices),
        ]
        for i in range(num_vertices)
    ]
    ring.append(ring[0])
    return {"type": "Polygon", "coordinates": [ring]}


def test_shared_validation_constants_and_exports_match():
    assert spatial_validation.CONUS_BOUNDS == (-125.5, 24.0, -66.5, 49.5)
    assert spatial_validation.MAX_CUSTOM_POLYGON_VERTICES == 500
    assert spatial_validation.MAX_GEOJSON_TEXT_BYTES == 64 * 1024
    assert spatial_validation.MAX_CUSTOM_POLYGON_AREA_DEG2 > 0

    # a11y_controls re-uses the exact shared module symbols
    assert a11y_controls.CONUS_BOUNDS == spatial_validation.CONUS_BOUNDS
    assert (
        a11y_controls.MAX_CUSTOM_POLYGON_VERTICES == spatial_validation.MAX_CUSTOM_POLYGON_VERTICES
    )
    assert (
        a11y_controls.MAX_CUSTOM_POLYGON_AREA_DEG2
        == spatial_validation.MAX_CUSTOM_POLYGON_AREA_DEG2
    )
    assert a11y_controls.validate_custom_polygon is spatial_validation.validate_custom_polygon


def test_no_buffer_zero_or_raw_shape_overwrite_in_boundary_paths():
    a11y_src = A11Y_CONTROLS_PATH.read_text(encoding="utf-8")
    assert ".buffer(0)" not in a11y_src

    app_src = APP_PATH.read_text(encoding="utf-8")
    assert "from spatial_validation import" in app_src
    assert "active_polygon = shape(" not in app_src

    tree = ast.parse(app_src)
    shape_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "shape"
    ]
    assert shape_calls == [], (
        "national_grid_simulator.py should delegate shape() to spatial_validation"
    )


def _run_custom_boundary_app(
    *,
    draw_geom: dict | None = None,
    session_geojson: dict | None = None,
    form_polygon_override: object | None = None,
):
    """Run national_grid_simulator.py in Custom Boundary mode with PostGIS query tracking."""
    dispatched_queries: list[str] = []

    def fake_fetch_iso_full_dataset(polygon_str, candidate_cap=5000, charger_cap=5000):
        dispatched_queries.append(polygon_str)
        import pandas as pd

        return pd.DataFrame(), pd.DataFrame(), False, []

    def fake_fetch_transmission_lines(polygon_str, transmission_cap=2500):
        dispatched_queries.append(polygon_str)
        import pandas as pd

        return pd.DataFrame(), []

    def fake_st_folium(*args, **kwargs):
        if draw_geom is not None:
            return {"last_active_drawing": {"type": "Feature", "geometry": draw_geom}}
        return {}

    class _FakeResp:
        def json(self):
            return {"response": {"data": []}}

        def raise_for_status(self):
            return None

    patches = [
        patch("streamlit_folium.st_folium", side_effect=fake_st_folium),
        patch("requests.get", return_value=_FakeResp()),
    ]
    if form_polygon_override is not None:
        patches.append(
            patch.object(
                a11y_controls,
                "render_coordinate_boundary_form",
                return_value=form_polygon_override,
            )
        )

    import streamlit as st

    st.cache_resource.clear()
    st.cache_data.clear()

    with patches[0], patches[1]:
        if len(patches) == 3:
            patches[2].start()
        try:
            at = AppTest.from_file(str(APP_PATH), default_timeout=20)
            at.secrets["DATABASE_URL"] = "postgresql://user:pass@localhost:5432/grid"
            at.secrets["EIA_API_KEY"] = "test-key"
            at.secrets["CARTO_API_KEY"] = "test-carto-key"
            if session_geojson is not None:
                at.session_state["drawn_polygon_geojson"] = session_geojson
            at.run()

            # Switch to custom boundary mode and track whether PostGIS queries fire
            with patch(
                "psycopg2.connect",
                side_effect=lambda *a, **kw: dispatched_queries.append("DB_CONNECT"),
            ):
                at.sidebar.radio[0].set_value(CONTROL_CUSTOM_BOUNDARY).run()
        finally:
            if len(patches) == 3:
                patches[2].stop()

    return at, dispatched_queries


def test_app_rejects_invalid_drawn_world_polygon_without_db_connect():
    world_poly = {
        "type": "Polygon",
        "coordinates": [
            [[-180.0, -85.0], [180.0, -85.0], [180.0, 85.0], [-180.0, 85.0], [-180.0, -85.0]]
        ],
    }
    at, dispatched = _run_custom_boundary_app(draw_geom=world_poly)
    assert not at.exception
    assert dispatched == []
    assert any("Invalid custom boundary" in w.value for w in at.warning)


def test_app_rejects_invalid_high_vertex_drawn_polygon_without_db_connect():
    at, dispatched = _run_custom_boundary_app(draw_geom=_make_high_vertex_polygon(600))
    assert not at.exception
    assert dispatched == []
    assert any("too many vertices" in w.value.lower() for w in at.warning)


def test_app_rejects_invalid_session_state_polygon_without_db_connect():
    bowtie = {
        "type": "Polygon",
        "coordinates": [
            [[-80.3, 40.2], [-79.7, 40.6], [-79.7, 40.2], [-80.3, 40.6], [-80.3, 40.2]]
        ],
    }
    at, dispatched = _run_custom_boundary_app(session_geojson=bowtie)
    assert not at.exception
    assert dispatched == []
    assert any("Invalid custom boundary" in w.value for w in at.warning)


def test_app_rejects_unvalidated_form_polygon_return_value_without_db_connect():
    # Even if render_coordinate_boundary_form returns an out-of-CONUS Shapely Polygon,
    # national_grid_simulator.py must validate it before PostGIS dispatch.
    world_shapely = Polygon([(-180.0, -85.0), (180.0, -85.0), (180.0, 85.0), (-180.0, 85.0)])
    at, dispatched = _run_custom_boundary_app(form_polygon_override=world_shapely)
    assert not at.exception
    assert dispatched == []
    assert any("Invalid custom boundary" in w.value for w in at.warning)


def test_validate_custom_polygon_rejects_3d_nan_and_accepts_valid_geojson():
    nan_z = {
        "type": "Polygon",
        "coordinates": [
            [
                [-80.3, 40.2, float("nan")],
                [-79.7, 40.2, 0.0],
                [-79.7, 40.6, 0.0],
                [-80.3, 40.6, 0.0],
                [-80.3, 40.2, 0.0],
            ]
        ],
    }
    assert spatial_validation.validate_custom_polygon(nan_z)[0] is None

    valid_json = json.dumps(
        {
            "type": "Polygon",
            "coordinates": [
                [[-80.3, 40.2], [-79.7, 40.2], [-79.7, 40.6], [-80.3, 40.6], [-80.3, 40.2]]
            ],
        }
    )
    geom, err = a11y_controls.parse_geojson_polygon(valid_json)
    assert err is None and isinstance(geom, Polygon) and geom.is_valid
