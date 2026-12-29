"""Tests for keyboard boundary forms, charger_core ID fix, and map controls."""

from pathlib import Path
import json
import sys
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import a11y_controls  # noqa: E402


def test_build_bounding_box_polygon_valid_and_invalid():
    poly, err = a11y_controls.build_bounding_box_polygon(
        north=40.68, south=40.20, east=-79.68, west=-80.36
    )
    assert err is None
    assert poly is not None
    assert poly.is_valid
    assert poly.bounds == pytest.approx((-80.36, 40.20, -79.68, 40.68))

    # Invalid: south >= north
    poly_bad, err_bad = a11y_controls.build_bounding_box_polygon(
        north=40.0, south=41.0, east=-79.0, west=-80.0
    )
    assert poly_bad is None
    assert "North Latitude" in err_bad

    # Invalid: west >= east
    poly_bad2, err_bad2 = a11y_controls.build_bounding_box_polygon(
        north=41.0, south=40.0, east=-80.0, west=-79.0
    )
    assert poly_bad2 is None
    assert "East Longitude" in err_bad2


def test_parse_geojson_polygon_accepts_polygon_feature_and_collection():
    polygon_dict = {
        "type": "Polygon",
        "coordinates": [
            [
                [-80.3, 40.2],
                [-79.7, 40.2],
                [-79.7, 40.6],
                [-80.3, 40.6],
                [-80.3, 40.2],
            ]
        ],
    }
    geom, err = a11y_controls.parse_geojson_polygon(json.dumps(polygon_dict))
    assert err is None and geom is not None and geom.is_valid

    feature = {"type": "Feature", "properties": {}, "geometry": polygon_dict}
    geom_f, err_f = a11y_controls.parse_geojson_polygon(json.dumps(feature))
    assert err_f is None and geom_f is not None

    fc = {"type": "FeatureCollection", "features": [feature]}
    geom_fc, err_fc = a11y_controls.parse_geojson_polygon(json.dumps(fc))
    assert err_fc is None and geom_fc is not None

    # Invalid geometry type
    point_str = json.dumps({"type": "Point", "coordinates": [-80.0, 40.4]})
    geom_pt, err_pt = a11y_controls.parse_geojson_polygon(point_str)
    assert geom_pt is None and "Polygon" in err_pt


def test_navigation_and_selection_sync_state():
    fake_state = {}
    with patch.object(a11y_controls.st, "session_state", fake_state):
        lat, lon, zoom = a11y_controls.init_map_view_state(
            "boundary_map_view", 40.0, -79.5, 6.0, context_key="iso:PJM"
        )
        assert (lat, lon, zoom) == (40.0, -79.5, 6.0)

        # Switching ISO resets context cleanly
        lat2, lon2, zoom2 = a11y_controls.init_map_view_state(
            "boundary_map_view", 31.5, -99.3, 6.0, context_key="iso:ERCOT"
        )
        assert (lat2, lon2, zoom2) == (31.5, -99.3, 6.0)


def test_national_grid_simulator_fixes_charger_core_id_and_wires_controls():
    source = (REPO_ROOT / "national_grid_simulator.py").read_text(encoding="utf-8")
    assert 'id="charger_core"' in source
    assert "render_coordinate_boundary_form" in source
    assert "render_map_navigation_controls" in source
    assert "render_synced_selectbox" in source
    assert "Keyboard & Coordinate Boundary Input" in source


def test_map_navigation_controls_live_region_and_plain_labels():
    source = (REPO_ROOT / "a11y_controls.py").read_text(encoding="utf-8")
    assert "queue_live_announcement(" in source
    assert "flush_live_announcement(" in source
    assert "mount_live_region(" in source
    for emoji in ('"🧭 ', '"\u2795 ', '"\u2796 ', '"🔄 ', '"⬆️ ', '"⬇️ ', '"⬅️ ', '"➡️ '):
        assert emoji not in source
