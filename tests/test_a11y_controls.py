"""Tests for keyboard boundary forms, charger_core ID fix, and map controls."""

import json
import sys
from pathlib import Path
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


def test_parse_geojson_polygon_enforces_size_finiteness_vertices_validity_and_bounds():
    import math

    # Oversized raw payload (> 64 KiB) rejected BEFORE json.loads
    oversized = "{" + (" " * (a11y_controls.MAX_GEOJSON_TEXT_BYTES + 16)) + "}"
    with patch.object(a11y_controls.json, "loads") as mock_loads:
        geom, err = a11y_controls.parse_geojson_polygon(oversized)
    assert geom is None and err is not None and "size" in err.lower()
    mock_loads.assert_not_called()

    # Non-finite JSON constants (NaN / Infinity) rejected
    nan_text = (
        '{"type":"Polygon","coordinates":[[[-80.3,40.2],[NaN,40.2],[-79.7,40.6],[-80.3,40.2]]]}'
    )
    assert a11y_controls.parse_geojson_polygon(nan_text)[0] is None
    inf_text = '{"type":"Polygon","coordinates":[[[-80.3,40.2],[Infinity,40.2],[-79.7,40.6],[-80.3,40.2]]]}'
    assert a11y_controls.parse_geojson_polygon(inf_text)[0] is None

    # World-spanning polygon rejected
    world_poly = {
        "type": "Polygon",
        "coordinates": [
            [[-180.0, -85.0], [180.0, -85.0], [180.0, 85.0], [-180.0, 85.0], [-180.0, -85.0]]
        ],
    }
    assert a11y_controls.parse_geojson_polygon(json.dumps(world_poly))[0] is None

    # > 500 vertices rejected
    ring = [
        [
            -80.0 + 0.1 * math.cos(2 * math.pi * i / 600),
            40.4 + 0.1 * math.sin(2 * math.pi * i / 600),
        ]
        for i in range(600)
    ]
    ring.append(ring[0])
    geom_hv, err_hv = a11y_controls.parse_geojson_polygon(
        json.dumps({"type": "Polygon", "coordinates": [ring]})
    )
    assert geom_hv is None and err_hv is not None and "vertices" in err_hv.lower()

    # Self-intersecting bowtie rejected cleanly without buffer(0)
    bowtie = {
        "type": "Polygon",
        "coordinates": [
            [[-80.3, 40.2], [-79.7, 40.6], [-79.7, 40.2], [-80.3, 40.6], [-80.3, 40.2]]
        ],
    }
    geom_bt, err_bt = a11y_controls.parse_geojson_polygon(json.dumps(bowtie))
    assert geom_bt is None and err_bt is not None and "self-intersecting" in err_bt.lower()

    # Oversized polygon inside CONUS rejected
    huge_conus = {
        "type": "Polygon",
        "coordinates": [
            [[-124.0, 25.0], [-67.0, 25.0], [-67.0, 49.0], [-124.0, 49.0], [-124.0, 25.0]]
        ],
    }
    geom_area, err_area = a11y_controls.parse_geojson_polygon(json.dumps(huge_conus))
    assert geom_area is None and err_area is not None and "area" in err_area.lower()


def test_build_bounding_box_polygon_enforces_conus_bounds_and_area_and_preserves_presets():
    # World-spanning box rejected
    poly_world, err_world = a11y_controls.build_bounding_box_polygon(
        north=85.0, south=-85.0, east=180.0, west=-180.0
    )
    assert poly_world is None and err_world is not None

    # Out-of-CONUS box rejected
    poly_eu, err_eu = a11y_controls.build_bounding_box_polygon(
        north=49.0, south=48.0, east=3.0, west=2.0
    )
    assert poly_eu is None and err_eu is not None and "continental u.s." in err_eu.lower()

    # Oversized CONUS box rejected
    poly_huge, err_huge = a11y_controls.build_bounding_box_polygon(
        north=49.0, south=25.0, east=-67.0, west=-124.0
    )
    assert poly_huge is None and err_huge is not None and "area" in err_huge.lower()

    # Non-finite coordinates rejected
    poly_nan, err_nan = a11y_controls.build_bounding_box_polygon(
        north=float("nan"), south=40.2, east=-79.7, west=-80.3
    )
    assert poly_nan is None and err_nan is not None

    # All preset corridors remain valid
    for name, bounds in a11y_controls.PRESET_CORRIDORS.items():
        if bounds is None:
            continue
        poly, err = a11y_controls.build_bounding_box_polygon(**bounds)
        assert err is None, f"Preset corridor {name!r} failed validation: {err}"
        assert poly is not None and poly.is_valid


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
    files = [
        REPO_ROOT / "national_grid_simulator.py",
        REPO_ROOT / "a11y_controls.py",
        *sorted((REPO_ROOT / "simulator").glob("*.py")),
    ]
    source = "\n".join(path.read_text(encoding="utf-8") for path in files)
    assert 'id="charger_core"' in source
    assert "render_coordinate_boundary_form" in source
    assert "render_map_navigation_controls" in source
    assert "render_synced_selectbox" in source
    assert "Keyboard & Coordinate Boundary Input" in source


def test_map_navigation_controls_live_region_and_plain_labels():
    import inspect

    source = inspect.getsource(a11y_controls.render_map_navigation_controls)
    assert "queue_live_announcement(" in source
    assert "flush_live_announcement(" in source
    assert "mount_live_region(" in source
    for emoji in ('"🧭 ', '"\u2795 ', '"\u2796 ', '"🔄 ', '"⬆️ ', '"⬇️ ', '"⬅️ ', '"➡️ '):
        assert emoji not in source


def test_render_accessible_folium_map_renders_summary_and_iframe_a11y_script():
    from unittest.mock import MagicMock

    script = a11y_controls.build_folium_iframe_a11y_script(
        "Interactive 2D Custom Boundary Drawing Map"
    )
    assert "data-a11y-folium-map" in script
    assert 'setAttribute("title", label)' in script
    assert 'setAttribute("aria-label", label)' in script
    assert "Interactive 2D Custom Boundary Drawing Map" in script

    summaries: list[tuple[str, str, str | None]] = []
    fake_folium_map = MagicMock()
    with (
        patch("streamlit_folium.st_folium", return_value={"last_active_drawing": None}) as mock_stf,
        patch.object(
            a11y_controls,
            "render_viz_summary",
            side_effect=lambda title, summary, region_label=None: summaries.append(
                (title, summary, region_label)
            ),
        ),
        patch("streamlit.components.v1.html") as mock_html,
    ):
        result = a11y_controls.render_accessible_folium_map(
            fake_folium_map,
            accessible_name="Interactive 2D Custom Boundary Drawing Map",
            summary_title="2D Custom Boundary Drawing Map Summary",
            summary_text="Centered at (40.440, -79.990).",
            width="100%",
            height=400,
            center=(40.44, -79.99),
            zoom=8.0,
            key="interactive_map_0",
        )

    assert result == {"last_active_drawing": None}
    mock_stf.assert_called_once()
    mock_html.assert_called_once()
    assert len(summaries) == 1
    assert summaries[0][0] == "2D Custom Boundary Drawing Map Summary"
    assert "Centered at (40.440, -79.990)." in summaries[0][1]
    assert summaries[0][2] == "Interactive 2D Custom Boundary Drawing Map"


def test_coordinate_boundary_form_announces_validation_error_and_uses_plain_labels():
    from unittest.mock import MagicMock

    import a11y_helpers

    class _Ctx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def number_input(self, label, **kwargs):
            if "North" in label:
                return 39.0
            if "South" in label:
                return 41.0
            if "West" in label:
                return -80.0
            return -79.0

        def button(self, label, **kwargs):
            return label == "Apply Boundary"

    fake_state: dict[str, object] = {}
    fake_st = MagicMock()
    fake_st.session_state = fake_state
    fake_st.expander.return_value = _Ctx()
    fake_st.columns.side_effect = lambda spec: [
        _Ctx() for _ in range(spec if isinstance(spec, int) else len(spec))
    ]
    fake_st.text_area.return_value = ""

    fake_container = MagicMock()
    fake_container.empty.side_effect = lambda: MagicMock()

    orig_ctrl_st = a11y_controls.st
    orig_helper_st = a11y_helpers.st
    try:
        a11y_controls.st = fake_st
        a11y_helpers.st = fake_st
        registry = a11y_helpers.mount_and_flush_live_channels(container=fake_container)
        a11y_controls.render_coordinate_boundary_form(live_channels=registry)
        fake_st.error.assert_called_once()
        assert "North Latitude" in registry.render_alert_live.last_message
    finally:
        a11y_controls.st = orig_ctrl_st
        a11y_helpers.st = orig_helper_st


def test_sync_selection_from_map_reuses_o1_containers_without_iterating():
    from collections.abc import Mapping
    from collections.abc import Set as AbstractSet

    class _NoIterSet(AbstractSet):
        def __init__(self, items: set[str]) -> None:
            self._items = items

        def __contains__(self, item: object) -> bool:
            return item in self._items

        def __iter__(self):
            raise AssertionError("sync_selection_from_map should not iterate an AbstractSet")

        def __len__(self) -> int:
            return len(self._items)

    class _NoIterMapping(Mapping):
        def __init__(self, data: dict[str, int]) -> None:
            self._data = data

        def __getitem__(self, key: str) -> int:
            return self._data[key]

        def __contains__(self, key: object) -> bool:
            return key in self._data

        def __iter__(self):
            raise AssertionError("sync_selection_from_map should not iterate a Mapping")

        def __len__(self) -> int:
            return len(self._data)

    # 1) AbstractSet: O(1) lookup, zero iteration
    fake_state: dict[str, object] = {}
    with patch.object(a11y_controls.st, "session_state", fake_state):
        selected = a11y_controls.sync_selection_from_map(
            state_prefix="national_site",
            selector_key="nat_keyboard_site_selector",
            map_selected_id="site-a",
            valid_ids=_NoIterSet({"site-a", "site-b"}),
        )
        assert selected == "site-a"
        assert fake_state["national_site_source"] == "map"
        assert fake_state["nat_keyboard_site_selector"] == "site-a"

    # 2) Mapping: O(1) lookup, clears stale selection when filtered out
    fake_state_map: dict[str, object] = {
        "national_site_selected_id": "removed-site",
        "nat_keyboard_site_selector": "removed-site",
    }
    with patch.object(a11y_controls.st, "session_state", fake_state_map):
        selected = a11y_controls.sync_selection_from_map(
            state_prefix="national_site",
            selector_key="nat_keyboard_site_selector",
            map_selected_id=None,
            valid_ids=_NoIterMapping({"site-a": 0}),
        )
        assert selected is None
        assert fake_state_map["nat_keyboard_site_selector"] is None

    # 3) dict_keys: works directly in O(1)
    backing = {"site-a": 0, "site-b": 1}
    fake_state_keys: dict[str, object] = {}
    with patch.object(a11y_controls.st, "session_state", fake_state_keys):
        selected = a11y_controls.sync_selection_from_map(
            state_prefix="national_site",
            selector_key="nat_keyboard_site_selector",
            map_selected_id="site-b",
            valid_ids=backing.keys(),
        )
        assert selected == "site-b"


def test_render_synced_selectbox_o1_valid_ids_and_no_options_copy():
    from collections.abc import Mapping

    class _NoIterMapping(Mapping):
        def __init__(self, data: dict[str, int]) -> None:
            self._data = data

        def __getitem__(self, key: str) -> int:
            return self._data[key]

        def __contains__(self, key: object) -> bool:
            return key in self._data

        def __iter__(self):
            raise AssertionError("render_synced_selectbox should not iterate valid_ids Mapping")

        def __len__(self) -> int:
            return len(self._data)

    options_tuple = ("site-a", "site-b", "site-c")
    options_list = ["site-a", "site-b", "site-c"]
    valid_map = _NoIterMapping({"site-a": 0, "site-b": 1, "site-c": 2})

    captured_calls: list[dict[str, object]] = []

    def _fake_selectbox(label, **kwargs):
        captured_calls.append({"label": label, **kwargs})
        return kwargs.get("key") and fake_state.get(kwargs["key"])

    # Tuple options passed without copying list(options)
    fake_state: dict[str, object] = {"national_site_selected_id": "site-b"}
    with (
        patch.object(a11y_controls.st, "session_state", fake_state),
        patch.object(a11y_controls.st, "selectbox", side_effect=_fake_selectbox),
    ):
        selected = a11y_controls.render_synced_selectbox(
            label="Site Selector",
            options=options_tuple,
            format_func=str,
            state_prefix="national_site",
            selector_key="nat_keyboard_site_selector",
            valid_ids=valid_map,
        )
        assert selected == "site-b"
        assert captured_calls[-1]["options"] is options_tuple

    # List options passed without copying list(options)
    fake_state = {"national_site_selected_id": "stale-id"}
    with (
        patch.object(a11y_controls.st, "session_state", fake_state),
        patch.object(a11y_controls.st, "selectbox", side_effect=_fake_selectbox),
    ):
        selected = a11y_controls.render_synced_selectbox(
            label="Site Selector",
            options=options_list,
            format_func=str,
            state_prefix="national_site",
            selector_key="nat_keyboard_site_selector",
            valid_ids=valid_map,
        )
        assert selected is None
        assert fake_state["nat_keyboard_site_selector"] is None
        assert captured_calls[-1]["options"] is options_list
