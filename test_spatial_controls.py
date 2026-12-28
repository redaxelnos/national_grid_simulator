import ast
from pathlib import Path
from unittest.mock import MagicMock, patch

import folium
from folium.plugins import Draw
import pytest
import requests
import streamlit as st


APP_PATH = Path(__file__).parent / "national_grid_simulator.py"

EXPORTED_NAMES = {
    "DEFAULT_MAP_CENTER",
    "DEFAULT_MAP_ZOOM",
    "NOMINATIM_SEARCH_URL",
    "NOMINATIM_HEADERS",
    "STREET_ADDRESS_TYPES",
    "STREET_ADDRESS_CLASSES",
    "style_map",
    "_determine_location_zoom",
    "geocode_location",
    "reset_drawn_boundary",
    "create_folium_map",
}


def _load_spatial_helpers():
    """Load only the spatial helper definitions from national_grid_simulator.py
    without executing top-level Streamlit UI or database calls."""
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(APP_PATH))

    selected_nodes = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in EXPORTED_NAMES:
            selected_nodes.append(node)
        elif isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(name in EXPORTED_NAMES for name in targets):
                selected_nodes.append(node)

    module_ast = ast.Module(body=selected_nodes, type_ignores=[])
    ast.fix_missing_locations(module_ast)

    namespace = {
        "st": st,
        "requests": requests,
        "folium": folium,
        "Draw": Draw,
    }
    exec(compile(module_ast, str(APP_PATH), "exec"), namespace)
    return namespace, tree


HELPERS, APP_AST = _load_spatial_helpers()
geocode_location = HELPERS["geocode_location"]
reset_drawn_boundary = HELPERS["reset_drawn_boundary"]
create_folium_map = HELPERS["create_folium_map"]
NOMINATIM_SEARCH_URL = HELPERS["NOMINATIM_SEARCH_URL"]
NOMINATIM_HEADERS = HELPERS["NOMINATIM_HEADERS"]


@pytest.fixture(autouse=True)
def clear_geocode_cache():
    geocode_location.clear()
    yield
    geocode_location.clear()


def _mock_response(payload, status_error=None):
    resp = MagicMock()
    if status_error is not None:
        resp.raise_for_status.side_effect = status_error
    else:
        resp.raise_for_status.return_value = None
    resp.json.return_value = payload
    return resp


def test_geocode_location_city_returns_zoom_12_and_sends_nominatim_params():
    payload = [
        {
            "lat": "30.2711286",
            "lon": "-97.7436995",
            "display_name": "Austin, Travis County, Texas, United States",
            "class": "boundary",
            "type": "administrative",
            "addresstype": "city",
        }
    ]
    with patch("requests.get", return_value=_mock_response(payload)) as mock_get:
        result = geocode_location("  Austin, TX  ")

    assert result == {
        "lat": pytest.approx(30.2711286),
        "lon": pytest.approx(-97.7436995),
        "label": "Austin, Travis County, Texas, United States",
        "zoom": 12,
    }
    mock_get.assert_called_once_with(
        NOMINATIM_SEARCH_URL,
        params={
            "q": "Austin, TX",
            "countrycodes": "us",
            "format": "json",
            "limit": 1,
        },
        headers=NOMINATIM_HEADERS,
        timeout=5,
    )
    assert "User-Agent" in NOMINATIM_HEADERS and NOMINATIM_HEADERS["User-Agent"]


def test_geocode_location_zip_code_returns_zoom_12():
    payload = [
        {
            "lat": "30.27127",
            "lon": "-97.74103",
            "display_name": "78701, Austin, Texas, United States",
            "class": "place",
            "type": "postcode",
            "addresstype": "postcode",
        }
    ]
    with patch("requests.get", return_value=_mock_response(payload)):
        result = geocode_location("78701")

    assert result is not None
    assert result["zoom"] == 12
    assert result["lat"] == pytest.approx(30.27127)
    assert result["lon"] == pytest.approx(-97.74103)


def test_geocode_location_street_address_returns_zoom_14():
    payload = [
        {
            "lat": "38.8976997",
            "lon": "-77.0365532",
            "display_name": "1600 Pennsylvania Avenue NW, Washington, DC 20500, United States",
            "class": "building",
            "type": "yes",
            "addresstype": "building",
        }
    ]
    with patch("requests.get", return_value=_mock_response(payload)):
        result = geocode_location("1600 Pennsylvania Ave NW, Washington, DC")

    assert result is not None
    assert result["zoom"] == 14
    assert result["lat"] == pytest.approx(38.8976997)
    assert result["lon"] == pytest.approx(-77.0365532)


@pytest.mark.parametrize("empty_query", ["", "   ", None])
def test_geocode_location_empty_query_skips_http_call(empty_query):
    with patch("requests.get") as mock_get:
        assert geocode_location(empty_query) is None
    mock_get.assert_not_called()


def test_geocode_location_handles_empty_results():
    with patch("requests.get", return_value=_mock_response([])):
        assert geocode_location("Nonexistent Place 999999") is None


def test_geocode_location_handles_timeout():
    with patch("requests.get", side_effect=requests.Timeout("timed out")):
        assert geocode_location("Denver, CO") is None


def test_geocode_location_handles_http_rate_limit():
    rate_limit_error = requests.HTTPError("429 Too Many Requests")
    with patch("requests.get", return_value=_mock_response([], status_error=rate_limit_error)):
        assert geocode_location("Seattle, WA") is None


def test_geocode_location_handles_malformed_payload():
    with patch("requests.get", return_value=_mock_response([{"lat": "not-a-float", "lon": "-97.7"}])):
        assert geocode_location("Austin, TX") is None


def test_reset_drawn_boundary_clears_only_interactive_map_keys():
    session_state = {
        "interactive_map_Voyager_0": {"last_active_drawing": {"geometry": {"type": "Polygon"}}},
        "interactive_map_Dark Matter_0": {"last_active_drawing": None},
        "draw_map_reset_counter": 0,
        "draw_map_center": [30.2711, -97.7437],
        "draw_map_zoom": 12,
        "draw_search_label": "Austin, Travis County, Texas, United States",
        "basemap_style_selector": "Dark Matter",
        "national_map": {"selection": {"objects": {}}},
        "j40_filter": True,
        "show_transmission": False,
    }

    reset_drawn_boundary(session_state)

    assert not any(k.startswith("interactive_map_") for k in session_state)
    assert session_state["draw_map_reset_counter"] == 1
    assert session_state["draw_map_center"] == [30.2711, -97.7437]
    assert session_state["draw_map_zoom"] == 12
    assert session_state["draw_search_label"] == "Austin, Travis County, Texas, United States"
    assert session_state["basemap_style_selector"] == "Dark Matter"
    assert session_state["national_map"] == {"selection": {"objects": {}}}
    assert session_state["j40_filter"] is True
    assert session_state["show_transmission"] is False


def test_reset_drawn_boundary_initializes_counter_if_missing():
    session_state = {
        "interactive_map_Positron_0": {"last_active_drawing": {}},
        "draw_map_center": [39.7392, -104.9903],
    }

    reset_drawn_boundary(session_state)

    assert "interactive_map_Positron_0" not in session_state
    assert session_state["draw_map_reset_counter"] == 1
    assert session_state["draw_map_center"] == [39.7392, -104.9903]


def test_create_folium_map_is_not_cached_resource_and_uses_center_zoom():
    fn_nodes = {
        node.name: node
        for node in APP_AST.body
        if isinstance(node, ast.FunctionDef)
    }
    assert fn_nodes["create_folium_map"].decorator_list == []

    # Verify geocode_location has @st.cache_data(ttl=86400)
    geocode_decorators = fn_nodes["geocode_location"].decorator_list
    assert len(geocode_decorators) == 1

    with patch.object(st, "secrets", {"CARTO_API_KEY": "test_key"}):
        m1 = create_folium_map("Voyager", [30.2711, -97.7437], 12)
        m2 = create_folium_map("Voyager", [38.8977, -77.0366], 14)

    assert isinstance(m1, folium.Map)
    assert m1 is not m2
    assert m1.location == [30.2711, -97.7437]
    assert m1.options["zoom"] == 12
    assert m2.location == [38.8977, -77.0366]
    assert m2.options["zoom"] == 14
