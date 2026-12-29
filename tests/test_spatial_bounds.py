import ast
import json
import math
import re
import tomllib
from pathlib import Path
from unittest.mock import patch

from shapely.geometry import MultiPolygon, Polygon, box, shape
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = REPO_ROOT / "national_grid_simulator.py"
CONFIG_PATH = REPO_ROOT / ".streamlit" / "config.toml"


def _load_validation_namespace():
    """Load pure validation constants and helpers from spatial_validation and national_grid_simulator.py."""
    import spatial_validation

    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    target_assigns = {
        "DB_STATEMENT_TIMEOUT_MS",
        "MAX_CANDIDATE_ROWS",
        "MAX_CHARGER_ROWS",
        "MAX_TRANSMISSION_ROWS",
    }

    selected_nodes = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if names & target_assigns:
                selected_nodes.append(node)

    module = ast.Module(body=selected_nodes, type_ignores=[])
    ast.fix_missing_locations(module)
    ns = {
        "math": math,
        "shape": shape,
        "box": box,
        "Polygon": Polygon,
        "MultiPolygon": MultiPolygon,
        "CONUS_BOUNDS": spatial_validation.CONUS_BOUNDS,
        "MAX_CUSTOM_POLYGON_VERTICES": spatial_validation.MAX_CUSTOM_POLYGON_VERTICES,
        "MAX_CUSTOM_POLYGON_AREA_DEG2": spatial_validation.MAX_CUSTOM_POLYGON_AREA_DEG2,
        "MAX_GEOJSON_TEXT_BYTES": spatial_validation.MAX_GEOJSON_TEXT_BYTES,
        "_validate_geojson_coordinates": spatial_validation._validate_geojson_coordinates,
        "validate_custom_polygon": spatial_validation.validate_custom_polygon,
    }
    exec(compile(module, str(APP_PATH), "exec"), ns)
    return ns


def _has_outer_limit(sql: str) -> bool:
    """Return True if the outer SELECT statement ends with a LIMIT clause."""
    cleaned = sql.strip().rstrip(";").strip()
    return bool(re.search(r"\bLIMIT\s+(?:%s|\d+)\s*$", cleaned, re.IGNORECASE))


class _FakeCursor:
    def __init__(self, dispatched, candidate_rows=None, charger_rows=None, trans_rows=None):
        self._dispatched = dispatched
        self._candidate_rows = candidate_rows
        self._charger_rows = charger_rows
        self._trans_rows = trans_rows
        self._rows = []
        self.description = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def execute(self, sql, params=None):
        self._dispatched.append((sql, params))
        if "FROM regional_candidates" in sql:
            self.description = [
                ("site_name",),
                ("source_lon",),
                ("source_lat",),
                ("nearest_charger",),
                ("target_lon",),
                ("target_lat",),
                ("dist_miles",),
                ("trans_dist_miles",),
            ]
            self._rows = (
                self._candidate_rows
                if self._candidate_rows is not None
                else [("Station A", -97.5, 30.3, "Hub A", -97.4, 30.2, 1.5, 0.8)]
            )
        elif "FROM ev_chargers" in sql:
            self.description = [
                ("station_name",),
                ("ports",),
                ("lon",),
                ("lat",),
            ]
            self._rows = (
                self._charger_rows
                if self._charger_rows is not None
                else [("Hub A", 4, -97.4, 30.2)]
            )
        elif "FROM transmission_lines" in sql:
            self.description = [("voltage",), ("geojson",)]
            self._rows = (
                self._trans_rows
                if self._trans_rows is not None
                else [
                    (
                        230,
                        json.dumps(
                            {"type": "LineString", "coordinates": [[-97.5, 30.3], [-97.4, 30.2]]}
                        ),
                    )
                ]
            )
        else:
            self.description = []
            self._rows = []

    def fetchall(self):
        return list(self._rows)

    def fetchmany(self, size=None):
        return list(self._rows[:size]) if size else list(self._rows)

    def close(self):
        pass


class _FakeConn:
    def __init__(self, dispatched, candidate_rows=None, charger_rows=None, trans_rows=None):
        self._dispatched = dispatched
        self._candidate_rows = candidate_rows
        self._charger_rows = charger_rows
        self._trans_rows = trans_rows
        self.closed = 0

    def cursor(self):
        return _FakeCursor(
            self._dispatched,
            candidate_rows=self._candidate_rows,
            charger_rows=self._charger_rows,
            trans_rows=self._trans_rows,
        )

    def rollback(self):
        pass

    def close(self):
        self.closed = 1


def _make_high_vertex_polygon(num_vertices=10001):
    """Build a valid circular polygon inside CONUS with num_vertices points."""
    cx, cy, r = -97.5, 30.3, 0.2
    ring = [
        [
            cx + r * math.cos(2 * math.pi * i / num_vertices),
            cy + r * math.sin(2 * math.pi * i / num_vertices),
        ]
        for i in range(num_vertices)
    ]
    ring.append(ring[0])
    return {"type": "Polygon", "coordinates": [ring]}


def _run_app_test(
    *,
    draw_geom=None,
    mode="Draw Custom Boundary (Manual Seam)",
    iso_key=None,
    candidate_rows=None,
    charger_rows=None,
    trans_rows=None,
):
    """Run national_grid_simulator.py via Streamlit AppTest with mocked DB, Folium, and EIA HTTP."""
    dispatched = []
    connect_calls = []

    def fake_connect(*args, **kwargs):
        connect_calls.append((args, kwargs))
        return _FakeConn(
            dispatched,
            candidate_rows=candidate_rows,
            charger_rows=charger_rows,
            trans_rows=trans_rows,
        )

    def fake_st_folium(*args, **kwargs):
        if draw_geom is not None:
            return {"last_active_drawing": {"type": "Feature", "geometry": draw_geom}}
        return {}

    class _FakeResp:
        def json(self):
            return {"response": {"data": []}}

    # Clear Streamlit cache_resource between runs so each test captures psycopg2.connect calls cleanly.
    import streamlit as st

    st.cache_resource.clear()

    with (
        patch("psycopg2.connect", side_effect=fake_connect),
        patch("streamlit_folium.st_folium", side_effect=fake_st_folium),
        patch("requests.get", return_value=_FakeResp()),
    ):
        at = AppTest.from_file(str(APP_PATH), default_timeout=20)
        at.secrets["DATABASE_URL"] = "postgresql://user:pass@localhost:5432/grid"
        at.secrets["EIA_API_KEY"] = "test-key"
        at.secrets["CARTO_API_KEY"] = "test-carto-key"
        at.run()

        if mode == "Draw Custom Boundary (Manual Seam)":
            # Clear queries from initial default-ISO run before switching to custom draw mode.
            dispatched.clear()
            at.sidebar.radio[0].set_value("Draw Custom Boundary (Manual Seam)").run()
        elif iso_key is not None:
            dispatched.clear()
            at.sidebar.selectbox[0].set_value(iso_key).run()

    return at, dispatched, connect_calls


def test_streamlit_config_max_message_size_bounded():
    config = tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    max_msg_size = config["server"]["maxMessageSize"]
    assert 10 <= max_msg_size <= 50, f"Expected maxMessageSize in [10, 50] MiB, got {max_msg_size}"


def test_streamlit_config_loads_via_streamlit_config_loader(monkeypatch):
    from streamlit import config as st_config

    parsed = tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    assert parsed["server"]["maxMessageSize"] == 25

    monkeypatch.chdir(REPO_ROOT)
    st_config.get_config_options(force_reparse=True)
    loaded_max_msg_size = st_config.get_option("server.maxMessageSize")
    assert loaded_max_msg_size == 25
    assert loaded_max_msg_size <= 50
    assert st_config.get_option("theme.base") == "dark"


def test_validate_custom_polygon_unit_cases():
    ns = _load_validation_namespace()
    validate = ns["validate_custom_polygon"]

    # Whole-world polygon -> rejected
    world_poly = {
        "type": "Polygon",
        "coordinates": [[[-180, -90], [180, -90], [180, 90], [-180, 90], [-180, -90]]],
    }
    geom, err = validate(world_poly)
    assert geom is None and err is not None

    # 10,001-vertex polygon -> rejected
    geom, err = validate(_make_high_vertex_polygon(10001))
    assert geom is None and "too many vertices" in err.lower()

    # Self-intersecting bowtie polygon inside CONUS -> rejected
    bowtie = {
        "type": "Polygon",
        "coordinates": [[[-98, 30], [-97, 31], [-98, 31], [-97, 30], [-98, 30]]],
    }
    geom, err = validate(bowtie)
    assert geom is None and "self-intersecting" in err.lower()

    # Non-polygon geometry -> rejected
    geom, err = validate({"type": "Point", "coordinates": [-97.5, 30.3]})
    assert geom is None and "polygon" in err.lower()

    # Empty polygon -> rejected
    geom, err = validate({"type": "Polygon", "coordinates": []})
    assert geom is None and err is not None

    # Non-finite coordinates -> rejected
    nan_poly = {
        "type": "Polygon",
        "coordinates": [[[-98, 30], [float("nan"), 30], [-97, 31], [-98, 30]]],
    }
    geom, err = validate(nan_poly)
    assert geom is None and "non-finite" in err.lower()

    # Oversized polygon inside CONUS bounds (area = 57 * 24 = 1368 deg^2 > 441 deg^2) -> rejected
    huge_conus = {
        "type": "Polygon",
        "coordinates": [[[-124, 25], [-67, 25], [-67, 49], [-124, 49], [-124, 25]]],
    }
    geom, err = validate(huge_conus)
    assert geom is None and "area" in err.lower()

    # Malformed inputs -> rejected
    assert validate(None)[0] is None
    assert validate("not a dict")[0] is None
    assert validate({"type": "Polygon", "coordinates": "bad"})[0] is None

    # Valid Polygon inside CONUS -> accepted
    valid_poly = {
        "type": "Polygon",
        "coordinates": [
            [[-98.0, 30.0], [-97.0, 30.0], [-97.0, 31.0], [-98.0, 31.0], [-98.0, 30.0]]
        ],
    }
    geom, err = validate(valid_poly)
    assert err is None and isinstance(geom, Polygon)

    # Valid MultiPolygon inside CONUS -> accepted
    valid_multi = {
        "type": "MultiPolygon",
        "coordinates": [
            [[[-98.0, 30.0], [-97.5, 30.0], [-97.5, 30.5], [-98.0, 30.5], [-98.0, 30.0]]],
            [[[-97.0, 30.0], [-96.5, 30.0], [-96.5, 30.5], [-97.0, 30.5], [-97.0, 30.0]]],
        ],
    }
    geom, err = validate(valid_multi)
    assert err is None and isinstance(geom, MultiPolygon)


def test_app_rejects_whole_world_polygon_before_querying():
    world_poly = {
        "type": "Polygon",
        "coordinates": [[[-180, -90], [180, -90], [180, 90], [-180, 90], [-180, -90]]],
    }
    at, dispatched, _ = _run_app_test(
        draw_geom=world_poly, mode="Draw Custom Boundary (Manual Seam)"
    )

    assert not at.exception
    assert len(dispatched) == 0, (
        f"Expected 0 queries for whole-world polygon, got {len(dispatched)}"
    )
    assert any("Invalid custom boundary" in w.value for w in at.warning)


def test_app_rejects_high_vertex_polygon_before_querying():
    high_vertex_poly = _make_high_vertex_polygon(10001)
    at, dispatched, _ = _run_app_test(
        draw_geom=high_vertex_poly, mode="Draw Custom Boundary (Manual Seam)"
    )

    assert not at.exception
    assert len(dispatched) == 0, (
        f"Expected 0 queries for 10001-vertex polygon, got {len(dispatched)}"
    )
    assert any("too many vertices" in w.value.lower() for w in at.warning)


def test_app_rejects_self_intersecting_polygon_before_querying():
    bowtie = {
        "type": "Polygon",
        "coordinates": [[[-98, 30], [-97, 31], [-98, 31], [-97, 30], [-98, 30]]],
    }
    at, dispatched, _ = _run_app_test(draw_geom=bowtie, mode="Draw Custom Boundary (Manual Seam)")

    assert not at.exception
    assert len(dispatched) == 0, (
        f"Expected 0 queries for self-intersecting polygon, got {len(dispatched)}"
    )
    assert any("self-intersecting" in w.value.lower() for w in at.warning)


def test_app_valid_custom_polygon_dispatches_bounded_queries_with_timeout():
    valid_poly = {
        "type": "Polygon",
        "coordinates": [
            [[-98.0, 30.0], [-97.0, 30.0], [-97.0, 31.0], [-98.0, 31.0], [-98.0, 30.0]]
        ],
    }
    at, dispatched, connect_calls = _run_app_test(
        draw_geom=valid_poly, mode="Draw Custom Boundary (Manual Seam)"
    )

    assert not at.exception
    assert len(dispatched) == 3, f"Expected 3 PostGIS queries, got {len(dispatched)}"
    for sql, params in dispatched:
        assert _has_outer_limit(sql), f"Query missing outer LIMIT clause:\n{sql}"
        assert params is not None and len(params) >= 2

    assert connect_calls, "Expected psycopg2.connect to be invoked"
    assert any(
        "statement_timeout=" in str(kwargs.get("options", "")) for _, kwargs in connect_calls
    ), f"Expected statement_timeout in psycopg2.connect options, got {connect_calls}"


def test_app_preset_miso_iso_works_with_bounded_queries():
    at, dispatched, connect_calls = _run_app_test(
        mode="Select Region / ISO (Instant Scope)",
        iso_key="MISO",
    )

    assert not at.exception
    assert len(dispatched) == 3
    for sql, _ in dispatched:
        assert _has_outer_limit(sql), f"Preset ISO query missing outer LIMIT clause:\n{sql}"
    assert not any("Invalid custom boundary" in w.value for w in at.warning)
    assert any(
        "statement_timeout=" in str(kwargs.get("options", "")) for _, kwargs in connect_calls
    )


def test_app_displays_truncation_warning_when_results_capped():
    ns = _load_validation_namespace()
    max_trans = ns["MAX_TRANSMISSION_ROWS"]
    line_json = json.dumps({"type": "LineString", "coordinates": [[-97.5, 30.3], [-97.4, 30.2]]})
    over_limit_trans = [(230, line_json)] * (max_trans + 1)

    valid_poly = {
        "type": "Polygon",
        "coordinates": [
            [[-98.0, 30.0], [-97.0, 30.0], [-97.0, 31.0], [-98.0, 31.0], [-98.0, 30.0]]
        ],
    }
    at, dispatched, _ = _run_app_test(
        draw_geom=valid_poly,
        mode="Draw Custom Boundary (Manual Seam)",
        trans_rows=over_limit_trans,
    )

    assert not at.exception
    assert len(dispatched) == 3
    assert any(
        "truncated" in w.value.lower() and "transmission lines" in w.value.lower()
        for w in at.warning
    )
