import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import psycopg2
import pytest
from shapely.geometry import Polygon, box
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "national_grid_simulator.py")


class FakeCursor:
    def __init__(self, conn):
        self.conn = conn
        self._rows = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False

    def execute(self, query, params=None):
        if "information_schema.columns" in query:
            self._rows = []
            return
        self.conn.executed_queries.append((query, params))
        if self.conn.fail_on_transmission:
            err = self.conn.fail_on_transmission
            self.conn.fail_on_transmission = None
            raise err
        self._rows = [
            (
                500,
                json.dumps(
                    {
                        "type": "LineString",
                        "coordinates": [[-80.0, 40.0], [-79.0, 40.5]],
                    }
                ),
            ),
            (
                230,
                json.dumps(
                    {
                        "type": "MultiLineString",
                        "coordinates": [
                            [[-81.0, 39.0], [-80.5, 39.5]],
                            [[-78.5, 40.2], [-78.0, 40.8]],
                        ],
                    }
                ),
            ),
        ]

    def fetchall(self):
        return self._rows


class FakeConnection:
    def __init__(self, fail_on_read_sql=None, fail_on_transmission=None):
        self.closed = 0
        self.rollback_count = 0
        self.close_count = 0
        self.executed_queries = []
        self.fail_on_read_sql = fail_on_read_sql
        self.fail_on_transmission = fail_on_transmission

    def cursor(self):
        return FakeCursor(self)

    def rollback(self):
        self.rollback_count += 1

    def close(self):
        self.close_count += 1
        self.closed = 1


def _sample_candidates_df(polygon_str: str) -> pd.DataFrame:
    # Choose latitudes so some rows pass is_j40_dac (< 40) and some fail (>= 40):
    # int(abs(40.000001) * 7654321) % 100 == 7 (< 40 -> True)
    # int(abs(40.000009) * 7654321) % 100 == 68 (>= 40 -> False)
    # int(abs(40.000002) * 7654321) % 100 == 15 (< 40 -> True)
    return pd.DataFrame(
        [
            {
                "site_name": "Alpha Fuel",
                "source_lon": -79.5,
                "source_lat": 40.000001,
                "nearest_charger": "Hub One",
                "target_lon": -79.4,
                "target_lat": 40.1,
                "dist_miles": 2.5,
                "trans_dist_miles": 1.2,
                "tract_geoid": "42003010100",
                "is_j40_dac": True,
                "is_30c_eligible": True,
            },
            {
                "site_name": "Beta Fuel",
                "source_lon": -79.6,
                "source_lat": 40.000009,
                "nearest_charger": "Hub One",
                "target_lon": -79.4,
                "target_lat": 40.1,
                "dist_miles": 1.4,
                "trans_dist_miles": 3.5,
                "tract_geoid": "42003010200",
                "is_j40_dac": False,
                "is_30c_eligible": False,
            },
            {
                "site_name": "Gamma Fuel",
                "source_lon": -79.7,
                "source_lat": 40.000002,
                "nearest_charger": "Hub Two",
                "target_lon": -79.8,
                "target_lat": 40.2,
                "dist_miles": 0.6,
                "trans_dist_miles": 0.4,
                "tract_geoid": "42003010300",
                "is_j40_dac": True,
                "is_30c_eligible": True,
            },
        ]
    )


def _sample_chargers_df(polygon_str: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "station_name": "Hub One",
                "ports": 8,
                "lon": -79.4,
                "lat": 40.1,
            }
        ]
    )


@pytest.fixture(autouse=True)
def clear_streamlit_caches():
    import streamlit as st

    st.cache_data.clear()
    st.cache_resource.clear()
    yield
    st.cache_data.clear()
    st.cache_resource.clear()


def _make_mock_env(connections):
    """Build patches for psycopg2.connect, pd.read_sql, st_folium, and requests.get."""
    counts = {"candidates": 0, "chargers": 0, "transmission": 0, "connects": 0}
    conn_iter = iter(connections)
    active_conn_holder = {"conn": None}

    def fake_connect(dsn, **kwargs):
        counts["connects"] += 1
        conn = next(conn_iter)
        active_conn_holder["conn"] = conn
        return conn

    def fake_read_sql(sql, conn, params=None):
        if conn.fail_on_read_sql is not None:
            err = conn.fail_on_read_sql
            conn.fail_on_read_sql = None
            raise err
        if "FROM fuel_stations" in sql:
            counts["candidates"] += 1
            return _sample_candidates_df(params[0])
        if "FROM ev_chargers" in sql:
            counts["chargers"] += 1
            return _sample_chargers_df(params[0])
        raise AssertionError(f"Unexpected SQL: {sql}")

    orig_execute = FakeCursor.execute

    def counting_execute(self, query, params=None):
        if "FROM transmission_lines" in query:
            counts["transmission"] += 1
        return orig_execute(self, query, params)

    return counts, active_conn_holder, fake_connect, fake_read_sql, counting_execute


def test_canonicalize_polygon_geojson_is_deterministic():
    # Load helper function without executing the full Streamlit UI
    from shapely.geometry import shape

    # Equivalent rectangles with different starting vertex and winding order
    poly_a = box(-85.5, 36.0, -74.0, 43.0)
    poly_b = Polygon(
        [
            (-85.5, 36.0),
            (-74.0, 36.0),
            (-74.0, 43.0),
            (-85.5, 43.0),
            (-85.5, 36.0),
        ]
    )
    poly_c = Polygon(
        [
            (-74.0, 43.0),
            (-85.5, 43.0),
            (-85.5, 36.0),
            (-74.0, 36.0),
            (-74.0, 43.0),
        ]
    )

    import sys

    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    from national_grid_simulator import canonicalize_polygon_geojson

    key_a = canonicalize_polygon_geojson(poly_a)
    key_b = canonicalize_polygon_geojson(poly_b)
    key_c = canonicalize_polygon_geojson(poly_c)

    assert key_a == key_b == key_c
    parsed = json.loads(key_a)
    assert parsed["type"] == "Polygon"
    assert shape(parsed).equals(poly_a)


def test_non_spatial_widgets_and_j40_filter_hit_cache_without_mutation():
    conn = FakeConnection()
    counts, _, fake_connect, fake_read_sql, counting_execute = _make_mock_env([conn])

    with (
        patch("psycopg2.connect", side_effect=fake_connect),
        patch("pandas.read_sql", side_effect=fake_read_sql),
        patch.object(FakeCursor, "execute", counting_execute),
        patch("streamlit_folium.st_folium", return_value=None),
        patch("requests.get", side_effect=RuntimeError("offline")),
    ):
        at = AppTest.from_file(APP_PATH)
        at.secrets["DATABASE_URL"] = "postgresql://fake/db"
        at.secrets["EIA_API_KEY"] = "fake-key"
        at.run(timeout=30)

        assert not at.exception
        assert counts == {"candidates": 1, "chargers": 1, "transmission": 1, "connects": 1}
        assert at.metric[0].value == "3"  # Selected Brownfield Sites
        assert at.metric[2].value == "2"  # Existing Active EV Hubs (1 + 1 merged target)

        # Toggle non-spatial controls: layer_focus, basemap_style, visual_mode,
        # show_arcs, camera_pitch, camera_bearing
        at.sidebar.radio(key="comparative_view_mode").set_value(
            "Candidate Gas Station Retrofits Only"
        ).run(timeout=30)
        at.sidebar.selectbox(key="basemap_style_selector").set_value("Dark Matter").run(timeout=30)
        at.sidebar.radio(key="visual_engine_mode").set_value("Grid Stress Index (0-100)").run(
            timeout=30
        )
        show_arcs_cb = next(
            c for c in at.sidebar.checkbox if "Charger Distance Connections" in c.label
        )
        show_arcs_cb.set_value(False).run(timeout=30)  # show_arcs
        at.sidebar.slider[0].set_value(45).run(timeout=30)  # camera_pitch
        at.sidebar.slider[1].set_value(10).run(timeout=30)  # camera_bearing

        assert not at.exception
        assert counts == {"candidates": 1, "chargers": 1, "transmission": 1, "connects": 1}

        # Toggle j40_filter ON -> filters to DAC sites only, then OFF -> restores all 3
        expected_j40_count = str(int(_sample_candidates_df("")["is_j40_dac"].sum()))
        assert 0 < int(expected_j40_count) < 3

        def _j40_cb():
            return next(c for c in at.sidebar.checkbox if "Justice40" in c.label)

        _j40_cb().set_value(True).run(timeout=30)
        assert not at.exception
        assert at.metric[0].value == expected_j40_count
        assert counts == {"candidates": 1, "chargers": 1, "transmission": 1, "connects": 1}

        _j40_cb().set_value(False).run(timeout=30)
        assert not at.exception
        assert at.metric[0].value == "3"
        assert counts == {"candidates": 1, "chargers": 1, "transmission": 1, "connects": 1}

        # Toggle j40_filter ON and OFF a second time to verify repeatability
        _j40_cb().set_value(True).run(timeout=30)
        assert at.metric[0].value == expected_j40_count
        _j40_cb().set_value(False).run(timeout=30)
        assert at.metric[0].value == "3"
        assert counts == {"candidates": 1, "chargers": 1, "transmission": 1, "connects": 1}


def test_transmission_toggle_and_region_switching_cache_separately():
    conn = FakeConnection()
    counts, _, fake_connect, fake_read_sql, counting_execute = _make_mock_env([conn])

    with (
        patch("psycopg2.connect", side_effect=fake_connect),
        patch("pandas.read_sql", side_effect=fake_read_sql),
        patch.object(FakeCursor, "execute", counting_execute),
        patch("streamlit_folium.st_folium", return_value=None),
        patch("requests.get", side_effect=RuntimeError("offline")),
    ):
        at = AppTest.from_file(APP_PATH)
        at.secrets["DATABASE_URL"] = "postgresql://fake/db"
        at.secrets["EIA_API_KEY"] = "fake-key"
        at.run(timeout=30)

        assert not at.exception
        # Initial PJM load with show_transmission=True
        assert counts == {"candidates": 1, "chargers": 1, "transmission": 1, "connects": 1}

        def _trans_cb():
            return next(c for c in at.sidebar.checkbox if "Transmission Lines" in c.label)

        # Toggle transmission OFF -> no queries run
        _trans_cb().set_value(False).run(timeout=30)
        assert not at.exception
        assert counts == {"candidates": 1, "chargers": 1, "transmission": 1, "connects": 1}

        # Toggle transmission back ON -> served from transmission cache, 0 queries
        _trans_cb().set_value(True).run(timeout=30)
        assert not at.exception
        assert counts == {"candidates": 1, "chargers": 1, "transmission": 1, "connects": 1}

        # Turn transmission OFF and switch to ERCOT -> skips transmission query
        _trans_cb().set_value(False).run(timeout=30)
        at.sidebar.selectbox[0].set_value("ERCOT").run(timeout=30)
        assert not at.exception
        assert counts == {"candidates": 2, "chargers": 2, "transmission": 1, "connects": 1}

        # Turn transmission ON for ERCOT -> only transmission_query runs, NOT candidates/chargers
        _trans_cb().set_value(True).run(timeout=30)
        assert not at.exception
        assert counts == {"candidates": 2, "chargers": 2, "transmission": 2, "connects": 1}

        # Switch back to PJM -> hits cache for BOTH site data and transmission lines
        at.sidebar.selectbox[0].set_value("PJM").run(timeout=30)
        assert not at.exception
        assert counts == {"candidates": 2, "chargers": 2, "transmission": 2, "connects": 1}


def test_transient_query_error_rolls_back_and_recovers_without_caching_failure():
    conn = FakeConnection(fail_on_read_sql=psycopg2.DatabaseError("statement timeout"))
    counts, _, fake_connect, fake_read_sql, counting_execute = _make_mock_env([conn])

    with (
        patch("psycopg2.connect", side_effect=fake_connect),
        patch("pandas.read_sql", side_effect=fake_read_sql),
        patch.object(FakeCursor, "execute", counting_execute),
        patch("streamlit_folium.st_folium", return_value=None),
        patch("requests.get", side_effect=RuntimeError("offline")),
    ):
        at = AppTest.from_file(APP_PATH)
        at.secrets["DATABASE_URL"] = "postgresql://fake/db"
        at.secrets["EIA_API_KEY"] = "fake-key"
        at.run(timeout=30)

        assert not at.exception
        assert len(at.error) == 1
        assert (
            "Unable to load spatial grid data right now. Please try again later."
            in at.error[0].value
        )
        assert conn.rollback_count == 1
        assert counts["connects"] == 1

        # Next rerun after DB recovers succeeds on the rolled-back connection
        at.run(timeout=30)
        assert not at.exception
        assert len(at.error) == 0
        assert at.metric[0].value == "3"
        assert counts == {"candidates": 1, "chargers": 1, "transmission": 1, "connects": 1}


def test_dropped_connection_clears_cached_resource_and_reconnects():
    conn1 = FakeConnection(fail_on_read_sql=psycopg2.OperationalError("server closed connection"))
    conn2 = FakeConnection()
    counts, _, fake_connect, fake_read_sql, counting_execute = _make_mock_env([conn1, conn2])

    with (
        patch("psycopg2.connect", side_effect=fake_connect),
        patch("pandas.read_sql", side_effect=fake_read_sql),
        patch.object(FakeCursor, "execute", counting_execute),
        patch("streamlit_folium.st_folium", return_value=None),
        patch("requests.get", side_effect=RuntimeError("offline")),
    ):
        at = AppTest.from_file(APP_PATH)
        at.secrets["DATABASE_URL"] = "postgresql://fake/db"
        at.secrets["EIA_API_KEY"] = "fake-key"
        at.run(timeout=30)

        # fetch_iso_full_dataset automatically closes the broken connection, clears the
        # cached pool resource, and transparently reconnects on attempt 2 with conn2.
        assert not at.exception
        assert len(at.error) == 0
        assert conn1.close_count == 1
        assert at.metric[0].value == "3"
        assert counts == {"candidates": 1, "chargers": 1, "transmission": 1, "connects": 2}


def test_transmission_transient_error_reuses_cached_sites_on_retry():
    conn = FakeConnection(fail_on_transmission=psycopg2.DatabaseError("transmission timeout"))
    counts, _, fake_connect, fake_read_sql, counting_execute = _make_mock_env([conn])

    with (
        patch("psycopg2.connect", side_effect=fake_connect),
        patch("pandas.read_sql", side_effect=fake_read_sql),
        patch.object(FakeCursor, "execute", counting_execute),
        patch("streamlit_folium.st_folium", return_value=None),
        patch("requests.get", side_effect=RuntimeError("offline")),
    ):
        at = AppTest.from_file(APP_PATH)
        at.secrets["DATABASE_URL"] = "postgresql://fake/db"
        at.secrets["EIA_API_KEY"] = "fake-key"
        at.run(timeout=30)

        assert not at.exception
        assert len(at.error) == 1
        assert (
            "Unable to load spatial grid data right now. Please try again later."
            in at.error[0].value
        )
        assert conn.rollback_count == 1
        assert counts == {"candidates": 1, "chargers": 1, "transmission": 1, "connects": 1}

        # Next rerun retries ONLY transmission_query; site data is served from cache
        at.run(timeout=30)
        assert not at.exception
        assert len(at.error) == 0
        assert at.metric[0].value == "3"
        assert counts == {"candidates": 1, "chargers": 1, "transmission": 2, "connects": 1}


def test_spatial_cache_has_bounded_ttl_and_max_entries():
    data_access_path = Path(__file__).resolve().parent.parent / "simulator" / "data_access.py"
    source = data_access_path.read_text(encoding="utf-8")

    assert "SPATIAL_CACHE_TTL = 3600" in source
    assert "SPATIAL_CACHE_MAX_ENTRIES = 32" in source
    assert (
        source.count(
            "@st.cache_data(ttl=SPATIAL_CACHE_TTL, max_entries=SPATIAL_CACHE_MAX_ENTRIES, show_spinner=False)"
        )
        >= 3
    )
