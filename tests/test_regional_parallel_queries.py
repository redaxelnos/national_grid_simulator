import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import psycopg2
import pytest
import requests
import streamlit as st
from psycopg2 import extensions as pg_extensions

import db_pool
import national_grid_simulator as ngs


class MockCursor:
    def __init__(self, conn, execute_handler):
        self.conn = conn
        self.execute_handler = execute_handler
        self.description = None
        self._rows = []
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.closed = True
        return False

    def execute(self, query, params=None):
        if self.conn.closed != 0:
            raise psycopg2.InterfaceError("connection already closed")
        self.conn.executed.append((query, params))
        desc, rows = self.execute_handler(self.conn, query, params)
        self.description = desc
        self._rows = rows

    def fetchall(self):
        return list(self._rows)


class MockConnection:
    def __init__(self, conn_id: int, execute_handler, autocommit: bool = True):
        self.conn_id = conn_id
        self.execute_handler = execute_handler
        self.autocommit = autocommit
        self.closed = 0
        self.status = pg_extensions.STATUS_READY
        self.info = SimpleNamespace(transaction_status=pg_extensions.TRANSACTION_STATUS_IDLE)
        self.executed: list[tuple[str, object]] = []
        self.rollbacks = 0

    def cursor(self):
        return MockCursor(self, self.execute_handler)

    def rollback(self):
        self.rollbacks += 1
        self.status = pg_extensions.STATUS_READY

    def close(self):
        self.closed = 1


class MockPool:
    def __init__(self, connections: list[MockConnection], maxconn: int = 12):
        self._lock = threading.Lock()
        self._available = list(connections)
        self._checked_out: set[int] = set()
        self.maxconn = maxconn
        self.putconn_calls: list[tuple[int, bool]] = []
        self.all_connections = list(connections)

    def getconn(self):
        with self._lock:
            if not self._available:
                raise RuntimeError("MockPool exhausted")
            conn = self._available.pop(0)
            self._checked_out.add(conn.conn_id)
            return conn

    def putconn(self, conn, close: bool = False):
        with self._lock:
            self._checked_out.discard(conn.conn_id)
            self.putconn_calls.append((conn.conn_id, close))
            if close:
                conn.closed = 1
            else:
                self._available.append(conn)

    @property
    def checked_out_count(self) -> int:
        with self._lock:
            return len(self._checked_out)


@pytest.fixture(autouse=True)
def clear_caches():
    st.cache_data.clear()
    st.cache_resource.clear()
    ngs.reset_db_connection()
    yield
    st.cache_data.clear()
    st.cache_resource.clear()
    ngs.reset_db_connection()


def test_simulator_has_no_nullpool_or_sqlalchemy_engine():
    root = Path(__file__).resolve().parent.parent
    targets = [root / "national_grid_simulator.py", *sorted((root / "simulator").rglob("*.py"))]
    forbidden = (
        "NullPool",
        "get_sqlalchemy_engine",
        "create_engine",
        "_get_read_sql_connectable",
    )
    for path in targets:
        source = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in source, (
                f"Found forbidden symbol {token!r} in {path.relative_to(root)}"
            )

    data_access_source = (root / "simulator" / "data_access.py").read_text(encoding="utf-8")
    assert "execute_regional_queries(" in data_access_source

    entrypoint_source = (root / "national_grid_simulator.py").read_text(encoding="utf-8")
    assert "fetch_regional_dataset(" in entrypoint_source
    assert "fetch_iso_full_dataset(" not in entrypoint_source


def test_statement_timeout_propagates_to_pool_and_simulator():
    created: list[MockConnection] = []

    def fake_connect(*args, **kwargs):
        conn = MockConnection(
            len(created) + 1, execute_handler=lambda *a: ([], []), autocommit=False
        )
        created.append(conn)
        return conn

    with patch("psycopg2.connect", side_effect=fake_connect) as mock_connect:
        pool_default = db_pool.create_connection_pool("postgresql://user:pass@localhost/db")
        mock_connect.assert_called_with(
            dsn="postgresql://user:pass@localhost/db",
            options="-c statement_timeout=15000",
        )
        pool_default.closeall()

        pool_custom = db_pool.create_connection_pool(
            "postgresql://user:pass@localhost/db",
            statement_timeout_ms=7500,
        )
        mock_connect.assert_called_with(
            dsn="postgresql://user:pass@localhost/db",
            options="-c statement_timeout=7500",
        )
        pool_custom.closeall()

    with (
        patch.object(ngs, "_get_secret", return_value="postgresql://user:pass@localhost/db"),
        patch.object(ngs, "create_connection_pool", return_value="fake-pool") as mock_create_pool,
    ):
        assert ngs.get_db_pool() == "fake-pool"
        mock_create_pool.assert_called_once_with(
            "postgresql://user:pass@localhost/db",
            minconn=ngs.DB_POOL_MINCONN,
            maxconn=ngs.DB_POOL_MAXCONN,
            statement_timeout_ms=ngs.DB_STATEMENT_TIMEOUT_MS,
        )


def test_get_ev_chargers_columns_cached_across_region_loads_until_reset():
    schema_calls = 0
    lock = threading.Lock()

    def handler(conn, query, params):
        nonlocal schema_calls
        if "information_schema.columns" in query:
            with lock:
                schema_calls += 1
            return ([("column_name",)], [("station_name",), ("ports",), ("ev_network",), ("geom",)])
        if "FROM fuel_stations" in query:
            return (
                [
                    ("site_name",),
                    ("source_lon",),
                    ("source_lat",),
                    ("nearest_charger",),
                    ("target_lon",),
                    ("target_lat",),
                    ("dist_miles",),
                    ("trans_dist_miles",),
                ],
                [("Site A", -79.5, 40.0, "Hub A", -79.6, 40.1, 1.5, 0.7)],
            )
        if "FROM ev_chargers" in query:
            return (
                [("station_name",), ("ports",), ("ev_network",), ("lon",), ("lat",)],
                [("Hub A", 8, "Tesla", -79.6, 40.1)],
            )
        if "FROM transmission_lines" in query:
            line = json.dumps({"type": "LineString", "coordinates": [[-79.5, 40.0], [-79.6, 40.1]]})
            return ([("voltage",), ("geojson",)], [(500, line)])
        raise AssertionError(f"Unexpected query: {query}")

    pool = MockPool([MockConnection(i, handler) for i in range(1, 6)], maxconn=5)

    with patch.object(ngs, "get_db_pool", return_value=pool):
        ngs.fetch_regional_dataset('{"type":"Polygon","id":1}', show_transmission=True)
        ngs.fetch_regional_dataset('{"type":"Polygon","id":2}', show_transmission=True)
        assert schema_calls == 1

        ngs.reset_db_connection()
        ngs.fetch_regional_dataset('{"type":"Polygon","id":3}', show_transmission=True)
        assert schema_calls == 2

    assert pool.checked_out_count == 0


def test_census_tracts_fallback_returns_flag_without_failing_parallel_workers():
    barrier = threading.Barrier(3, timeout=3.0)
    concurrent_conn_ids: set[int] = set()
    lock = threading.Lock()

    def handler(conn, query, params):
        if "information_schema.columns" in query:
            return ([("column_name",)], [("station_name",), ("ports",), ("ev_network",)])
        if "census_tracts_eligibility" in query:
            with lock:
                concurrent_conn_ids.add(conn.conn_id)
            barrier.wait()
            raise psycopg2.ProgrammingError('relation "census_tracts_eligibility" does not exist')
        if "FROM fuel_stations" in query:
            return (
                [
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
                ],
                [
                    (
                        "Fallback Site",
                        -80.0,
                        40.0,
                        "Target Hub",
                        6,
                        "Electrify America",
                        -80.1,
                        40.1,
                        2.0,
                        1.0,
                    )
                ],
            )
        if "FROM ev_chargers" in query:
            with lock:
                concurrent_conn_ids.add(conn.conn_id)
            barrier.wait()
            return (
                [("station_name",), ("ports",), ("ev_network",), ("lon",), ("lat",)],
                [("Existing Hub", 4, "EVgo", -80.2, 40.2)],
            )
        if "FROM transmission_lines" in query:
            with lock:
                concurrent_conn_ids.add(conn.conn_id)
            barrier.wait()
            line = json.dumps({"type": "LineString", "coordinates": [[-80.0, 40.0], [-80.1, 40.1]]})
            return ([("voltage",), ("geojson",)], [(230, line)])
        raise AssertionError(f"Unexpected query: {query}")

    pool = MockPool([MockConnection(i, handler) for i in range(1, 6)], maxconn=5)

    with patch.object(ngs, "get_db_pool", return_value=pool):
        df, chargers_df, trans_df, tract_available, site_trunc, trans_trunc = (
            ngs.fetch_regional_dataset('{"type":"Polygon","fallback":true}', show_transmission=True)
        )

    assert len(concurrent_conn_ids) == 3
    assert tract_available is False
    assert site_trunc == []
    assert trans_trunc == []
    assert list(df["site_name"]) == ["Fallback Site"]
    assert set(chargers_df["station_name"]) == {"Existing Hub", "Target Hub"}
    target_row = chargers_df[chargers_df["station_name"] == "Target Hub"].iloc[0]
    assert target_row["ev_network"] == "Electrify America"
    assert target_row["ports"] == 6
    assert list(trans_df.columns) == ["path", "voltage", "color", "width"]
    assert trans_df.iloc[0]["width"] == 4.0
    assert pool.checked_out_count == 0


def test_row_cap_truncation_and_ev_network_and_width_preservation():
    observed_params: dict[str, tuple] = {}
    lock = threading.Lock()

    def handler(conn, query, params):
        if "information_schema.columns" in query:
            return ([("column_name",)], [("station_name",), ("ev_network",)])
        if "FROM fuel_stations" in query:
            with lock:
                observed_params["candidates"] = params
            return (
                [
                    ("site_name",),
                    ("source_lon",),
                    ("source_lat",),
                    ("nearest_charger",),
                    ("nearest_charger_network",),
                    ("target_lon",),
                    ("target_lat",),
                    ("dist_miles",),
                    ("trans_dist_miles",),
                ],
                [
                    ("Site 1", -79.1, 40.1, "Target 1", "Tesla", -79.2, 40.2, 1.0, 0.5),
                    ("Site 2", -79.3, 40.3, "Target 2", "ChargePoint", -79.4, 40.4, 2.0, 0.6),
                    (
                        "Site 3 Truncated",
                        -79.5,
                        40.5,
                        "Target 3 Dropped",
                        "EVgo",
                        -79.6,
                        40.6,
                        3.0,
                        0.7,
                    ),
                ],
            )
        if "FROM ev_chargers" in query:
            with lock:
                observed_params["chargers"] = params
            return (
                [("station_name",), ("ports",), ("ev_network",), ("lon",), ("lat",)],
                [
                    ("Existing 1", None, "EVgo", -79.7, 40.7),
                    ("Existing 2", None, "Tesla", -79.8, 40.8),
                    ("Existing 3 Truncated", None, "Blink", -79.9, 40.9),
                ],
            )
        if "FROM transmission_lines" in query:
            with lock:
                observed_params["transmission"] = params
            multi = json.dumps(
                {
                    "type": "MultiLineString",
                    "coordinates": [
                        [[-79.1, 40.1], [-79.2, 40.2]],
                        [[-79.3, 40.3], [-79.4, 40.4]],
                    ],
                }
            )
            line = json.dumps({"type": "LineString", "coordinates": [[-79.5, 40.5], [-79.6, 40.6]]})
            return ([("voltage",), ("geojson",)], [(500, multi), (115, line)])
        raise AssertionError(f"Unexpected query: {query}")

    pool = MockPool([MockConnection(i, handler) for i in range(1, 6)], maxconn=5)

    with patch.object(ngs, "get_db_pool", return_value=pool):
        df, chargers_df, trans_df, tract_available, site_trunc, trans_trunc = (
            ngs.fetch_regional_dataset(
                '{"type":"Polygon","caps":true}',
                candidate_cap=2,
                charger_cap=2,
                transmission_cap=1,
                show_transmission=True,
            )
        )

    assert observed_params["candidates"][1] == 3
    assert observed_params["chargers"][1] == 3
    assert observed_params["transmission"] == (
        '{"type":"Polygon","caps":true}',
        ngs.DEFAULT_TRANSMISSION_SIMPLIFY_TOLERANCE,
        2,
    )
    assert tract_available is True

    assert len(df) == 2
    assert list(df["site_name"]) == ["Site 1", "Site 2"]
    assert site_trunc == ["candidate sites (capped at 2)", "EV chargers (capped at 2)"]
    assert trans_trunc == ["transmission lines (capped at 1)"]

    # 2 kept existing chargers + 2 target chargers from kept candidates (truncated candidate 3 excluded)
    assert set(chargers_df["station_name"]) == {"Existing 1", "Existing 2", "Target 1", "Target 2"}
    assert "Target 3 Dropped" not in set(chargers_df["station_name"])
    assert "Existing 3 Truncated" not in set(chargers_df["station_name"])
    target_1 = chargers_df[chargers_df["station_name"] == "Target 1"].iloc[0]
    assert target_1["ev_network"] == "Tesla"
    assert pd.isna(target_1["ports"])

    # 1 kept MultiLineString row yields 2 paths with simulator color and width columns
    assert len(trans_df) == 2
    assert list(trans_df.columns) == ["path", "voltage", "color", "width"]
    assert trans_df.iloc[0]["color"] == ngs.get_voltage_color(500.0)
    assert trans_df.iloc[0]["width"] == 6.0


def test_parallel_execution_benchmark_speedup_over_sequential():
    query_delay_s = 0.15

    def delayed_handler(conn, query, params):
        if "information_schema.columns" in query:
            return ([("column_name",)], [("station_name",), ("ports",), ("ev_network",)])
        time.sleep(query_delay_s)
        if "FROM fuel_stations" in query:
            return (
                [
                    ("site_name",),
                    ("source_lon",),
                    ("source_lat",),
                    ("nearest_charger",),
                    ("target_lon",),
                    ("target_lat",),
                    ("dist_miles",),
                    ("trans_dist_miles",),
                ],
                [("Bench Site", -79.5, 40.0, "Bench Hub", -79.6, 40.1, 1.0, 0.5)],
            )
        if "FROM ev_chargers" in query:
            return (
                [("station_name",), ("ports",), ("ev_network",), ("lon",), ("lat",)],
                [("Bench Hub", 8, "Tesla", -79.6, 40.1)],
            )
        if "FROM transmission_lines" in query:
            line = json.dumps({"type": "LineString", "coordinates": [[-79.5, 40.0], [-79.6, 40.1]]})
            return ([("voltage",), ("geojson",)], [(500, line)])
        raise AssertionError(f"Unexpected query: {query}")

    seq_pool = MockPool([MockConnection(i, delayed_handler) for i in range(1, 5)], maxconn=4)
    t0 = time.perf_counter()
    db_pool.execute_regional_queries(
        pool=seq_pool,
        candidates_query="SELECT * FROM fuel_stations",
        chargers_query="SELECT * FROM ev_chargers",
        transmission_query="SELECT * FROM transmission_lines",
        polygon_str="{}",
        show_transmission=True,
        max_workers=1,
    )
    sequential_elapsed = time.perf_counter() - t0

    par_pool = MockPool([MockConnection(i, delayed_handler) for i in range(1, 5)], maxconn=4)
    with patch.object(ngs, "get_db_pool", return_value=par_pool):
        # Warm schema cache once before timing the regional load
        ngs.get_ev_chargers_columns()
        t1 = time.perf_counter()
        df, chargers_df, trans_df, _, _, _ = ngs.fetch_regional_dataset(
            '{"type":"Polygon","bench":true}',
            show_transmission=True,
        )
        parallel_elapsed = time.perf_counter() - t1

    assert len(df) == 1
    assert len(chargers_df) == 1
    assert len(trans_df) == 1
    assert sequential_elapsed >= query_delay_s * 2.8
    assert parallel_elapsed < sequential_elapsed * 0.65
    assert par_pool.checked_out_count == 0


def test_stale_connection_retry_on_parallel_regional_load():
    attempts = {"candidates": 0}
    lock = threading.Lock()

    def handler(conn, query, params):
        if "information_schema.columns" in query:
            return ([("column_name",)], [("station_name",), ("ports",), ("ev_network",)])
        if "FROM fuel_stations" in query:
            with lock:
                attempts["candidates"] += 1
                is_first = attempts["candidates"] == 1
            if is_first:
                conn.closed = 2
                raise psycopg2.OperationalError("server closed the connection unexpectedly")
            return (
                [
                    ("site_name",),
                    ("source_lon",),
                    ("source_lat",),
                    ("nearest_charger",),
                    ("target_lon",),
                    ("target_lat",),
                    ("dist_miles",),
                    ("trans_dist_miles",),
                ],
                [("Recovered Site", -79.5, 40.0, "Recovered Hub", -79.6, 40.1, 1.0, 0.5)],
            )
        if "FROM ev_chargers" in query:
            return (
                [("station_name",), ("ports",), ("ev_network",), ("lon",), ("lat",)],
                [("Recovered Hub", 4, "EVgo", -79.6, 40.1)],
            )
        if "FROM transmission_lines" in query:
            line = json.dumps({"type": "LineString", "coordinates": [[-79.5, 40.0], [-79.6, 40.1]]})
            return ([("voltage",), ("geojson",)], [(230, line)])
        raise AssertionError(f"Unexpected query: {query}")

    pool = MockPool([MockConnection(i, handler) for i in range(1, 7)], maxconn=6)

    with patch.object(ngs, "get_db_pool", return_value=pool):
        df, chargers_df, trans_df, tract_available, _, _ = ngs.fetch_regional_dataset(
            '{"type":"Polygon","stale":true}', show_transmission=True
        )

    assert attempts["candidates"] == 2
    assert tract_available is True
    assert list(df["site_name"]) == ["Recovered Site"]
    assert len(chargers_df) == 1
    assert len(trans_df) == 1
    assert pool.checked_out_count == 0
    assert any(closed for _, closed in pool.putconn_calls)


def test_apptest_toggle_transmission_reuses_cached_site_data():
    from streamlit.testing.v1 import AppTest

    counts = {"schema": 0, "candidates": 0, "chargers": 0, "transmission": 0}
    lock = threading.Lock()

    def handler(conn, query, params):
        if "information_schema.columns" in query:
            with lock:
                counts["schema"] += 1
            return ([("column_name",)], [("station_name",), ("ports",), ("ev_network",)])
        if "FROM fuel_stations" in query:
            with lock:
                counts["candidates"] += 1
            return (
                [
                    ("site_name",),
                    ("source_lon",),
                    ("source_lat",),
                    ("nearest_charger",),
                    ("target_lon",),
                    ("target_lat",),
                    ("dist_miles",),
                    ("trans_dist_miles",),
                ],
                [("Alpha Fuel", -79.5, 40.0, "Hub One", -79.4, 40.1, 2.5, 1.2)],
            )
        if "FROM ev_chargers" in query:
            with lock:
                counts["chargers"] += 1
            return (
                [("station_name",), ("ports",), ("ev_network",), ("lon",), ("lat",)],
                [("Hub One", 8, "Tesla", -79.4, 40.1)],
            )
        if "FROM transmission_lines" in query:
            with lock:
                counts["transmission"] += 1
            line = json.dumps({"type": "LineString", "coordinates": [[-80.0, 40.0], [-79.0, 40.5]]})
            return ([("voltage",), ("geojson",)], [(500, line)])
        raise AssertionError(f"Unexpected query: {query}")

    conns = [MockConnection(i, handler) for i in range(1, 10)]
    conn_idx = {"i": 0}

    def fake_connect(*args, **kwargs):
        with lock:
            conn = conns[conn_idx["i"] % len(conns)]
            conn_idx["i"] += 1
            return conn

    app_path = str(Path(__file__).resolve().parent.parent / "national_grid_simulator.py")
    with (
        patch("psycopg2.connect", side_effect=fake_connect),
        patch("streamlit_folium.st_folium", return_value=None),
        patch("requests.Session.get", side_effect=requests.RequestException("offline")),
    ):
        at = AppTest.from_file(app_path, default_timeout=30)
        at.secrets["DATABASE_URL"] = "postgresql://fake/db"
        at.secrets["EIA_API_KEY"] = "fake-key"
        at.run()

        assert not at.exception
        assert counts == {"schema": 1, "candidates": 1, "chargers": 1, "transmission": 1}

        # Toggle transmission visibility OFF in the sidebar — must not re-query site data
        trans_checkbox = next(cb for cb in at.sidebar.checkbox if "Transmission" in cb.label)
        trans_checkbox.set_value(False).run()
        assert not at.exception
        assert counts == {"schema": 1, "candidates": 1, "chargers": 1, "transmission": 1}

        # Toggle transmission visibility back ON — must reuse cached transmission paths
        trans_checkbox = next(cb for cb in at.sidebar.checkbox if "Transmission" in cb.label)
        trans_checkbox.set_value(True).run()
        assert not at.exception
        assert counts == {"schema": 1, "candidates": 1, "chargers": 1, "transmission": 1}


def test_render_app_dispatches_regional_queries_concurrently_without_sqlalchemy_engine():
    from streamlit.testing.v1 import AppTest

    barrier = threading.Barrier(3, timeout=3.0)
    concurrent_conn_ids: set[int] = set()
    lock = threading.Lock()

    def handler(conn, query, params):
        if "information_schema.columns" in query:
            return ([("column_name",)], [("station_name",), ("ports",), ("ev_network",)])
        if "FROM fuel_stations" in query:
            with lock:
                concurrent_conn_ids.add(conn.conn_id)
            barrier.wait()
            return (
                [
                    ("site_name",),
                    ("source_lon",),
                    ("source_lat",),
                    ("nearest_charger",),
                    ("target_lon",),
                    ("target_lat",),
                    ("dist_miles",),
                    ("trans_dist_miles",),
                ],
                [("Parallel Site", -79.5, 40.0, "Parallel Hub", -79.4, 40.1, 2.5, 1.2)],
            )
        if "FROM ev_chargers" in query:
            with lock:
                concurrent_conn_ids.add(conn.conn_id)
            barrier.wait()
            return (
                [("station_name",), ("ports",), ("ev_network",), ("lon",), ("lat",)],
                [("Parallel Hub", 8, "Tesla", -79.4, 40.1)],
            )
        if "FROM transmission_lines" in query:
            with lock:
                concurrent_conn_ids.add(conn.conn_id)
            barrier.wait()
            line = json.dumps({"type": "LineString", "coordinates": [[-80.0, 40.0], [-79.0, 40.5]]})
            return ([("voltage",), ("geojson",)], [(500, line)])
        raise AssertionError(f"Unexpected query: {query}")

    pool = MockPool([MockConnection(i, handler) for i in range(1, 7)], maxconn=6)

    def _run_app_entrypoint() -> None:
        import national_grid_simulator as app_mod

        app_mod.render_app()

    with (
        patch.object(ngs, "get_db_pool", return_value=pool),
        patch(
            "sqlalchemy.create_engine",
            side_effect=AssertionError("SQLAlchemy engine must not be created"),
        ) as mock_create_engine,
        patch("streamlit_folium.st_folium", return_value=None),
        patch("streamlit.pydeck_chart", return_value=None),
        patch("requests.Session.get", side_effect=requests.RequestException("offline")),
    ):
        at = AppTest.from_function(_run_app_entrypoint, default_timeout=30)
        at.secrets["DATABASE_URL"] = "postgresql://fake/db"
        at.secrets["EIA_API_KEY"] = "fake-key"
        at.run()

        assert not at.exception
        assert not at.error
        assert len(concurrent_conn_ids) == 3
        mock_create_engine.assert_not_called()
        assert pool.checked_out_count == 0


def test_custom_sites_and_iso_full_dataset_use_pooled_parallel_queries():
    custom_barrier = threading.Barrier(3, timeout=3.0)
    custom_conn_ids: set[int] = set()
    iso_barrier = threading.Barrier(2, timeout=3.0)
    iso_conn_ids: set[int] = set()
    lock = threading.Lock()

    def custom_handler(conn, query, params):
        if "information_schema.columns" in query:
            return ([("column_name",)], [("station_name",), ("ports",), ("ev_network",)])
        if "jsonb_to_recordset" in query:
            with lock:
                custom_conn_ids.add(conn.conn_id)
            custom_barrier.wait()
            return (
                [
                    ("site_name",),
                    ("source_lon",),
                    ("source_lat",),
                    ("nearest_charger",),
                    ("target_lon",),
                    ("target_lat",),
                    ("dist_miles",),
                    ("trans_dist_miles",),
                ],
                [("Custom Site", -82.99, 39.96, "Custom Hub", -82.95, 39.98, 1.8, 0.9)],
            )
        if "FROM ev_chargers" in query:
            with lock:
                custom_conn_ids.add(conn.conn_id)
            custom_barrier.wait()
            return (
                [("station_name",), ("ports",), ("ev_network",), ("lon",), ("lat",)],
                [("Custom Hub", 6, "EVgo", -82.95, 39.98)],
            )
        if "FROM transmission_lines" in query:
            with lock:
                custom_conn_ids.add(conn.conn_id)
            custom_barrier.wait()
            line = json.dumps({"type": "LineString", "coordinates": [[-83.0, 39.9], [-82.9, 40.0]]})
            return ([("voltage",), ("geojson",)], [(345, line)])
        raise AssertionError(f"Unexpected query: {query}")

    def iso_handler(conn, query, params):
        if "information_schema.columns" in query:
            return ([("column_name",)], [("station_name",), ("ports",), ("ev_network",)])
        if "FROM fuel_stations" in query:
            with lock:
                iso_conn_ids.add(conn.conn_id)
            iso_barrier.wait()
            return (
                [
                    ("site_name",),
                    ("source_lon",),
                    ("source_lat",),
                    ("nearest_charger",),
                    ("target_lon",),
                    ("target_lat",),
                    ("dist_miles",),
                    ("trans_dist_miles",),
                ],
                [("ISO Site", -79.5, 40.0, "ISO Hub", -79.4, 40.1, 1.5, 0.8)],
            )
        if "FROM ev_chargers" in query:
            with lock:
                iso_conn_ids.add(conn.conn_id)
            iso_barrier.wait()
            return (
                [("station_name",), ("ports",), ("ev_network",), ("lon",), ("lat",)],
                [("ISO Hub", 8, "Tesla", -79.4, 40.1)],
            )
        raise AssertionError(f"Unexpected query: {query}")

    custom_pool = MockPool([MockConnection(i, custom_handler) for i in range(1, 7)], maxconn=6)
    with (
        patch.object(ngs, "get_db_pool", return_value=custom_pool),
        patch(
            "sqlalchemy.create_engine",
            side_effect=AssertionError("SQLAlchemy engine must not be created"),
        ),
    ):
        points_json = json.dumps([{"site_name": "Custom Site", "lat": 39.96, "lon": -82.99}])
        df, chargers_df, trans_df, tract_ok, site_trunc, trans_trunc = (
            ngs.fetch_custom_sites_dataset(
                points_json,
                '{"type":"Polygon","custom":true}',
                show_transmission=True,
                transmission_cap=10,
                simplify_tolerance=0.002,
            )
        )
    assert len(custom_conn_ids) == 3
    assert tract_ok is True
    assert site_trunc == []
    assert trans_trunc == []
    assert len(df) == 1
    assert len(chargers_df) == 1
    assert len(trans_df) == 1
    assert custom_pool.checked_out_count == 0

    iso_pool = MockPool([MockConnection(i, iso_handler) for i in range(1, 6)], maxconn=5)
    with (
        patch.object(ngs, "get_db_pool", return_value=iso_pool),
        patch(
            "sqlalchemy.create_engine",
            side_effect=AssertionError("SQLAlchemy engine must not be created"),
        ),
    ):
        iso_df, iso_chargers, iso_tract_ok, iso_trunc = ngs.fetch_iso_full_dataset(
            '{"type":"Polygon","iso_parallel":true}'
        )
    assert len(iso_conn_ids) == 2
    assert iso_tract_ok is True
    assert iso_trunc == []
    assert len(iso_df) == 1
    assert len(iso_chargers) == 1
    assert iso_pool.checked_out_count == 0
