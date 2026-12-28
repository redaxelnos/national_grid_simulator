import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import psycopg2
import psycopg2.extensions
import psycopg2.pool
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

APP_FILE = str(Path(__file__).resolve().parent.parent / "national_grid_simulator.py")


class FakeCursor:
    def __init__(self, conn):
        self.conn = conn
        self.closed = False
        self._rows = []
        self.description = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def execute(self, query, params=None):
        if self.closed:
            raise psycopg2.InterfaceError("cursor already closed")
        if self.conn.closed:
            raise psycopg2.InterfaceError("connection already closed")

        self.conn.queries_executed += 1
        if (
            self.conn.fail_on_query_num is not None
            and self.conn.queries_executed >= self.conn.fail_on_query_num
        ):
            self.conn.closed = 2
            raise psycopg2.OperationalError("server closed the connection unexpectedly")

        if "FROM fuel_stations" in query:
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
            self._rows = [
                ("Test Station", -79.5, 40.0, "Test Charger", -79.4, 40.1, 2.5, 1.2)
            ]
        elif "FROM ev_chargers" in query:
            self.description = [
                ("station_name",),
                ("ports",),
                ("lon",),
                ("lat",),
            ]
            self._rows = [("Test Charger", 4, -79.4, 40.1)]
        elif "FROM transmission_lines" in query:
            if self.conn.fail_transmission_error is not None:
                raise self.conn.fail_transmission_error
            self.description = [("voltage",), ("geojson",)]
            self._rows = [
                (
                    500,
                    json.dumps(
                        {
                            "type": "LineString",
                            "coordinates": [[-79.6, 40.0], [-79.4, 40.1]],
                        }
                    ),
                )
            ]
        else:
            self.description = []
            self._rows = []

    def fetchall(self):
        if self.closed:
            raise psycopg2.InterfaceError("cursor already closed")
        return list(self._rows)

    def close(self):
        if not self.closed:
            self.closed = True
            self.conn.cursors_closed += 1


class FakeConnection:
    def __init__(self, dsn=None):
        self.dsn = dsn
        self.closed = 0
        self.cursors_created = 0
        self.cursors_closed = 0
        self.queries_executed = 0
        self.rollbacks = 0
        self.fail_on_query_num = None
        self.fail_transmission_error = None
        self._cursors = []
        self.info = SimpleNamespace(
            transaction_status=psycopg2.extensions.TRANSACTION_STATUS_IDLE
        )

    def cursor(self):
        if self.closed:
            raise psycopg2.InterfaceError("connection already closed")
        self.cursors_created += 1
        cur = FakeCursor(self)
        self._cursors.append(cur)
        return cur

    def rollback(self):
        if self.closed:
            raise psycopg2.InterfaceError("connection already closed")
        self.rollbacks += 1

    def close(self):
        self.closed = 1
        for cur in self._cursors:
            cur.close()


@pytest.fixture(autouse=True)
def clear_streamlit_caches():
    st.cache_resource.clear()
    st.cache_data.clear()
    yield
    st.cache_resource.clear()
    st.cache_data.clear()


def _load_pool_helpers():
    """Extract pool helpers from national_grid_simulator.py without running the Streamlit UI."""
    source = Path(APP_FILE).read_text(encoding="utf-8")
    # Execute only imports and the database pool section before ISO_FOOTPRINTS
    marker = "# Comprehensive National Balancing Authority Footprints"
    prefix = source.split(marker)[0]
    # Replace top-level st.set_page_config / st.markdown / st.title calls with no-ops
    ns = {"__name__": "test_ns"}
    with (
        patch.object(st, "set_page_config"),
        patch.object(st, "markdown"),
        patch.object(st, "title"),
    ):
        exec(compile(prefix, APP_FILE, "exec"), ns)
    return ns


def test_concurrent_sessions_receive_distinct_connections():
    ns = _load_pool_helpers()
    connections = []
    lock = threading.Lock()

    def fake_connect(*args, **kwargs):
        conn = FakeConnection(*args, **kwargs)
        with lock:
            connections.append(conn)
        return conn

    num_workers = 4
    barrier = threading.Barrier(num_workers)
    checked_out_ids = []
    errors = []

    def worker():
        try:
            with ns["get_db_connection"]() as conn:
                with lock:
                    checked_out_ids.append(id(conn))
                # Hold all connections simultaneously to prove isolation
                barrier.wait(timeout=5)
        except Exception as exc:
            with lock:
                errors.append(exc)

    with (
        patch.object(psycopg2, "connect", side_effect=fake_connect),
        patch.object(st, "secrets", {"DATABASE_URL": "postgresql://fake/db"}),
    ):
        threads = [threading.Thread(target=worker) for _ in range(num_workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

    assert not errors
    assert len(checked_out_ids) == num_workers
    assert len(set(checked_out_ids)) == num_workers
    assert len(connections) >= num_workers


def test_broken_connection_evicted_on_operational_and_wrapped_errors():
    ns = _load_pool_helpers()
    connections = []

    def fake_connect(*args, **kwargs):
        conn = FakeConnection(*args, **kwargs)
        connections.append(conn)
        return conn

    with (
        patch.object(psycopg2, "connect", side_effect=fake_connect),
        patch.object(st, "secrets", {"DATABASE_URL": "postgresql://fake/db"}),
    ):
        # 1. Direct OperationalError evicts the connection
        with pytest.raises(psycopg2.OperationalError):
            with ns["get_db_connection"]() as conn1:
                raise psycopg2.OperationalError("connection reset by peer")
        assert conn1.closed != 0

        # 2. Next checkout gets a brand new open connection
        with ns["get_db_connection"]() as conn2:
            assert conn2 is not conn1
            assert conn2.closed == 0

        # 3. pandas.errors.DatabaseError wrapping OperationalError also evicts
        with pytest.raises(pd.errors.DatabaseError):
            with ns["get_db_connection"]() as conn3:
                try:
                    raise psycopg2.OperationalError("server terminated connection")
                except psycopg2.OperationalError as cause:
                    raise pd.errors.DatabaseError("Execution failed") from cause
        assert conn3.closed != 0

        # 4. Subsequent checkout recovers cleanly on a fresh connection
        with ns["get_db_connection"]() as conn4:
            assert conn4 is not conn3
            assert conn4.closed == 0


def test_non_connection_error_rolls_back_and_reuses_connection():
    ns = _load_pool_helpers()
    connections = []

    def fake_connect(*args, **kwargs):
        conn = FakeConnection(*args, **kwargs)
        connections.append(conn)
        return conn

    with (
        patch.object(psycopg2, "connect", side_effect=fake_connect),
        patch.object(st, "secrets", {"DATABASE_URL": "postgresql://fake/db"}),
    ):
        with pytest.raises(psycopg2.ProgrammingError):
            with ns["get_db_connection"]() as conn1:
                raise psycopg2.ProgrammingError("syntax error")

        assert conn1.rollbacks == 1
        assert conn1.closed == 0

        # Healthy rolled-back connection is reused from pool
        with ns["get_db_connection"]() as conn2:
            assert conn2 is conn1
            assert conn2.closed == 0


def test_stale_closed_connection_in_pool_is_discarded_on_checkout():
    ns = _load_pool_helpers()
    connections = []

    def fake_connect(*args, **kwargs):
        conn = FakeConnection(*args, **kwargs)
        connections.append(conn)
        return conn

    with (
        patch.object(psycopg2, "connect", side_effect=fake_connect),
        patch.object(st, "secrets", {"DATABASE_URL": "postgresql://fake/db"}),
    ):
        # Simulate the idle connection in the pool being closed externally
        pool = ns["get_db_pool"]()
        stale_conn = connections[0]
        stale_conn.closed = 2

        with ns["get_db_connection"]() as fresh_conn:
            assert fresh_conn is not stale_conn
            assert fresh_conn.closed == 0
            assert len(connections) == 2


def test_pool_exhaustion_raises_pool_error_cleanly():
    ns = _load_pool_helpers()
    connections = []

    def fake_connect(*args, **kwargs):
        conn = FakeConnection(*args, **kwargs)
        connections.append(conn)
        return conn

    with (
        patch.object(psycopg2, "connect", side_effect=fake_connect),
        patch.object(st, "secrets", {"DATABASE_URL": "postgresql://fake/db"}),
    ):
        pool = ns["get_db_pool"]()
        held = [pool.getconn() for _ in range(ns["DB_POOL_MAXCONN"])]
        try:
            with pytest.raises(psycopg2.pool.PoolError):
                with ns["get_db_connection"]():
                    pass
        finally:
            for c in held:
                pool.putconn(c)


def test_apptest_sessions_cursor_cleanup_and_disconnect_recovery():
    connections = []

    def fake_connect(*args, **kwargs):
        conn = FakeConnection(*args, **kwargs)
        connections.append(conn)
        return conn

    fake_response = SimpleNamespace(
        json=lambda: {
            "response": {
                "data": [
                    {"type": "D", "value": 850.0},
                    {"type": "DF", "value": 1000.0},
                ]
            }
        }
    )

    with (
        patch.object(psycopg2, "connect", side_effect=fake_connect),
        patch("requests.get", return_value=fake_response),
        patch("streamlit_folium.st_folium", return_value=None),
        patch.object(
            st,
            "secrets",
            {
                "DATABASE_URL": "postgresql://fake/db",
                "EIA_API_KEY": "fake-eia-key",
                "CARTO_API_KEY": "fake-carto-key",
            },
        ),
    ):
        # Session 1 & 2: verify pooled connections work and every cursor closes
        at1 = AppTest.from_file(APP_FILE, default_timeout=30)
        at1.run()
        assert not at1.exception
        assert not at1.error

        at2 = AppTest.from_file(APP_FILE, default_timeout=30)
        at2.run()
        assert not at2.exception
        assert not at2.error
        assert sum(c.cursors_created - c.cursors_closed for c in connections) == 0

        # Session 3: simulate server disconnect on active connection
        connections[-1].fail_on_query_num = connections[-1].queries_executed + 1
        at3 = AppTest.from_file(APP_FILE, default_timeout=30)
        at3.run()
        assert not at3.exception
        assert any("Database Query Error" in e.value for e in at3.error)
        assert sum(c.cursors_created - c.cursors_closed for c in connections) == 0

        # Session 4: subsequent user session must recover without "already closed"
        at4 = AppTest.from_file(APP_FILE, default_timeout=30)
        at4.run()
        assert not at4.exception
        assert not any("already closed" in e.value for e in at4.error)
        assert not at4.error
        assert len(connections) >= 2
        assert sum(c.cursors_created - c.cursors_closed for c in connections) == 0


def test_apptest_handles_pool_error_without_unbound_local_error():
    fake_response = SimpleNamespace(
        json=lambda: {"response": {"data": []}}
    )

    class ExhaustedPool:
        def getconn(self):
            raise psycopg2.pool.PoolError("connection pool exhausted")

        def putconn(self, conn, close=False):
            pass

    with (
        patch.object(
            psycopg2.pool,
            "ThreadedConnectionPool",
            return_value=ExhaustedPool(),
        ),
        patch("requests.get", return_value=fake_response),
        patch("streamlit_folium.st_folium", return_value=None),
        patch.object(
            st,
            "secrets",
            {
                "DATABASE_URL": "postgresql://fake/db",
                "EIA_API_KEY": "fake-eia-key",
                "CARTO_API_KEY": "fake-carto-key",
            },
        ),
    ):
        at = AppTest.from_file(APP_FILE, default_timeout=30)
        at.run()
        assert not at.exception
        assert any("pool is currently exhausted" in e.value for e in at.error)


def test_apptest_transmission_cursor_closes_on_query_failure():
    connections = []

    def fake_connect(*args, **kwargs):
        conn = FakeConnection(*args, **kwargs)
        conn.fail_transmission_error = psycopg2.ProgrammingError("invalid geometry")
        connections.append(conn)
        return conn

    fake_response = SimpleNamespace(json=lambda: {"response": {"data": []}})

    with (
        patch.object(psycopg2, "connect", side_effect=fake_connect),
        patch("requests.get", return_value=fake_response),
        patch("streamlit_folium.st_folium", return_value=None),
        patch.object(
            st,
            "secrets",
            {
                "DATABASE_URL": "postgresql://fake/db",
                "EIA_API_KEY": "fake-eia-key",
                "CARTO_API_KEY": "fake-carto-key",
            },
        ),
    ):
        at = AppTest.from_file(APP_FILE, default_timeout=30)
        at.run()
        assert not at.exception
        assert any("Database Query Error" in e.value for e in at.error)
        # Connection stays open (healthy) and rolled back, and transmission cursor was closed
        assert len(connections) == 1
        assert connections[0].closed == 0
        assert connections[0].rollbacks == 1
        assert connections[0].cursors_created == connections[0].cursors_closed
