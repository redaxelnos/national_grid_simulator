import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import psycopg2
import psycopg2.extensions
import psycopg2.pool
import pytest
import streamlit as st
from psycopg2 import extensions as pg_extensions
from streamlit.testing.v1 import AppTest

import db_pool

APP_FILE = str(Path(__file__).resolve().parent.parent / "national_grid_simulator.py")


class AppFakeCursor:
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
            self._rows = [("Test Station", -79.5, 40.0, "Test Charger", -79.4, 40.1, 2.5, 1.2)]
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


class AppFakeConnection:
    def __init__(self, dsn=None, **kwargs):
        self.dsn = dsn
        self.connect_kwargs = kwargs
        self.autocommit = False
        self.closed = 0
        self.cursors_created = 0
        self.cursors_closed = 0
        self.queries_executed = 0
        self.rollbacks = 0
        self.fail_on_query_num = None
        self.fail_transmission_error = None
        self._cursors = []
        self.info = SimpleNamespace(transaction_status=psycopg2.extensions.TRANSACTION_STATUS_IDLE)

    def cursor(self):
        if self.closed:
            raise psycopg2.InterfaceError("connection already closed")
        self.cursors_created += 1
        cur = AppFakeCursor(self)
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
        conn = AppFakeConnection(*args, **kwargs)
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
        except (RuntimeError, psycopg2.Error, threading.BrokenBarrierError) as exc:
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
        conn = AppFakeConnection(*args, **kwargs)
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
        conn = AppFakeConnection(*args, **kwargs)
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
        conn = AppFakeConnection(*args, **kwargs)
        connections.append(conn)
        return conn

    with (
        patch.object(psycopg2, "connect", side_effect=fake_connect),
        patch.object(st, "secrets", {"DATABASE_URL": "postgresql://fake/db"}),
    ):
        # Simulate the idle connection in the pool being closed externally
        ns["get_db_pool"]()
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
        conn = AppFakeConnection(*args, **kwargs)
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
        conn = AppFakeConnection(*args, **kwargs)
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
    fake_response = SimpleNamespace(json=lambda: {"response": {"data": []}})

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
        conn = AppFakeConnection(*args, **kwargs)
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


class PoolFakeCursor:
    def __init__(self, conn, execute_handler=None):
        self.conn = conn
        self.execute_handler = execute_handler
        self.description = None
        self._rows = []
        self.closed = False
        self.entered = False
        self.exited = False

    def __enter__(self):
        self.entered = True
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.exited = True
        self.closed = True
        return False

    def execute(self, query, params=None):
        if self.conn.closed != 0:
            raise psycopg2.InterfaceError("connection already closed")
        self.conn.executed_queries.append(query)
        if query.strip().upper() == "SELECT 1":
            if self.conn.fail_health_check:
                self.conn.closed = 2
                raise psycopg2.OperationalError("server closed the connection unexpectedly")
            if not self.conn.autocommit:
                self.conn.status = pg_extensions.STATUS_IN_TRANSACTION
            self.description = [("?column?",)]
            self._rows = [(1,)]
            return

        if not self.conn.autocommit:
            self.conn.status = pg_extensions.STATUS_IN_TRANSACTION
        if self.execute_handler is not None:
            desc, rows = self.execute_handler(self.conn, query, params)
            self.description = desc
            self._rows = rows
        else:
            self.description = [("val",)]
            self._rows = [(1,)]

    def fetchall(self):
        return list(self._rows)


class PoolFakeConnection:
    def __init__(
        self,
        conn_id: int,
        execute_handler=None,
        closed: int = 0,
        fail_health_check: bool = False,
        fail_rollback: bool = False,
        autocommit: bool = True,
    ):
        self.conn_id = conn_id
        self.execute_handler = execute_handler
        self.closed = closed
        self.fail_health_check = fail_health_check
        self.fail_rollback = fail_rollback
        self.autocommit = autocommit
        self.status = pg_extensions.STATUS_READY
        self.info = SimpleNamespace(transaction_status=pg_extensions.TRANSACTION_STATUS_IDLE)
        self.rollback_calls = 0
        self.executed_queries: list[str] = []
        self.cursors: list[PoolFakeCursor] = []

    def cursor(self):
        cur = PoolFakeCursor(self, execute_handler=self.execute_handler)
        self.cursors.append(cur)
        return cur

    def rollback(self):
        self.rollback_calls += 1
        if self.fail_rollback:
            self.closed = 2
            raise psycopg2.OperationalError("rollback failed on broken socket")
        self.status = pg_extensions.STATUS_READY

    def close(self):
        self.closed = 1


class FakePool:
    def __init__(self, connections: list[PoolFakeConnection], maxconn: int = 12):
        self._lock = threading.Lock()
        self._available = list(connections)
        self._checked_out: set[int] = set()
        self.maxconn = maxconn
        self.putconn_calls: list[tuple[int, bool]] = []
        self.all_connections = list(connections)

    def getconn(self):
        with self._lock:
            if not self._available:
                raise RuntimeError("Pool exhausted in FakePool")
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


def test_create_connection_pool_uses_bounded_threaded_pool():
    created_conns: list[PoolFakeConnection] = []

    def fake_connect(*args, **kwargs):
        conn = PoolFakeConnection(len(created_conns) + 1, autocommit=False)
        created_conns.append(conn)
        return conn

    with patch("psycopg2.connect", side_effect=fake_connect) as mock_connect:
        pool = db_pool.create_connection_pool("postgresql://user:pass@localhost/db")
        assert isinstance(pool, db_pool.ThreadedConnectionPool)
        assert pool.minconn == db_pool.DB_POOL_MINCONN
        assert pool.maxconn == db_pool.DB_POOL_MAXCONN
        assert 1 <= db_pool.DB_POOL_MINCONN <= db_pool.DB_POOL_MAXCONN
        assert len(created_conns) == db_pool.DB_POOL_MINCONN
        assert all(conn.autocommit is True for conn in created_conns)
        mock_connect.assert_called_with(
            dsn="postgresql://user:pass@localhost/db",
            options=f"-c statement_timeout={db_pool.DB_STATEMENT_TIMEOUT_MS}",
        )

        # Verify replacement connections also get autocommit enabled
        first = pool.getconn()
        pool.putconn(first, close=True)
        replacement = pool.getconn()
        assert replacement is not first
        assert replacement.autocommit is True
        pool.putconn(replacement)
        pool.closeall()


def test_db_connection_checks_out_returns_and_closes_cursor():
    conn = PoolFakeConnection(1, autocommit=True)
    pool = FakePool([conn])

    df = db_pool.fetch_dataframe(pool, "SELECT 1 AS a", ("{}",))

    assert list(df.columns) == ["val"]
    assert len(df) == 1
    assert pool.checked_out_count == 0
    assert pool.putconn_calls == [(1, False)]
    assert conn.executed_queries == ["SELECT 1 AS a"]
    assert conn.rollback_calls == 0
    assert all(cur.entered and cur.exited and cur.closed for cur in conn.cursors)


def test_fetch_helpers_execute_single_round_trip_without_probe_or_rollback():
    """Regression test: healthy read queries must not run SELECT 1 or ROLLBACK."""
    line = json.dumps({"type": "LineString", "coordinates": [[-79.5, 40.0], [-79.6, 40.1]]})

    def handler(conn, query, params):
        if "TRANSMISSION" in query:
            return ([("voltage",), ("geojson",)], [(500, line)])
        return ([("val",)], [(42,)])

    conn = PoolFakeConnection(1, execute_handler=handler, autocommit=True)
    pool = FakePool([conn])

    df = db_pool.fetch_dataframe(pool, "SELECT val FROM candidates", ("{}",))
    assert list(df["val"]) == [42]
    assert conn.executed_queries == ["SELECT val FROM candidates"]
    assert conn.rollback_calls == 0

    trans_df = db_pool.fetch_transmission_dataframe(pool, "SELECT TRANSMISSION", ("{}",))
    assert len(trans_df) == 1
    assert conn.executed_queries == ["SELECT val FROM candidates", "SELECT TRANSMISSION"]
    assert "SELECT 1" not in [q.strip().upper() for q in conn.executed_queries]
    assert conn.rollback_calls == 0
    assert pool.putconn_calls == [(1, False), (1, False)]


def test_db_connection_rolls_back_and_returns_on_query_error_non_autocommit():
    def failing_handler(conn, query, params):
        raise psycopg2.DataError("invalid GeoJSON geometry")

    conn = PoolFakeConnection(1, execute_handler=failing_handler, autocommit=False)
    pool = FakePool([conn])

    with pytest.raises(psycopg2.DataError, match="invalid GeoJSON geometry"):
        db_pool.fetch_dataframe(pool, "SELECT bad", ("bad",))

    assert pool.checked_out_count == 0
    assert pool.putconn_calls == [(1, False)]
    assert conn.executed_queries == ["SELECT bad"]
    # Non-autocommit connection rolls back once on error (no pre-checkout rollback)
    assert conn.rollback_calls == 1
    assert conn.status == pg_extensions.STATUS_READY
    assert all(cur.closed for cur in conn.cursors)


def test_db_connection_rolls_back_non_autocommit_connection_left_in_transaction():
    conn = PoolFakeConnection(1, autocommit=False)
    pool = FakePool([conn])

    df = db_pool.fetch_dataframe(pool, "SELECT ok", ("{}",))

    assert len(df) == 1
    assert conn.executed_queries == ["SELECT ok"]
    assert conn.rollback_calls == 1
    assert conn.status == pg_extensions.STATUS_READY
    assert pool.putconn_calls == [(1, False)]


@pytest.mark.parametrize(
    "error_exc",
    [
        psycopg2.DataError("invalid GeoJSON geometry"),
        psycopg2.ProgrammingError("relation does not exist"),
    ],
)
def test_non_connection_errors_propagate_without_retry_or_rollback_in_autocommit(error_exc):
    attempts = 0

    def failing_handler(conn, query, params):
        nonlocal attempts
        attempts += 1
        raise error_exc

    conn = PoolFakeConnection(1, execute_handler=failing_handler, autocommit=True)
    pool = FakePool([conn])

    with pytest.raises(type(error_exc)):
        db_pool.fetch_dataframe(pool, "SELECT bad", ("bad",))

    assert attempts == 1
    assert conn.rollback_calls == 0
    assert pool.checked_out_count == 0
    assert pool.putconn_calls == [(1, False)]
    assert conn.closed == 0


def test_db_connection_discards_broken_connection_on_operational_error():
    def operational_failure(conn, query, params):
        raise psycopg2.OperationalError("connection terminated by server restart")

    conn1 = PoolFakeConnection(1, execute_handler=operational_failure, autocommit=True)
    conn2 = PoolFakeConnection(2, execute_handler=operational_failure, autocommit=True)
    pool = FakePool([conn1, conn2])

    with pytest.raises(psycopg2.OperationalError, match="server restart"):
        db_pool.fetch_dataframe(pool, "SELECT broken", ("{}",))

    assert pool.checked_out_count == 0
    assert pool.putconn_calls == [(1, True), (2, True)]
    assert conn1.closed != 0
    assert conn2.closed != 0


@pytest.mark.parametrize(
    "stale_error",
    [
        psycopg2.OperationalError("server closed the connection unexpectedly"),
        psycopg2.InterfaceError("connection already closed"),
    ],
)
def test_fetch_dataframe_retries_once_on_stale_connection_error(stale_error):
    def stale_handler(conn, query, params):
        raise stale_error

    def healthy_handler(conn, query, params):
        return ([("val",)], [(99,)])

    stale_conn = PoolFakeConnection(1, execute_handler=stale_handler, autocommit=True)
    healthy_conn = PoolFakeConnection(2, execute_handler=healthy_handler, autocommit=True)
    pool = FakePool([stale_conn, healthy_conn], maxconn=2)

    df = db_pool.fetch_dataframe(pool, "SELECT ok", ("{}",))

    assert list(df["val"]) == [99]
    assert stale_conn.closed != 0
    assert stale_conn.rollback_calls == 0
    assert healthy_conn.closed == 0
    assert healthy_conn.rollback_calls == 0
    assert pool.putconn_calls == [(1, True), (2, False)]
    assert pool.checked_out_count == 0


def test_fetch_transmission_dataframe_retries_once_on_stale_connection_error():
    line = json.dumps({"type": "LineString", "coordinates": [[-79.5, 40.0], [-79.6, 40.1]]})

    def stale_handler(conn, query, params):
        raise psycopg2.OperationalError("EOF detected on idle socket")

    def healthy_handler(conn, query, params):
        return ([("voltage",), ("geojson",)], [(230, line)])

    stale_conn = PoolFakeConnection(1, execute_handler=stale_handler, autocommit=True)
    healthy_conn = PoolFakeConnection(2, execute_handler=healthy_handler, autocommit=True)
    pool = FakePool([stale_conn, healthy_conn], maxconn=2)

    trans_df = db_pool.fetch_transmission_dataframe(pool, "SELECT TRANSMISSION", ("{}",))

    assert len(trans_df) == 1
    assert trans_df.iloc[0]["voltage"] == 230
    assert stale_conn.closed != 0
    assert healthy_conn.closed == 0
    assert pool.putconn_calls == [(1, True), (2, False)]
    assert pool.checked_out_count == 0


def test_db_connection_discards_connection_when_rollback_fails():
    def query_error(conn, query, params):
        conn.fail_rollback = True
        raise ValueError("unexpected error")

    conn = PoolFakeConnection(1, execute_handler=query_error, autocommit=False)
    pool = FakePool([conn])

    with pytest.raises(ValueError, match="unexpected error"):
        db_pool.fetch_dataframe(pool, "SELECT err", ("{}",))

    assert pool.checked_out_count == 0
    assert pool.putconn_calls == [(1, True)]


def test_db_connection_discards_closed_and_stale_connections_on_checkout():
    def stale_handler(conn, query, params):
        raise psycopg2.OperationalError("server closed the connection unexpectedly")

    closed_conn = PoolFakeConnection(1, closed=1, autocommit=True)
    stale_conn = PoolFakeConnection(2, execute_handler=stale_handler, autocommit=True)
    healthy_conn = PoolFakeConnection(3, autocommit=True)
    pool = FakePool([closed_conn, stale_conn, healthy_conn], maxconn=3)

    df = db_pool.fetch_dataframe(pool, "SELECT ok", ("{}",))

    assert len(df) == 1
    assert closed_conn.executed_queries == []
    assert stale_conn.executed_queries == ["SELECT ok"]
    assert healthy_conn.executed_queries == ["SELECT ok"]
    assert pool.putconn_calls == [
        (1, True),
        (2, True),
        (3, False),
    ]
    assert pool.checked_out_count == 0


def test_execute_regional_queries_runs_in_parallel_and_preserves_shapes():
    barrier = threading.Barrier(3, timeout=3.0)
    used_conn_ids = set()
    lock = threading.Lock()

    def handler(conn, query, params):
        with lock:
            used_conn_ids.add(conn.conn_id)
        # Prove all 3 queries execute simultaneously on separate connections
        barrier.wait()
        time.sleep(0.05)
        if "CANDIDATES" in query:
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
                [
                    ("Gas Station A", -79.5, 40.0, "Hub Target", -79.6, 40.1, 2.5, 0.8),
                    ("Gas Station B", -79.4, 40.2, "Hub Existing", -79.7, 40.2, 1.2, 1.5),
                ],
            )
        if "CHARGERS" in query:
            return (
                [("station_name",), ("ports",), ("lon",), ("lat",)],
                [("Hub Existing", 8, -79.7, 40.2)],
            )
        if "TRANSMISSION" in query:
            line = json.dumps({"type": "LineString", "coordinates": [[-79.5, 40.0], [-79.6, 40.1]]})
            multi = json.dumps(
                {
                    "type": "MultiLineString",
                    "coordinates": [
                        [[-79.1, 40.1], [-79.2, 40.2]],
                        [[-79.3, 40.3], [-79.4, 40.4]],
                    ],
                }
            )
            return (
                [("voltage",), ("geojson",)],
                [
                    (500, line),
                    (230, multi),
                    (115, line),
                ],
            )
        raise AssertionError(f"Unexpected query: {query}")

    conns = [PoolFakeConnection(i, execute_handler=handler) for i in range(1, 5)]
    pool = FakePool(conns, maxconn=4)

    df, chargers_df, trans_df = db_pool.execute_regional_queries(
        pool=pool,
        candidates_query="SELECT CANDIDATES",
        chargers_query="SELECT CHARGERS",
        transmission_query="SELECT TRANSMISSION",
        polygon_str='{"type": "Polygon", "coordinates": []}',
        show_transmission=True,
    )

    assert len(used_conn_ids) == 3
    assert pool.checked_out_count == 0
    assert all(all(c.closed for c in conn.cursors) for conn in conns)
    all_executed = [q for conn in conns for q in conn.executed_queries]
    assert len(all_executed) == 3
    assert "SELECT 1" not in [q.strip().upper() for q in all_executed]
    assert sum(conn.rollback_calls for conn in conns) == 0

    assert list(df.columns) == [
        "site_name",
        "source_lon",
        "source_lat",
        "nearest_charger",
        "target_lon",
        "target_lat",
        "dist_miles",
        "trans_dist_miles",
    ]
    assert len(df) == 2

    # Existing charger + 1 deduplicated target charger ("Hub Target")
    assert len(chargers_df) == 2
    assert set(chargers_df["station_name"]) == {"Hub Existing", "Hub Target"}
    merged_target = chargers_df[chargers_df["station_name"] == "Hub Target"].iloc[0]
    assert merged_target["ports"] == 4

    # 1 LineString (500kV) + 2 from MultiLineString (230kV) + 1 LineString (115kV) = 4 paths
    assert len(trans_df) == 4
    assert list(trans_df.columns) == ["path", "voltage", "color"]
    assert trans_df.iloc[0]["color"] == [255, 0, 128, 200]
    assert trans_df.iloc[1]["color"] == [255, 140, 0, 200]
    assert trans_df.iloc[3]["color"] == [0, 229, 255, 160]


def test_execute_regional_queries_skips_transmission_when_disabled():
    executed_queries = []
    lock = threading.Lock()

    def handler(conn, query, params):
        with lock:
            executed_queries.append(query)
        if "CANDIDATES" in query:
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
                [],
            )
        if "CHARGERS" in query:
            return ([("station_name",), ("ports",), ("lon",), ("lat",)], [])
        raise AssertionError("Transmission query should not run when show_transmission=False")

    pool = FakePool([PoolFakeConnection(i, execute_handler=handler) for i in range(1, 4)])

    df, chargers_df, trans_df = db_pool.execute_regional_queries(
        pool=pool,
        candidates_query="SELECT CANDIDATES",
        chargers_query="SELECT CHARGERS",
        transmission_query="SELECT TRANSMISSION",
        polygon_str="{}",
        show_transmission=False,
    )

    assert len(executed_queries) == 2
    assert df.empty
    assert chargers_df.empty
    assert trans_df.empty
    assert pool.checked_out_count == 0


def test_concurrent_sessions_isolate_failures_and_rollbacks():
    """A failing query in session A must never abort or roll back session B."""
    start_barrier = threading.Barrier(2, timeout=3.0)

    def handler(conn, query, params):
        polygon = params[0]
        if polygon == "INVALID_GEOM" and "CANDIDATES" in query:
            start_barrier.wait()
            raise psycopg2.DataError("invalid geometry")
        if polygon == "VALID_GEOM" and "CANDIDATES" in query:
            start_barrier.wait()
            time.sleep(0.05)
        if "CANDIDATES" in query:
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
                [("Valid Site", -79.5, 40.0, "Valid Hub", -79.6, 40.1, 1.0, 0.5)],
            )
        return ([("station_name",), ("ports",), ("lon",), ("lat",)], [])

    conns = [PoolFakeConnection(i, execute_handler=handler) for i in range(1, 7)]
    pool = FakePool(conns, maxconn=6)

    def run_session(poly):
        return db_pool.execute_regional_queries(
            pool=pool,
            candidates_query="SELECT CANDIDATES",
            chargers_query="SELECT CHARGERS",
            transmission_query="SELECT TRANSMISSION",
            polygon_str=poly,
            show_transmission=False,
        )

    with ThreadPoolExecutor(max_workers=2) as session_exec:
        f_bad = session_exec.submit(run_session, "INVALID_GEOM")
        f_good = session_exec.submit(run_session, "VALID_GEOM")

        with pytest.raises(psycopg2.DataError, match="invalid geometry"):
            f_bad.result()

        df_good, chargers_good, trans_good = f_good.result()

    assert len(df_good) == 1
    assert df_good.iloc[0]["site_name"] == "Valid Site"
    assert len(chargers_good) == 1
    assert trans_good.empty
    assert pool.checked_out_count == 0


def test_simulator_source_uses_pool_and_parallel_queries():
    source_path = Path(__file__).resolve().parent.parent / "national_grid_simulator.py"
    source = source_path.read_text(encoding="utf-8")

    assert "def get_db_pool():" in source
    assert "create_connection_pool(" in source
    assert "execute_regional_queries(" in source
    assert "from db_pool import (" in source
