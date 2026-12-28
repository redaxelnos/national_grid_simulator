import ast
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time
from unittest.mock import patch

import pandas as pd
import psycopg2
from psycopg2 import extensions as pg_extensions
import pytest

import db_pool


class FakeCursor:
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
        if query.strip().upper() == "SELECT 1":
            if self.conn.fail_health_check:
                self.conn.closed = 2
                raise psycopg2.OperationalError("server closed the connection unexpectedly")
            self.conn.status = pg_extensions.STATUS_IN_TRANSACTION
            self.description = [("?column?",)]
            self._rows = [(1,)]
            return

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


class FakeConnection:
    def __init__(
        self,
        conn_id: int,
        execute_handler=None,
        closed: int = 0,
        fail_health_check: bool = False,
        fail_rollback: bool = False,
    ):
        self.conn_id = conn_id
        self.execute_handler = execute_handler
        self.closed = closed
        self.fail_health_check = fail_health_check
        self.fail_rollback = fail_rollback
        self.autocommit = False
        self.status = pg_extensions.STATUS_READY
        self.rollback_calls = 0
        self.cursors: list[FakeCursor] = []

    def cursor(self):
        cur = FakeCursor(self, execute_handler=self.execute_handler)
        self.cursors.append(cur)
        return cur

    def rollback(self):
        self.rollback_calls += 1
        if self.fail_rollback:
            self.closed = 2
            raise psycopg2.OperationalError("rollback failed on broken socket")
        self.status = pg_extensions.STATUS_READY


class FakePool:
    def __init__(self, connections: list[FakeConnection], maxconn: int = 12):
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
    with patch("db_pool.ThreadedConnectionPool") as mock_pool_cls:
        pool = db_pool.create_connection_pool("postgresql://user:pass@localhost/db")
        mock_pool_cls.assert_called_once_with(
            minconn=db_pool.DB_POOL_MINCONN,
            maxconn=db_pool.DB_POOL_MAXCONN,
            dsn="postgresql://user:pass@localhost/db",
        )
        assert pool is mock_pool_cls.return_value
        assert 1 <= db_pool.DB_POOL_MINCONN <= db_pool.DB_POOL_MAXCONN


def test_db_connection_checks_out_returns_and_closes_cursor():
    conn = FakeConnection(1)
    pool = FakePool([conn])

    df = db_pool.fetch_dataframe(pool, "SELECT 1 AS a", ("{}",))

    assert list(df.columns) == ["val"]
    assert len(df) == 1
    assert pool.checked_out_count == 0
    assert pool.putconn_calls == [(1, False)]
    assert all(cur.entered and cur.exited and cur.closed for cur in conn.cursors)


def test_db_connection_rolls_back_and_returns_on_query_error():
    def failing_handler(conn, query, params):
        raise psycopg2.DataError("invalid GeoJSON geometry")

    conn = FakeConnection(1, execute_handler=failing_handler)
    pool = FakePool([conn])

    with pytest.raises(psycopg2.DataError, match="invalid GeoJSON geometry"):
        db_pool.fetch_dataframe(pool, "SELECT bad", ("bad",))

    assert pool.checked_out_count == 0
    assert pool.putconn_calls == [(1, False)]
    # Health check rollback + error rollback
    assert conn.rollback_calls == 2
    assert conn.status == pg_extensions.STATUS_READY
    assert all(cur.closed for cur in conn.cursors)


def test_db_connection_discards_broken_connection_on_operational_error():
    def operational_failure(conn, query, params):
        raise psycopg2.OperationalError("connection terminated by server restart")

    conn = FakeConnection(1, execute_handler=operational_failure)
    pool = FakePool([conn])

    with pytest.raises(psycopg2.OperationalError, match="server restart"):
        db_pool.fetch_dataframe(pool, "SELECT broken", ("{}",))

    assert pool.checked_out_count == 0
    assert pool.putconn_calls == [(1, True)]
    assert conn.closed != 0


def test_db_connection_discards_connection_when_rollback_fails():
    def query_error(conn, query, params):
        conn.fail_rollback = True
        raise ValueError("unexpected error")

    conn = FakeConnection(1, execute_handler=query_error)
    pool = FakePool([conn])

    with pytest.raises(ValueError, match="unexpected error"):
        db_pool.fetch_dataframe(pool, "SELECT err", ("{}",))

    assert pool.checked_out_count == 0
    assert pool.putconn_calls == [(1, True)]


def test_db_connection_discards_closed_and_stale_connections_on_checkout():
    closed_conn = FakeConnection(1, closed=1)
    stale_conn = FakeConnection(2, fail_health_check=True)
    healthy_conn = FakeConnection(3)
    pool = FakePool([closed_conn, stale_conn, healthy_conn], maxconn=3)

    df = db_pool.fetch_dataframe(pool, "SELECT ok", ("{}",))

    assert len(df) == 1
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

    conns = [FakeConnection(i, execute_handler=handler) for i in range(1, 5)]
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

    pool = FakePool([FakeConnection(i, execute_handler=handler) for i in range(1, 4)])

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

    conns = [FakeConnection(i, execute_handler=handler) for i in range(1, 7)]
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


def test_simulator_source_uses_pool_and_no_global_connection():
    source_path = Path(__file__).resolve().parent.parent / "national_grid_simulator.py"
    source = source_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    func_names = {
        node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
    }
    assert "get_db_pool" in func_names
    assert "get_db_connection" not in func_names
    assert "psycopg2.connect" not in source
    assert "conn.rollback()" not in source
    assert "pd.read_sql" not in source
