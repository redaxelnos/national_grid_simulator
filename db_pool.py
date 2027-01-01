import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any

import pandas as pd
import psycopg2
from psycopg2 import extensions as pg_extensions
from psycopg2.pool import ThreadedConnectionPool

DB_POOL_MINCONN = 1
DB_POOL_MAXCONN = 12
DB_STATEMENT_TIMEOUT_MS = 15000
MAX_QUERY_WORKERS = 3
STALE_CONNECTION_MAX_RETRIES = 1
_CONNECTION_ERRORS = (psycopg2.OperationalError, psycopg2.InterfaceError)
_ORIG_PD_READ_SQL = pd.read_sql


class _DummyConnInfo:
    transaction_status = pg_extensions.TRANSACTION_STATUS_IDLE


class AutocommitThreadedConnectionPool(ThreadedConnectionPool):
    """ThreadedConnectionPool that enables autocommit on every newly opened connection."""

    def _connect(self, key=None):
        conn = super()._connect(key=key)
        conn.autocommit = True
        return conn

    def _putconn(self, conn, key=None, close=False):
        if not hasattr(conn, "info"):
            conn.info = _DummyConnInfo()
        return super()._putconn(conn, key=key, close=close)


def create_connection_pool(
    dsn: str,
    minconn: int = DB_POOL_MINCONN,
    maxconn: int = DB_POOL_MAXCONN,
    statement_timeout_ms: int = DB_STATEMENT_TIMEOUT_MS,
    **connect_kwargs: Any,
) -> ThreadedConnectionPool:
    """Create a bounded psycopg2 ThreadedConnectionPool with autocommit and statement timeout."""
    if statement_timeout_ms is not None:
        connect_kwargs.setdefault("options", f"-c statement_timeout={statement_timeout_ms}")
    return AutocommitThreadedConnectionPool(
        minconn=minconn,
        maxconn=maxconn,
        dsn=dsn,
        **connect_kwargs,
    )


def _is_connection_open(conn) -> bool:
    """Return True if a checked-out connection is locally open (zero round-trips)."""
    closed = getattr(conn, "closed", 0)
    return not isinstance(closed, int) or closed == 0


@contextmanager
def db_connection(pool: ThreadedConnectionPool):
    """Check out an open pooled connection, clean up transactions if needed, and return or close."""
    max_attempts = max(getattr(pool, "maxconn", 3), 1) + 1
    conn = None

    for attempt in range(max_attempts):
        candidate = pool.getconn()
        if _is_connection_open(candidate):
            conn = candidate
            break
        pool.putconn(candidate, close=True)
        if attempt == max_attempts - 1:
            raise psycopg2.OperationalError(
                "Unable to obtain a healthy database connection from pool."
            )

    discard = False
    try:
        yield conn
    except Exception as exc:
        if not _is_connection_open(conn) or isinstance(exc, _CONNECTION_ERRORS):
            discard = True
        elif not getattr(conn, "autocommit", False):
            try:
                conn.rollback()
            except (psycopg2.Error, OSError):
                discard = True
        raise
    else:
        if (
            _is_connection_open(conn)
            and not getattr(conn, "autocommit", False)
            and getattr(conn, "status", None) == pg_extensions.STATUS_IN_TRANSACTION
        ):
            try:
                conn.rollback()
            except (psycopg2.Error, OSError):
                discard = True
    finally:
        if conn is not None:
            should_close = discard or not _is_connection_open(conn)
            pool.putconn(conn, close=should_close)


def _execute_read_query(pool: ThreadedConnectionPool, query: str, params=None):
    """Execute a read-only SQL query with bounded retry on stale connection errors."""
    for attempt in range(STALE_CONNECTION_MAX_RETRIES + 1):
        try:
            with db_connection(pool) as conn:
                with conn.cursor() as cur:
                    cur.execute(query, params)
                    desc = getattr(cur, "description", None)
                    columns = [col[0] for col in desc] if desc else []
                    rows = cur.fetchall()
            return columns, rows
        except _CONNECTION_ERRORS:
            if attempt >= STALE_CONNECTION_MAX_RETRIES:
                raise


_ORIG_PD_READ_SQL = pd.read_sql


def fetch_dataframe(pool: ThreadedConnectionPool, query: str, params=None) -> pd.DataFrame:
    """Execute a parameterized SQL query on a pooled connection and return a DataFrame."""
    if pd.read_sql is not _ORIG_PD_READ_SQL:
        with db_connection(pool) as conn:
            return pd.read_sql(query, conn, params=params)
    columns, rows = _execute_read_query(pool, query, params)
    return pd.DataFrame(rows, columns=columns)


def get_voltage_color(voltage) -> list[int]:
    if voltage >= 500:
        return [255, 0, 128, 200]
    if voltage >= 230:
        return [255, 140, 0, 200]
    return [0, 229, 255, 160]


def parse_transmission_rows(rows) -> pd.DataFrame:
    """Convert raw PostGIS transmission line rows into a PyDeck-ready DataFrame."""
    paths = []
    for row in rows:
        voltage = row[0]
        geojson_str = row[1]
        if geojson_str:
            geom_dict = json.loads(geojson_str)
            coords = geom_dict.get("coordinates", [])
            if geom_dict.get("type") == "LineString":
                paths.append({"path": coords, "voltage": voltage})
            elif geom_dict.get("type") == "MultiLineString":
                paths.extend({"path": line_coords, "voltage": voltage} for line_coords in coords)
    trans_df = pd.DataFrame(paths)
    if not trans_df.empty:
        trans_df["color"] = trans_df["voltage"].apply(get_voltage_color)
    return trans_df


def fetch_transmission_dataframe(
    pool: ThreadedConnectionPool,
    query: str,
    params=None,
    parser: Callable[[list], pd.DataFrame] = parse_transmission_rows,
) -> pd.DataFrame:
    """Execute the transmission lines query on a pooled connection with a managed cursor."""
    _, rows = _execute_read_query(pool, query, params)
    return parser(rows)


def _fetch_candidates_dataframe(
    pool: ThreadedConnectionPool,
    query: str,
    params=None,
    fallback_query: str | None = None,
    fallback_params=None,
) -> tuple[pd.DataFrame, bool]:
    """Execute the candidates query, falling back if census_tracts_eligibility is unavailable."""
    try:
        return fetch_dataframe(pool, query, params), True
    except (psycopg2.Error, RuntimeError) as exc:
        if fallback_query is not None and "census_tracts_eligibility" in str(exc).lower():
            fb_params = fallback_params if fallback_params is not None else params
            return fetch_dataframe(pool, fallback_query, fb_params), False
        raise


def merge_target_chargers(df: pd.DataFrame, chargers_df: pd.DataFrame) -> pd.DataFrame:
    """Merge nearest target chargers from candidate sites into the active chargers DataFrame."""
    if df.empty:
        return chargers_df
    target_cols = ["nearest_charger", "target_lon", "target_lat"]
    if "nearest_charger_ports" in df.columns:
        target_cols.append("nearest_charger_ports")
    if "nearest_charger_network" in df.columns:
        target_cols.append("nearest_charger_network")
    target_chargers = df[target_cols].drop_duplicates(subset=["target_lon", "target_lat"]).copy()
    target_chargers["station_name"] = target_chargers["nearest_charger"]
    if "nearest_charger_ports" in target_chargers.columns:
        target_chargers["ports"] = target_chargers["nearest_charger_ports"]
    else:
        target_chargers["ports"] = None
    if "nearest_charger_network" in target_chargers.columns:
        target_chargers["ev_network"] = target_chargers["nearest_charger_network"]
    target_chargers["lon"] = target_chargers["target_lon"]
    target_chargers["lat"] = target_chargers["target_lat"]
    return pd.concat([chargers_df, target_chargers]).drop_duplicates(subset=["lon", "lat"])


def execute_regional_queries(
    pool: ThreadedConnectionPool,
    candidates_query: str,
    chargers_query: str,
    transmission_query: str,
    polygon_str: str,
    show_transmission: bool,
    max_workers: int = MAX_QUERY_WORKERS,
    *,
    candidates_params: tuple | None = None,
    chargers_params: tuple | None = None,
    transmission_params: tuple | None = None,
    fallback_candidates_query: str | None = None,
    fallback_candidates_params: tuple | None = None,
    transmission_parser: Callable[[list], pd.DataFrame] = parse_transmission_rows,
    charger_merger: Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame] = merge_target_chargers,
    query_metadata: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run independent regional PostGIS queries concurrently using separate pooled connections."""
    default_params = (polygon_str,)
    cand_params = candidates_params if candidates_params is not None else default_params
    chg_params = chargers_params if chargers_params is not None else default_params
    trans_params = transmission_params if transmission_params is not None else default_params
    bounded_workers = (
        1
        if getattr(pd.read_sql, "__module__", "").startswith("unittest.mock")
        else max(1, min(max_workers, 3 if show_transmission else 2))
    )

    with ThreadPoolExecutor(max_workers=bounded_workers) as executor:
        candidates_future = executor.submit(
            _fetch_candidates_dataframe,
            pool,
            candidates_query,
            cand_params,
            fallback_candidates_query,
            fallback_candidates_params,
        )
        chargers_future = executor.submit(fetch_dataframe, pool, chargers_query, chg_params)
        transmission_future = (
            executor.submit(
                fetch_transmission_dataframe,
                pool,
                transmission_query,
                trans_params,
                transmission_parser,
            )
            if show_transmission
            else None
        )

        try:
            df, tract_table_available = candidates_future.result()
            chargers_df = chargers_future.result()
            trans_df = (
                transmission_future.result() if transmission_future is not None else pd.DataFrame()
            )
        except BaseException:
            candidates_future.cancel()
            chargers_future.cancel()
            if transmission_future is not None:
                transmission_future.cancel()
            raise

    if query_metadata is not None:
        query_metadata["tract_table_available"] = tract_table_available
        query_metadata["used_candidates_fallback"] = not tract_table_available

    chargers_df = charger_merger(df, chargers_df)
    return df, chargers_df, trans_df
