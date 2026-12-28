import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import pandas as pd
import psycopg2
from psycopg2 import extensions as pg_extensions
from psycopg2.pool import ThreadedConnectionPool

DB_POOL_MINCONN = 1
DB_POOL_MAXCONN = 12
MAX_QUERY_WORKERS = 3


def create_connection_pool(
    dsn: str,
    minconn: int = DB_POOL_MINCONN,
    maxconn: int = DB_POOL_MAXCONN,
) -> ThreadedConnectionPool:
    """Create a bounded psycopg2 ThreadedConnectionPool for concurrent sessions."""
    return ThreadedConnectionPool(minconn=minconn, maxconn=maxconn, dsn=dsn)


def _is_connection_healthy(conn) -> bool:
    """Validate that a checked-out connection is open and responsive."""
    if getattr(conn, "closed", 0) != 0:
        return False
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
        if (
            not getattr(conn, "autocommit", False)
            and getattr(conn, "status", None) == pg_extensions.STATUS_IN_TRANSACTION
        ):
            conn.rollback()
        return getattr(conn, "closed", 0) == 0
    except (psycopg2.Error, OSError, AttributeError):
        return False


@contextmanager
def db_connection(pool: ThreadedConnectionPool):
    """Check out a healthy pooled connection, roll back on error, and always return or close it."""
    max_attempts = max(getattr(pool, "maxconn", 3), 1) + 1
    conn = None

    for attempt in range(max_attempts):
        candidate = pool.getconn()
        if _is_connection_healthy(candidate):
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
        if getattr(conn, "closed", 0) != 0 or isinstance(
            exc, (psycopg2.OperationalError, psycopg2.InterfaceError)
        ):
            discard = True
        else:
            try:
                conn.rollback()
            except (psycopg2.Error, OSError):
                discard = True
        raise
    else:
        if (
            getattr(conn, "closed", 0) == 0
            and not getattr(conn, "autocommit", False)
            and getattr(conn, "status", None) == pg_extensions.STATUS_IN_TRANSACTION
        ):
            try:
                conn.rollback()
            except (psycopg2.Error, OSError):
                discard = True
    finally:
        if conn is not None:
            should_close = discard or getattr(conn, "closed", 0) != 0
            pool.putconn(conn, close=should_close)


def fetch_dataframe(pool: ThreadedConnectionPool, query: str, params=None) -> pd.DataFrame:
    """Execute a parameterized SQL query on a pooled connection and return a DataFrame."""
    with db_connection(pool) as conn:
        with conn.cursor() as cur:
            cur.execute(query, params)
            columns = [desc[0] for desc in cur.description] if cur.description else []
            rows = cur.fetchall()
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
    pool: ThreadedConnectionPool, query: str, params=None
) -> pd.DataFrame:
    """Execute the transmission lines query on a pooled connection with a managed cursor."""
    with db_connection(pool) as conn:
        with conn.cursor() as cur:
            cur.execute(query, params)
            rows = cur.fetchall()
    return parse_transmission_rows(rows)


def merge_target_chargers(df: pd.DataFrame, chargers_df: pd.DataFrame) -> pd.DataFrame:
    """Merge nearest target chargers from candidate sites into the active chargers DataFrame."""
    if df.empty:
        return chargers_df
    target_cols = ["nearest_charger", "target_lon", "target_lat"]
    if "nearest_charger_ports" in df.columns:
        target_cols.append("nearest_charger_ports")
    target_chargers = df[target_cols].drop_duplicates(subset=["target_lon", "target_lat"]).copy()
    target_chargers["station_name"] = target_chargers["nearest_charger"]
    if "nearest_charger_ports" in target_chargers.columns:
        target_chargers["ports"] = target_chargers["nearest_charger_ports"]
    else:
        target_chargers["ports"] = 4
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
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run independent regional PostGIS queries concurrently using separate pooled connections."""
    params = (polygon_str,)
    bounded_workers = min(max_workers, 3 if show_transmission else 2)

    with ThreadPoolExecutor(max_workers=bounded_workers) as executor:
        candidates_future = executor.submit(fetch_dataframe, pool, candidates_query, params)
        chargers_future = executor.submit(fetch_dataframe, pool, chargers_query, params)
        transmission_future = (
            executor.submit(fetch_transmission_dataframe, pool, transmission_query, params)
            if show_transmission
            else None
        )

        df = candidates_future.result()
        chargers_df = chargers_future.result()
        trans_df = (
            transmission_future.result() if transmission_future is not None else pd.DataFrame()
        )

    chargers_df = merge_target_chargers(df, chargers_df)
    return df, chargers_df, trans_df
