import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

APP_FILE = str(Path(__file__).resolve().parent.parent / "national_grid_simulator.py")
GENERIC_ERROR_MESSAGE = "Unable to load spatial grid data right now. Please try again later."


@pytest.fixture(autouse=True)
def clear_streamlit_caches():
    st.cache_resource.clear()
    st.cache_data.clear()
    yield
    st.cache_resource.clear()
    st.cache_data.clear()


def test_connection_failure_sanitizes_ui_error_and_logs_server_side(caplog):
    inert_dsn = "postgresql://inert_user@127.0.0.1:1/inert_db?connect_timeout=1"

    with caplog.at_level(logging.ERROR):
        at = AppTest.from_file(APP_FILE, default_timeout=20)
        at.secrets["DATABASE_URL"] = inert_dsn
        at.run()

    assert not at.exception, f"Unexpected uncaught app exception: {at.exception}"

    errors = [e.value for e in at.error]
    assert errors, "Expected a user-facing st.error message"
    assert GENERIC_ERROR_MESSAGE in errors
    assert all(
        "127.0.0.1" not in msg
        and "port 1" not in msg
        and "inert_user" not in msg
        and "inert_db" not in msg
        and "Connection refused" not in msg
        for msg in errors
    )

    matching_records = [
        r for r in caplog.records if "Database query failed" in r.getMessage() and r.exc_info
    ]
    assert matching_records, "Expected server-side logger.exception('Database query failed') record"


def test_query_failure_rolls_back_sanitizes_ui_error_and_logs_server_side(caplog):
    fake_conn = MagicMock()
    sensitive_error = RuntimeError(
        'relation "internal_grid_secrets" does not exist at host 10.42.0.99:5432'
    )

    with (
        caplog.at_level(logging.ERROR),
        patch("psycopg2.connect", return_value=fake_conn),
        patch("pandas.read_sql", side_effect=sensitive_error),
    ):
        at = AppTest.from_file(APP_FILE, default_timeout=20)
        at.secrets["DATABASE_URL"] = "postgresql://user:pass@10.42.0.99:5432/prod_grid"
        at.run()

    assert not at.exception, f"Unexpected uncaught app exception: {at.exception}"
    assert fake_conn.autocommit is True
    fake_conn.close.assert_not_called()

    errors = [e.value for e in at.error]
    assert errors == [GENERIC_ERROR_MESSAGE]
    assert all(
        "internal_grid_secrets" not in msg and "10.42.0.99" not in msg and "5432" not in msg
        for msg in errors
    )

    matching_records = [
        r for r in caplog.records if "Database query failed" in r.getMessage() and r.exc_info
    ]
    assert matching_records, "Expected server-side logger.exception('Database query failed') record"
