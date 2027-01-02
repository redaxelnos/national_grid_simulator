"""Unit tests for consolidated EIA commercial rate parser, fetcher, and numeric helpers."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

from grid_domain import federal_benchmarks as fb
from scripts import refresh_federal_benchmarks as rfb

DUMMY_SECRET = "SUPER_SECRET_EIA_KEY_98765"


def _make_response(
    url: str,
    status_code: int,
    *,
    text: str = "",
    content: bytes | None = None,
) -> requests.Response:
    resp = requests.Response()
    resp.status_code = status_code
    resp.url = url
    resp._content = content if content is not None else text.encode("utf-8")
    resp.reason = "OK" if status_code < 400 else "Error"
    return resp


def _build_epm_table_56a_html(period_label: str = "November 2026") -> str:
    """Build a valid 51-state/DC EIA Electric Power Monthly Table 5.6.A HTML page."""
    rows_html = [
        "<tr><th>Census Division and State</th><th>Res Cur</th><th>Res Prior</th>"
        "<th>Com Cur</th><th>Com Prior</th></tr>"
    ]
    for idx, (state_name, _abbr) in enumerate(sorted(fb._STATE_NAME_TO_ABBR.items())):
        display_name = (
            "District of Columbia" if state_name == "district of columbia" else state_name.title()
        )
        cents = 11.50 + (idx % 7) * 0.25
        rows_html.append(
            f"<tr><td>{display_name}</td><td>15.00</td><td>14.50</td>"
            f"<td>{cents:.2f}</td><td>{cents - 0.10:.2f}</td></tr>"
        )
    return (
        f"<html><body><h1>Table 5.6.A. Average Price of Electricity to Ultimate Customers "
        f"({period_label})</h1><table>{''.join(rows_html)}</table></body></html>"
    )


# ---------------------------------------------------------------------------
# 1. Numeric helpers (_safe_float, _safe_int) & canonical delegation
# ---------------------------------------------------------------------------
def test_safe_float_and_safe_int_reject_booleans_and_handle_defaults() -> None:
    for mod in (fb, rfb):
        assert mod._safe_float(True) is None
        assert mod._safe_float(False) is None
        assert mod._safe_float(True, -1.0) == -1.0
        assert mod._safe_float(None) is None
        assert mod._safe_float(float("nan")) is None
        assert mod._safe_float(float("inf")) is None
        assert mod._safe_float("not-a-number", 3.5) == 3.5
        assert mod._safe_float("12.34") == pytest.approx(12.34)

        assert mod._safe_int(True) == 0
        assert mod._safe_int(False) == 0
        assert mod._safe_int(True, -9) == -9
        assert mod._safe_int("14.6") == 15
        assert mod._safe_int(None, 7) == 7

    # Confirm scripts/refresh_federal_benchmarks.py delegates to grid_domain/federal_benchmarks.py
    expected_path = Path(fb.__file__).resolve()
    assert Path(rfb._safe_float.__code__.co_filename).resolve() == expected_path
    assert Path(rfb._safe_int.__code__.co_filename).resolve() == expected_path
    assert Path(rfb._clean_api_key.__code__.co_filename).resolve() == expected_path
    assert (
        Path(rfb.fetch_all_state_commercial_rates.__code__.co_filename).resolve() == expected_path
    )


# ---------------------------------------------------------------------------
# 2. Secret prefix cleaning (_clean_api_key)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, ""),
        ("", ""),
        ("   ", ""),
        ("abc123", "abc123"),
        ('  "abc123"  ', "abc123"),
        (" 'abc123' ", "abc123"),
        ("EIA_API_KEY=abc123", "abc123"),
        ("EIA_API_KEY = 'abc123'", "abc123"),
        ('BLS_API_KEY = "xyz_789"', "xyz_789"),
        ("lowercase_key=keep_me", "lowercase_key=keep_me"),
        ("abc==def", "abc==def"),
    ],
)
def test_clean_api_key_strips_prefixes_quotes_and_whitespace(
    raw: str | None, expected: str
) -> None:
    assert fb._clean_api_key(raw) == expected
    assert rfb._clean_api_key(raw) == expected


# ---------------------------------------------------------------------------
# 3. EIA Table 5.6.A HTML parsing (_parse_eia_epm_table_56a_html)
# ---------------------------------------------------------------------------
def test_parse_eia_epm_table_56a_html_extracts_period_and_state_rows() -> None:
    html = """
    <html>
      <body>
        <h2>Table 5.6.A — October 2026</h2>
        <table>
          <tr><th>State</th><th>Res Cur</th><th>Res Prior</th><th>Com Cur</th></tr>
          <tr><td>California*</td><td>30.10</td><td>29.50</td><td>24.75</td></tr>
          <tr><td>California</td><td>99.99</td><td>99.99</td><td>99.99</td></tr>
          <tr><td>District of Columbia</td><td>16.20</td><td>15.90</td><td>17.40</td></tr>
          <tr><td>New   York</td><td>22.00</td><td>21.00</td><td>1,018.50</td></tr>
          <tr><td>Texas</td><td>14.00</td><td>13.80</td><td>0.00</td></tr>
          <tr><td>Florida</td><td>14.00</td><td>13.80</td><td>--</td></tr>
          <tr><td>Short Row</td><td>1.0</td></tr>
        </table>
      </body>
    </html>
    """
    states, period = fb._parse_eia_epm_table_56a_html(html)

    assert period == "2026-10"
    assert set(states.keys()) == {"CA", "DC", "NY"}
    # Duplicate state row keeps first valid entry
    assert states["CA"]["price_cents_kwh"] == 24.75
    assert states["CA"]["price_usd_kwh"] == 0.2475
    assert states["CA"]["period"] == "2026-10"
    assert states["DC"]["state_name"] == "District of Columbia"
    assert states["DC"]["price_cents_kwh"] == 17.4
    # Commas stripped cleanly from commercial rate
    assert states["NY"]["price_cents_kwh"] == 1018.5
    assert states["NY"]["price_usd_kwh"] == 10.185


# ---------------------------------------------------------------------------
# 4. fetch_all_state_commercial_rates: retries, malformed JSON fallback, redaction
# ---------------------------------------------------------------------------
def test_fetch_all_state_commercial_rates_retry_status_codes_behavior() -> None:
    # Default retry_status_codes=None retries all 3 EIA API v2 modes on HTTP 500
    calls_default: list[str] = []

    def _fake_get_500(url: str, **_kwargs) -> requests.Response:
        calls_default.append(url)
        if "api.eia.gov" in url:
            return _make_response(url, 500, text="Internal Server Error")
        return _make_response(url, 503, text="EPM Unavailable")

    session_default = MagicMock(spec=requests.Session)
    session_default.get.side_effect = _fake_get_500
    payload, err = fb.fetch_all_state_commercial_rates(
        eia_api_key=DUMMY_SECRET,
        session=session_default,
    )
    assert payload["states"] == {}
    assert "HTTP 500" in err
    assert sum(1 for u in calls_default if "api.eia.gov" in u) == 3

    # Restricted retry_status_codes=(400, 403) stops after 1st HTTP 500
    calls_restricted: list[str] = []

    def _fake_get_500_restricted(url: str, **_kwargs) -> requests.Response:
        calls_restricted.append(url)
        if "api.eia.gov" in url:
            return _make_response(url, 500, text="Internal Server Error")
        return _make_response(url, 503, text="EPM Unavailable")

    session_restricted = MagicMock(spec=requests.Session)
    session_restricted.get.side_effect = _fake_get_500_restricted
    payload_r, err_r = fb.fetch_all_state_commercial_rates(
        eia_api_key=DUMMY_SECRET,
        session=session_restricted,
        retry_status_codes=(400, 403),
    )
    assert payload_r["states"] == {}
    assert "HTTP 500" in err_r
    assert sum(1 for u in calls_restricted if "api.eia.gov" in u) == 1

    # Restricted retry_status_codes=(400, 403) still tries all 3 modes on 400 and 403
    calls_403: list[str] = []
    api_statuses = iter([400, 403, 403])

    def _fake_get_400_403(url: str, **_kwargs) -> requests.Response:
        calls_403.append(url)
        if "api.eia.gov" in url:
            return _make_response(url, next(api_statuses), text="Denied")
        return _make_response(url, 503, text="EPM Unavailable")

    session_403 = MagicMock(spec=requests.Session)
    session_403.get.side_effect = _fake_get_400_403
    fb.fetch_all_state_commercial_rates(
        eia_api_key=DUMMY_SECRET,
        session=session_403,
        retry_status_codes=(400, 403),
    )
    assert sum(1 for u in calls_403 if "api.eia.gov" in u) == 3


def test_fetch_all_state_commercial_rates_malformed_json_falls_back_to_table_56a() -> None:
    epm_html = _build_epm_table_56a_html("December 2026")
    captured_params: list[object] = []

    def _fake_get(url: str, **kwargs) -> requests.Response:
        if "api.eia.gov" in url:
            captured_params.append(kwargs.get("params"))
            return _make_response(url, 200, text="<html>not valid json</html>")
        if url == fb.EIA_EPM_TABLE_56A_URL:
            return _make_response(url, 200, text=epm_html)
        return _make_response(url, 404, text="Not Found")

    session = MagicMock(spec=requests.Session)
    session.get.side_effect = _fake_get

    # Also verify secret prefix cleaning is applied before sending API key
    payload, err = fb.fetch_all_state_commercial_rates(
        eia_api_key=f"EIA_API_KEY = '{DUMMY_SECRET}'",
        session=session,
    )

    assert err == ""
    assert payload["source"] == fb.EIA_EPM_TABLE_56A_URL
    assert len(payload["states"]) == 51
    assert payload["states"]["CA"]["period"] == "2026-12"
    assert captured_params == [[("api_key", DUMMY_SECRET)]]


def test_fetch_all_state_commercial_rates_redacts_api_key_in_json_and_text_errors() -> None:
    # 1. Structured JSON error body containing the secret
    json_err_body = (
        f'{{"error": {{"code": "API_KEY_INVALID", "message": "Invalid key {DUMMY_SECRET}"}}}}'
    )
    session_json = MagicMock(spec=requests.Session)
    session_json.get.side_effect = lambda url, **_kw: (
        _make_response(url, 403, text=json_err_body)
        if "api.eia.gov" in url
        else _make_response(url, 503, text="EPM down")
    )
    payload_j, err_j = fb.fetch_all_state_commercial_rates(
        eia_api_key=DUMMY_SECRET,
        session=session_json,
    )
    assert payload_j["states"] == {}
    assert DUMMY_SECRET not in err_j
    assert "[REDACTED]" in err_j
    assert "API_KEY_INVALID" in err_j

    # 2. Plain text error body containing the secret
    session_txt = MagicMock(spec=requests.Session)
    session_txt.get.side_effect = lambda url, **_kw: (
        _make_response(url, 403, text=f"Forbidden for {DUMMY_SECRET}")
        if "api.eia.gov" in url
        else _make_response(url, 503, text="EPM down")
    )
    payload_t, err_t = fb.fetch_all_state_commercial_rates(
        eia_api_key=DUMMY_SECRET,
        session=session_txt,
    )
    assert payload_t["states"] == {}
    assert DUMMY_SECRET not in err_t
    assert "[REDACTED]" in err_t


# ---------------------------------------------------------------------------
# 5. scripts/refresh_federal_benchmarks.py wrapper tests
# ---------------------------------------------------------------------------
def test_wrapper_none_api_key_does_not_read_env_secret() -> None:
    requested_urls: list[str] = []

    def _fake_get(url: str, **_kwargs) -> requests.Response:
        requested_urls.append(url)
        return _make_response(url, 404, text="Not Found")

    session = MagicMock(spec=requests.Session)
    session.get.side_effect = _fake_get

    with patch.dict(os.environ, {"EIA_API_KEY": DUMMY_SECRET}, clear=False):
        payload = rfb.fetch_state_commercial_rates(
            session,
            None,
            max_attempts=1,
            backoff_base=0.0,
            sleep_fn=lambda _s: None,
        )

    assert payload["states"] == {}
    assert "warning" in payload
    assert not any("api.eia.gov" in u for u in requested_urls)
    assert DUMMY_SECRET not in payload["warning"]


def test_wrapper_malformed_json_falls_back_to_table_56a_and_does_not_raise() -> None:
    epm_html = _build_epm_table_56a_html("November 2026")
    recorded_timeouts: list[float | None] = []

    def _fake_get(url: str, **kwargs) -> requests.Response:
        if "api.eia.gov" in url or url == fb.EIA_EPM_TABLE_56A_URL:
            recorded_timeouts.append(kwargs.get("timeout"))
        if "api.eia.gov" in url:
            return _make_response(url, 200, text="{malformed json")
        if url == fb.EIA_EPM_TABLE_56A_URL:
            return _make_response(url, 200, text=epm_html)
        return _make_response(url, 404, text="Not Found")

    session = MagicMock(spec=requests.Session)
    session.get.side_effect = _fake_get

    payload = rfb.fetch_state_commercial_rates(
        session,
        DUMMY_SECRET,
        max_attempts=1,
        backoff_base=0.0,
        sleep_fn=lambda _s: None,
    )

    assert len(payload["states"]) == 51
    assert payload["source"] == fb.EIA_EPM_TABLE_56A_URL
    assert "warning" not in payload
    assert recorded_timeouts == [30.0, 30.0]


def test_wrapper_logs_and_appends_redacted_warning_when_states_empty(
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = MagicMock(spec=requests.Session)
    session.get.side_effect = lambda url, **_kw: (
        _make_response(url, 403, text=f"WAF blocked key {DUMMY_SECRET}")
        if "api.eia.gov" in url
        else _make_response(url, 403, text="Blocked")
    )

    with caplog.at_level(logging.WARNING, logger="refresh_federal_benchmarks"):
        payload = rfb.fetch_state_commercial_rates(
            session,
            DUMMY_SECRET,
            max_attempts=1,
            backoff_base=0.0,
            sleep_fn=lambda _s: None,
        )

    assert payload["states"] == {}
    assert "warning" in payload
    assert payload["warning"].startswith("EIA refresh skipped: ")
    assert DUMMY_SECRET not in payload["warning"]
    assert "[REDACTED]" in payload["warning"]
    assert any(
        "Continuing without EIA commercial retail rates refresh" in r.message
        for r in caplog.records
    )
