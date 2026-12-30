"""Compatibility shim delegating ``grid_domain.iso`` to ``ev_grid_shared.iso``
while providing centralized header-authenticated EIA-930 requests and secret redaction.
"""

from __future__ import annotations

import logging
import math
import re
import time
from collections.abc import Iterable
from typing import Any
from urllib.parse import quote

import numpy as np
import requests
from ev_grid_shared import iso as _impl
from ev_grid_shared.iso import (
    BASELINE_REGION_LOAD_PCT,
    ISO_FOOTPRINTS,
    UNMAPPED_ISO_NAME,
    is_unmapped_iso,
)

logger = logging.getLogger(__name__)

EIA_REGION_DATA_URL = "https://api.eia.gov/v2/electricity/rto/region-data/data/"
_EIA_PLACEHOLDER_KEY = "YOUR_EIA_API_KEY_HERE"
_API_KEY_QUERY_RE = re.compile(r"(api_key=)[^&\s'\"]+", re.IGNORECASE)
_KNOWN_ISO_CODES: frozenset[str] = frozenset(data["code"] for data in ISO_FOOTPRINTS.values())


def _to_float_or_nan(value: Any) -> float:
    """Convert a single value to float, returning NaN on missing or non-numeric inputs."""
    if value is None:
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _coerce_float_array(
    values: Iterable[Any],
    *,
    error_message: str = "Input sequences must be one-dimensional.",
) -> np.ndarray:
    """Convert an iterable of values into a 1D float64 array without raising on bad entries."""
    seq = (
        values
        if isinstance(values, (np.ndarray, list, tuple)) or hasattr(values, "__array__")
        else list(values)
    )
    try:
        arr = np.asarray(seq, dtype=np.float64)
    except (TypeError, ValueError):
        arr = np.fromiter((_to_float_or_nan(v) for v in seq), dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(error_message)
    return arr


def _coerce_coordinate_array(values: Iterable[Any]) -> np.ndarray:
    """Convert an iterable of coordinates into a 1D float64 array without raising on bad entries."""
    return _coerce_float_array(
        values,
        error_message="Coordinate sequences must be one-dimensional.",
    )


def redact_eia_secret(text: str, secret: str | None = None) -> str:
    """Scrub EIA API keys and api_key query parameters from error or log strings."""
    redacted = _API_KEY_QUERY_RE.sub(r"\1[REDACTED]", text or "")
    clean_secret = str(secret).strip() if secret else ""
    if clean_secret:
        redacted = redacted.replace(clean_secret, "[REDACTED]")
        encoded_secret = quote(clean_secret, safe="")
        if encoded_secret != clean_secret:
            redacted = redacted.replace(encoded_secret, "[REDACTED]")
    return redacted


def _extract_eia_load_pct(
    rows: list[dict[str, Any]],
) -> tuple[float | None, int, str | None]:
    """Compute demand-to-forecast load percentage from EIA-930 records.

    Prefers period-paired D/DF records when ``period`` is present and falls back
    to the first non-null D and DF values for minimal mock payloads.
    """
    by_period: dict[str, dict[str, float]] = {}
    for row in rows:
        period = row.get("period")
        series_type = row.get("type")
        val = row.get("value")
        if period is None or series_type not in ("D", "DF") or val is None:
            continue
        try:
            by_period.setdefault(str(period), {})[str(series_type)] = float(val)
        except (TypeError, ValueError):
            continue

    paired = [p for p, pair in by_period.items() if "D" in pair and "DF" in pair and pair["DF"] > 0]
    if paired:
        latest_period = max(paired)
        pair = by_period[latest_period]
        return round((pair["D"] / pair["DF"]) * 100.0, 1), len(paired), latest_period

    actual_demand = next(
        (float(r["value"]) for r in rows if r.get("type") == "D" and r.get("value") is not None),
        None,
    )
    forecast_demand = next(
        (float(r["value"]) for r in rows if r.get("type") == "DF" and r.get("value") is not None),
        None,
    )
    if actual_demand is not None and forecast_demand and forecast_demand > 0:
        return round((actual_demand / forecast_demand) * 100.0, 1), 1, None

    return None, 0, None


def probe_eia_region_load(
    respondent: str,
    api_key: str | None,
    *,
    key_source: str = "unspecified",
    session: requests.Session | None = None,
    timeout: float | tuple[float, float] = (5.0, 25.0),
    retries: int = 2,
    backoffs: tuple[float, ...] = (0.75, 1.5),
) -> dict[str, Any]:
    """Query EIA-930 hourly demand/forecast for a validated ISO and return redacted diagnostics."""
    clean_respondent = str(respondent).strip().upper() if respondent else ""
    clean_key = str(api_key).strip() if api_key else ""
    key_present = bool(clean_key and clean_key != _EIA_PLACEHOLDER_KEY)

    info: dict[str, Any] = {
        "respondent": clean_respondent or str(respondent or ""),
        "key_source": key_source,
        "key_present": key_present,
        "key_len": len(clean_key),
        "http_status": None,
        "attempts": 0,
        "row_count": 0,
        "paired_periods": 0,
        "latest_period": None,
        "computed_load_pct": None,
        "error": None,
    }

    if is_unmapped_iso(clean_respondent) or clean_respondent not in _KNOWN_ISO_CODES:
        info["error"] = "Unmapped or unknown balancing authority"
        return info

    if not key_present:
        info["error"] = "EIA_API_KEY missing or placeholder"
        return info

    headers = {"X-Api-Key": clean_key}
    params = [
        ("frequency", "hourly"),
        ("data[0]", "value"),
        ("facets[respondent][]", clean_respondent),
        ("facets[type][]", "D"),
        ("facets[type][]", "DF"),
        ("sort[0][column]", "period"),
        ("sort[0][direction]", "desc"),
        ("length", "48"),
    ]

    http = session or requests
    payload: Any = None
    max_attempts = max(1, int(retries) + 1)

    for attempt in range(max_attempts):
        info["attempts"] = attempt + 1
        try:
            response = http.get(
                EIA_REGION_DATA_URL,
                params=params,
                headers=headers,
                timeout=timeout,
            )
            status = getattr(response, "status_code", 200)
            info["http_status"] = status
            if status != 200:
                raw_text = getattr(response, "text", f"HTTP {status}")
                info["error"] = redact_eia_secret(str(raw_text), clean_key)[:240]
                retryable_status = status in (429, 500, 502, 503, 504)
                if retryable_status and attempt < max_attempts - 1:
                    delay = backoffs[min(attempt, len(backoffs) - 1)] if backoffs else 0.0
                    if delay > 0:
                        time.sleep(delay)
                    continue
                return info

            payload = response.json()
            info["error"] = None
            break
        except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError) as exc:
            detail = getattr(exc, "response", None)
            status = getattr(detail, "status_code", None) if detail is not None else None
            if status is not None:
                info["http_status"] = status
                raw_err = getattr(detail, "text", str(exc))
            else:
                raw_err = str(exc)
            info["error"] = redact_eia_secret(str(raw_err), clean_key)[:240]

            logger.debug(
                "EIA-930 fetch failed for respondent %s (%s); falling back to baseline",
                clean_respondent,
                type(exc).__name__,
            )

            retryable = isinstance(exc, (requests.Timeout, requests.ConnectionError)) or (
                status in (429, 500, 502, 503, 504)
            )
            if retryable and attempt < max_attempts - 1:
                delay = backoffs[min(attempt, len(backoffs) - 1)] if backoffs else 0.0
                if delay > 0:
                    time.sleep(delay)
                continue
            return info

    if isinstance(payload, dict) and payload.get("error"):
        err = payload["error"]
        msg = err.get("message", err) if isinstance(err, dict) else err
        info["error"] = redact_eia_secret(str(msg), clean_key)[:240]
        return info

    rows = payload.get("response", {}).get("data", []) if isinstance(payload, dict) else []
    info["row_count"] = len(rows)
    if not rows:
        info["error"] = "No EIA-930 records in response"
        return info

    load_pct, paired_count, latest_period = _extract_eia_load_pct(rows)
    info["paired_periods"] = paired_count
    info["latest_period"] = latest_period
    if load_pct is None:
        info["error"] = "No paired D/DF records in response"
        return info

    info["computed_load_pct"] = load_pct
    return info


def fetch_eia_region_load(
    respondent: str,
    api_key: str | None,
    session: requests.Session | None = None,
    timeout: int = 10,
) -> tuple[float, bool, str]:
    """Fetch live EIA-930 demand-to-forecast load percentage for a balancing authority.

    Returns (load_pct, is_live, source_label). Always falls back cleanly to
    BASELINE_REGION_LOAD_PCT with an explicit label when offline, unconfigured, or unmapped.
    """
    clean_respondent = str(respondent).strip().upper() if respondent else ""
    if is_unmapped_iso(clean_respondent) or clean_respondent not in _KNOWN_ISO_CODES:
        return (
            BASELINE_REGION_LOAD_PCT,
            False,
            f"Baseline Load ({UNMAPPED_ISO_NAME})",
        )

    clean_key = str(api_key).strip() if api_key else ""
    if not clean_key or clean_key == _EIA_PLACEHOLDER_KEY:
        return (
            BASELINE_REGION_LOAD_PCT,
            False,
            f"Baseline Fallback ({clean_respondent}, EIA-930 key unavailable)",
        )

    probe = probe_eia_region_load(
        clean_respondent,
        clean_key,
        session=session,
        timeout=timeout,
        retries=0,
    )
    if probe["computed_load_pct"] is not None and not probe["error"]:
        return (
            float(probe["computed_load_pct"]),
            True,
            f"Live EIA-930 ({clean_respondent})",
        )

    if probe["http_status"] is not None and probe["http_status"] != 200:
        return (
            BASELINE_REGION_LOAD_PCT,
            False,
            f"Baseline Fallback ({clean_respondent}, EIA-930 unavailable)",
        )

    if (
        probe["http_status"] == 200
        and probe["row_count"] == 0
        and probe["error"] == "No EIA-930 records in response"
    ):
        return (
            BASELINE_REGION_LOAD_PCT,
            False,
            f"Baseline Fallback ({clean_respondent}, no EIA-930 data)",
        )

    return (
        BASELINE_REGION_LOAD_PCT,
        False,
        f"Baseline Fallback ({clean_respondent}, EIA-930 offline)",
    )


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_impl)))
