"""Compatibility shim delegating ``grid_domain.iso`` to ``ev_grid_shared.iso``
while providing centralized header-authenticated EIA-930 requests and secret redaction.
"""

from __future__ import annotations

import concurrent.futures
import logging
import math
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal
from urllib.parse import quote, quote_plus

import numpy as np
import requests
from ev_grid_shared import iso as _impl
from ev_grid_shared.iso import (
    BASELINE_REGION_LOAD_PCT,
    DEFAULT_EIA_MAX_WORKERS,
    ISO_FOOTPRINTS,
    UNMAPPED_ISO_CODE,
    UNMAPPED_ISO_NAME,
    is_unmapped_iso,
)
from ev_grid_shared.iso import (
    EIA_CACHE_TTL_SECONDS as EIA_CACHE_TTL_SECONDS,
)

logger = logging.getLogger(__name__)

EIA_REGION_DATA_URL = "https://api.eia.gov/v2/electricity/rto/region-data/data/"
EIA_BACKGROUND_CONNECT_TIMEOUT_SECONDS = 3.0
EIA_BACKGROUND_READ_TIMEOUT_SECONDS = 8.0
EIA_BACKGROUND_TIMEOUT: tuple[float, float] = (
    EIA_BACKGROUND_CONNECT_TIMEOUT_SECONDS,
    EIA_BACKGROUND_READ_TIMEOUT_SECONDS,
)
EIA_BACKGROUND_MAX_RETRIES = 1
EIA_BACKGROUND_BACKOFFS: tuple[float, ...] = (0.25,)
EIA_FAILURE_RETRY_COOLDOWN_SECONDS = 60.0
_EIA_PLACEHOLDER_KEY = "YOUR_EIA_API_KEY_HERE"
_API_KEY_QUERY_RE = re.compile(r"((?:[?&]key|api_key)=)[^&\s'\"]+", re.IGNORECASE)
_KNOWN_ISO_CODES: frozenset[str] = frozenset(data["code"] for data in ISO_FOOTPRINTS.values())

DEFAULT_EIA_CONNECT_TIMEOUT_SECONDS: float = 2.0
DEFAULT_EIA_READ_TIMEOUT_SECONDS: float = 3.5
DEFAULT_EIA_TIMEOUT: tuple[float, float] = (
    DEFAULT_EIA_CONNECT_TIMEOUT_SECONDS,
    DEFAULT_EIA_READ_TIMEOUT_SECONDS,
)
DEFAULT_EIA_RETRIES: int = 1
DEFAULT_EIA_BACKOFFS: tuple[float, ...] = (0.5,)
DEFAULT_EIA_TOTAL_BUDGET_SECONDS: float = 8.0
DEFAULT_EIA_BATCH_DEADLINE_SECONDS: float = 8.5

TelemetryFreshness = Literal["live", "stale", "refreshing", "fallback"]
TELEMETRY_FRESHNESS_LIVE: TelemetryFreshness = "live"
TELEMETRY_FRESHNESS_STALE: TelemetryFreshness = "stale"
TELEMETRY_FRESHNESS_REFRESHING: TelemetryFreshness = "refreshing"
TELEMETRY_FRESHNESS_FALLBACK: TelemetryFreshness = "fallback"
VALID_TELEMETRY_FRESHNESS_STATES: frozenset[str] = frozenset(
    {
        TELEMETRY_FRESHNESS_LIVE,
        TELEMETRY_FRESHNESS_STALE,
        TELEMETRY_FRESHNESS_REFRESHING,
        TELEMETRY_FRESHNESS_FALLBACK,
    }
)


def infer_telemetry_freshness(
    is_live: bool,
    source: str = "",
    freshness: TelemetryFreshness | None = None,
) -> TelemetryFreshness:
    """Resolve canonical 4-state telemetry freshness from an explicit state or (is_live, source)."""
    if freshness is not None and freshness in VALID_TELEMETRY_FRESHNESS_STATES:
        return freshness
    source_lower = str(source or "").strip().lower()
    if "stale cache" in source_lower or source_lower.startswith("stale"):
        return TELEMETRY_FRESHNESS_STALE
    if is_live:
        return TELEMETRY_FRESHNESS_LIVE
    if "refreshing" in source_lower:
        return TELEMETRY_FRESHNESS_REFRESHING
    return TELEMETRY_FRESHNESS_FALLBACK


_EIA_LAST_GOOD_LOCK = threading.Lock()
_EIA_LAST_GOOD_CACHE: dict[str, tuple[float, str]] = {}


def _normalize_respondent_key(respondent: str) -> str:
    return str(respondent).strip().upper() if respondent else ""


def get_last_good_iso_load(respondent: str) -> tuple[float, str] | None:
    """Return the last known good (load_pct, source) for a respondent from the thread-safe cache."""
    key = _normalize_respondent_key(respondent)
    if not key:
        return None
    with _EIA_LAST_GOOD_LOCK:
        return _EIA_LAST_GOOD_CACHE.get(key)


def record_last_good_iso_load(respondent: str, load_pct: float, source: str) -> None:
    """Record a live (load_pct, source) reading in the process-scoped thread-safe cache."""
    key = _normalize_respondent_key(respondent)
    if not key:
        return
    with _EIA_LAST_GOOD_LOCK:
        _EIA_LAST_GOOD_CACHE[key] = (float(load_pct), str(source))


def clear_last_good_iso_loads() -> None:
    """Clear all entries from the process-scoped thread-safe last-good ISO load cache."""
    with _EIA_LAST_GOOD_LOCK:
        _EIA_LAST_GOOD_CACHE.clear()


def _clamp_request_timeout(
    timeout: float | tuple[float, float],
    remaining: float,
) -> float | tuple[float, float]:
    """Clamp a scalar or (connect, read) timeout so it does not exceed the remaining budget."""
    bounded_remaining = max(0.05, float(remaining))
    if isinstance(timeout, tuple) and len(timeout) == 2:
        connect_t, read_t = float(timeout[0]), float(timeout[1])
        return (min(connect_t, bounded_remaining), min(read_t, bounded_remaining))
    return min(float(timeout), bounded_remaining)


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
    """Scrub API keys and api_key/key query parameters from error or log strings."""
    redacted = _API_KEY_QUERY_RE.sub(r"\1[REDACTED]", text or "")
    clean_secret = str(secret).strip() if secret else ""
    if clean_secret:
        redacted = redacted.replace(clean_secret, "[REDACTED]")
        for encoded_secret in (quote(clean_secret, safe=""), quote_plus(clean_secret)):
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
    timeout: float | tuple[float, float] = DEFAULT_EIA_TIMEOUT,
    retries: int = DEFAULT_EIA_RETRIES,
    backoffs: tuple[float, ...] = DEFAULT_EIA_BACKOFFS,
    total_budget: float | None = DEFAULT_EIA_TOTAL_BUDGET_SECONDS,
) -> dict[str, Any]:
    """Query EIA-930 hourly demand/forecast for a validated ISO and return redacted diagnostics."""
    start_time = time.monotonic()
    deadline = start_time + float(total_budget) if total_budget is not None else None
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
        "elapsed_seconds": 0.0,
    }

    def _finish() -> dict[str, Any]:
        info["elapsed_seconds"] = round(time.monotonic() - start_time, 3)
        return info

    if is_unmapped_iso(clean_respondent) or clean_respondent not in _KNOWN_ISO_CODES:
        info["error"] = "Unmapped or unknown balancing authority"
        return _finish()

    if not key_present:
        info["error"] = "EIA_API_KEY missing or placeholder"
        return _finish()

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
        effective_timeout = timeout
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if not info["error"]:
                    info["error"] = "EIA-930 request budget exceeded"
                return _finish()
            effective_timeout = _clamp_request_timeout(timeout, remaining)

        info["attempts"] = attempt + 1
        try:
            response = http.get(
                EIA_REGION_DATA_URL,
                params=params,
                headers=headers,
                timeout=effective_timeout,
            )
            status = getattr(response, "status_code", 200)
            info["http_status"] = status
            if status != 200:
                raw_text = getattr(response, "text", f"HTTP {status}")
                info["error"] = redact_eia_secret(str(raw_text), clean_key)[:240]
                retryable_status = status in (429, 500, 502, 503, 504)
                if retryable_status and attempt < max_attempts - 1:
                    delay = backoffs[min(attempt, len(backoffs) - 1)] if backoffs else 0.0
                    if deadline is not None:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0 or delay >= remaining:
                            return _finish()
                    if delay > 0:
                        time.sleep(delay)
                    continue
                return _finish()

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
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or delay >= remaining:
                        return _finish()
                if delay > 0:
                    time.sleep(delay)
                continue
            return _finish()

    if isinstance(payload, dict) and payload.get("error"):
        err = payload["error"]
        msg = err.get("message", err) if isinstance(err, dict) else err
        info["error"] = redact_eia_secret(str(msg), clean_key)[:240]
        return _finish()

    rows = payload.get("response", {}).get("data", []) if isinstance(payload, dict) else []
    info["row_count"] = len(rows)
    if not rows:
        info["error"] = "No EIA-930 records in response"
        return _finish()

    load_pct, paired_count, latest_period = _extract_eia_load_pct(rows)
    info["paired_periods"] = paired_count
    info["latest_period"] = latest_period
    if load_pct is None:
        info["error"] = "No paired D/DF records in response"
        return _finish()

    info["computed_load_pct"] = load_pct
    return _finish()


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


@dataclass(frozen=True)
class EIATelemetrySnapshot:
    """Immutable in-memory EIA-930 telemetry reading for a balancing authority."""

    respondent: str
    load_pct: float
    is_live: bool
    source: str
    fetched_at: float
    fetched_wall_time: float


@dataclass(frozen=True)
class EIATelemetryReading:
    """Typed non-blocking telemetry reading with explicit 4-state freshness."""

    load_pct: float
    is_live: bool
    source: str
    freshness: TelemetryFreshness
    in_flight: bool = False

    def as_tuple(self) -> tuple[float, bool, str]:
        """Return backward-compatible ``(load_pct, is_live, source)`` 3-tuple."""
        return (self.load_pct, self.is_live, self.source)


def _format_utc_timestamp(wall_time: float | None) -> str | None:
    if wall_time is None:
        return None
    return datetime.fromtimestamp(wall_time, tz=UTC).isoformat()


class EIATelemetryManager:
    """Process-scoped, thread-safe background EIA-930 telemetry manager.

    Reads return immediately from in-memory snapshots protected by a short-held
    ``threading.Lock`` and never block on network I/O. Missing or expired
    respondents trigger single-flight background refreshes on a bounded pool of
    daemon threads (capped at ``DEFAULT_EIA_MAX_WORKERS``).
    """

    def __init__(
        self,
        *,
        ttl_seconds: float = float(EIA_CACHE_TTL_SECONDS),
        failure_ttl_seconds: float = EIA_FAILURE_RETRY_COOLDOWN_SECONDS,
        max_workers: int = DEFAULT_EIA_MAX_WORKERS,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self._ttl_seconds = max(0.0, float(ttl_seconds))
        self._failure_ttl_seconds = max(0.0, float(failure_ttl_seconds))
        self._max_workers = max(1, int(max_workers))
        self._clock = clock
        self._wall_clock = wall_clock

        self._lock = threading.Lock()
        self._idle_cond = threading.Condition(self._lock)
        self._snapshots: dict[str, EIATelemetrySnapshot] = {}
        self._last_good: dict[str, EIATelemetrySnapshot] = {}
        self._diagnostics: dict[str, dict[str, Any]] = {}
        self._in_flight: dict[str, threading.Event] = {}
        self._pending_queue: deque[tuple[str, Callable[[str], dict[str, Any]]]] = deque()
        self._active_workers = 0
        self._worker_seq = 0
        self._threads: set[threading.Thread] = set()
        self._shutdown = False

    def _normalize_respondent(self, respondent: str) -> str:
        return str(respondent).strip().upper() if respondent else ""

    def _is_valid_respondent(self, clean_respondent: str) -> bool:
        return bool(
            clean_respondent
            and not is_unmapped_iso(clean_respondent)
            and clean_respondent in _KNOWN_ISO_CODES
        )

    def _record_probe_result(
        self,
        clean_respondent: str,
        probe: dict[str, Any],
    ) -> EIATelemetrySnapshot:
        now = self._clock()
        wall_now = self._wall_clock()
        computed = probe.get("computed_load_pct")
        error = probe.get("error")

        if computed is not None and not error:
            latest_period = probe.get("latest_period")
            source = f"EIA-930 {clean_respondent} ({latest_period})"
            snap = EIATelemetrySnapshot(
                respondent=clean_respondent,
                load_pct=float(computed),
                is_live=True,
                source=source,
                fetched_at=now,
                fetched_wall_time=wall_now,
            )
        else:
            status = probe.get("http_status")
            err_text = error or "EIA-930 response unavailable"
            source = (
                f"{clean_respondent}: EIA HTTP {status} — {err_text}"
                if status
                else f"{clean_respondent}: {err_text}"
            )
            logger.warning("EIA-930 fetch failed for %s: %s", clean_respondent, source)
            snap = EIATelemetrySnapshot(
                respondent=clean_respondent,
                load_pct=BASELINE_REGION_LOAD_PCT,
                is_live=False,
                source=source,
                fetched_at=now,
                fetched_wall_time=wall_now,
            )

        diag_copy = dict(probe)
        diag_copy["last_probe_utc"] = _format_utc_timestamp(wall_now)
        diag_copy["snapshot_source"] = snap.source
        diag_copy["snapshot_is_live"] = snap.is_live

        with self._lock:
            self._snapshots[clean_respondent] = snap
            if snap.is_live:
                self._last_good[clean_respondent] = snap
            self._diagnostics[clean_respondent] = diag_copy

        if snap.is_live:
            record_last_good_iso_load(clean_respondent, snap.load_pct, snap.source)

        return snap

    def _execute_probe(
        self,
        clean_respondent: str,
        probe_fn: Callable[[str], dict[str, Any]],
    ) -> dict[str, Any]:
        try:
            probe = probe_fn(clean_respondent)
            if not isinstance(probe, dict):
                probe = {
                    "respondent": clean_respondent,
                    "http_status": None,
                    "computed_load_pct": None,
                    "error": "Invalid EIA-930 probe payload",
                }
        except (
            requests.RequestException,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            RuntimeError,
            OSError,
        ) as exc:
            logger.warning(
                "EIA-930 background probe raised %s for %s",
                type(exc).__name__,
                clean_respondent,
            )
            probe = {
                "respondent": clean_respondent,
                "http_status": None,
                "computed_load_pct": None,
                "error": redact_eia_secret(str(exc))[:240] or type(exc).__name__,
            }
        self._record_probe_result(clean_respondent, probe)
        return probe

    def _worker_loop(self) -> None:
        current = threading.current_thread()
        while True:
            with self._lock:
                if self._shutdown or not self._pending_queue:
                    self._active_workers -= 1
                    self._threads.discard(current)
                    self._idle_cond.notify_all()
                    return
                code, probe_fn = self._pending_queue.popleft()

            try:
                self._execute_probe(code, probe_fn)
            finally:
                with self._lock:
                    event = self._in_flight.pop(code, None)
                    if event is not None:
                        event.set()
                    self._idle_cond.notify_all()

    def schedule_refresh(
        self,
        respondent: str,
        probe_fn: Callable[[str], dict[str, Any]],
    ) -> bool:
        """Schedule a single-flight background refresh for ``respondent`` if not already active."""
        clean_respondent = self._normalize_respondent(respondent)
        if not self._is_valid_respondent(clean_respondent):
            return False

        thread_to_start: threading.Thread | None = None
        with self._lock:
            if self._shutdown:
                return False
            if clean_respondent in self._in_flight:
                return False
            self._in_flight[clean_respondent] = threading.Event()
            self._pending_queue.append((clean_respondent, probe_fn))
            if self._active_workers < self._max_workers:
                self._active_workers += 1
                self._worker_seq += 1
                thread_to_start = threading.Thread(
                    target=self._worker_loop,
                    name=f"eia-telemetry-worker-{self._worker_seq}",
                    daemon=True,
                )
                self._threads.add(thread_to_start)

        if thread_to_start is not None:
            thread_to_start.start()
        return True

    def get_load_reading(
        self,
        respondent: str,
        probe_fn: Callable[[str], dict[str, Any]],
    ) -> EIATelemetryReading:
        """Return a typed telemetry snapshot immediately and refresh in background if needed."""
        clean_respondent = self._normalize_respondent(respondent)
        if not self._is_valid_respondent(clean_respondent):
            return EIATelemetryReading(
                load_pct=BASELINE_REGION_LOAD_PCT,
                is_live=False,
                source=f"Baseline Load ({UNMAPPED_ISO_NAME})",
                freshness=TELEMETRY_FRESHNESS_FALLBACK,
                in_flight=False,
            )

        now = self._clock()
        needs_refresh = False
        reading: EIATelemetryReading

        with self._lock:
            snap = self._snapshots.get(clean_respondent)
            last_good = self._last_good.get(clean_respondent)
            already_in_flight = clean_respondent in self._in_flight

            if snap is not None:
                effective_ttl = self._ttl_seconds if snap.is_live else self._failure_ttl_seconds
                is_fresh = (now - snap.fetched_at) < effective_ttl
                if is_fresh:
                    if snap.is_live:
                        return EIATelemetryReading(
                            load_pct=snap.load_pct,
                            is_live=True,
                            source=snap.source,
                            freshness=TELEMETRY_FRESHNESS_LIVE,
                            in_flight=already_in_flight,
                        )
                    if last_good is not None:
                        return EIATelemetryReading(
                            load_pct=float(last_good.load_pct),
                            is_live=False,
                            source=f"Stale cache · {last_good.source} (retry failed: {snap.source})",
                            freshness=TELEMETRY_FRESHNESS_STALE,
                            in_flight=already_in_flight,
                        )
                    return EIATelemetryReading(
                        load_pct=BASELINE_REGION_LOAD_PCT,
                        is_live=False,
                        source=snap.source,
                        freshness=TELEMETRY_FRESHNESS_FALLBACK,
                        in_flight=already_in_flight,
                    )

            needs_refresh = True
            has_last_good = last_good is not None
            last_good_snap = last_good

        scheduled = False
        if needs_refresh:
            scheduled = self.schedule_refresh(clean_respondent, probe_fn)

        in_flight = scheduled or self.is_in_flight(clean_respondent)
        if has_last_good and last_good_snap is not None:
            reading = EIATelemetryReading(
                load_pct=float(last_good_snap.load_pct),
                is_live=False,
                source=f"Stale cache · {last_good_snap.source} (refreshing in background)",
                freshness=TELEMETRY_FRESHNESS_STALE,
                in_flight=in_flight,
            )
        elif in_flight:
            reading = EIATelemetryReading(
                load_pct=BASELINE_REGION_LOAD_PCT,
                is_live=False,
                source=f"Baseline Fallback ({clean_respondent} — refreshing live EIA-930 in background)",
                freshness=TELEMETRY_FRESHNESS_REFRESHING,
                in_flight=True,
            )
        else:
            reading = EIATelemetryReading(
                load_pct=BASELINE_REGION_LOAD_PCT,
                is_live=False,
                source=f"Baseline Fallback ({clean_respondent}, EIA-930 unavailable)",
                freshness=TELEMETRY_FRESHNESS_FALLBACK,
                in_flight=False,
            )
        return reading

    def get_load(
        self,
        respondent: str,
        probe_fn: Callable[[str], dict[str, Any]],
    ) -> tuple[float, bool, str]:
        """Return the latest in-memory load snapshot immediately and refresh in background if needed."""
        return self.get_load_reading(respondent, probe_fn).as_tuple()

    def get_diagnostics(self, respondent: str) -> dict[str, Any]:
        """Return stored diagnostic metadata for ``respondent`` without issuing network requests."""
        clean_respondent = self._normalize_respondent(respondent)
        now = self._clock()
        with self._lock:
            stored = self._diagnostics.get(clean_respondent)
            snap = self._snapshots.get(clean_respondent)
            last_good = self._last_good.get(clean_respondent)
            in_flight = clean_respondent in self._in_flight

        is_fresh_live = bool(
            snap is not None and snap.is_live and (now - snap.fetched_at) < self._ttl_seconds
        )
        if is_fresh_live:
            freshness: TelemetryFreshness = TELEMETRY_FRESHNESS_LIVE
        elif last_good is not None:
            freshness = TELEMETRY_FRESHNESS_STALE
        elif in_flight:
            freshness = TELEMETRY_FRESHNESS_REFRESHING
        else:
            freshness = TELEMETRY_FRESHNESS_FALLBACK

        if stored is not None:
            info = dict(stored)
            info["in_flight"] = in_flight
            info["has_last_good"] = last_good is not None
            info["freshness"] = freshness
            info["status"] = "refreshing" if in_flight else freshness
            return info

        return {
            "respondent": clean_respondent or str(respondent or ""),
            "status": "refreshing" if in_flight else "not_probed",
            "freshness": freshness,
            "in_flight": in_flight,
            "has_last_good": last_good is not None,
            "last_probe_utc": None,
            "http_status": None,
            "computed_load_pct": last_good.load_pct if last_good is not None else None,
            "error": None,
        }

    def run_diagnostic_probe(
        self,
        respondent: str,
        probe_fn: Callable[[str], dict[str, Any]],
    ) -> dict[str, Any]:
        """Execute an explicit on-demand diagnostic probe and persist its metadata."""
        clean_respondent = self._normalize_respondent(respondent)
        if not self._is_valid_respondent(clean_respondent):
            return {
                "respondent": clean_respondent or str(respondent or ""),
                "status": "unmapped",
                "in_flight": False,
                "has_last_good": False,
                "http_status": None,
                "computed_load_pct": None,
                "error": "Unmapped or unknown balancing authority",
            }
        self._execute_probe(clean_respondent, probe_fn)
        return self.get_diagnostics(clean_respondent)

    def invalidate(self, respondent: str | None = None) -> None:
        """Expire cached snapshots while preserving last-good entries for stale fallback."""
        with self._lock:
            if respondent is None:
                self._snapshots.clear()
            else:
                self._snapshots.pop(self._normalize_respondent(respondent), None)

    def invalidate_all(self) -> None:
        """Expire all cached snapshots while preserving last-good entries for stale fallback."""
        self.invalidate(None)

    def is_in_flight(self, respondent: str) -> bool:
        clean_respondent = self._normalize_respondent(respondent)
        with self._lock:
            return clean_respondent in self._in_flight

    def wait_for_idle(self, timeout: float | None = 5.0) -> bool:
        """Block until all queued/in-flight background refreshes complete and workers exit."""
        deadline = None if timeout is None else (time.monotonic() + max(0.0, timeout))
        with self._idle_cond:
            while self._in_flight or self._pending_queue or self._active_workers > 0:
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    self._idle_cond.wait(timeout=remaining)
                else:
                    self._idle_cond.wait()
            return True

    def shutdown(self, wait: bool = False, timeout: float | None = 2.0) -> None:
        """Stop scheduling new background work and optionally wait for active workers to exit."""
        with self._lock:
            self._shutdown = True
            self._pending_queue.clear()
            for event in self._in_flight.values():
                event.set()
            threads = list(self._threads)
            self._idle_cond.notify_all()

        if wait:
            deadline = None if timeout is None else (time.monotonic() + max(0.0, timeout))
            for thread in threads:
                remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                thread.join(timeout=remaining)


def _fallback_iso_load(code: str, reason: str) -> tuple[float, bool, str]:
    """Return a thread-safe stale-cache reading if available, otherwise the baseline fallback."""
    cached_good = get_last_good_iso_load(code)
    if cached_good is not None:
        stale_pct, stale_source = cached_good
        return float(stale_pct), False, f"Stale cache · {stale_source} (retry failed: {reason})"
    return (
        BASELINE_REGION_LOAD_PCT,
        False,
        f"Baseline Fallback ({code}, {reason})",
    )


def fetch_loads_for_iso_codes(
    iso_codes: Iterable[str],
    fetch_fn: Callable[[str], tuple[float, bool, str]],
    max_workers: int = DEFAULT_EIA_MAX_WORKERS,
    timeout: float | None = DEFAULT_EIA_BATCH_DEADLINE_SECONDS,
) -> dict[str, tuple[float, bool, str]]:
    """Deduplicate unique ISO codes and resolve telemetry within a bounded deadline.

    When ``fetch_fn`` is marked as a non-blocking snapshot reader (such as
    ``fetch_real_time_grid_load``), reads execute directly in-memory without
    allocating a ``ThreadPoolExecutor`` or blocking on ``future.result()``.
    Otherwise executes concurrently up to ``timeout`` seconds with stale/baseline fallback.
    """
    unmapped_result = (
        BASELINE_REGION_LOAD_PCT,
        False,
        f"Baseline Load ({UNMAPPED_ISO_NAME})",
    )
    if getattr(fetch_fn, "_is_nonblocking_snapshot_reader", False):
        results: dict[str, tuple[float, bool, str]] = {}
        for code in dict.fromkeys(iso_codes):
            key = UNMAPPED_ISO_CODE if is_unmapped_iso(code) else code
            if key in results:
                continue
            results[key] = unmapped_result if key == UNMAPPED_ISO_CODE else fetch_fn(key)
        return results

    ordered_keys: list[str] = []
    seen_keys: set[str] = set()
    mapped_codes: list[str] = []

    for code in dict.fromkeys(iso_codes):
        key = UNMAPPED_ISO_CODE if is_unmapped_iso(code) else code
        if key in seen_keys:
            continue
        seen_keys.add(key)
        ordered_keys.append(key)
        if key != UNMAPPED_ISO_CODE:
            mapped_codes.append(key)

    fetched: dict[str, tuple[float, bool, str]] = {}
    if len(mapped_codes) == 1 or max_workers <= 1:
        for code in mapped_codes:
            fetched[code] = fetch_fn(code)
    elif len(mapped_codes) > 1:
        worker_count = min(max_workers, len(mapped_codes))
        effective_deadline = None if timeout is None else max(0.0, float(timeout))
        executor = _impl.ThreadPoolExecutor(max_workers=worker_count)
        try:
            futures = {code: executor.submit(fetch_fn, code) for code in mapped_codes}
            done, _not_done = concurrent.futures.wait(
                futures.values(),
                timeout=effective_deadline,
                return_when=concurrent.futures.ALL_COMPLETED,
            )
            for code, future in futures.items():
                if future in done:
                    try:
                        fetched[code] = future.result(timeout=0)
                    except (
                        requests.RequestException,
                        RuntimeError,
                        ValueError,
                        TypeError,
                        KeyError,
                        OSError,
                    ) as exc:
                        logger.warning(
                            "EIA-930 batch worker failed for %s (%s); using fallback",
                            code,
                            type(exc).__name__,
                        )
                        fetched[code] = _fallback_iso_load(
                            code, f"EIA-930 worker error ({type(exc).__name__})"
                        )
                else:
                    future.cancel()
                    reason = (
                        f"EIA-930 batch timeout ({effective_deadline:.1f}s)"
                        if effective_deadline is not None
                        else "EIA-930 batch timeout"
                    )
                    logger.warning("EIA-930 batch deadline exceeded for %s; using fallback", code)
                    fetched[code] = _fallback_iso_load(code, reason)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    return {
        key: unmapped_result if key == UNMAPPED_ISO_CODE else fetched[key] for key in ordered_keys
    }


__all_local__ = (
    "BASELINE_REGION_LOAD_PCT",
    "DEFAULT_EIA_BACKOFFS",
    "DEFAULT_EIA_BATCH_DEADLINE_SECONDS",
    "DEFAULT_EIA_CONNECT_TIMEOUT_SECONDS",
    "DEFAULT_EIA_MAX_WORKERS",
    "DEFAULT_EIA_READ_TIMEOUT_SECONDS",
    "DEFAULT_EIA_RETRIES",
    "DEFAULT_EIA_TIMEOUT",
    "DEFAULT_EIA_TOTAL_BUDGET_SECONDS",
    "EIA_BACKGROUND_BACKOFFS",
    "EIA_BACKGROUND_CONNECT_TIMEOUT_SECONDS",
    "EIA_BACKGROUND_MAX_RETRIES",
    "EIA_BACKGROUND_READ_TIMEOUT_SECONDS",
    "EIA_BACKGROUND_TIMEOUT",
    "EIA_CACHE_TTL_SECONDS",
    "EIA_FAILURE_RETRY_COOLDOWN_SECONDS",
    "EIATelemetryManager",
    "EIATelemetryReading",
    "EIATelemetrySnapshot",
    "TELEMETRY_FRESHNESS_FALLBACK",
    "TELEMETRY_FRESHNESS_LIVE",
    "TELEMETRY_FRESHNESS_REFRESHING",
    "TELEMETRY_FRESHNESS_STALE",
    "TelemetryFreshness",
    "VALID_TELEMETRY_FRESHNESS_STATES",
    "clear_last_good_iso_loads",
    "fetch_eia_region_load",
    "fetch_loads_for_iso_codes",
    "get_last_good_iso_load",
    "infer_telemetry_freshness",
    "probe_eia_region_load",
    "record_last_good_iso_load",
    "redact_eia_secret",
)


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_impl)))
