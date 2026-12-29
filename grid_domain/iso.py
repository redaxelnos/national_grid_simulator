"""Non-overlapping U.S. balancing authority (ISO) polygons and EIA-930 telemetry helpers."""

from __future__ import annotations

import logging
import math
import re
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.parse import quote

import numpy as np
import requests
import shapely
from requests.adapters import HTTPAdapter
from shapely import STRtree
from shapely.geometry import Point, Polygon

logger = logging.getLogger(__name__)

UNMAPPED_ISO_CODE = "UNMAPPED"
UNMAPPED_ISO_NAME = "Unmapped Balancing Authority"
BASELINE_REGION_LOAD_PCT = 70.0
EIA_CACHE_TTL_SECONDS = 3600
DEFAULT_EIA_MAX_WORKERS = 8
EIA_REGION_DATA_URL = "https://api.eia.gov/v2/electricity/rto/region-data/data/"
_EIA_PLACEHOLDER_KEY = "YOUR_EIA_API_KEY_HERE"
_API_KEY_QUERY_RE = re.compile(r"(api_key=)[^&\s'\"]+", re.IGNORECASE)


def _build_region(
    name: str,
    code: str,
    coords: list[tuple[float, float]],
    center: tuple[float, float],
) -> dict[str, Any]:
    polygon = Polygon(coords)
    shapely.prepare(polygon)
    return {
        "name": name,
        "code": code,
        "polygon": polygon,
        "bounds": polygon.bounds,
        "center": center,
    }


ISO_FOOTPRINTS: dict[str, dict[str, Any]] = {
    "PJM": _build_region(
        name="PJM Interconnection (Mid-Atlantic / East)",
        code="PJM",
        coords=[
            (-84.82, 36.55),
            (-73.9, 36.55),
            (-73.9, 40.5),
            (-74.25, 40.5),
            (-74.25, 41.0),
            (-75.35, 42.0),
            (-84.82, 42.0),
        ],
        center=(40.0, -79.5),
    ),
    "MISO": _build_region(
        name="MISO (Midwest ISO)",
        code="MISO",
        coords=[
            (-94.6, 28.9),
            (-88.5, 28.9),
            (-88.5, 34.98),
            (-90.3, 34.98),
            (-90.3, 36.68),
            (-84.82, 36.68),
            (-84.82, 42.0),
            (-82.4, 42.0),
            (-82.4, 48.0),
            (-96.5, 48.0),
            (-96.5, 43.5),
            (-94.6, 43.5),
        ],
        center=(41.5, -89.5),
    ),
    "CISO": _build_region(
        name="CAISO (California ISO)",
        code="CISO",
        coords=[
            (-124.5, 32.5),
            (-114.6, 32.5),
            (-114.6, 35.0),
            (-120.0, 39.0),
            (-120.0, 42.0),
            (-124.5, 42.0),
        ],
        center=(37.2, -119.5),
    ),
    "ERCOT": _build_region(
        name="ERCOT (Texas Reliability Entity)",
        code="ERCO",
        coords=[
            (-106.6, 25.8),
            (-94.6, 25.8),
            (-94.6, 33.6),
            (-100.0, 33.6),
            (-100.0, 36.5),
            (-103.0, 36.5),
            (-103.0, 32.0),
            (-106.6, 32.0),
        ],
        center=(31.5, -99.3),
    ),
    "SPP": _build_region(
        name="SPP (Southwest Power Pool)",
        code="SWPP",
        coords=[
            (-100.0, 33.6),
            (-94.6, 33.6),
            (-94.6, 43.5),
            (-96.5, 43.5),
            (-96.5, 49.0),
            (-104.0, 49.0),
            (-104.0, 44.3),
            (-103.0, 44.3),
            (-103.0, 36.5),
            (-100.0, 36.5),
        ],
        center=(38.5, -98.0),
    ),
    "NYISO": _build_region(
        name="NYISO (New York ISO)",
        code="NYIS",
        coords=[
            (-79.76, 42.0),
            (-75.35, 42.0),
            (-74.25, 41.0),
            (-74.25, 40.5),
            (-73.5, 40.5),
            (-73.5, 45.0),
            (-79.76, 45.0),
        ],
        center=(43.0, -75.5),
    ),
    "ISNE": _build_region(
        name="ISO-NE (New England ISO)",
        code="ISNE",
        coords=[
            (-73.5, 41.0),
            (-66.9, 41.0),
            (-66.9, 47.5),
            (-73.5, 47.5),
        ],
        center=(42.3, -71.5),
    ),
    "NW_BPAT": _build_region(
        name="Northwest - Bonneville Power Administration (WA / OR / ID)",
        code="BPAT",
        coords=[
            (-124.8, 42.0),
            (-111.0, 42.0),
            (-111.0, 44.3),
            (-116.0, 44.3),
            (-116.0, 49.0),
            (-124.8, 49.0),
        ],
        center=(45.5, -120.5),
    ),
    "NW_NWMT": _build_region(
        name="Northwest - NorthWestern Energy (Montana)",
        code="NWMT",
        coords=[
            (-116.0, 44.3),
            (-104.0, 44.3),
            (-104.0, 49.0),
            (-116.0, 49.0),
        ],
        center=(47.0, -110.0),
    ),
    "SW_AZPS": _build_region(
        name="Southwest - Arizona Public Service (AZ / NM)",
        code="AZPS",
        coords=[
            (-114.6, 31.3),
            (-106.6, 31.3),
            (-106.6, 32.0),
            (-103.0, 32.0),
            (-103.0, 37.0),
            (-114.6, 37.0),
        ],
        center=(34.2, -111.5),
    ),
    "SE_SOCO": _build_region(
        name="Southeast - Southern Company",
        code="SOCO",
        coords=[
            (-88.5, 31.0),
            (-80.8, 31.0),
            (-80.8, 32.05),
            (-83.35, 34.98),
            (-88.5, 34.98),
        ],
        center=(33.2, -85.0),
    ),
    "CAR_DUK": _build_region(
        name="Carolinas - Duke Energy",
        code="DUK",
        coords=[
            (-80.8, 32.05),
            (-75.4, 32.05),
            (-75.4, 36.55),
            (-81.65, 36.55),
            (-83.35, 34.98),
        ],
        center=(35.2, -80.5),
    ),
    "FLA_FPL": _build_region(
        name="Florida - Florida Power & Light",
        code="FPL",
        coords=[
            (-87.6, 24.5),
            (-79.8, 24.5),
            (-79.8, 31.0),
            (-87.6, 31.0),
        ],
        center=(27.8, -81.5),
    ),
    "TVA": _build_region(
        name="Tennessee Valley Authority (TVA)",
        code="TVA",
        coords=[
            (-90.3, 34.98),
            (-83.35, 34.98),
            (-81.65, 36.55),
            (-84.82, 36.55),
            (-84.82, 36.68),
            (-90.3, 36.68),
        ],
        center=(35.8, -86.3),
    ),
}


_UNMAPPED_ISO: tuple[str, str] = (UNMAPPED_ISO_CODE, UNMAPPED_ISO_NAME)
_ISO_POLYGONS: tuple[Polygon, ...] = tuple(data["polygon"] for data in ISO_FOOTPRINTS.values())
_ISO_CODES: tuple[str, ...] = tuple(data["code"] for data in ISO_FOOTPRINTS.values())
_KNOWN_ISO_CODES: frozenset[str] = frozenset(_ISO_CODES)
_ISO_NAMES: tuple[str, ...] = tuple(data["name"] for data in ISO_FOOTPRINTS.values())
_ISO_PAIRS: tuple[tuple[str, str], ...] = tuple(zip(_ISO_CODES, _ISO_NAMES, strict=True))
_NUM_ISO_POLYGONS = len(_ISO_POLYGONS)
_ISO_TREE = STRtree(_ISO_POLYGONS)
_ISO_ENTRIES: tuple[tuple[float, float, float, float, Polygon, tuple[str, str]], ...] = tuple(
    (
        data["bounds"][0],
        data["bounds"][1],
        data["bounds"][2],
        data["bounds"][3],
        data["polygon"],
        (data["code"], data["name"]),
    )
    for data in ISO_FOOTPRINTS.values()
)
_ALL_MIN_X = min(entry[0] for entry in _ISO_ENTRIES)
_ALL_MIN_Y = min(entry[1] for entry in _ISO_ENTRIES)
_ALL_MAX_X = max(entry[2] for entry in _ISO_ENTRIES)
_ALL_MAX_Y = max(entry[3] for entry in _ISO_ENTRIES)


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


def is_unmapped_iso(iso_code: str | None) -> bool:
    """Return True if the balancing authority code represents an unmapped area."""
    return not iso_code or str(iso_code).upper() == UNMAPPED_ISO_CODE


def resolve_site_iso(lon: float, lat: float) -> tuple[str, str]:
    """Resolve a single (lon, lat) point to its non-overlapping balancing authority.

    Returns (UNMAPPED_ISO_CODE, UNMAPPED_ISO_NAME) when the point falls outside all
    mapped balancing authority polygons instead of silently assigning MISO.
    """
    try:
        x = float(lon)
        y = float(lat)
    except (TypeError, ValueError):
        return _UNMAPPED_ISO

    if not (math.isfinite(x) and math.isfinite(y)):
        return _UNMAPPED_ISO

    if not (_ALL_MIN_X <= x <= _ALL_MAX_X and _ALL_MIN_Y <= y <= _ALL_MAX_Y):
        return _UNMAPPED_ISO

    pt: Point | None = None
    for minx, miny, maxx, maxy, polygon, pair in _ISO_ENTRIES:
        if minx <= x <= maxx and miny <= y <= maxy:
            if pt is None:
                pt = Point(x, y)
            if polygon.covers(pt):
                return pair

    return _UNMAPPED_ISO


def resolve_site_isos(lons: Iterable[Any], lats: Iterable[Any]) -> list[tuple[str, str]]:
    """Vectorized batch lookup resolving sequences of (lon, lat) to balancing authorities.

    Uses ``shapely.points`` and the module-level prepared ``STRtree`` spatial index
    with ``predicate="covered_by"`` (equivalent to ``polygon.covers(point)``).
    Preserves deterministic first-match ordering in ``ISO_FOOTPRINTS`` order on shared
    boundaries and returns ``(UNMAPPED_ISO_CODE, UNMAPPED_ISO_NAME)`` for missing,
    non-finite, non-numeric, or outside coordinates.
    """
    lon_arr = _coerce_coordinate_array(lons)
    lat_arr = _coerce_coordinate_array(lats)
    if len(lon_arr) != len(lat_arr):
        raise ValueError(
            f"lons and lats must have the same length (got {len(lon_arr)} and {len(lat_arr)})"
        )

    count = len(lon_arr)
    if count == 0:
        return []

    results: list[tuple[str, str]] = [_UNMAPPED_ISO] * count
    valid_mask = np.isfinite(lon_arr) & np.isfinite(lat_arr)
    if not np.any(valid_mask):
        return results

    if np.all(valid_mask):
        valid_indices: np.ndarray | None = None
        query_lons = lon_arr
        query_lats = lat_arr
    else:
        valid_indices = np.flatnonzero(valid_mask)
        query_lons = lon_arr[valid_indices]
        query_lats = lat_arr[valid_indices]

    pts = shapely.points(query_lons, query_lats)
    pt_indices, poly_indices = _ISO_TREE.query(pts, predicate="covered_by")
    if len(pt_indices) == 0:
        return results

    best_poly = np.full(len(query_lons), _NUM_ISO_POLYGONS, dtype=np.intp)
    np.minimum.at(best_poly, pt_indices, poly_indices)
    matched = np.flatnonzero(best_poly < _NUM_ISO_POLYGONS)

    if valid_indices is None:
        for pt_idx, poly_idx in zip(matched.tolist(), best_poly[matched].tolist(), strict=True):
            results[pt_idx] = _ISO_PAIRS[poly_idx]
    else:
        for orig_idx, poly_idx in zip(
            valid_indices[matched].tolist(), best_poly[matched].tolist(), strict=True
        ):
            results[orig_idx] = _ISO_PAIRS[poly_idx]

    return results


def get_iso_for_point(lon: float, lat: float) -> list[tuple[str, str]]:
    """Return a single-element list containing the governing balancing authority for (lon, lat)."""
    return [resolve_site_iso(lon, lat)]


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


def create_eia_http_session(pool_size: int = DEFAULT_EIA_MAX_WORKERS) -> requests.Session:
    """Create a requests.Session configured with a pooled HTTPAdapter for EIA-930 requests."""
    size = max(1, int(pool_size))
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=size, pool_maxsize=size)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def get_or_fetch_iso_load(
    iso_loads: dict[str, tuple[float, bool, str]],
    iso_code: str,
    fetch_fn: Callable[[str], tuple[float, bool, str]],
) -> tuple[float, bool, str]:
    """Return cached telemetry for iso_code, invoking fetch_fn only on a cache miss."""
    key = UNMAPPED_ISO_CODE if is_unmapped_iso(iso_code) else iso_code
    if key in iso_loads:
        return iso_loads[key]
    load = fetch_fn(iso_code)
    iso_loads[key] = load
    return load


def fetch_loads_for_iso_codes(
    iso_codes: Iterable[str],
    fetch_fn: Callable[[str], tuple[float, bool, str]],
    max_workers: int = DEFAULT_EIA_MAX_WORKERS,
) -> dict[str, tuple[float, bool, str]]:
    """Deduplicate unique ISO codes and fetch telemetry concurrently with a bounded thread pool."""
    unmapped_result = (
        BASELINE_REGION_LOAD_PCT,
        False,
        f"Baseline Load ({UNMAPPED_ISO_NAME})",
    )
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
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = {code: executor.submit(fetch_fn, code) for code in mapped_codes}
            for code, future in futures.items():
                fetched[code] = future.result()

    return {
        key: unmapped_result if key == UNMAPPED_ISO_CODE else fetched[key] for key in ordered_keys
    }
