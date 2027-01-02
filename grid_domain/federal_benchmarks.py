"""Traceable federal & state benchmark engine for EV charging site analysis.

Zero-synthetic-data module combining pre-cached county/state federal artifacts with
on-demand federal/state API lookups:
  - County Electrical Labor Ratio: BLS QCEW Open Data CSV API (NAICS 23821 Electrical Contractors)
  - Equipment & Civil Cost Escalation: BLS Producer Price Index API v2
      * PCU335313335313 (Switchgear and Switchboard Apparatus Manufacturing)
      * WPUSI012011 (Inputs to Construction Industries, Goods)
      * WPUFD432 (Final Demand: Construction for Government)
  - Commercial Utility Tariffs: OpenEI Utility Rate Database (URDB) REST API v8
      with EIA API v2 monthly state commercial electricity price fallback
  - Competitive Landscape & Pipeline: NLR / NREL Alternative Fuel Stations API v1
      (Active=E, Planned=P, Temporarily Unavailable=T)
  - Demographic Demand Context: U.S. Census Bureau ACS 5-Year County API
  - County / Tract FIPS Resolution: U.S. Census Bureau Geocoder API

Every computed metric carries explicit provenance (source agency, endpoint/series ID,
geography level, vintage period, and verification status). Missing API keys or
suppressed county cells are never silently fabricated.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import logging
import math
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, quote_plus

import requests
from requests.adapters import HTTPAdapter

try:
    from grid_domain.iso import redact_eia_secret as _redact_api_secret
except ImportError:
    _FALLBACK_API_KEY_QUERY_RE = re.compile(r"((?:[?&]key|api_key)=)[^&\s'\"]+", re.IGNORECASE)

    def _redact_api_secret(text: str, secret: str | None = None) -> str:
        """Fallback secret redactor when federal_benchmarks.py is loaded standalone."""
        redacted = _FALLBACK_API_KEY_QUERY_RE.sub(r"\1[REDACTED]", text or "")
        clean_secret = str(secret).strip() if secret else ""
        if clean_secret:
            redacted = redacted.replace(clean_secret, "[REDACTED]")
            for encoded_secret in (quote(clean_secret, safe=""), quote_plus(clean_secret)):
                if encoded_secret != clean_secret:
                    redacted = redacted.replace(encoded_secret, "[REDACTED]")
        return redacted


logger = logging.getLogger(__name__)

# ------------------------------------------------------------------------------
# Verified Official Federal API Endpoints & Series Identifiers
# ------------------------------------------------------------------------------
BLS_QCEW_INDUSTRY_URL = "https://data.bls.gov/cew/data/api/{year}/{qtr}/industry/{naics}.csv"
BLS_QCEW_AREA_URL = "https://data.bls.gov/cew/data/api/{year}/{qtr}/area/{area_fips}.csv"
BLS_API_V2_URL = "https://api.bls.gov/publicAPI/v2/timeseries/data/"
BLS_API_V1_URL = "https://api.bls.gov/publicAPI/v1/timeseries/data/"

BLS_PPI_SWITCHGEAR_SERIES = "PCU335313335313"
BLS_PPI_CONSTRUCTION_INPUTS_SERIES = "WPUSI012011"
BLS_PPI_GOV_CONSTRUCTION_SERIES = "WPUFD432"

EIA_RETAIL_SALES_URL = "https://api.eia.gov/v2/electricity/retail-sales/data/"
OPENEI_URDB_URL = "https://api.openei.org/utility_rates"

AFDC_NEAREST_URLS: tuple[str, ...] = (
    "https://developer.nlr.gov/api/alt-fuel-stations/v1/nearest.json",
    "https://developer.nrel.gov/api/alt-fuel-stations/v1/nearest.json",
)
CENSUS_GEOCODER_COORDS_URL = "https://geocoding.geo.census.gov/geocoder/geographies/coordinates"
CENSUS_ACS5_URL = "https://api.census.gov/data/{year}/acs/acs5"
SAM_WAGE_DETERMINATIONS_URL = "https://sam.gov/wage-determinations"

DEFAULT_HTTP_HEADERS = {
    "User-Agent": "NationalEVGridSimulator/1.0 (FederalBenchmarkEngine)",
    "Accept": "application/json, text/csv;q=0.9, */*;q=0.8",
}

DEFAULT_FEDERAL_SITE_WORKERS = 4
DEFAULT_FEDERAL_BATCH_MAX_WORKERS = 8


def create_federal_http_session(
    pool_size: int = DEFAULT_FEDERAL_BATCH_MAX_WORKERS,
) -> requests.Session:
    """Create a requests.Session configured with pooled HTTPAdapters for federal API lookups."""
    size = max(1, int(pool_size))
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=size, pool_maxsize=size)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


# Standard FIPS -> 2-letter USPS state abbreviation mapping
STATE_FIPS_TO_ABBR: dict[str, str] = {
    "01": "AL",
    "02": "AK",
    "04": "AZ",
    "05": "AR",
    "06": "CA",
    "08": "CO",
    "09": "CT",
    "10": "DE",
    "11": "DC",
    "12": "FL",
    "13": "GA",
    "15": "HI",
    "16": "ID",
    "17": "IL",
    "18": "IN",
    "19": "IA",
    "20": "KS",
    "21": "KY",
    "22": "LA",
    "23": "ME",
    "24": "MD",
    "25": "MA",
    "26": "MI",
    "27": "MN",
    "28": "MS",
    "29": "MO",
    "30": "MT",
    "31": "NE",
    "32": "NV",
    "33": "NH",
    "34": "NJ",
    "35": "NM",
    "36": "NY",
    "37": "NC",
    "38": "ND",
    "39": "OH",
    "40": "OK",
    "41": "OR",
    "42": "PA",
    "44": "RI",
    "45": "SC",
    "46": "SD",
    "47": "TN",
    "48": "TX",
    "49": "UT",
    "50": "VT",
    "51": "VA",
    "53": "WA",
    "54": "WV",
    "55": "WI",
    "56": "WY",
}

# Repository-relative data artifact paths (generated by scripts/refresh_federal_benchmarks.py)
_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = _REPO_ROOT / "data"
COUNTY_COST_FILENAME = "county_cost_indices.csv.gz"
STATE_RATES_FILENAME = "state_commercial_rates.json"
METADATA_FILENAME = "federal_cost_metadata.json"

# Proprietary / single-OEM network identifiers for open-network RFP scoring
_PROPRIETARY_NETWORK_TOKENS = ("tesla",)


# ------------------------------------------------------------------------------
# Typed Provenance & Result Models
# ------------------------------------------------------------------------------
@dataclass(frozen=True)
class ProvenanceItem:
    """Single auditable data source entry for RFP documentation."""

    domain: str
    agency: str
    dataset: str
    identifier: str
    vintage: str
    status: str  # "VERIFIED" | "FALLBACK" | "UNAVAILABLE"
    url: str = ""
    notes: str = ""


@dataclass(frozen=True)
class CountyCostIndex:
    """County-level construction cost multipliers derived from BLS QCEW & PPI."""

    county_fips: str
    state_abbr: str
    county_name: str
    resolution_level: (
        str  # "county_23821" | "county_238212" | "county_238" | "state_23821" | "unverified"
    )
    qcew_period: str
    electrical_avg_weekly_wage: float | None
    national_avg_weekly_wage: float | None
    electrical_wage_ratio: float | None
    dod_acf: float | None
    ppi_switchgear_latest: float | None
    ppi_switchgear_base: float | None
    ppi_switchgear_ratio: float | None
    ppi_civil_latest: float | None
    ppi_civil_base: float | None
    ppi_civil_ratio: float | None
    hardware_multiplier: float | None
    civil_multiplier: float | None
    make_ready_multiplier: float | None
    sam_dba_url: str
    status: str  # "VERIFIED" | "FALLBACK" | "UNAVAILABLE"
    notes: str = ""


@dataclass(frozen=True)
class TariffBenchmark:
    """Real commercial electricity tariff from OpenEI URDB v8 or EIA v2."""

    source: str  # "OpenEI URDB v8" | "EIA API v2 Retail Sales" | "Unverified"
    utility_name: str
    rate_schedule_name: str
    energy_rate_kwh: float | None
    demand_charge_kw: float | None
    fixed_monthly_charge: float | None
    vintage: str
    uri: str
    status: str  # "VERIFIED" | "FALLBACK" | "UNAVAILABLE"
    notes: str = ""


@dataclass(frozen=True)
class CompetitiveLandscape:
    """NLR / NREL AFDC competitive fast-charging & pipeline analysis."""

    radius_miles: float
    active_stations_5mi: int
    active_dcfc_ports_5mi: int
    active_stations_15mi: int
    active_dcfc_ports_15mi: int
    active_stations_25mi: int
    active_dcfc_ports_25mi: int
    planned_stations_15mi: int
    planned_dcfc_ports_15mi: int
    planned_stations_25mi: int
    planned_dcfc_ports_25mi: int
    temp_unavailable_stations_25mi: int
    network_hhi: float | None  # 0 to 10,000 Herfindahl-Hirschman Index by port share
    top_network_name: str
    top_network_share_pct: float | None
    open_network_port_share_pct: float | None
    nearest_active_name: str
    nearest_active_miles: float | None
    nearest_active_network: str
    nearest_planned_name: str
    nearest_planned_miles: float | None
    network_breakdown: dict[str, int] = field(default_factory=dict)
    status: str = "UNAVAILABLE"
    vintage: str = ""
    notes: str = ""


@dataclass(frozen=True)
class CountyDemandContext:
    """U.S. Census Bureau ACS 5-Year county demographic demand indicators."""

    county_fips: str
    county_name: str
    acs_year: int | None
    population: int | None
    median_household_income: float | None
    multi_unit_10plus_share_pct: float | None
    drove_alone_commute_share_pct: float | None
    status: str = "UNAVAILABLE"
    notes: str = ""


@dataclass(frozen=True)
class AdjustedCapexSummary:
    """County- and PPI-adjusted CAPEX delta relative to unadjusted baseline."""

    baseline_gross_capex: float
    adjusted_hardware_cost: float
    adjusted_civil_cost: float
    adjusted_make_ready_cost: float
    adjusted_gross_capex: float
    adjusted_30c_credit: float
    adjusted_net_capex: float
    capex_delta_dollars: float
    capex_delta_pct: float
    applied: bool
    formula_note: str


@dataclass(frozen=True)
class RFPSiteIntelligence:
    """Complete source-traceable benchmark packet for a single candidate site."""

    site_title: str
    county_fips: str
    state_abbr: str
    tract_geoid: str
    cost_index: CountyCostIndex
    tariff: TariffBenchmark
    competition: CompetitiveLandscape
    demographics: CountyDemandContext
    adjusted_capex: AdjustedCapexSummary | None
    justification_bullets: tuple[str, ...]
    provenance: tuple[ProvenanceItem, ...]
    retrieved_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ------------------------------------------------------------------------------
# Secret Resolution & Thread-Safe Artifact Cache
# ------------------------------------------------------------------------------
_ARTIFACT_LOCK = threading.Lock()
_ARTIFACT_CACHE: dict[str, Any] = {}


def _get_api_key(*env_or_secret_names: str) -> str | None:
    """Read an API key from Streamlit secrets (if running under Streamlit) or env vars."""
    try:
        import streamlit as st

        for name in env_or_secret_names:
            try:
                if name in st.secrets:
                    val = st.secrets[name]
                    if val is not None and str(val).strip():
                        return str(val).strip()
            except (OSError, KeyError, AttributeError, RuntimeError) as exc:
                logger.debug("Streamlit secret lookup skipped for %s: %s", name, exc)
    except ImportError:
        pass
    for name in env_or_secret_names:
        env_val = os.environ.get(name)
        if env_val is not None and env_val.strip():
            return env_val.strip()
    return None


def _clean_api_key(raw: str | None) -> str:
    """Trim whitespace, accidental quotes, or pasted 'KEY = value' prefixes from a CI secret."""
    if not raw:
        return ""
    val = str(raw).strip()
    if "=" in val:
        left, right = val.split("=", 1)
        if left.strip().replace("_", "").isalnum() and left.strip().isupper():
            val = right.strip()
    return val.strip().strip('"').strip("'").strip()


def _extract_eia_error_detail(resp: Any, api_key: str) -> str:
    """Extract redacted error code/message from an EIA API v2 error response."""
    status_code = getattr(resp, "status_code", "ERR")
    detail = f"HTTP {status_code}"
    try:
        body = resp.json()
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict):
                code = str(err.get("code") or "").strip()
                msg = str(err.get("message") or "").strip()
                detail = (
                    f"HTTP {status_code} ({code}: {msg})" if code else f"HTTP {status_code}: {msg}"
                )
            elif isinstance(err, str) and err.strip():
                detail = f"HTTP {status_code}: {err.strip()}"
    except (ValueError, AttributeError, TypeError):
        raw_text = getattr(resp, "text", None)
        snippet = (raw_text if isinstance(raw_text, str) else "").strip().replace("\n", " ")[:180]
        if snippet:
            detail = f"HTTP {status_code}: {snippet}"
    if api_key and api_key in detail:
        detail = detail.replace(api_key, "[REDACTED]")
    return detail


def _safe_float(value: Any, default: float | None = None) -> float | None:
    if value is None or isinstance(value, bool):
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    return num if math.isfinite(num) else default


def _safe_int(value: Any, default: int = 0) -> int:
    num = _safe_float(value, None)
    return round(num) if num is not None else default


def _extract_county_fips_from_tract(tract_geoid: Any) -> str:
    if tract_geoid is None:
        return ""
    digits = "".join(ch for ch in str(tract_geoid).strip() if ch.isdigit())
    if len(digits) >= 5:
        return digits[:5]
    return ""


def load_local_federal_artifacts(
    data_dir: Path | str | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    """Load pre-refreshed county cost CSV.gz, state EIA rates JSON, and metadata JSON."""
    base_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    cache_key = str(base_dir.resolve())
    with _ARTIFACT_LOCK:
        if cache_key in _ARTIFACT_CACHE:
            return _ARTIFACT_CACHE[cache_key]

    county_map: dict[str, dict[str, Any]] = {}
    state_rates: dict[str, dict[str, Any]] = {}
    metadata: dict[str, Any] = {}

    cost_path = base_dir / COUNTY_COST_FILENAME
    if cost_path.is_file():
        try:
            with gzip.open(cost_path, "rt", encoding="utf-8", newline="") as gz:
                reader = csv.DictReader(gz)
                for row in reader:
                    fips = str(row.get("county_fips", "")).strip().zfill(5)
                    if fips and fips.isdigit():
                        county_map[fips] = dict(row)
        except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
            logger.warning("Failed reading %s: %s", cost_path, exc)

    rates_path = base_dir / STATE_RATES_FILENAME
    if rates_path.is_file():
        try:
            raw_rates = json.loads(rates_path.read_text(encoding="utf-8"))
            if isinstance(raw_rates, dict):
                states_obj = raw_rates.get("states", raw_rates)
                if isinstance(states_obj, dict):
                    state_rates = {
                        str(k).upper(): dict(v)
                        for k, v in states_obj.items()
                        if isinstance(v, dict)
                    }
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Failed reading %s: %s", rates_path, exc)

    meta_path = base_dir / METADATA_FILENAME
    if meta_path.is_file():
        try:
            raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(raw_meta, dict):
                metadata = raw_meta
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Failed reading %s: %s", meta_path, exc)

    result = (county_map, state_rates, metadata)
    with _ARTIFACT_LOCK:
        _ARTIFACT_CACHE[cache_key] = result
    return result


# ------------------------------------------------------------------------------
# 1. County & Tract FIPS Resolution (U.S. Census Geocoder API)
# ------------------------------------------------------------------------------
def resolve_county_fips_from_coords(
    lat: float,
    lon: float,
    *,
    session: requests.Session | None = None,
    timeout: float = 6.0,
) -> tuple[str, str, str, str]:
    """Resolve (county_fips, state_abbr, county_name, tract_geoid) via U.S. Census Geocoder."""
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return "", "", "", ""
    http = session or requests
    try:
        resp = http.get(
            CENSUS_GEOCODER_COORDS_URL,
            params={
                "x": f"{lon:.6f}",
                "y": f"{lat:.6f}",
                "benchmark": "Public_AR_Current",
                "vintage": "Current_Current",
                "layers": "Counties,Census Tracts",
                "format": "json",
            },
            headers=DEFAULT_HTTP_HEADERS,
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        geogs = (
            payload.get("result", {}).get("geographies", {}) if isinstance(payload, dict) else {}
        )

        county_fips = ""
        county_name = ""
        tract_geoid = ""

        counties = geogs.get("Counties") or []
        if isinstance(counties, list) and counties:
            c0 = counties[0]
            county_fips = str(c0.get("GEOID") or "").strip().zfill(5)
            county_name = str(c0.get("NAME") or c0.get("BASENAME") or "").strip()

        tracts = geogs.get("Census Tracts") or []
        if isinstance(tracts, list) and tracts:
            t0 = tracts[0]
            tract_geoid = str(t0.get("GEOID") or "").strip()
            if not county_fips and len(tract_geoid) >= 5:
                county_fips = tract_geoid[:5]

        state_abbr = STATE_FIPS_TO_ABBR.get(county_fips[:2], "") if len(county_fips) == 5 else ""
        return county_fips, state_abbr, county_name, tract_geoid
    except (requests.RequestException, OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        logger.debug("Census Geocoder county lookup failed for (%.5f, %.5f): %s", lat, lon, exc)
        return "", "", "", ""


# ------------------------------------------------------------------------------
# 2. County Construction Cost Index (Local Artifact -> Live BLS QCEW + PPI)
# ------------------------------------------------------------------------------
_DIRECT_COUNTY_QCEW_LEVELS = frozenset({"county_23821", "county_238212", "county_238210"})
_QCEW_ELECTRICAL_PRIORITY: tuple[str, ...] = ("23821", "238212", "238210", "2382", "238")


def _candidate_qcew_periods(now: datetime | None = None) -> list[tuple[int, int]]:
    """Return recent (year, qtr) pairs ordered newest-first accounting for ~6mo BLS QCEW lag."""
    ref = now or datetime.now(UTC)
    # QCEW has an ~6 month publication lag; start from 2 quarters prior and walk back 8 quarters
    total_q = (ref.year * 4) + ((ref.month - 1) // 3) - 2
    periods: list[tuple[int, int]] = []
    for offset in range(8):
        q_idx = total_q - offset
        yr = q_idx // 4
        qtr = (q_idx % 4) + 1
        if yr >= 2022:
            periods.append((yr, qtr))
    return periods


def _fetch_live_qcew_area_wage(
    area_fips: str,
    *,
    preferred_industries: tuple[str, ...] = _QCEW_ELECTRICAL_PRIORITY,
    session: requests.Session | None = None,
    timeout: float = 8.0,
) -> tuple[float | None, str, str]:
    """Fetch private NAICS 23821 Electrical Contractors (or fallback) avg_wkly_wage from BLS QCEW area slice.

    Note: BLS QCEW splits 6-digit electrical contractors into BLS-only residential (238211)
    and nonresidential (238212) codes and publishes the combined industry under 5-digit 23821
    (6-digit 238210 returns HTTP 404 on QCEW Open Data).
    """
    http = session or requests
    target_set = set(preferred_industries)
    for yr, qtr in _candidate_qcew_periods():
        url = BLS_QCEW_AREA_URL.format(year=yr, qtr=qtr, area_fips=area_fips)
        try:
            resp = http.get(url, headers=DEFAULT_HTTP_HEADERS, timeout=timeout)
            if resp.status_code == 404:
                continue
            resp.raise_for_status()
            reader = csv.DictReader(io.StringIO(resp.text))
            wages_by_ind: dict[str, float] = {}
            for row in reader:
                if str(row.get("own_code", "")).strip() != "5":  # Private sector
                    continue
                if str(row.get("size_code", "0")).strip() not in (
                    "",
                    "0",
                ):  # All establishment sizes
                    continue
                if str(row.get("disclosure_code", "")).strip().upper() == "N":
                    continue
                ind = str(row.get("industry_code", "")).strip()
                if ind not in target_set or ind in wages_by_ind:
                    continue
                wage = _safe_float(row.get("avg_wkly_wage"), None)
                if wage is not None and wage > 0:
                    wages_by_ind[ind] = wage
            for ind in preferred_industries:
                if ind in wages_by_ind:
                    return wages_by_ind[ind], f"{yr} Q{qtr}", ind
        except (
            requests.RequestException,
            OSError,
            ValueError,
            KeyError,
            TypeError,
            csv.Error,
        ) as exc:
            logger.debug("BLS QCEW area fetch failed for %s (%s Q%s): %s", area_fips, yr, qtr, exc)
            continue
    return None, "", ""


def fetch_bls_ppi_series(
    series_ids: tuple[str, ...] = (
        BLS_PPI_SWITCHGEAR_SERIES,
        BLS_PPI_CONSTRUCTION_INPUTS_SERIES,
        BLS_PPI_GOV_CONSTRUCTION_SERIES,
    ),
    *,
    base_year: int = 2024,
    bls_api_key: str | None = None,
    session: requests.Session | None = None,
    timeout: float = 10.0,
) -> dict[str, dict[str, Any]]:
    """Fetch latest & base-year average values from BLS Public Data API (v2 with key, v1 fallback)."""
    key = bls_api_key if bls_api_key is not None else _get_api_key("BLS_API_KEY")
    now_year = datetime.now(UTC).year
    start_year = min(base_year, now_year - 2)
    payload: dict[str, Any] = {
        "seriesid": list(series_ids),
        "startyear": str(start_year),
        "endyear": str(now_year),
    }
    url = BLS_API_V2_URL if key else BLS_API_V1_URL
    if key:
        payload["registrationkey"] = key

    http = session or requests
    out: dict[str, dict[str, Any]] = {}
    try:
        resp = http.post(url, json=payload, headers=DEFAULT_HTTP_HEADERS, timeout=timeout)
        resp.raise_for_status()
        body = resp.json()
        if not isinstance(body, dict) or body.get("status") != "REQUEST_SUCCEEDED":
            return out
        series_list = body.get("Results", {}).get("series", [])
        for s_item in series_list:
            sid = str(s_item.get("seriesID", "")).strip()
            data_pts = s_item.get("data", [])
            if not sid or not isinstance(data_pts, list):
                continue
            valid_pts: list[tuple[int, int, float, str]] = []
            base_vals: list[float] = []
            for pt in data_pts:
                period = str(pt.get("period", "")).strip()
                if not period.startswith("M") or period == "M13":
                    continue
                yr = _safe_int(pt.get("year"), 0)
                mo = _safe_int(period[1:], 0)
                val = _safe_float(pt.get("value"), None)
                if yr <= 0 or mo <= 0 or val is None or val <= 0:
                    continue
                valid_pts.append((yr, mo, val, f"{yr}-{mo:02d}"))
                if yr == base_year:
                    base_vals.append(val)
            if not valid_pts:
                continue
            valid_pts.sort(key=lambda x: (x[0], x[1]))
            _latest_yr, _latest_mo, latest_val, latest_period = valid_pts[-1]
            # If base_year had no points, use earliest available year average
            if not base_vals:
                earliest_yr = valid_pts[0][0]
                base_vals = [v for y, _, v, _ in valid_pts if y == earliest_yr]
                effective_base_year = earliest_yr
            else:
                effective_base_year = base_year
            base_avg = sum(base_vals) / len(base_vals)
            ratio = round(latest_val / base_avg, 4) if base_avg > 0 else None
            out[sid] = {
                "series_id": sid,
                "latest_value": round(latest_val, 3),
                "latest_period": latest_period,
                "base_year": effective_base_year,
                "base_average": round(base_avg, 3),
                "ratio": ratio,
            }
    except (requests.RequestException, OSError, ValueError, KeyError, TypeError) as exc:
        logger.debug("BLS PPI API fetch failed: %s", _redact_api_secret(str(exc), key))
    return out


def resolve_county_cost_index(
    county_fips: str,
    *,
    county_name: str = "",
    data_dir: Path | str | None = None,
    allow_live_api: bool = True,
    session: requests.Session | None = None,
) -> CountyCostIndex:
    """Resolve traceable county construction cost multipliers from cached or live BLS data."""
    fips = "".join(ch for ch in str(county_fips or "").strip() if ch.isdigit())
    if len(fips) == 5:
        state_abbr = STATE_FIPS_TO_ABBR.get(fips[:2], "")
    else:
        fips = ""
        state_abbr = ""

    county_map, _, metadata = load_local_federal_artifacts(data_dir=data_dir)

    # Extract macro PPI scalars from local metadata if present
    ppi_meta = metadata.get("bls_ppi", {}) if isinstance(metadata, dict) else {}
    sw_info = ppi_meta.get(BLS_PPI_SWITCHGEAR_SERIES, {}) if isinstance(ppi_meta, dict) else {}
    civ_info = (
        ppi_meta.get(BLS_PPI_CONSTRUCTION_INPUTS_SERIES, {}) if isinstance(ppi_meta, dict) else {}
    )

    sw_latest = _safe_float(sw_info.get("latest_value"), None)
    sw_base = _safe_float(sw_info.get("base_average"), None)
    sw_ratio = _safe_float(sw_info.get("ratio"), None)
    civ_latest = _safe_float(civ_info.get("latest_value"), None)
    civ_base = _safe_float(civ_info.get("base_average"), None)
    civ_ratio = _safe_float(civ_info.get("ratio"), None)

    if fips and fips in county_map:
        rec = county_map[fips]
        c_name = county_name or str(rec.get("county_name") or f"County {fips}")
        res_level = str(rec.get("resolution_level") or "county_23821")
        qcew_period = str(rec.get("qcew_period") or metadata.get("qcew_period") or "")
        elec_wage = _safe_float(rec.get("electrical_avg_weekly_wage"), None)
        nat_wage = _safe_float(rec.get("national_avg_weekly_wage"), None)
        wage_ratio = _safe_float(rec.get("electrical_wage_ratio"), None)
        dod_acf = _safe_float(rec.get("dod_acf"), None)

        ppi_degraded = sw_ratio is None or civ_ratio is None or wage_ratio is None
        missing_components: list[str] = []
        if sw_ratio is None:
            missing_components.append(f"BLS PPI {BLS_PPI_SWITCHGEAR_SERIES} (defaulted to 1.0)")
        if civ_ratio is None:
            missing_components.append(
                f"BLS PPI {BLS_PPI_CONSTRUCTION_INPUTS_SERIES} (defaulted to 1.0)"
            )
        if dod_acf is None:
            missing_components.append("DoD Area Cost Factor (using QCEW electrical wage ratio)")

        eff_sw_ratio = sw_ratio if sw_ratio is not None else 1.0
        eff_civ_ratio = civ_ratio if civ_ratio is not None else 1.0
        eff_labor = wage_ratio if wage_ratio is not None else 1.0
        area_factor = dod_acf if dod_acf is not None else eff_labor

        hw_mult = round(eff_sw_ratio, 4) if sw_ratio is not None else None
        civ_mult = (
            round(area_factor * eff_civ_ratio, 4)
            if (wage_ratio is not None or dod_acf is not None) and civ_ratio is not None
            else None
        )
        mr_mult = (
            round((0.55 * eff_labor) + (0.45 * eff_sw_ratio), 4)
            if wage_ratio is not None and sw_ratio is not None
            else None
        )
        status = (
            "VERIFIED"
            if (res_level in _DIRECT_COUNTY_QCEW_LEVELS and not ppi_degraded)
            else "FALLBACK"
        )
        status = (
            "VERIFIED"
            if (res_level in _DIRECT_COUNTY_QCEW_LEVELS and not missing_components)
            else "FALLBACK"
        )
        notes = f"Loaded from federal county benchmark artifact ({res_level}, {qcew_period})."
        if missing_components:
            notes += f" Fallback components: {'; '.join(missing_components)}."
        return CountyCostIndex(
            county_fips=fips,
            state_abbr=state_abbr or str(rec.get("state_abbr") or ""),
            county_name=c_name,
            resolution_level=res_level,
            qcew_period=qcew_period,
            electrical_avg_weekly_wage=elec_wage,
            national_avg_weekly_wage=nat_wage,
            electrical_wage_ratio=wage_ratio,
            dod_acf=dod_acf,
            ppi_switchgear_latest=sw_latest,
            ppi_switchgear_base=sw_base,
            ppi_switchgear_ratio=sw_ratio,
            ppi_civil_latest=civ_latest,
            ppi_civil_base=civ_base,
            ppi_civil_ratio=civ_ratio,
            hardware_multiplier=hw_mult,
            civil_multiplier=civ_mult,
            make_ready_multiplier=mr_mult,
            sam_dba_url=SAM_WAGE_DETERMINATIONS_URL,
            status=status,
            notes=notes,
        )

    # Live on-demand fallback when county_cost_indices.csv.gz hasn't been generated yet
    if fips and allow_live_api:
        if sw_ratio is None or civ_ratio is None:
            live_ppi = fetch_bls_ppi_series(session=session)
            if BLS_PPI_SWITCHGEAR_SERIES in live_ppi:
                sw_info = live_ppi[BLS_PPI_SWITCHGEAR_SERIES]
                sw_latest = _safe_float(sw_info.get("latest_value"), None)
                sw_base = _safe_float(sw_info.get("base_average"), None)
                sw_ratio = _safe_float(sw_info.get("ratio"), None)
            if BLS_PPI_CONSTRUCTION_INPUTS_SERIES in live_ppi:
                civ_info = live_ppi[BLS_PPI_CONSTRUCTION_INPUTS_SERIES]
                civ_latest = _safe_float(civ_info.get("latest_value"), None)
                civ_base = _safe_float(civ_info.get("base_average"), None)
                civ_ratio = _safe_float(civ_info.get("ratio"), None)

        county_wage, q_period, ind_used = _fetch_live_qcew_area_wage(fips, session=session)
        res_level = f"county_{ind_used}" if county_wage is not None else "unverified"

        if county_wage is None and len(fips) == 5:
            state_wage, sq_period, s_ind = _fetch_live_qcew_area_wage(
                f"{fips[:2]}000", session=session
            )
            if state_wage is not None:
                county_wage = state_wage
                q_period = sq_period
                ind_used = s_ind
                res_level = f"state_{s_ind}"

        nat_pref = (ind_used, *_QCEW_ELECTRICAL_PRIORITY) if ind_used else _QCEW_ELECTRICAL_PRIORITY
        nat_wage, _, _ = _fetch_live_qcew_area_wage(
            "US000", preferred_industries=nat_pref, session=session
        )
        wage_ratio = (
            round(county_wage / nat_wage, 4)
            if (county_wage is not None and nat_wage is not None and nat_wage > 0)
            else None
        )
        missing_components: list[str] = []
        if sw_ratio is None:
            missing_components.append(f"BLS PPI {BLS_PPI_SWITCHGEAR_SERIES} (defaulted to 1.0)")
        if civ_ratio is None:
            missing_components.append(
                f"BLS PPI {BLS_PPI_CONSTRUCTION_INPUTS_SERIES} (defaulted to 1.0)"
            )
        missing_components.append("DoD Area Cost Factor (using QCEW electrical wage ratio)")

        eff_sw = sw_ratio if sw_ratio is not None else 1.0
        eff_civ = civ_ratio if civ_ratio is not None else 1.0

        if wage_ratio is not None or sw_ratio is not None:
            eff_labor = wage_ratio if wage_ratio is not None else 1.0
            hw_mult = round(eff_sw, 4) if sw_ratio is not None else None
            civ_mult = round(eff_labor * eff_civ, 4) if wage_ratio is not None else None
            mr_mult = (
                round((0.55 * eff_labor) + (0.45 * eff_sw), 4) if wage_ratio is not None else None
            )
            status = (
                "VERIFIED"
                if (res_level in _DIRECT_COUNTY_QCEW_LEVELS and not missing_components)
                else "FALLBACK"
            )
            notes = f"Live BLS QCEW ({res_level}, {q_period}) + BLS PPI lookup."
            if missing_components:
                notes += f" Fallback components: {'; '.join(missing_components)}."
            return CountyCostIndex(
                county_fips=fips,
                state_abbr=state_abbr,
                county_name=county_name or f"County {fips}",
                resolution_level=res_level,
                qcew_period=q_period,
                electrical_avg_weekly_wage=county_wage,
                national_avg_weekly_wage=nat_wage,
                electrical_wage_ratio=wage_ratio,
                dod_acf=None,
                ppi_switchgear_latest=sw_latest,
                ppi_switchgear_base=sw_base,
                ppi_switchgear_ratio=sw_ratio,
                ppi_civil_latest=civ_latest,
                ppi_civil_base=civ_base,
                ppi_civil_ratio=civ_ratio,
                hardware_multiplier=hw_mult,
                civil_multiplier=civ_mult,
                make_ready_multiplier=mr_mult,
                sam_dba_url=SAM_WAGE_DETERMINATIONS_URL,
                status=status,
                notes=notes,
            )

    return CountyCostIndex(
        county_fips=fips,
        state_abbr=state_abbr,
        county_name=county_name or ("Unknown County" if not fips else f"County {fips}"),
        resolution_level="unverified",
        qcew_period="",
        electrical_avg_weekly_wage=None,
        national_avg_weekly_wage=None,
        electrical_wage_ratio=None,
        dod_acf=None,
        ppi_switchgear_latest=sw_latest,
        ppi_switchgear_base=sw_base,
        ppi_switchgear_ratio=sw_ratio,
        ppi_civil_latest=civ_latest,
        ppi_civil_base=civ_base,
        ppi_civil_ratio=civ_ratio,
        hardware_multiplier=round(sw_ratio, 4) if sw_ratio is not None else None,
        civil_multiplier=None,
        make_ready_multiplier=None,
        sam_dba_url=SAM_WAGE_DETERMINATIONS_URL,
        status="UNAVAILABLE",
        notes="Run scripts/refresh_federal_benchmarks.py or enable live BLS lookup to populate county cost indices.",
    )


# ------------------------------------------------------------------------------
# 3. Real Commercial Electricity Tariffs (OpenEI URDB v8 -> EIA API v2)
# ------------------------------------------------------------------------------
def _extract_urdb_blended_rates(
    item: Mapping[str, Any],
) -> tuple[float | None, float | None, float | None]:
    """Parse mean tiered energy rate ($/kWh), peak demand charge ($/kW), and fixed fee ($/mo)."""
    energy_rates: list[float] = []
    raw_ers = item.get("energyratestructure")
    if isinstance(raw_ers, list):
        for period in raw_ers:
            if isinstance(period, list):
                for tier in period:
                    if isinstance(tier, Mapping):
                        base = _safe_float(tier.get("rate"), None)
                        adj = _safe_float(tier.get("adj"), 0.0) or 0.0
                        if base is not None and (base + adj) > 0:
                            energy_rates.append(base + adj)

    demand_rates: list[float] = []
    for key in ("demandratestructure", "flatdemandstructure"):
        raw_drs = item.get(key)
        if isinstance(raw_drs, list):
            for period in raw_drs:
                if isinstance(period, list):
                    for tier in period:
                        if isinstance(tier, Mapping):
                            base = _safe_float(tier.get("rate"), None)
                            adj = _safe_float(tier.get("adj"), 0.0) or 0.0
                            if base is not None and (base + adj) > 0:
                                demand_rates.append(base + adj)

    energy_kwh = round(sum(energy_rates) / len(energy_rates), 4) if energy_rates else None
    demand_kw = round(max(demand_rates), 2) if demand_rates else None
    fixed_mo = _safe_float(item.get("fixedchargefirstmeter"), None)
    if fixed_mo is not None:
        fixed_units = str(item.get("fixedchargeunits") or "$/month").lower()
        if "day" in fixed_units:
            fixed_mo = round(fixed_mo * 30.4375, 2)
        else:
            fixed_mo = round(fixed_mo, 2)
    return energy_kwh, demand_kw, fixed_mo


def fetch_site_tariff(
    lat: float,
    lon: float,
    state_abbr: str = "",
    *,
    openei_api_key: str | None = None,
    eia_api_key: str | None = None,
    data_dir: Path | str | None = None,
    allow_live_api: bool = True,
    session: requests.Session | None = None,
    timeout: float = 8.0,
) -> TariffBenchmark:
    """Fetch commercial tariff from OpenEI URDB v8, falling back to EIA v2 monthly state commercial rate."""
    http = session or requests
    urdb_key = (
        openei_api_key
        if openei_api_key is not None
        else _get_api_key("OPENEI_API_KEY", "NREL_API_KEY")
    )

    # Tier 1: OpenEI Utility Rate Database (URDB) REST API v8
    if allow_live_api and urdb_key and math.isfinite(lat) and math.isfinite(lon):
        try:
            resp = http.get(
                OPENEI_URDB_URL,
                params={
                    "version": "8",
                    "format": "json",
                    "detail": "full",
                    "sector": "Commercial",
                    "approved": "true",
                    "lat": f"{lat:.5f}",
                    "lon": f"{lon:.5f}",
                    "limit": "15",
                    "api_key": urdb_key,
                },
                headers=DEFAULT_HTTP_HEADERS,
                timeout=timeout,
            )
            resp.raise_for_status()
            payload = resp.json()
            items = payload.get("items", []) if isinstance(payload, dict) else []
            if isinstance(items, list) and items:
                # Prefer is_default=True and Bundled service, newest startdate
                def _rank_urdb(rec: Mapping[str, Any]) -> tuple[int, int, float]:
                    is_def = 1 if rec.get("is_default") else 0
                    is_bundled = 1 if str(rec.get("servicetype", "")).lower() == "bundled" else 0
                    sdate = _safe_float(rec.get("startdate"), 0.0) or 0.0
                    return (is_def, is_bundled, sdate)

                items_sorted = sorted(
                    [it for it in items if isinstance(it, Mapping)],
                    key=_rank_urdb,
                    reverse=True,
                )
                for candidate in items_sorted:
                    e_rate, d_rate, f_mo = _extract_urdb_blended_rates(candidate)
                    if e_rate is not None or d_rate is not None:
                        sdate = _safe_float(candidate.get("startdate"), None)
                        vintage = (
                            datetime.fromtimestamp(sdate, tz=UTC).strftime("%Y-%m-%d")
                            if sdate and sdate > 0
                            else "Current Approved"
                        )
                        return TariffBenchmark(
                            source="OpenEI URDB v8",
                            utility_name=str(candidate.get("utility") or "Local Utility"),
                            rate_schedule_name=str(candidate.get("name") or "Commercial Schedule"),
                            energy_rate_kwh=e_rate,
                            demand_charge_kw=d_rate,
                            fixed_monthly_charge=f_mo,
                            vintage=vintage,
                            uri=str(candidate.get("uri") or OPENEI_URDB_URL),
                            status="VERIFIED",
                            notes="Approved commercial rate schedule retrieved by site coordinates from DOE/OpenEI URDB v8.",
                        )
        except (requests.RequestException, OSError, ValueError, KeyError, TypeError) as exc:
            logger.debug("OpenEI URDB v8 lookup failed: %s", _redact_api_secret(str(exc), urdb_key))

    # Tier 2A: Cached monthly EIA v2 commercial retail price artifact
    st_code = str(state_abbr or "").strip().upper()
    _, state_rates, _ = load_local_federal_artifacts(data_dir=data_dir)
    if st_code and st_code in state_rates:
        rec = state_rates[st_code]
        rate_kwh = _safe_float(rec.get("price_usd_kwh"), None)
        if rate_kwh is not None and rate_kwh > 0:
            period = str(rec.get("period") or "")
            return TariffBenchmark(
                source="EIA API v2 Retail Sales",
                utility_name=f"{st_code} Statewide Commercial Average",
                rate_schedule_name=f"EIA Form 826/861M Commercial ({st_code})",
                energy_rate_kwh=round(rate_kwh, 4),
                demand_charge_kw=None,
                fixed_monthly_charge=None,
                vintage=period,
                uri=EIA_RETAIL_SALES_URL,
                status="VERIFIED",
                notes=f"Monthly statewide commercial retail electricity price ({period}) from cached EIA API v2 table.",
            )

    # Tier 2B: Live EIA API v2 Electricity Retail Sales (monthly commercial sector via X-Params header)
    eia_key = eia_api_key if eia_api_key is not None else _get_api_key("EIA_API_KEY")
    if allow_live_api and eia_key and st_code:
        try:
            x_params = json.dumps(
                {
                    "frequency": "monthly",
                    "data": ["price"],
                    "facets": {"sectorid": ["COM"], "stateid": [st_code]},
                    "sort": [{"column": "period", "direction": "desc"}],
                    "length": 6,
                },
                separators=(",", ":"),
            )
            resp = http.get(
                EIA_RETAIL_SALES_URL,
                params={"api_key": eia_key},
                headers={
                    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36",
                    "Accept": "application/json",
                    "X-Params": x_params,
                },
                timeout=timeout,
            )
            if resp.status_code in (400, 403):
                resp = http.get(
                    EIA_RETAIL_SALES_URL,
                    params=[
                        ("api_key", eia_key),
                        ("frequency", "monthly"),
                        ("data[0]", "price"),
                        ("facets[sectorid][]", "COM"),
                        ("facets[stateid][]", st_code),
                        ("sort[0][column]", "period"),
                        ("sort[0][direction]", "desc"),
                        ("length", "6"),
                    ],
                    headers=DEFAULT_HTTP_HEADERS,
                    timeout=timeout,
                )
            resp.raise_for_status()
            rows = resp.json().get("response", {}).get("data", [])
            for row in rows:
                cents = _safe_float(row.get("price"), None)
                if cents is not None and cents > 0:
                    period = str(row.get("period") or "")
                    return TariffBenchmark(
                        source="EIA API v2 Retail Sales",
                        utility_name=f"{row.get('stateDescription') or st_code} Commercial Average",
                        rate_schedule_name=f"EIA Monthly Commercial Retail ({st_code})",
                        energy_rate_kwh=round(cents / 100.0, 4),
                        demand_charge_kw=None,
                        fixed_monthly_charge=None,
                        vintage=period,
                        uri=EIA_RETAIL_SALES_URL,
                        status="VERIFIED",
                        notes=f"Live monthly commercial electricity price ({cents:.2f} cents/kWh, period {period}) from EIA API v2.",
                    )
        except (requests.RequestException, OSError, ValueError, KeyError, TypeError) as exc:
            logger.debug(
                "EIA API v2 retail-sales lookup failed for %s: %s",
                st_code,
                _redact_api_secret(str(exc), eia_key),
            )

    return TariffBenchmark(
        source="Unverified",
        utility_name="Unavailable (Configure OPENEI_API_KEY or EIA_API_KEY)",
        rate_schedule_name="ISO Commercial Preset Fallback",
        energy_rate_kwh=None,
        demand_charge_kw=None,
        fixed_monthly_charge=None,
        vintage="",
        uri="",
        status="UNAVAILABLE",
        notes="No live URDB or EIA commercial rate available; retaining app ISO commercial preset.",
    )


EIA_EPM_TABLE_56A_URL = "https://www.eia.gov/electricity/monthly/epm_table_grapher.php?t=epmt_5_6_a"
EIA_861M_BULK_URLS: tuple[tuple[str, str], ...] = (
    ("csv", "https://www.eia.gov/electricity/data/eia861m/csv/sales_revenue.csv"),
    ("xlsx", "https://www.eia.gov/electricity/data/eia861m/xls/sales_revenue.xlsx"),
    ("xlsx", "https://www.eia.gov/electricity/monthly/xls/table_5_06_a.xlsx"),
)
_RETRYABLE_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})
DEFAULT_EIA_MAX_ATTEMPTS = 3
DEFAULT_EIA_BACKOFF_BASE = 1.0
_BROWSER_LIKE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

_STATE_NAME_TO_ABBR: dict[str, str] = {
    "alabama": "AL",
    "alaska": "AK",
    "arizona": "AZ",
    "arkansas": "AR",
    "california": "CA",
    "colorado": "CO",
    "connecticut": "CT",
    "delaware": "DE",
    "district of columbia": "DC",
    "florida": "FL",
    "georgia": "GA",
    "hawaii": "HI",
    "idaho": "ID",
    "illinois": "IL",
    "indiana": "IN",
    "iowa": "IA",
    "kansas": "KS",
    "kentucky": "KY",
    "louisiana": "LA",
    "maine": "ME",
    "maryland": "MD",
    "massachusetts": "MA",
    "michigan": "MI",
    "minnesota": "MN",
    "mississippi": "MS",
    "missouri": "MO",
    "montana": "MT",
    "nebraska": "NE",
    "nevada": "NV",
    "new hampshire": "NH",
    "new jersey": "NJ",
    "new mexico": "NM",
    "new york": "NY",
    "north carolina": "NC",
    "north dakota": "ND",
    "ohio": "OH",
    "oklahoma": "OK",
    "oregon": "OR",
    "pennsylvania": "PA",
    "rhode island": "RI",
    "south carolina": "SC",
    "south dakota": "SD",
    "tennessee": "TN",
    "texas": "TX",
    "utah": "UT",
    "vermont": "VT",
    "virginia": "VA",
    "washington": "WA",
    "west virginia": "WV",
    "wisconsin": "WI",
    "wyoming": "WY",
}

_MONTH_NAME_TO_NUM: dict[str, str] = {
    "january": "01",
    "february": "02",
    "march": "03",
    "april": "04",
    "may": "05",
    "june": "06",
    "july": "07",
    "august": "08",
    "september": "09",
    "october": "10",
    "november": "11",
    "december": "12",
}


def _parse_eia_epm_table_56a_html(html_text: str) -> tuple[dict[str, dict[str, Any]], str]:
    """Parse EIA Electric Power Monthly Table 5.6.A HTML for latest commercial state rates."""
    import re
    from html.parser import HTMLParser

    class _TableExtractor(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.in_row = False
            self.in_cell = False
            self.current_row: list[str] = []
            self.current_cell: list[str] = []
            self.rows: list[list[str]] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            t = tag.lower()
            if t == "tr":
                self.in_row = True
                self.current_row = []
            elif t in ("td", "th") and self.in_row:
                self.in_cell = True
                self.current_cell = []

        def handle_endtag(self, tag: str) -> None:
            t = tag.lower()
            if t in ("td", "th") and self.in_cell:
                self.in_cell = False
                cell_text = " ".join("".join(self.current_cell).split())
                self.current_row.append(cell_text)
            elif t == "tr" and self.in_row:
                self.in_row = False
                if self.current_row:
                    self.rows.append(self.current_row)

        def handle_data(self, data: str) -> None:
            if self.in_cell:
                self.current_cell.append(data)

    period = ""
    m = re.search(
        r"(January|February|March|April|May|June|July|August|September|October|November|December)\s+(20\d{2})",
        html_text,
        re.IGNORECASE,
    )
    if m:
        mo_num = _MONTH_NAME_TO_NUM.get(m.group(1).lower(), "")
        if mo_num:
            period = f"{m.group(2)}-{mo_num}"

    parser = _TableExtractor()
    parser.feed(html_text)

    states_out: dict[str, dict[str, Any]] = {}
    for row in parser.rows:
        if len(row) < 4:
            continue
        state_key = re.sub(r"[^a-z\s]", "", row[0].lower()).strip()
        state_key = " ".join(state_key.split())
        st_abbr = _STATE_NAME_TO_ABBR.get(state_key)
        if not st_abbr or st_abbr in states_out:
            continue
        cents = _safe_float(row[3].replace(",", ""), None)
        if cents is None or cents <= 0:
            continue
        states_out[st_abbr] = {
            "state_abbr": st_abbr,
            "state_name": row[0].strip(),
            "period": period or "Latest EPM 5.6.A",
            "price_cents_kwh": round(cents, 2),
            "price_usd_kwh": round(cents / 100.0, 4),
            "units": "cents per kilowatt-hour",
        }
    return states_out, period


def _request_with_backoff(
    http: Any,
    url: str,
    *,
    params: Any = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
    max_attempts: int = DEFAULT_EIA_MAX_ATTEMPTS,
    backoff_base: float = DEFAULT_EIA_BACKOFF_BASE,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Any:
    """Execute a bounded GET request with exponential backoff on transient errors.

    Returns immediately on HTTP 403 (Akamai WAF) or other non-retryable 4xx codes
    so callers can advance to the next fallback source promptly.
    """
    attempts = max(1, int(max_attempts))
    last_exc: Exception | None = None
    last_resp: Any = None

    for attempt in range(1, attempts + 1):
        try:
            resp = http.get(url, params=params, headers=headers, timeout=timeout)
            last_resp = resp
            is_ok = getattr(resp, "ok", False) or getattr(resp, "status_code", 500) == 200
            status_code = getattr(resp, "status_code", 500)
            if is_ok or status_code not in _RETRYABLE_HTTP_STATUSES:
                return resp
        except requests.RequestException as exc:
            last_exc = exc

        if attempt < attempts:
            delay = max(0.0, float(backoff_base)) * (2 ** (attempt - 1))
            if delay > 0:
                sleep_fn(delay)

    if last_resp is not None:
        return last_resp
    assert last_exc is not None
    raise last_exc


def _col_letters_to_index(col_letters: str) -> int:
    idx = 0
    for ch in col_letters:
        if "A" <= ch <= "Z":
            idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return max(0, idx - 1)


def _read_xlsx_first_sheet_rows(xlsx_bytes: bytes) -> list[list[str]]:
    """Parse rows from the first worksheet of an .xlsx workbook using Python stdlib only."""
    try:
        with zipfile.ZipFile(io.BytesIO(xlsx_bytes)) as zf:
            shared_strings: list[str] = []
            if "xl/sharedStrings.xml" in zf.namelist():
                ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
                for si in ss_root.iter():
                    if si.tag.endswith("}si") or si.tag == "si":
                        text_parts = [
                            node.text or ""
                            for node in si.iter()
                            if node.tag.endswith("}t") or node.tag == "t"
                        ]
                        shared_strings.append("".join(text_parts))

            sheet_names = sorted(
                name
                for name in zf.namelist()
                if name.startswith("xl/worksheets/sheet") and name.endswith(".xml")
            )
            if not sheet_names:
                return []

            sheet_root = ET.fromstring(zf.read(sheet_names[0]))
            rows: list[list[str]] = []
            for row_el in sheet_root.iter():
                if not (row_el.tag.endswith("}row") or row_el.tag == "row"):
                    continue
                row_vals: list[str] = []
                for cell in row_el:
                    if not (cell.tag.endswith("}c") or cell.tag == "c"):
                        continue
                    ref = cell.attrib.get("r", "")
                    letters = "".join(ch for ch in ref if ch.isalpha()).upper()
                    col_idx = _col_letters_to_index(letters) if letters else len(row_vals)
                    while len(row_vals) <= col_idx:
                        row_vals.append("")

                    cell_type = cell.attrib.get("t", "")
                    val_text = ""
                    if cell_type == "inlineStr":
                        val_text = "".join(
                            n.text or ""
                            for n in cell.iter()
                            if n.tag.endswith("}t") or n.tag == "t"
                        )
                    else:
                        v_el = next(
                            (n for n in cell if n.tag.endswith("}v") or n.tag == "v"),
                            None,
                        )
                        if v_el is not None and v_el.text is not None:
                            if cell_type == "s":
                                try:
                                    val_text = shared_strings[int(v_el.text)]
                                except (ValueError, IndexError):
                                    val_text = ""
                            else:
                                val_text = v_el.text
                    row_vals[col_idx] = val_text.strip()
                if any(v for v in row_vals):
                    rows.append(row_vals)
            return rows
    except (zipfile.BadZipFile, ET.ParseError, KeyError, ValueError, OSError):
        return []


def _normalize_state_abbr(raw_state: str) -> str:
    cleaned = raw_state.strip()
    upper = cleaned.upper()
    valid_states = set(STATE_FIPS_TO_ABBR.values())
    if upper in valid_states:
        return upper
    state_key = " ".join(re.sub(r"[^a-z\s]", "", cleaned.lower()).split())
    return _STATE_NAME_TO_ABBR.get(state_key, "")


def _parse_eia_861m_tabular_rows(
    rows: list[list[str]],
) -> tuple[dict[str, dict[str, Any]], str]:
    """Extract latest monthly commercial state prices from Form EIA-861M CSV/XLSX rows."""
    if not rows:
        return {}, ""

    valid_states = set(STATE_FIPS_TO_ABBR.values())
    abbr_to_name = {abbr: name.title() for name, abbr in _STATE_NAME_TO_ABBR.items()}
    abbr_to_name["DC"] = "District of Columbia"

    # Strategy 1: Form EIA-861M sales_revenue table with Year, Month, State, and Commercial Price columns
    header_idx: int | None = None
    col_map: dict[str, int] = {}
    for idx, row in enumerate(rows[:15]):
        norm_cells = [" ".join(c.lower().split()) for c in row]
        has_state = any(c in ("state", "state code", "stateid") for c in norm_cells)
        has_year = any("year" in c for c in norm_cells)
        has_month = any("month" in c for c in norm_cells)
        if has_state and has_year and has_month:
            header_idx = idx
            for c_idx, cell in enumerate(norm_cells):
                if cell in ("state", "state code", "stateid") and "state" not in col_map:
                    col_map["state"] = c_idx
                elif "year" in cell and "year" not in col_map:
                    col_map["year"] = c_idx
                elif "month" in cell and "month" not in col_map:
                    col_map["month"] = c_idx
                elif ("commercial" in cell and "price" in cell) or cell in (
                    "com_price",
                    "commercial_price",
                    "commercial cents/kwh",
                ):
                    col_map["com_price"] = c_idx
            # Multi-row header fallback (EIA-861M Excel puts "COMMERCIAL" on row above "Price")
            if "com_price" not in col_map and idx > 0:
                prev_row = [" ".join(c.lower().split()) for c in rows[idx - 1]]
                active_sector = ""
                for c_idx, cell in enumerate(norm_cells):
                    if c_idx < len(prev_row) and prev_row[c_idx]:
                        active_sector = prev_row[c_idx]
                    if "commercial" in active_sector and "price" in cell:
                        col_map["com_price"] = c_idx
                        break
            break

    if header_idx is not None and {"state", "year", "month", "com_price"}.issubset(col_map):
        latest_by_state: dict[str, tuple[tuple[int, int], float]] = {}
        for row in rows[header_idx + 1 :]:
            max_needed = max(col_map.values())
            if len(row) <= max_needed:
                continue
            st_abbr = _normalize_state_abbr(row[col_map["state"]])
            if st_abbr not in valid_states:
                continue
            yr_val = _safe_int(row[col_map["year"]])
            mo_val = _safe_int(row[col_map["month"]])
            cents = _safe_float(row[col_map["com_price"]].replace(",", ""))
            if yr_val < 2000 or not (1 <= mo_val <= 12) or cents is None or cents <= 0:
                continue
            ym = (yr_val, mo_val)
            prev = latest_by_state.get(st_abbr)
            if prev is None or ym > prev[0]:
                latest_by_state[st_abbr] = (ym, cents)

        if len(latest_by_state) >= 45:
            states_out: dict[str, dict[str, Any]] = {}
            latest_period = ""
            for st_abbr, ((yr_val, mo_val), cents) in sorted(latest_by_state.items()):
                period_str = f"{yr_val:04d}-{mo_val:02d}"
                if period_str > latest_period:
                    latest_period = period_str
                states_out[st_abbr] = {
                    "state_abbr": st_abbr,
                    "state_name": abbr_to_name.get(st_abbr, st_abbr),
                    "period": period_str,
                    "price_cents_kwh": round(cents, 2),
                    "price_usd_kwh": round(cents / 100.0, 4),
                    "units": "cents per kilowatt-hour",
                }
            return states_out, latest_period

    # Strategy 2: EPM Table 5.6.A Excel layout [State, Res Current, Res Prior, Com Current, ...]
    period = ""
    for row in rows[:10]:
        joined = " ".join(row)
        m = re.search(
            r"(January|February|March|April|May|June|July|August|September|October|November|December)\s+(20\d{2})",
            joined,
            re.IGNORECASE,
        )
        if m:
            mo_num = _MONTH_NAME_TO_NUM.get(m.group(1).lower(), "")
            if mo_num:
                period = f"{m.group(2)}-{mo_num}"
                break

    epm_states: dict[str, dict[str, Any]] = {}
    for row in rows:
        if len(row) < 4:
            continue
        st_abbr = _normalize_state_abbr(row[0])
        if not st_abbr or st_abbr in epm_states:
            continue
        cents = _safe_float(row[3].replace(",", ""))
        if cents is None or cents <= 0:
            continue
        epm_states[st_abbr] = {
            "state_abbr": st_abbr,
            "state_name": row[0].strip() or abbr_to_name.get(st_abbr, st_abbr),
            "period": period or "Latest Form EIA-861M",
            "price_cents_kwh": round(cents, 2),
            "price_usd_kwh": round(cents / 100.0, 4),
            "units": "cents per kilowatt-hour",
        }
    return epm_states, period


def _parse_eia_861m_csv(csv_text: str) -> tuple[dict[str, dict[str, Any]], str]:
    rows = list(csv.reader(io.StringIO(csv_text)))
    return _parse_eia_861m_tabular_rows(rows)


def _parse_eia_861m_xlsx(xlsx_bytes: bytes) -> tuple[dict[str, dict[str, Any]], str]:
    rows = _read_xlsx_first_sheet_rows(xlsx_bytes)
    return _parse_eia_861m_tabular_rows(rows)


def _fetch_state_rates_from_eia_861m_bulk(
    http: Any,
    *,
    timeout: float = 45.0,
    max_attempts: int = DEFAULT_EIA_MAX_ATTEMPTS,
    backoff_base: float = DEFAULT_EIA_BACKOFF_BASE,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any] | None:
    """Fallback to official Form EIA-861M bulk CSV/Excel downloads (non-API endpoint)."""
    for fmt, url in EIA_861M_BULK_URLS:
        try:
            resp = _request_with_backoff(
                http,
                url,
                headers={
                    **_BROWSER_LIKE_HEADERS,
                    "Accept": "text/csv,application/vnd.openxmlformats-officedocument.spreadsheetml.sheet,*/*;q=0.8",
                },
                timeout=timeout,
                max_attempts=max_attempts,
                backoff_base=backoff_base,
                sleep_fn=sleep_fn,
            )
            if not (getattr(resp, "ok", False) or getattr(resp, "status_code", 500) == 200):
                logger.warning(
                    "EIA Form 861M bulk (%s) returned HTTP %s.",
                    fmt,
                    getattr(resp, "status_code", "ERR"),
                )
                continue
            if fmt == "csv":
                states_out, period = _parse_eia_861m_csv(resp.text)
            else:
                states_out, period = _parse_eia_861m_xlsx(resp.content)
            if len(states_out) >= 45:
                logger.info(
                    "Fetched latest monthly EIA commercial electricity prices for %d states/DC "
                    "from Form EIA-861M bulk %s (%s).",
                    len(states_out),
                    fmt.upper(),
                    period or "latest",
                )
                return {
                    "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
                    "source": url,
                    "sector": "COM",
                    "frequency": "monthly",
                    "states": dict(sorted(states_out.items())),
                }
            logger.warning(
                "EIA Form 861M bulk (%s) parsed only %d states; trying next source.",
                fmt,
                len(states_out),
            )
        except requests.RequestException as exc:
            logger.warning("EIA Form 861M bulk (%s) request error: %s", fmt, type(exc).__name__)
    return None


def fetch_all_state_commercial_rates(
    *,
    eia_api_key: str | None = None,
    session: requests.Session | None = None,
    timeout: float = 20.0,
    retry_status_codes: Collection[int] | None = None,
    max_attempts: int = 1,
    backoff_base: float = 0.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    include_bulk_861m_fallback: bool = False,
) -> tuple[dict[str, Any], str]:
    """Fetch latest monthly commercial electricity rates for all 50 states + DC from EIA.

    Returns ``(payload_dict, error_message)`` where ``error_message`` is empty on success.
    Tries EIA API v2 via ``X-Params`` header, ``X-Api-Key`` header, standard query params,
    optionally Form EIA-861M bulk CSV/Excel downloads, and finally EIA's official
    Electric Power Monthly Table 5.6.A HTML.
    """
    http = session or requests
    raw_key = eia_api_key if eia_api_key is not None else _get_api_key("EIA_API_KEY")
    clean_key = _clean_api_key(raw_key)

    last_err = "EIA_API_KEY not configured."
    resp: Any = None

    if clean_key:
        x_params_json = json.dumps(
            {
                "frequency": "monthly",
                "data": ["price"],
                "facets": {"sectorid": ["COM"]},
                "sort": [{"column": "period", "direction": "desc"}],
                "length": 600,
            },
            separators=(",", ":"),
        )
        bracket_params = [
            ("api_key", clean_key),
            ("frequency", "monthly"),
            ("data[0]", "price"),
            ("facets[sectorid][]", "COM"),
            ("sort[0][column]", "period"),
            ("sort[0][direction]", "desc"),
            ("length", "600"),
        ]
        attempts = [
            (
                "X-Params header",
                [("api_key", clean_key)],
                {**_BROWSER_LIKE_HEADERS, "Accept": "application/json", "X-Params": x_params_json},
            ),
            (
                "X-Api-Key + X-Params headers",
                None,
                {
                    **_BROWSER_LIKE_HEADERS,
                    "Accept": "application/json",
                    "X-Api-Key": clean_key,
                    "X-Params": x_params_json,
                },
            ),
            (
                "query params",
                bracket_params,
                {**_BROWSER_LIKE_HEADERS, "Accept": "application/json"},
            ),
        ]
        for label, params, headers in attempts:
            try:
                candidate = _request_with_backoff(
                    http,
                    EIA_RETAIL_SALES_URL,
                    params=params,
                    headers=headers,
                    timeout=timeout,
                    max_attempts=max_attempts,
                    backoff_base=backoff_base,
                    sleep_fn=sleep_fn,
                )
                if getattr(candidate, "ok", False) or getattr(candidate, "status_code", 500) == 200:
                    resp = candidate
                    break
                status_code = getattr(candidate, "status_code", None)
                detail = _extract_eia_error_detail(candidate, clean_key)
                last_err = f"EIA API v2 ({label}) returned {detail}"
                if retry_status_codes is not None and status_code not in retry_status_codes:
                    break
            except (requests.RequestException, OSError, ValueError, KeyError, TypeError) as exc:
                last_err = f"EIA API v2 ({label}) failed ({type(exc).__name__})"
                break

    if resp is not None:
        try:
            payload_json = resp.json()
            response_obj = payload_json.get("response") if isinstance(payload_json, dict) else None
            rows = response_obj.get("data", []) if isinstance(response_obj, dict) else []
            valid_states = set(STATE_FIPS_TO_ABBR.values())
            states_out: dict[str, dict[str, Any]] = {}
            for row in rows:
                st_id = str(row.get("stateid") or "").strip().upper()
                if st_id not in valid_states or st_id in states_out:
                    continue
                cents = _safe_float(row.get("price"), None)
                if cents is None or cents <= 0:
                    continue
                states_out[st_id] = {
                    "state_abbr": st_id,
                    "state_name": str(row.get("stateDescription") or st_id),
                    "period": str(row.get("period") or ""),
                    "price_cents_kwh": round(cents, 2),
                    "price_usd_kwh": round(cents / 100.0, 4),
                    "units": str(row.get("price-units") or "cents per kilowatt-hour"),
                }
            if states_out:
                return (
                    {
                        "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
                        "source": EIA_RETAIL_SALES_URL,
                        "sector": "COM",
                        "frequency": "monthly",
                        "states": dict(sorted(states_out.items())),
                    },
                    "",
                )
            last_err = "EIA API v2 returned 0 valid state commercial rate rows."
        except (requests.RequestException, OSError, ValueError, KeyError, TypeError) as exc:
            last_err = f"Failed parsing EIA API v2 JSON ({type(exc).__name__})"

    # Optional fallback: official Form EIA-861M bulk CSV/Excel downloads (bypasses api.eia.gov WAF)
    if include_bulk_861m_fallback:
        bulk_payload = _fetch_state_rates_from_eia_861m_bulk(
            http,
            timeout=max(45.0, float(timeout)),
            max_attempts=max_attempts,
            backoff_base=backoff_base,
            sleep_fn=sleep_fn,
        )
        if bulk_payload is not None:
            return bulk_payload, ""

    # Fallback: official EIA Electric Power Monthly Table 5.6.A HTML
    try:
        epm_resp = _request_with_backoff(
            http,
            EIA_EPM_TABLE_56A_URL,
            headers={
                **_BROWSER_LIKE_HEADERS,
                "Accept": "text/html,application/xhtml+xml,*/*;q=0.8",
            },
            timeout=timeout,
            max_attempts=max_attempts,
            backoff_base=backoff_base,
            sleep_fn=sleep_fn,
        )
        if getattr(epm_resp, "ok", False) or getattr(epm_resp, "status_code", 500) == 200:
            states_out, _period = _parse_eia_epm_table_56a_html(epm_resp.text)
            if len(states_out) >= 45:
                return (
                    {
                        "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
                        "source": EIA_EPM_TABLE_56A_URL,
                        "sector": "COM",
                        "frequency": "monthly",
                        "states": dict(sorted(states_out.items())),
                    },
                    "",
                )
            last_err = f"EIA EPM Table 5.6.A parsed only {len(states_out)} states."
        else:
            last_err = f"{last_err}; EIA EPM Table 5.6.A returned HTTP {getattr(epm_resp, 'status_code', 'ERR')}"
    except (requests.RequestException, OSError, ValueError, KeyError, TypeError) as exc:
        last_err = f"{last_err}; EIA EPM Table 5.6.A failed ({type(exc).__name__})"

    return (
        {
            "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
            "source": EIA_RETAIL_SALES_URL,
            "sector": "COM",
            "frequency": "monthly",
            "states": {},
        },
        last_err,
    )


def inject_runtime_state_rates(
    state_rates_payload: Mapping[str, Any],
    *,
    data_dir: Path | str | None = None,
) -> int:
    """Update the in-memory federal artifact cache with newly fetched 51-state EIA rates."""
    base_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    county_map, existing_rates, metadata = load_local_federal_artifacts(data_dir=base_dir)
    raw_states = state_rates_payload.get("states", {})
    if not isinstance(raw_states, Mapping) or not raw_states:
        return len(existing_rates)

    updated_rates = {
        str(k).upper(): dict(v) for k, v in raw_states.items() if isinstance(v, Mapping)
    }
    updated_meta = dict(metadata)
    updated_meta["eia_state_count"] = len(updated_rates)
    updated_meta["generated_at"] = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    sources = dict(updated_meta.get("sources") or {})
    sources["eia_retail_sales"] = str(state_rates_payload.get("source") or EIA_RETAIL_SALES_URL)
    updated_meta["sources"] = sources

    cache_key = str(base_dir.resolve())
    with _ARTIFACT_LOCK:
        _ARTIFACT_CACHE[cache_key] = (county_map, updated_rates, updated_meta)
    return len(updated_rates)


def build_updated_metadata_payload(
    state_rates_payload: Mapping[str, Any],
    *,
    data_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Return an updated copy of data/federal_cost_metadata.json reflecting the fetched EIA state count."""
    _, _, metadata = load_local_federal_artifacts(data_dir=data_dir)
    updated = dict(metadata)
    raw_states = state_rates_payload.get("states", {})
    state_count = len(raw_states) if isinstance(raw_states, Mapping) else 0
    updated["generated_at"] = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    updated["eia_state_count"] = state_count
    sources = dict(updated.get("sources") or {})
    sources["eia_retail_sales"] = str(state_rates_payload.get("source") or EIA_RETAIL_SALES_URL)
    updated["sources"] = sources
    return updated


# ------------------------------------------------------------------------------
# 4. Competitive Landscape & Planned Pipeline (NLR / NREL AFDC API v1)
# ------------------------------------------------------------------------------
def fetch_competitive_landscape(
    lat: float,
    lon: float,
    *,
    radius_miles: float = 25.0,
    nrel_api_key: str | None = None,
    allow_live_api: bool = True,
    session: requests.Session | None = None,
    timeout: float = 8.0,
) -> CompetitiveLandscape:
    """Query NLR/NREL AFDC v1 for active (E), planned (P), and temporarily down (T) DCFC stations."""
    empty = CompetitiveLandscape(
        radius_miles=radius_miles,
        active_stations_5mi=0,
        active_dcfc_ports_5mi=0,
        active_stations_15mi=0,
        active_dcfc_ports_15mi=0,
        active_stations_25mi=0,
        active_dcfc_ports_25mi=0,
        planned_stations_15mi=0,
        planned_dcfc_ports_15mi=0,
        planned_stations_25mi=0,
        planned_dcfc_ports_25mi=0,
        temp_unavailable_stations_25mi=0,
        network_hhi=None,
        top_network_name="N/A",
        top_network_share_pct=None,
        open_network_port_share_pct=None,
        nearest_active_name="None within radius",
        nearest_active_miles=None,
        nearest_active_network="",
        nearest_planned_name="None within radius",
        nearest_planned_miles=None,
        network_breakdown={},
        status="UNAVAILABLE",
        vintage="",
        notes="Configure NREL_API_KEY (or AFDC_API_KEY) to enable live competitive DCFC & planned pipeline analysis.",
    )
    if not (allow_live_api and math.isfinite(lat) and math.isfinite(lon)):
        return empty

    api_key = (
        nrel_api_key
        if nrel_api_key is not None
        else _get_api_key("NREL_API_KEY", "AFDC_API_KEY", "DATA_GOV_API_KEY")
    )
    if not api_key:
        return empty

    http = session or requests
    payload: dict[str, Any] | None = None
    last_err = ""
    params = {
        "api_key": api_key,
        "latitude": f"{lat:.5f}",
        "longitude": f"{lon:.5f}",
        "radius": f"{radius_miles:.1f}",
        "fuel_type": "ELEC",
        "access": "public",
        "status": "E,P,T",
        "ev_charging_level": "dc_fast",
        "limit": "200",
    }

    for endpoint in AFDC_NEAREST_URLS:
        try:
            resp = http.get(endpoint, params=params, headers=DEFAULT_HTTP_HEADERS, timeout=timeout)
            resp.raise_for_status()
            body = resp.json()
            if isinstance(body, dict) and "fuel_stations" in body:
                payload = body
                break
        except (requests.RequestException, OSError, ValueError, KeyError, TypeError) as exc:
            last_err = _redact_api_secret(str(exc), api_key)
            continue

    if payload is None:
        return CompetitiveLandscape(
            **{**asdict(empty), "notes": f"AFDC API v1 request failed: {last_err[:140]}"}
        )

    stations = payload.get("fuel_stations") or []
    a5_s = a5_p = a15_s = a15_p = a25_s = a25_p = 0
    p15_s = p15_p = p25_s = p25_p = 0
    t25_s = 0
    net_ports: Counter[str] = Counter()
    open_ports = 0
    total_active_ports = 0

    nearest_active_name = "None within 25 mi"
    nearest_active_miles: float | None = None
    nearest_active_net = ""
    nearest_planned_name = "None within 25 mi"
    nearest_planned_miles: float | None = None
    latest_updated = ""

    for stn in stations:
        if not isinstance(stn, Mapping):
            continue
        status_code = str(stn.get("status_code") or "").strip().upper()
        dist = _safe_float(stn.get("distance"), None)
        if dist is None:
            continue
        ports = max(0, _safe_int(stn.get("ev_dc_fast_num"), 0))
        # Do not fabricate synthetic port counts (e.g. ports = 4) when planned stations omit ev_dc_fast_num.
        net_name = str(stn.get("ev_network") or "Non-Networked").strip() or "Non-Networked"
        stn_name = str(stn.get("station_name") or "Unnamed Station").strip()
        upd = str(stn.get("updated_at") or "").strip()
        if upd > latest_updated:
            latest_updated = upd

        if status_code == "E":
            if dist <= 25.0:
                a25_s += 1
                a25_p += ports
                net_ports[net_name] += max(ports, 1)
                total_active_ports += max(ports, 1)
                if not any(tok in net_name.lower() for tok in _PROPRIETARY_NETWORK_TOKENS):
                    open_ports += max(ports, 1)
            if dist <= 15.0:
                a15_s += 1
                a15_p += ports
            if dist <= 5.0:
                a5_s += 1
                a5_p += ports
            if nearest_active_miles is None or dist < nearest_active_miles:
                nearest_active_miles = round(dist, 2)
                nearest_active_name = stn_name
                nearest_active_net = net_name
        elif status_code == "P":
            if dist <= 25.0:
                p25_s += 1
                p25_p += ports
            if dist <= 15.0:
                p15_s += 1
                p15_p += ports
            if nearest_planned_miles is None or dist < nearest_planned_miles:
                nearest_planned_miles = round(dist, 2)
                nearest_planned_name = stn_name
        elif status_code == "T" and dist <= 25.0:
            t25_s += 1

    # Compute Herfindahl-Hirschman Index (HHI, 0-10,000) across active network port shares
    hhi: float | None = None
    top_net_name = "None"
    top_net_share: float | None = None
    open_share: float | None = None
    if total_active_ports > 0 and net_ports:
        hhi = round(
            sum(((cnt / total_active_ports) * 100.0) ** 2 for cnt in net_ports.values()),
            0,
        )
        top_net_name, top_cnt = net_ports.most_common(1)[0]
        top_net_share = round((top_cnt / total_active_ports) * 100.0, 1)
        open_share = round((open_ports / total_active_ports) * 100.0, 1)

    vintage_str = latest_updated[:10] if latest_updated else "Unavailable"
    return CompetitiveLandscape(
        radius_miles=radius_miles,
        active_stations_5mi=a5_s,
        active_dcfc_ports_5mi=a5_p,
        active_stations_15mi=a15_s,
        active_dcfc_ports_15mi=a15_p,
        active_stations_25mi=a25_s,
        active_dcfc_ports_25mi=a25_p,
        planned_stations_15mi=p15_s,
        planned_dcfc_ports_15mi=p15_p,
        planned_stations_25mi=p25_s,
        planned_dcfc_ports_25mi=p25_p,
        temp_unavailable_stations_25mi=t25_s,
        network_hhi=hhi,
        top_network_name=top_net_name,
        top_network_share_pct=top_net_share,
        open_network_port_share_pct=open_share,
        nearest_active_name=nearest_active_name,
        nearest_active_miles=nearest_active_miles,
        nearest_active_network=nearest_active_net,
        nearest_planned_name=nearest_planned_name,
        nearest_planned_miles=nearest_planned_miles,
        network_breakdown=dict(net_ports.most_common(6)),
        status="VERIFIED",
        vintage=vintage_str,
        notes=f"Live NLR/NREL AFDC v1 query ({len(stations)} DCFC records within {radius_miles:.0f} mi).",
    )


# ------------------------------------------------------------------------------
# 5. County Demographic Demand Context (U.S. Census ACS 5-Year API)
# ------------------------------------------------------------------------------
def fetch_county_acs_context(
    county_fips: str,
    *,
    census_api_key: str | None = None,
    allow_live_api: bool = True,
    session: requests.Session | None = None,
    timeout: float = 7.0,
) -> CountyDemandContext:
    """Fetch county population, median income, multi-unit share, and drove-alone share via Census ACS 5-Year API."""
    fips = "".join(ch for ch in str(county_fips or "").strip() if ch.isdigit())
    empty = CountyDemandContext(
        county_fips=fips,
        county_name="Unavailable",
        acs_year=None,
        population=None,
        median_household_income=None,
        multi_unit_10plus_share_pct=None,
        drove_alone_commute_share_pct=None,
        status="UNAVAILABLE",
        notes="County FIPS unavailable or live Census ACS lookup disabled.",
    )
    if not (allow_live_api and len(fips) == 5):
        return empty

    state_f, county_f = fips[:2], fips[2:]
    key = census_api_key if census_api_key is not None else _get_api_key("CENSUS_API_KEY")
    http = session or requests
    vars_list = (
        "NAME,B01003_001E,B19013_001E,"
        "B25024_001E,B25024_007E,B25024_008E,B25024_009E,"
        "B08301_001E,B08301_003E"
    )

    for acs_year in (2024, 2023, 2022):
        params: dict[str, str] = {
            "get": vars_list,
            "for": f"county:{county_f}",
            "in": f"state:{state_f}",
        }
        if key:
            params["key"] = key
        try:
            resp = http.get(
                CENSUS_ACS5_URL.format(year=acs_year),
                params=params,
                headers=DEFAULT_HTTP_HEADERS,
                timeout=timeout,
            )
            if resp.status_code == 404:
                continue
            resp.raise_for_status()
            rows = resp.json()
            if not isinstance(rows, list) or len(rows) < 2:
                continue
            rec = dict(zip(rows[0], rows[1], strict=True))
            pop = _safe_int(rec.get("B01003_001E"), 0)
            mhi = _safe_float(rec.get("B19013_001E"), None)
            if mhi is not None and mhi < 0:
                mhi = None
            h_tot = _safe_float(rec.get("B25024_001E"), None)
            h_multi = sum(
                _safe_float(rec.get(c), 0.0) or 0.0
                for c in ("B25024_007E", "B25024_008E", "B25024_009E")
            )
            multi_pct = round((h_multi / h_tot) * 100.0, 1) if (h_tot and h_tot > 0) else None
            c_tot = _safe_float(rec.get("B08301_001E"), None)
            c_alone = _safe_float(rec.get("B08301_003E"), None)
            alone_pct = (
                round((c_alone / c_tot) * 100.0, 1)
                if (c_tot and c_tot > 0 and c_alone is not None)
                else None
            )
            return CountyDemandContext(
                county_fips=fips,
                county_name=str(rec.get("NAME") or f"County {fips}"),
                acs_year=acs_year,
                population=pop if pop > 0 else None,
                median_household_income=round(mhi, 0) if mhi is not None else None,
                multi_unit_10plus_share_pct=multi_pct,
                drove_alone_commute_share_pct=alone_pct,
                status="VERIFIED",
                notes=f"U.S. Census Bureau ACS {acs_year} 5-Year County Estimates.",
            )
        except (
            requests.RequestException,
            OSError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
        ) as exc:
            logger.debug(
                "Census ACS %s fetch failed for %s: %s",
                acs_year,
                fips,
                _redact_api_secret(str(exc), key),
            )
            continue
    return empty


# ------------------------------------------------------------------------------
# 6. Auditable County-Adjusted CAPEX & RFP Justification Engine
# ------------------------------------------------------------------------------
def compute_adjusted_capex_breakdown(
    financials: Mapping[str, Any],
    cost_index: CountyCostIndex,
) -> AdjustedCapexSummary | None:
    """Apply verified county QCEW + BLS PPI multipliers to baseline CAPEX components."""
    base_hw = _safe_float(financials.get("hardware_cost"), None)
    base_civ = _safe_float(financials.get("civil_cost"), None)
    base_mr = _safe_float(financials.get("make_ready_cost"), None)
    base_gross = _safe_float(financials.get("gross_capex"), None)
    if (
        base_hw is None
        or base_civ is None
        or base_mr is None
        or base_gross is None
        or base_gross <= 0
    ):
        return None

    hw_m = cost_index.hardware_multiplier
    civ_m = cost_index.civil_multiplier
    mr_m = cost_index.make_ready_multiplier
    if hw_m is None and civ_m is None and mr_m is None:
        return AdjustedCapexSummary(
            baseline_gross_capex=round(base_gross, 2),
            adjusted_hardware_cost=round(base_hw, 2),
            adjusted_civil_cost=round(base_civ, 2),
            adjusted_make_ready_cost=round(base_mr, 2),
            adjusted_gross_capex=round(base_gross, 2),
            adjusted_30c_credit=round(
                _safe_float(financials.get("section_30c_credit"), 0.0) or 0.0, 2
            ),
            adjusted_net_capex=round(
                _safe_float(financials.get("net_capex"), base_gross) or base_gross, 2
            ),
            capex_delta_dollars=0.0,
            capex_delta_pct=0.0,
            applied=False,
            formula_note="No verified county/PPI multipliers available; baseline CAPEX unchanged.",
        )

    eff_hw_m = hw_m if hw_m is not None else 1.0
    eff_civ_m = civ_m if civ_m is not None else 1.0
    eff_mr_m = mr_m if mr_m is not None else 1.0

    adj_hw = round(base_hw * eff_hw_m, 2)
    adj_civ = round(base_civ * eff_civ_m, 2)
    adj_mr = round(base_mr * eff_mr_m, 2)
    adj_gross = round(adj_hw + adj_civ + adj_mr, 2)

    # Recompute Section 30C credit proportionally if site qualified in baseline financials
    base_credit = _safe_float(financials.get("section_30c_credit"), 0.0) or 0.0
    ports = max(1, _safe_int(financials.get("ports"), 4))
    if base_credit > 0:
        rate = 0.30 if financials.get("pwa_met", True) else 0.06
        adj_credit = round(min(adj_gross * rate, ports * 100000.0), 2)
    else:
        adj_credit = 0.0
    adj_net = round(max(0.0, adj_gross - adj_credit), 2)

    delta_usd = round(adj_gross - base_gross, 2)
    delta_pct = round((delta_usd / base_gross) * 100.0, 1)
    return AdjustedCapexSummary(
        baseline_gross_capex=round(base_gross, 2),
        adjusted_hardware_cost=adj_hw,
        adjusted_civil_cost=adj_civ,
        adjusted_make_ready_cost=adj_mr,
        adjusted_gross_capex=adj_gross,
        adjusted_30c_credit=adj_credit,
        adjusted_net_capex=adj_net,
        capex_delta_dollars=delta_usd,
        capex_delta_pct=delta_pct,
        applied=True,
        formula_note=(
            f"HW x{eff_hw_m:.3f} (BLS {BLS_PPI_SWITCHGEAR_SERIES}) · "
            f"Civil x{eff_civ_m:.3f} (QCEW/ACF x {BLS_PPI_CONSTRUCTION_INPUTS_SERIES}) · "
            f"Make-Ready x{eff_mr_m:.3f} (55% QCEW NAICS 23821 + 45% Switchgear PPI)"
        ),
    )


def build_rfp_justification_points(
    site: Mapping[str, Any],
    cost_index: CountyCostIndex,
    tariff: TariffBenchmark,
    competition: CompetitiveLandscape,
    demographics: CountyDemandContext,
    adjusted_capex: AdjustedCapexSummary | None,
) -> tuple[str, ...]:
    """Generate concise, auditable RFP justification statements strictly from verified fields."""
    points: list[str] = []

    if competition.status == "VERIFIED":
        if competition.active_dcfc_ports_5mi == 0 and competition.planned_stations_15mi == 0:
            points.append(
                f"Verified Whitespace (NLR AFDC): 0 active public DCFC ports within 5 mi and 0 planned "
                f"pipeline sites within 15 mi (nearest active hub: {competition.nearest_active_miles} mi)."
            )
        else:
            points.append(
                f"Competitive Footprint (NLR AFDC): {competition.active_dcfc_ports_5mi} active ports within 5 mi, "
                f"{competition.active_dcfc_ports_15mi} within 15 mi; {competition.planned_stations_15mi} planned "
                f"pipeline station(s) within 15 mi ({competition.temp_unavailable_stations_25mi} temporarily offline within 25 mi)."
            )
        if (
            competition.network_hhi is not None
            and competition.open_network_port_share_pct is not None
        ):
            conc_label = (
                "highly concentrated"
                if competition.network_hhi >= 2500
                else (
                    "moderately concentrated" if competition.network_hhi >= 1500 else "competitive"
                )
            )
            points.append(
                f"Market Structure (HHI {competition.network_hhi:.0f} — {conc_label}): "
                f"{competition.top_network_name} holds {competition.top_network_share_pct:.1f}% of active 25-mi ports; "
                f"open non-proprietary network share is {competition.open_network_port_share_pct:.1f}%."
            )

    if cost_index.status != "UNAVAILABLE" and cost_index.electrical_wage_ratio is not None:
        wage_dir = "above" if cost_index.electrical_wage_ratio >= 1.0 else "below"
        pct_diff = abs((cost_index.electrical_wage_ratio - 1.0) * 100.0)
        capex_note = (
            f" -> {adjusted_capex.capex_delta_pct:+.1f}% vs. flat national CAPEX."
            if (adjusted_capex and adjusted_capex.applied)
            else "."
        )
        points.append(
            f"Regional Construction Cost Basis (BLS QCEW {cost_index.qcew_period}, {cost_index.resolution_level}): "
            f"{cost_index.county_name} electrical contractor wages run {pct_diff:.1f}% {wage_dir} U.S. baseline "
            f"(ratio {cost_index.electrical_wage_ratio:.2f}x){capex_note}"
        )

    if tariff.status != "UNAVAILABLE" and tariff.energy_rate_kwh is not None:
        demand_part = (
            f", peak demand ${tariff.demand_charge_kw:.2f}/kW"
            if tariff.demand_charge_kw is not None
            else ""
        )
        points.append(
            f"Verified Commercial Tariff ({tariff.source}, {tariff.vintage}): "
            f"{tariff.utility_name} — {tariff.rate_schedule_name} at ${tariff.energy_rate_kwh:.4f}/kWh{demand_part}."
        )

    if demographics.status == "VERIFIED":
        parts: list[str] = []
        if demographics.population is not None:
            parts.append(f"pop. {demographics.population:,}")
        if demographics.median_household_income is not None:
            parts.append(f"median income ${demographics.median_household_income:,.0f}")
        if demographics.multi_unit_10plus_share_pct is not None:
            parts.append(
                f"{demographics.multi_unit_10plus_share_pct:.1f}% in 10+ unit multi-family housing"
            )
        if parts:
            points.append(
                f"County Demand Profile (Census ACS {demographics.acs_year} 5-Yr, {demographics.county_name}): "
                + ", ".join(parts)
                + "."
            )

    raw_30c = site.get("is_30c_eligible", False)
    if (
        raw_30c is not None
        and not (isinstance(raw_30c, float) and math.isnan(raw_30c))
        and bool(raw_30c)
    ):
        points.append(
            "Federal Credit & PWA Alignment: Tract flagged eligible for IRS Section 30C; "
            f"verify county Davis-Bacon prevailing wage schedule at {SAM_WAGE_DETERMINATIONS_URL} for 30% credit tier."
        )

    return tuple(points)


@dataclass
class _SiteLookupContext:
    """Normalized site metadata resolved before running concurrent federal lookups."""

    site_title: str
    lat: float | None
    lon: float | None
    tract_geoid: str
    county_fips: str
    state_abbr: str
    county_name: str

    @property
    def lat_or_nan(self) -> float:
        return self.lat if self.lat is not None else math.nan

    @property
    def lon_or_nan(self) -> float:
        return self.lon if self.lon is not None else math.nan

    @property
    def needs_geocoding(self) -> bool:
        return bool(
            not self.county_fips
            and self.lat is not None
            and self.lon is not None
            and math.isfinite(self.lat)
            and math.isfinite(self.lon)
        )


def _extract_site_lookup_context(site: Mapping[str, Any]) -> _SiteLookupContext:
    site_title = str(site.get("site_title") or site.get("site_name") or "Candidate Site").strip()
    lat = _safe_float(site.get("source_lat", site.get("lat")), math.nan)
    lon = _safe_float(site.get("source_lon", site.get("lon")), math.nan)

    tract_geoid = str(site.get("tract_geoid") or "").strip()
    county_fips = _extract_county_fips_from_tract(tract_geoid)
    if not county_fips:
        raw_county = str(site.get("county_fips") or "").strip()
        if raw_county.isdigit() and len(raw_county) == 5:
            county_fips = raw_county
    state_abbr = STATE_FIPS_TO_ABBR.get(county_fips[:2], "") if len(county_fips) == 5 else ""
    if not state_abbr:
        raw_state = str(site.get("state_abbr") or "").strip().upper()
        if len(raw_state) == 2 and raw_state in STATE_FIPS_TO_ABBR.values():
            state_abbr = raw_state
    county_name = str(site.get("county_name") or "").strip()

    return _SiteLookupContext(
        site_title=site_title,
        lat=lat,
        lon=lon,
        tract_geoid=tract_geoid,
        county_fips=county_fips,
        state_abbr=state_abbr,
        county_name=county_name,
    )


def _apply_geocoder_result(
    ctx: _SiteLookupContext, geocoder_result: tuple[str, str, str, str]
) -> None:
    g_fips, g_state, g_name, g_tract = geocoder_result
    if g_fips:
        ctx.county_fips = g_fips
        ctx.state_abbr = g_state or ctx.state_abbr
        ctx.county_name = g_name
        if not ctx.tract_geoid or ctx.tract_geoid.lower() == "unverified":
            ctx.tract_geoid = g_tract or ctx.tract_geoid


def _unavailable_cost_index(
    county_fips: str,
    state_abbr: str,
    county_name: str,
    error_detail: str = "",
) -> CountyCostIndex:
    fips = "".join(ch for ch in str(county_fips or "").strip() if ch.isdigit())
    if len(fips) != 5:
        fips = ""
    st_abbr = state_abbr or (STATE_FIPS_TO_ABBR.get(fips[:2], "") if fips else "")
    notes = (
        f"Live BLS cost lookup failed: {error_detail[:140]}"
        if error_detail
        else "Run scripts/refresh_federal_benchmarks.py or enable live BLS lookup to populate county cost indices."
    )
    return CountyCostIndex(
        county_fips=fips,
        state_abbr=st_abbr,
        county_name=county_name or ("Unknown County" if not fips else f"County {fips}"),
        resolution_level="unverified",
        qcew_period="",
        electrical_avg_weekly_wage=None,
        national_avg_weekly_wage=None,
        electrical_wage_ratio=None,
        dod_acf=None,
        ppi_switchgear_latest=None,
        ppi_switchgear_base=None,
        ppi_switchgear_ratio=None,
        ppi_civil_latest=None,
        ppi_civil_base=None,
        ppi_civil_ratio=None,
        hardware_multiplier=None,
        civil_multiplier=None,
        make_ready_multiplier=None,
        sam_dba_url=SAM_WAGE_DETERMINATIONS_URL,
        status="UNAVAILABLE",
        notes=notes,
    )


def _unavailable_tariff(error_detail: str = "") -> TariffBenchmark:
    notes = (
        f"Live utility tariff lookup failed: {error_detail[:140]}"
        if error_detail
        else "No live URDB or EIA commercial rate available; retaining app ISO commercial preset."
    )
    return TariffBenchmark(
        source="Unverified",
        utility_name="Unavailable (Configure OPENEI_API_KEY or EIA_API_KEY)",
        rate_schedule_name="ISO Commercial Preset Fallback",
        energy_rate_kwh=None,
        demand_charge_kw=None,
        fixed_monthly_charge=None,
        vintage="",
        uri="",
        status="UNAVAILABLE",
        notes=notes,
    )


def _unavailable_competition(
    radius_miles: float = 25.0, error_detail: str = ""
) -> CompetitiveLandscape:
    notes = (
        f"AFDC API v1 request failed: {error_detail[:140]}"
        if error_detail
        else "Configure NREL_API_KEY (or AFDC_API_KEY) to enable live competitive DCFC & planned pipeline analysis."
    )
    return CompetitiveLandscape(
        radius_miles=radius_miles,
        active_stations_5mi=0,
        active_dcfc_ports_5mi=0,
        active_stations_15mi=0,
        active_dcfc_ports_15mi=0,
        active_stations_25mi=0,
        active_dcfc_ports_25mi=0,
        planned_stations_15mi=0,
        planned_dcfc_ports_15mi=0,
        planned_stations_25mi=0,
        planned_dcfc_ports_25mi=0,
        temp_unavailable_stations_25mi=0,
        network_hhi=None,
        top_network_name="N/A",
        top_network_share_pct=None,
        open_network_port_share_pct=None,
        nearest_active_name="None within radius",
        nearest_active_miles=None,
        nearest_active_network="",
        nearest_planned_name="None within radius",
        nearest_planned_miles=None,
        network_breakdown={},
        status="UNAVAILABLE",
        vintage="",
        notes=notes,
    )


def _unavailable_demographics(county_fips: str, error_detail: str = "") -> CountyDemandContext:
    fips = "".join(ch for ch in str(county_fips or "").strip() if ch.isdigit())
    notes = (
        f"Live Census ACS lookup failed: {error_detail[:140]}"
        if error_detail
        else "County FIPS unavailable or live Census ACS lookup disabled."
    )
    return CountyDemandContext(
        county_fips=fips,
        county_name="Unavailable",
        acs_year=None,
        population=None,
        median_household_income=None,
        multi_unit_10plus_share_pct=None,
        drove_alone_commute_share_pct=None,
        status="UNAVAILABLE",
        notes=notes,
    )


_FEDERAL_LOOKUP_ERRORS = (
    requests.RequestException,
    OSError,
    ValueError,
    KeyError,
    TypeError,
    IndexError,
    AttributeError,
    RuntimeError,
    TimeoutError,
    LookupError,
    csv.Error,
)


def _resolve_future_with_fallback(
    future: Future[Any],
    fallback_fn: Callable[[str], Any],
    *,
    label: str,
) -> Any:
    try:
        return future.result()
    except _FEDERAL_LOOKUP_ERRORS as exc:
        redacted = _redact_api_secret(str(exc))
        logger.debug("Concurrent federal lookup %s failed: %s", label, redacted)
        return fallback_fn(redacted or type(exc).__name__)


def _assemble_rfp_site_intelligence(
    site: Mapping[str, Any],
    *,
    ctx: _SiteLookupContext,
    financials: Mapping[str, Any] | None,
    cost_index: CountyCostIndex,
    tariff: TariffBenchmark,
    competition: CompetitiveLandscape,
    demographics: CountyDemandContext,
) -> RFPSiteIntelligence:
    adjusted_capex = (
        compute_adjusted_capex_breakdown(financials, cost_index) if financials is not None else None
    )

    justification = build_rfp_justification_points(
        site=site,
        cost_index=cost_index,
        tariff=tariff,
        competition=competition,
        demographics=demographics,
        adjusted_capex=adjusted_capex,
    )

    provenance = (
        ProvenanceItem(
            domain="Regional Electrical Labor",
            agency="U.S. Bureau of Labor Statistics (BLS)",
            dataset="Quarterly Census of Employment and Wages (QCEW) — NAICS 23821",
            identifier=f"FIPS {cost_index.county_fips or 'N/A'} ({cost_index.resolution_level})",
            vintage=cost_index.qcew_period or "Unavailable",
            status=cost_index.status,
            url="https://data.bls.gov/cew/data/api/",
            notes=cost_index.notes,
        ),
        ProvenanceItem(
            domain="Equipment & Civil Escalation",
            agency="U.S. Bureau of Labor Statistics (BLS)",
            dataset="Producer Price Index (Switchgear & Construction Inputs)",
            identifier=f"{BLS_PPI_SWITCHGEAR_SERIES} / {BLS_PPI_CONSTRUCTION_INPUTS_SERIES}",
            vintage="Latest BLS PPI Release" if cost_index.ppi_switchgear_ratio else "Unavailable",
            status="VERIFIED" if cost_index.ppi_switchgear_ratio else "UNAVAILABLE",
            url=BLS_API_V2_URL,
            notes=(
                f"Switchgear ratio {cost_index.ppi_switchgear_ratio}x; Civil ratio {cost_index.ppi_civil_ratio}x"
                if cost_index.ppi_switchgear_ratio
                else "Run refresh_federal_benchmarks.py to cache BLS PPI ratios."
            ),
        ),
        ProvenanceItem(
            domain="Commercial Utility Tariff",
            agency="U.S. DOE / OpenEI & U.S. EIA",
            dataset=tariff.source,
            identifier=tariff.rate_schedule_name,
            vintage=tariff.vintage or "Unavailable",
            status=tariff.status,
            url=tariff.uri,
            notes=tariff.notes,
        ),
        ProvenanceItem(
            domain="Competitive DCFC & Pipeline",
            agency="U.S. DOE / NLR AFDC",
            dataset="Alternative Fuel Stations API v1 (Status E, P, T)",
            identifier=f"25-mi radius ({competition.active_stations_25mi} active, {competition.planned_stations_25mi} planned)",
            vintage=competition.vintage or "Unavailable",
            status=competition.status,
            url=AFDC_NEAREST_URLS[0],
            notes=competition.notes,
        ),
        ProvenanceItem(
            domain="County Demand Demographics",
            agency="U.S. Census Bureau",
            dataset="American Community Survey (ACS) 5-Year Estimates",
            identifier=f"FIPS {demographics.county_fips or 'N/A'} (B01003, B19013, B25024, B08301)",
            vintage=f"ACS {demographics.acs_year} 5-Yr" if demographics.acs_year else "Unavailable",
            status=demographics.status,
            url="https://api.census.gov/data/",
            notes=demographics.notes,
        ),
        ProvenanceItem(
            domain="Prevailing Wage (IRS 30C PWA)",
            agency="U.S. Department of Labor / SAM.gov",
            dataset="Davis-Bacon Act Wage Determinations",
            identifier=f"County FIPS {cost_index.county_fips or 'N/A'} ({cost_index.state_abbr or 'US'})",
            vintage="Live SAM.gov Registry",
            status="VERIFIED" if cost_index.county_fips else "UNAVAILABLE",
            url=SAM_WAGE_DETERMINATIONS_URL,
            notes="Reference official county DBA wage determination for 30% IRS Section 30C PWA qualification.",
        ),
    )

    return RFPSiteIntelligence(
        site_title=ctx.site_title,
        county_fips=cost_index.county_fips,
        state_abbr=ctx.state_abbr or cost_index.state_abbr,
        tract_geoid=ctx.tract_geoid or "Unverified",
        cost_index=cost_index,
        tariff=tariff,
        competition=competition,
        demographics=demographics,
        adjusted_capex=adjusted_capex,
        justification_bullets=justification,
        provenance=provenance,
        retrieved_at=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
    )


def evaluate_site_federal_intelligence(
    site: Mapping[str, Any],
    *,
    financials: Mapping[str, Any] | None = None,
    data_dir: Path | str | None = None,
    allow_live_api: bool = True,
    session: requests.Session | None = None,
    max_workers: int = DEFAULT_FEDERAL_SITE_WORKERS,
) -> RFPSiteIntelligence:
    """Assemble full county cost index, real tariff, AFDC competitive landscape, and ACS profile."""
    ctx = _extract_site_lookup_context(site)

    if not allow_live_api:
        cost_index = resolve_county_cost_index(
            ctx.county_fips,
            county_name=ctx.county_name,
            data_dir=data_dir,
            allow_live_api=False,
            session=session,
        )
        tariff = fetch_site_tariff(
            ctx.lat_or_nan,
            ctx.lon_or_nan,
            state_abbr=ctx.state_abbr or cost_index.state_abbr,
            data_dir=data_dir,
            allow_live_api=False,
            session=session,
        )
        competition = fetch_competitive_landscape(
            ctx.lat_or_nan,
            ctx.lon_or_nan,
            allow_live_api=False,
            session=session,
        )
        demographics = fetch_county_acs_context(
            ctx.county_fips,
            allow_live_api=False,
            session=session,
        )
        return _assemble_rfp_site_intelligence(
            site,
            ctx=ctx,
            financials=financials,
            cost_index=cost_index,
            tariff=tariff,
            competition=competition,
            demographics=demographics,
        )

    worker_limit = max(1, min(int(max_workers), DEFAULT_FEDERAL_SITE_WORKERS))
    owned_session: requests.Session | None = None
    active_session = session
    if active_session is None:
        owned_session = create_federal_http_session(pool_size=worker_limit)
        active_session = owned_session

    try:
        # Warm local artifact cache once before spawning worker threads
        load_local_federal_artifacts(data_dir=data_dir)

        if ctx.needs_geocoding:
            try:
                _apply_geocoder_result(
                    ctx,
                    resolve_county_fips_from_coords(
                        ctx.lat_or_nan, ctx.lon_or_nan, session=active_session
                    ),
                )
            except _FEDERAL_LOOKUP_ERRORS as exc:
                logger.debug(
                    "Census Geocoder lookup raised unexpectedly for %s: %s",
                    ctx.site_title,
                    _redact_api_secret(str(exc)),
                )

        with ThreadPoolExecutor(max_workers=worker_limit) as executor:
            cost_future = executor.submit(
                resolve_county_cost_index,
                ctx.county_fips,
                county_name=ctx.county_name,
                data_dir=data_dir,
                allow_live_api=True,
                session=active_session,
            )
            tariff_future = executor.submit(
                fetch_site_tariff,
                ctx.lat_or_nan,
                ctx.lon_or_nan,
                state_abbr=ctx.state_abbr,
                data_dir=data_dir,
                allow_live_api=True,
                session=active_session,
            )
            comp_future = executor.submit(
                fetch_competitive_landscape,
                ctx.lat_or_nan,
                ctx.lon_or_nan,
                allow_live_api=True,
                session=active_session,
            )
            demo_future = executor.submit(
                fetch_county_acs_context,
                ctx.county_fips,
                allow_live_api=True,
                session=active_session,
            )

            cost_index = _resolve_future_with_fallback(
                cost_future,
                lambda err: _unavailable_cost_index(
                    ctx.county_fips, ctx.state_abbr, ctx.county_name, err
                ),
                label="cost_index",
            )
            tariff = _resolve_future_with_fallback(
                tariff_future,
                _unavailable_tariff,
                label="tariff",
            )
            competition = _resolve_future_with_fallback(
                comp_future,
                lambda err: _unavailable_competition(error_detail=err),
                label="competition",
            )
            demographics = _resolve_future_with_fallback(
                demo_future,
                lambda err: _unavailable_demographics(ctx.county_fips, err),
                label="demographics",
            )

        return _assemble_rfp_site_intelligence(
            site,
            ctx=ctx,
            financials=financials,
            cost_index=cost_index,
            tariff=tariff,
            competition=competition,
            demographics=demographics,
        )
    finally:
        if owned_session is not None:
            owned_session.close()


def evaluate_sites_federal_intelligence(
    sites: Sequence[Mapping[str, Any]],
    *,
    financials_list: Sequence[Mapping[str, Any] | None] | None = None,
    data_dir: Path | str | None = None,
    allow_live_api: bool = True,
    session: requests.Session | None = None,
    max_workers: int = DEFAULT_FEDERAL_BATCH_MAX_WORKERS,
) -> list[RFPSiteIntelligence]:
    """Evaluate federal benchmark intelligence for a batch of candidate sites under a bounded worker cap."""
    if not sites:
        return []

    if financials_list is None:
        fins: list[Mapping[str, Any] | None] = [None] * len(sites)
    else:
        if len(financials_list) != len(sites):
            raise ValueError("financials_list must have the same length as sites")
        fins = list(financials_list)

    if not allow_live_api:
        return [
            evaluate_site_federal_intelligence(
                site,
                financials=fin,
                data_dir=data_dir,
                allow_live_api=False,
                session=session,
            )
            for site, fin in zip(sites, fins, strict=True)
        ]

    worker_limit = max(1, min(int(max_workers), len(sites) * DEFAULT_FEDERAL_SITE_WORKERS))
    owned_session: requests.Session | None = None
    active_session = session
    if active_session is None:
        owned_session = create_federal_http_session(pool_size=worker_limit)
        active_session = owned_session

    try:
        load_local_federal_artifacts(data_dir=data_dir)
        contexts = [_extract_site_lookup_context(site) for site in sites]

        with ThreadPoolExecutor(max_workers=worker_limit) as executor:
            # Stage 1: Resolve missing county FIPS concurrently across sites
            geo_futures: list[tuple[int, Future[tuple[str, str, str, str]]]] = [
                (
                    idx,
                    executor.submit(
                        resolve_county_fips_from_coords,
                        ctx.lat_or_nan,
                        ctx.lon_or_nan,
                        session=active_session,
                    ),
                )
                for idx, ctx in enumerate(contexts)
                if ctx.needs_geocoding
            ]
            for idx, geo_future in geo_futures:
                geo_result = _resolve_future_with_fallback(
                    geo_future,
                    lambda _err: ("", "", "", ""),
                    label=f"geocoder[{idx}]",
                )
                _apply_geocoder_result(contexts[idx], geo_result)

            # Stage 2: Submit all four independent lookups per site to the single bounded pool
            site_futures: list[
                tuple[
                    Future[CountyCostIndex],
                    Future[TariffBenchmark],
                    Future[CompetitiveLandscape],
                    Future[CountyDemandContext],
                ]
            ] = []
            for ctx in contexts:
                cost_f = executor.submit(
                    resolve_county_cost_index,
                    ctx.county_fips,
                    county_name=ctx.county_name,
                    data_dir=data_dir,
                    allow_live_api=True,
                    session=active_session,
                )
                tariff_f = executor.submit(
                    fetch_site_tariff,
                    ctx.lat_or_nan,
                    ctx.lon_or_nan,
                    state_abbr=ctx.state_abbr,
                    data_dir=data_dir,
                    allow_live_api=True,
                    session=active_session,
                )
                comp_f = executor.submit(
                    fetch_competitive_landscape,
                    ctx.lat_or_nan,
                    ctx.lon_or_nan,
                    allow_live_api=True,
                    session=active_session,
                )
                demo_f = executor.submit(
                    fetch_county_acs_context,
                    ctx.county_fips,
                    allow_live_api=True,
                    session=active_session,
                )
                site_futures.append((cost_f, tariff_f, comp_f, demo_f))

            # Stage 3: Collect isolated results and assemble packets in input order on calling thread
            results: list[RFPSiteIntelligence] = []
            for idx, (site, fin, ctx, (cost_f, tariff_f, comp_f, demo_f)) in enumerate(
                zip(sites, fins, contexts, site_futures, strict=True)
            ):
                cost_index = _resolve_future_with_fallback(
                    cost_f,
                    lambda err, c=ctx: _unavailable_cost_index(
                        c.county_fips, c.state_abbr, c.county_name, err
                    ),
                    label=f"cost_index[{idx}]",
                )
                tariff = _resolve_future_with_fallback(
                    tariff_f,
                    _unavailable_tariff,
                    label=f"tariff[{idx}]",
                )
                competition = _resolve_future_with_fallback(
                    comp_f,
                    lambda err: _unavailable_competition(error_detail=err),
                    label=f"competition[{idx}]",
                )
                demographics = _resolve_future_with_fallback(
                    demo_f,
                    lambda err, c=ctx: _unavailable_demographics(c.county_fips, err),
                    label=f"demographics[{idx}]",
                )
                results.append(
                    _assemble_rfp_site_intelligence(
                        site,
                        ctx=ctx,
                        financials=fin,
                        cost_index=cost_index,
                        tariff=tariff,
                        competition=competition,
                        demographics=demographics,
                    )
                )
        return results
    finally:
        if owned_session is not None:
            owned_session.close()
