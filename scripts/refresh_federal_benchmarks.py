#!/usr/bin/env python3
"""Batch-refresh traceable county construction cost indices and state commercial electric rates.

Pulls directly from official federal APIs (zero synthetic data):
  1. BLS QCEW Open Data CSV API (NAICS 23821 Electrical Contractors + NAICS 238 fallback)
     -> data/county_cost_indices.csv.gz (all ~3,143 U.S. counties with disclosure-safe state fallback)
  2. BLS Public Data API v2 (PCU335313335313 Switchgear PPI, WPUSI012011 Construction Inputs PPI,
     WPUFD432 Gov Construction PPI)
     -> data/federal_cost_metadata.json
  3. EIA API v2 Electricity Retail Sales (monthly commercial electricity price by state)
     -> data/state_commercial_rates.json
  4. Optional DoD Area Cost Factor (UFC 3-701-01) CSV merge via --dod-acf-csv
  5. Optional Supabase/PostGIS upsert via --push-postgis (uses DATABASE_URL)

Usage:
  python scripts/refresh_federal_benchmarks.py
  python scripts/refresh_federal_benchmarks.py --base-year 2024 --push-postgis
"""

from __future__ import annotations

import argparse
import csv
import gzip
import importlib.util
import io
import json
import logging
import math
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

# Load grid_domain/federal_benchmarks.py directly so lightweight CI runners do NOT trigger
# grid_domain/__init__.py (which imports ev_grid_shared, pandas, streamlit, etc.).
_REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_federal_benchmarks_module():
    module_path = _REPO_ROOT / "grid_domain" / "federal_benchmarks.py"
    if not module_path.is_file():
        raise FileNotFoundError(f"Expected federal benchmarks module at {module_path}")
    spec = importlib.util.spec_from_file_location("_standalone_federal_benchmarks", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to construct import spec for {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_fb = _load_federal_benchmarks_module()
BLS_PPI_CONSTRUCTION_INPUTS_SERIES = _fb.BLS_PPI_CONSTRUCTION_INPUTS_SERIES
BLS_PPI_GOV_CONSTRUCTION_SERIES = _fb.BLS_PPI_GOV_CONSTRUCTION_SERIES
BLS_PPI_SWITCHGEAR_SERIES = _fb.BLS_PPI_SWITCHGEAR_SERIES
BLS_QCEW_INDUSTRY_URL = _fb.BLS_QCEW_INDUSTRY_URL
COUNTY_COST_FILENAME = _fb.COUNTY_COST_FILENAME
DEFAULT_HTTP_HEADERS = _fb.DEFAULT_HTTP_HEADERS
EIA_RETAIL_SALES_URL = _fb.EIA_RETAIL_SALES_URL
METADATA_FILENAME = _fb.METADATA_FILENAME
STATE_FIPS_TO_ABBR = _fb.STATE_FIPS_TO_ABBR
STATE_RATES_FILENAME = _fb.STATE_RATES_FILENAME
_candidate_qcew_periods = _fb._candidate_qcew_periods
fetch_bls_ppi_series = _fb.fetch_bls_ppi_series

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("refresh_federal_benchmarks")


def _safe_float(val: Any) -> float | None:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _safe_int(val: Any) -> int:
    num = _safe_float(val)
    return round(num) if num is not None else 0


def _format_qcew_period(yr: int, qtr: int | str) -> str:
    return f"{yr} Annual" if str(qtr).lower() == "a" else f"{yr} Q{qtr}"


def _fetch_qcew_industry_slice(
    naics: str,
    session: requests.Session,
    preferred_period: tuple[int, int | str] | None = None,
) -> tuple[list[dict[str, str]], int, int | str]:
    """Download the latest available BLS QCEW industry CSV slice (quarterly, with annual fallback)."""
    periods: list[tuple[int, int | str]]
    if preferred_period is not None:
        periods = [preferred_period]
    else:
        periods = list(_candidate_qcew_periods())
        now_yr = datetime.now(UTC).year
        for fallback_yr in (now_yr - 1, now_yr - 2):
            if fallback_yr >= 2022:
                periods.append((fallback_yr, "a"))

    for yr, qtr in periods:
        url = BLS_QCEW_INDUSTRY_URL.format(year=yr, qtr=qtr, naics=naics)
        period_lbl = _format_qcew_period(yr, qtr)
        logger.info("Fetching BLS QCEW NAICS %s slice for %s (%s)...", naics, period_lbl, url)
        try:
            resp = session.get(url, headers=DEFAULT_HTTP_HEADERS, timeout=45)
            if resp.status_code == 404:
                logger.info(
                    "BLS QCEW NAICS %s %s not published (HTTP 404); stepping back.",
                    naics,
                    period_lbl,
                )
                continue
            resp.raise_for_status()
            rows = list(csv.DictReader(io.StringIO(resp.text)))
            if rows:
                logger.info(
                    "Downloaded %s rows for NAICS %s (%s).", f"{len(rows):,}", naics, period_lbl
                )
                return rows, yr, qtr
        except requests.RequestException as exc:
            logger.warning("QCEW request error for NAICS %s (%s): %s", naics, period_lbl, exc)
    raise RuntimeError(f"Unable to fetch any recent BLS QCEW slice for NAICS {naics}.")


def _load_optional_dod_acf(csv_path: Path | None) -> dict[str, float]:
    """Load optional county_fips -> dod_acf mapping from an official DoD UFC 3-701-01 CSV."""
    if csv_path is None or not csv_path.is_file():
        return {}
    mapping: dict[str, float] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            fips = str(row.get("county_fips") or row.get("fips") or "").strip().zfill(5)
            acf = _safe_float(row.get("dod_acf") or row.get("acf"))
            if len(fips) == 5 and fips.isdigit() and acf is not None and acf > 0:
                mapping[fips] = round(acf, 4)
    logger.info("Loaded %s DoD Area Cost Factor overrides from %s.", f"{len(mapping):,}", csv_path)
    return mapping


def _extract_qcew_row_metrics(row: dict[str, str]) -> tuple[float | None, int, int]:
    """Extract (avg_wkly_wage, establishments, employment) across quarterly or annual QCEW layouts."""
    wage = _safe_float(row.get("avg_wkly_wage"))
    if wage is None:
        annual_pay = _safe_float(row.get("avg_annual_pay"))
        if annual_pay is not None and annual_pay > 0:
            wage = annual_pay / 52.0
    estabs = _safe_int(row.get("qtrly_estabs")) or _safe_int(row.get("annual_avg_estabs"))
    emp = (
        _safe_int(row.get("month3_emplvl"))
        or _safe_int(row.get("month1_emplvl"))
        or _safe_int(row.get("annual_avg_emplvl"))
    )
    return wage, estabs, emp


def build_county_cost_table(
    session: requests.Session,
    dod_acf_map: dict[str, float],
) -> tuple[list[dict[str, Any]], str, float]:
    """Compile county electrical contractor cost ratios from BLS QCEW NAICS 23821 + 238.

    BLS QCEW splits 6-digit electrical contractors into BLS-only residential (238211)
    and nonresidential (238212) codes and publishes the combined industry under 5-digit
    NAICS 23821 (6-digit 238210 returns HTTP 404 on the QCEW Open Data API).
    """
    rows_23821, yr, qtr = _fetch_qcew_industry_slice("23821", session)
    rows_238, _, _ = _fetch_qcew_industry_slice("238", session, preferred_period=(yr, qtr))
    qcew_period = _format_qcew_period(yr, qtr)

    national_wage_23821: float | None = None
    state_wages_23821: dict[str, float] = {}
    county_23821: dict[str, dict[str, Any]] = {}
    all_county_fips: set[str] = set()

    for row in rows_23821:
        if str(row.get("own_code", "")).strip() != "5":  # Private sector
            continue
        if str(row.get("size_code", "0")).strip() not in ("", "0"):  # All establishment sizes
            continue
        fips = str(row.get("area_fips", "")).strip()
        disclosed = str(row.get("disclosure_code", "")).strip().upper() != "N"
        wage, estabs, emp = _extract_qcew_row_metrics(row)

        if fips == "US000" and disclosed and wage and wage > 0:
            national_wage_23821 = wage
        elif len(fips) == 5 and fips.endswith("000") and fips[:2] in STATE_FIPS_TO_ABBR:
            if disclosed and wage and wage > 0:
                state_wages_23821[fips[:2]] = wage
        elif (
            len(fips) == 5
            and fips.isdigit()
            and not fips.endswith("000")
            and fips[:2] in STATE_FIPS_TO_ABBR
        ):
            if not fips.endswith("999"):
                all_county_fips.add(fips)
                if disclosed and wage and wage > 0:
                    county_23821[fips] = {
                        "wage": wage,
                        "estabs": estabs,
                        "emp": emp,
                    }

    if national_wage_23821 is None or national_wage_23821 <= 0:
        raise RuntimeError(f"Missing US000 national NAICS 23821 wage in QCEW {qcew_period}.")

    # Parse NAICS 238 (Specialty Trade Contractors) for disclosure-suppressed rural counties
    county_238: dict[str, dict[str, Any]] = {}
    national_wage_238: float | None = None
    for row in rows_238:
        if str(row.get("own_code", "")).strip() != "5":
            continue
        if str(row.get("size_code", "0")).strip() not in ("", "0"):
            continue
        fips = str(row.get("area_fips", "")).strip()
        disclosed = str(row.get("disclosure_code", "")).strip().upper() != "N"
        wage, estabs, emp = _extract_qcew_row_metrics(row)
        if fips == "US000" and disclosed and wage and wage > 0:
            national_wage_238 = wage
        elif (
            len(fips) == 5
            and fips.isdigit()
            and not fips.endswith("000")
            and not fips.endswith("999")
            and fips[:2] in STATE_FIPS_TO_ABBR
        ):
            all_county_fips.add(fips)
            if disclosed and wage and wage > 0:
                county_238[fips] = {
                    "wage": wage,
                    "estabs": estabs,
                    "emp": emp,
                }

    records: list[dict[str, Any]] = []
    for fips in sorted(all_county_fips):
        st_fips = fips[:2]
        st_abbr = STATE_FIPS_TO_ABBR.get(st_fips, "")
        estabs = 0
        emp = 0
        if fips in county_23821:
            wage = county_23821[fips]["wage"]
            estabs = county_23821[fips]["estabs"]
            emp = county_23821[fips]["emp"]
            ratio = round(wage / national_wage_23821, 4)
            res_level = "county_23821"
        elif fips in county_238 and national_wage_238 and national_wage_238 > 0:
            wage = county_238[fips]["wage"]
            estabs = county_238[fips]["estabs"]
            emp = county_238[fips]["emp"]
            ratio = round(wage / national_wage_238, 4)
            res_level = "county_238"
        elif st_fips in state_wages_23821:
            wage = state_wages_23821[st_fips]
            ratio = round(wage / national_wage_23821, 4)
            res_level = "state_23821"
        else:
            continue

        records.append(
            {
                "county_fips": fips,
                "state_abbr": st_abbr,
                "county_name": f"County {fips} ({st_abbr})",
                "resolution_level": res_level,
                "qcew_period": qcew_period,
                "electrical_avg_weekly_wage": round(wage, 2),
                "national_avg_weekly_wage": round(national_wage_23821, 2),
                "electrical_wage_ratio": ratio,
                "electrical_establishments": estabs,
                "electrical_employment": emp,
                "dod_acf": dod_acf_map.get(fips, ""),
            }
        )

    logger.info(
        "Compiled %s U.S. counties (national NAICS 23821 weekly wage: $%.2f).",
        f"{len(records):,}",
        national_wage_23821,
    )
    return records, qcew_period, round(national_wage_23821, 2)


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


def _extract_eia_error_detail(resp: requests.Response, api_key: str) -> str:
    """Extract redacted error code/message from an EIA API v2 error response."""
    detail = f"HTTP {resp.status_code}"
    try:
        body = resp.json()
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict):
                code = str(err.get("code") or "").strip()
                msg = str(err.get("message") or "").strip()
                detail = (
                    f"HTTP {resp.status_code} ({code}: {msg})"
                    if code
                    else f"HTTP {resp.status_code}: {msg}"
                )
            elif isinstance(err, str) and err.strip():
                detail = f"HTTP {resp.status_code}: {err.strip()}"
    except ValueError:
        snippet = (resp.text or "").strip().replace("\n", " ")[:180]
        if snippet:
            detail = f"HTTP {resp.status_code}: {snippet}"
    if api_key and api_key in detail:
        detail = detail.replace(api_key, "[REDACTED]")
    return detail


EIA_EPM_TABLE_56A_URL = "https://www.eia.gov/electricity/monthly/epm_table_grapher.php?t=epmt_5_6_a"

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

_BROWSER_LIKE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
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
        # Table 5.6.A columns: [State, Res Current, Res Prior, Com Current, Com Prior, ...]
        cents = _safe_float(row[3].replace(",", ""))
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


def _fetch_state_rates_from_epm_56a(session: requests.Session) -> dict[str, Any] | None:
    """Fallback to official EIA Electric Power Monthly Table 5.6.A (Form EIA-861M) HTML table."""
    try:
        resp = session.get(
            EIA_EPM_TABLE_56A_URL,
            headers={
                **_BROWSER_LIKE_HEADERS,
                "Accept": "text/html,application/xhtml+xml,*/*;q=0.8",
            },
            timeout=30,
        )
        if not resp.ok:
            logger.warning("EIA EPM Table 5.6.A returned HTTP %d.", resp.status_code)
            return None
        states_out, period = _parse_eia_epm_table_56a_html(resp.text)
        if len(states_out) >= 45:
            logger.info(
                "Fetched latest monthly EIA commercial electricity prices for %d states/DC from EPM Table 5.6.A (%s).",
                len(states_out),
                period or "latest",
            )
            return {
                "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
                "source": EIA_EPM_TABLE_56A_URL,
                "sector": "COM",
                "frequency": "monthly",
                "states": dict(sorted(states_out.items())),
            }
        logger.warning("EIA EPM Table 5.6.A parsed only %d states; ignoring.", len(states_out))
    except requests.RequestException as exc:
        logger.warning("EIA EPM Table 5.6.A request error: %s", type(exc).__name__)
    return None


def fetch_state_commercial_rates(
    session: requests.Session,
    eia_api_key: str | None,
) -> dict[str, Any]:
    """Fetch latest monthly commercial retail electricity prices ($/kWh) for all U.S. states from EIA.

    Tries EIA API v2 with official X-Params JSON header (avoids bracketed query strings blocked by
    Akamai WAF on some CI runners), then standard query params, and finally falls back to EIA's
    official Form EIA-861M Electric Power Monthly Table 5.6.A.
    """
    clean_key = _clean_api_key(eia_api_key)
    empty_payload = {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "source": EIA_RETAIL_SALES_URL,
        "sector": "COM",
        "frequency": "monthly",
        "states": {},
    }

    last_detail = "EIA_API_KEY not set"
    resp: requests.Response | None = None

    if clean_key:
        logger.info(
            "Fetching latest monthly commercial electricity retail prices from EIA API v2 (key length=%d)...",
            len(clean_key),
        )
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
                "X-Params JSON header",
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
                "query-param",
                bracket_params,
                {**_BROWSER_LIKE_HEADERS, "Accept": "application/json"},
            ),
        ]
        for mode_label, params, headers in attempts:
            try:
                candidate = session.get(
                    EIA_RETAIL_SALES_URL,
                    params=params,
                    headers=headers,
                    timeout=30,
                )
                if candidate.ok:
                    resp = candidate
                    break
                last_detail = _extract_eia_error_detail(candidate, clean_key)
                logger.warning("EIA retail-sales (%s) returned %s.", mode_label, last_detail)
                if candidate.status_code not in (400, 403):
                    break
            except requests.RequestException as exc:
                last_detail = f"{type(exc).__name__}"
                logger.warning("EIA retail-sales (%s) request error: %s", mode_label, last_detail)
                break

    if resp is not None:
        rows = resp.json().get("response", {}).get("data", [])
        states_out: dict[str, dict[str, Any]] = {}
        valid_states = set(STATE_FIPS_TO_ABBR.values())
        for row in rows:
            st_id = str(row.get("stateid") or "").strip().upper()
            if st_id not in valid_states or st_id in states_out:
                continue
            cents = _safe_float(row.get("price"))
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
            logger.info(
                "Fetched latest monthly EIA commercial electricity prices for %s states/DC.",
                len(states_out),
            )
            return {
                "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
                "source": EIA_RETAIL_SALES_URL,
                "sector": "COM",
                "frequency": "monthly",
                "states": dict(sorted(states_out.items())),
            }

    # Official EIA Form 861M Electric Power Monthly Table 5.6.A fallback (bypasses api-a.eia.gov WAF)
    epm_payload = _fetch_state_rates_from_epm_56a(session)
    if epm_payload is not None:
        return epm_payload

    logger.warning(
        "Continuing without EIA commercial retail rates refresh (%s).",
        last_detail,
    )
    return {**empty_payload, "warning": f"EIA refresh skipped: {last_detail}"}


def push_to_postgis(
    db_url: str,
    county_records: list[dict[str, Any]],
    state_rates_payload: dict[str, Any],
    metadata: dict[str, Any],
) -> None:
    """Upsert refreshed federal benchmark tables into Supabase/PostGIS."""
    import psycopg2
    from psycopg2.extras import execute_values

    with psycopg2.connect(db_url) as conn:
        with conn.cursor() as cur:
            if county_records:
                execute_values(
                    cur,
                    """
                    INSERT INTO county_cost_indices (
                        county_fips, state_abbr, county_name, resolution_level, qcew_period,
                        electrical_avg_weekly_wage, national_avg_weekly_wage,
                        electrical_wage_ratio, electrical_establishments,
                        electrical_employment, dod_acf, updated_at
                    ) VALUES %s
                    ON CONFLICT (county_fips) DO UPDATE SET
                        state_abbr = EXCLUDED.state_abbr,
                        county_name = EXCLUDED.county_name,
                        resolution_level = EXCLUDED.resolution_level,
                        qcew_period = EXCLUDED.qcew_period,
                        electrical_avg_weekly_wage = EXCLUDED.electrical_avg_weekly_wage,
                        national_avg_weekly_wage = EXCLUDED.national_avg_weekly_wage,
                        electrical_wage_ratio = EXCLUDED.electrical_wage_ratio,
                        electrical_establishments = EXCLUDED.electrical_establishments,
                        electrical_employment = EXCLUDED.electrical_employment,
                        dod_acf = EXCLUDED.dod_acf,
                        updated_at = NOW();
                    """,
                    [
                        (
                            r["county_fips"],
                            r["state_abbr"],
                            r["county_name"],
                            r["resolution_level"],
                            r["qcew_period"],
                            r["electrical_avg_weekly_wage"],
                            r["national_avg_weekly_wage"],
                            r["electrical_wage_ratio"],
                            r["electrical_establishments"],
                            r["electrical_employment"],
                            r["dod_acf"] if r["dod_acf"] != "" else None,
                            datetime.now(UTC),
                        )
                        for r in county_records
                    ],
                )

            states_dict = state_rates_payload.get("states", {})
            if states_dict:
                execute_values(
                    cur,
                    """
                    INSERT INTO state_commercial_rates (
                        state_abbr, state_name, period, price_cents_kwh, price_usd_kwh, updated_at
                    ) VALUES %s
                    ON CONFLICT (state_abbr) DO UPDATE SET
                        state_name = EXCLUDED.state_name,
                        period = EXCLUDED.period,
                        price_cents_kwh = EXCLUDED.price_cents_kwh,
                        price_usd_kwh = EXCLUDED.price_usd_kwh,
                        updated_at = NOW();
                    """,
                    [
                        (
                            v["state_abbr"],
                            v["state_name"],
                            v["period"],
                            v["price_cents_kwh"],
                            v["price_usd_kwh"],
                            datetime.now(UTC),
                        )
                        for v in states_dict.values()
                    ],
                )

            cur.execute(
                """
                INSERT INTO federal_index_metadata (metadata_key, payload, updated_at)
                VALUES ('latest_benchmarks', %s::jsonb, NOW())
                ON CONFLICT (metadata_key) DO UPDATE SET
                    payload = EXCLUDED.payload,
                    updated_at = NOW();
                """,
                (json.dumps(metadata),),
            )
    logger.info("Upserted federal benchmark tables into PostGIS successfully.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Refresh traceable federal EV grid cost & rate benchmarks."
    )
    parser.add_argument(
        "--data-dir", type=Path, default=_REPO_ROOT / "data", help="Output directory for artifacts."
    )
    parser.add_argument(
        "--base-year", type=int, default=2024, help="PPI normalization base year (default: 2024)."
    )
    parser.add_argument(
        "--dod-acf-csv",
        type=Path,
        default=None,
        help="Optional DoD UFC 3-701-01 Area Cost Factor CSV.",
    )
    parser.add_argument(
        "--push-postgis",
        action="store_true",
        help="Also upsert into Supabase/PostGIS via DATABASE_URL.",
    )
    args = parser.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()

    dod_acf_map = _load_optional_dod_acf(args.dod_acf_csv)
    county_records, qcew_period, national_wage = build_county_cost_table(session, dod_acf_map)

    if len(county_records) < 2500:
        raise RuntimeError(
            f"Expected >= 2,500 U.S. counties from BLS QCEW, got {len(county_records)}."
        )

    clean_bls_key = _clean_api_key(os.environ.get("BLS_API_KEY"))
    ppi_data = fetch_bls_ppi_series(
        series_ids=(
            BLS_PPI_SWITCHGEAR_SERIES,
            BLS_PPI_CONSTRUCTION_INPUTS_SERIES,
            BLS_PPI_GOV_CONSTRUCTION_SERIES,
        ),
        base_year=args.base_year,
        bls_api_key=clean_bls_key or None,
        session=session,
    )
    logger.info(
        "Fetched %d BLS PPI series (%s).",
        len(ppi_data),
        ", ".join(f"{k}={v.get('ratio')}x" for k, v in ppi_data.items()) or "none",
    )
    state_rates_payload = fetch_state_commercial_rates(session, os.environ.get("EIA_API_KEY"))

    # Write county_cost_indices.csv.gz
    cost_path = args.data_dir / COUNTY_COST_FILENAME
    fieldnames = [
        "county_fips",
        "state_abbr",
        "county_name",
        "resolution_level",
        "qcew_period",
        "electrical_avg_weekly_wage",
        "national_avg_weekly_wage",
        "electrical_wage_ratio",
        "electrical_establishments",
        "electrical_employment",
        "dod_acf",
    ]
    with gzip.open(cost_path, "wt", encoding="utf-8", newline="") as gz:
        writer = csv.DictWriter(gz, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(county_records)
    logger.info("Wrote %s (%s bytes).", cost_path, f"{cost_path.stat().st_size:,}")

    # Write state_commercial_rates.json (only overwrite if EIA returned rows or file doesn't exist)
    rates_path = args.data_dir / STATE_RATES_FILENAME
    if state_rates_payload.get("states") or not rates_path.exists():
        rates_path.write_text(json.dumps(state_rates_payload, indent=2) + "\n", encoding="utf-8")
        logger.info("Wrote %s.", rates_path)

    # Write federal_cost_metadata.json
    metadata = {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "qcew_period": qcew_period,
        "qcew_naics_code": "23821",
        "qcew_national_23821_weekly_wage": national_wage,
        "county_count": len(county_records),
        "county_23821_direct_count": sum(
            1 for r in county_records if r["resolution_level"] == "county_23821"
        ),
        "county_238_fallback_count": sum(
            1 for r in county_records if r["resolution_level"] == "county_238"
        ),
        "state_23821_fallback_count": sum(
            1 for r in county_records if r["resolution_level"] == "state_23821"
        ),
        "ppi_base_year": args.base_year,
        "bls_ppi": ppi_data,
        "eia_state_count": len(state_rates_payload.get("states", {})),
        "sources": {
            "bls_qcew": "https://data.bls.gov/cew/data/api/",
            "bls_ppi": "https://api.bls.gov/publicAPI/v2/timeseries/data/",
            "eia_retail_sales": EIA_RETAIL_SALES_URL,
        },
    }
    meta_path = args.data_dir / METADATA_FILENAME
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote %s.", meta_path)

    if args.push_postgis:
        db_url = os.environ.get("DATABASE_URL")
        if not db_url:
            raise RuntimeError("--push-postgis requested but DATABASE_URL is not set.")
        push_to_postgis(db_url, county_records, state_rates_payload, metadata)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
