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
import re
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable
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
EIA_861M_BULK_URLS: tuple[tuple[str, str], ...] = (
    ("csv", "https://www.eia.gov/electricity/data/eia861m/csv/sales_revenue.csv"),
    ("xlsx", "https://www.eia.gov/electricity/data/eia861m/xls/sales_revenue.xlsx"),
    ("xlsx", "https://www.eia.gov/electricity/monthly/xls/table_5_06_a.xlsx"),
)
_RETRYABLE_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})
DEFAULT_EIA_MAX_ATTEMPTS = 3
DEFAULT_EIA_BACKOFF_BASE = 1.0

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


def _request_with_backoff(
    session: requests.Session,
    url: str,
    *,
    params: Any = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30,
    max_attempts: int = DEFAULT_EIA_MAX_ATTEMPTS,
    backoff_base: float = DEFAULT_EIA_BACKOFF_BASE,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> requests.Response:
    """Execute a bounded GET request with exponential backoff on transient errors.

    Returns immediately on HTTP 403 (Akamai WAF) or other non-retryable 4xx codes
    so callers can advance to the next fallback source promptly.
    """
    attempts = max(1, int(max_attempts))
    last_exc: requests.RequestException | None = None
    last_resp: requests.Response | None = None

    for attempt in range(1, attempts + 1):
        try:
            resp = session.get(url, params=params, headers=headers, timeout=timeout)
            last_resp = resp
            if resp.ok or resp.status_code not in _RETRYABLE_HTTP_STATUSES:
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
    session: requests.Session,
    *,
    max_attempts: int = DEFAULT_EIA_MAX_ATTEMPTS,
    backoff_base: float = DEFAULT_EIA_BACKOFF_BASE,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any] | None:
    """Fallback to official Form EIA-861M bulk CSV/Excel downloads (non-API endpoint)."""
    for fmt, url in EIA_861M_BULK_URLS:
        try:
            resp = _request_with_backoff(
                session,
                url,
                headers={
                    **_BROWSER_LIKE_HEADERS,
                    "Accept": "text/csv,application/vnd.openxmlformats-officedocument.spreadsheetml.sheet,*/*;q=0.8",
                },
                timeout=45,
                max_attempts=max_attempts,
                backoff_base=backoff_base,
                sleep_fn=sleep_fn,
            )
            if not resp.ok:
                logger.warning("EIA Form 861M bulk (%s) returned HTTP %d.", fmt, resp.status_code)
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


def _fetch_state_rates_from_epm_56a(
    session: requests.Session,
    *,
    max_attempts: int = DEFAULT_EIA_MAX_ATTEMPTS,
    backoff_base: float = DEFAULT_EIA_BACKOFF_BASE,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any] | None:
    """Fallback to official EIA Electric Power Monthly Table 5.6.A (Form EIA-861M) HTML table."""
    try:
        resp = _request_with_backoff(
            session,
            EIA_EPM_TABLE_56A_URL,
            headers={
                **_BROWSER_LIKE_HEADERS,
                "Accept": "text/html,application/xhtml+xml,*/*;q=0.8",
            },
            timeout=30,
            max_attempts=max_attempts,
            backoff_base=backoff_base,
            sleep_fn=sleep_fn,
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
    *,
    max_attempts: int = DEFAULT_EIA_MAX_ATTEMPTS,
    backoff_base: float = DEFAULT_EIA_BACKOFF_BASE,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Fetch latest monthly commercial retail electricity prices ($/kWh) for all U.S. states from EIA.

    Tries EIA API v2 with bounded retries/backoff, then falls back to official Form EIA-861M
    bulk CSV/Excel downloads and finally EIA Electric Power Monthly Table 5.6.A HTML.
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
                candidate = _request_with_backoff(
                    session,
                    EIA_RETAIL_SALES_URL,
                    params=params,
                    headers=headers,
                    timeout=30,
                    max_attempts=max_attempts,
                    backoff_base=backoff_base,
                    sleep_fn=sleep_fn,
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

    # Official Form EIA-861M bulk CSV/Excel fallback (bypasses api.eia.gov Akamai WAF)
    bulk_payload = _fetch_state_rates_from_eia_861m_bulk(
        session,
        max_attempts=max_attempts,
        backoff_base=backoff_base,
        sleep_fn=sleep_fn,
    )
    if bulk_payload is not None:
        return bulk_payload

    # Official EIA Form 861M Electric Power Monthly Table 5.6.A HTML fallback
    epm_payload = _fetch_state_rates_from_epm_56a(
        session,
        max_attempts=max_attempts,
        backoff_base=backoff_base,
        sleep_fn=sleep_fn,
    )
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
    effective_rates_payload = state_rates_payload
    eia_refresh_status = "ok"
    eia_fallback_reason: str | None = None

    if state_rates_payload.get("states"):
        rates_path.write_text(json.dumps(state_rates_payload, indent=2) + "\n", encoding="utf-8")
        logger.info("Wrote %s.", rates_path)
    elif rates_path.exists():
        eia_refresh_status = "fallback_preserved"
        eia_fallback_reason = str(
            state_rates_payload.get("warning") or "All EIA rate fetches failed; preserved snapshot."
        )
        try:
            existing_rates = json.loads(rates_path.read_text(encoding="utf-8"))
            if isinstance(existing_rates, dict) and isinstance(existing_rates.get("states"), dict):
                effective_rates_payload = existing_rates
        except (OSError, json.JSONDecodeError, ValueError):
            pass
        logger.warning(
            "Preserving existing %s snapshot (%d states) because live EIA refresh failed: %s",
            rates_path,
            len(effective_rates_payload.get("states", {})),
            eia_fallback_reason,
        )
    else:
        eia_refresh_status = "unavailable"
        eia_fallback_reason = str(
            state_rates_payload.get("warning") or "All EIA rate fetches failed."
        )
        rates_path.write_text(json.dumps(state_rates_payload, indent=2) + "\n", encoding="utf-8")
        logger.info("Wrote %s.", rates_path)

    effective_states = effective_rates_payload.get("states", {})
    eia_periods = [
        str(v.get("period") or "").strip()
        for v in effective_states.values()
        if isinstance(v, dict) and str(v.get("period") or "").strip()
    ]
    eia_period = max(eia_periods) if eia_periods else ""

    # Write federal_cost_metadata.json
    metadata: dict[str, Any] = {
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
        "eia_state_count": len(effective_states),
        "eia_period": eia_period,
        "eia_refresh_status": eia_refresh_status,
        "sources": {
            "bls_qcew": "https://data.bls.gov/cew/data/api/",
            "bls_ppi": "https://api.bls.gov/publicAPI/v2/timeseries/data/",
            "eia_retail_sales": str(effective_rates_payload.get("source") or EIA_RETAIL_SALES_URL),
        },
    }
    if eia_fallback_reason:
        metadata["eia_fallback_reason"] = eia_fallback_reason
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
