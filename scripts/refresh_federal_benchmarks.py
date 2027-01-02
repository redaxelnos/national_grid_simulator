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
import time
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
DEFAULT_EIA_BACKOFF_BASE = _fb.DEFAULT_EIA_BACKOFF_BASE
DEFAULT_EIA_MAX_ATTEMPTS = _fb.DEFAULT_EIA_MAX_ATTEMPTS
DEFAULT_HTTP_HEADERS = _fb.DEFAULT_HTTP_HEADERS
EIA_861M_BULK_URLS = _fb.EIA_861M_BULK_URLS
EIA_EPM_TABLE_56A_URL = _fb.EIA_EPM_TABLE_56A_URL
EIA_RETAIL_SALES_URL = _fb.EIA_RETAIL_SALES_URL
METADATA_FILENAME = _fb.METADATA_FILENAME
STATE_FIPS_TO_ABBR = _fb.STATE_FIPS_TO_ABBR
STATE_RATES_FILENAME = _fb.STATE_RATES_FILENAME
_candidate_qcew_periods = _fb._candidate_qcew_periods
_clean_api_key = _fb._clean_api_key
_extract_eia_error_detail = _fb._extract_eia_error_detail
_parse_eia_epm_table_56a_html = _fb._parse_eia_epm_table_56a_html
_request_with_backoff = _fb._request_with_backoff
_safe_float = _fb._safe_float
_safe_int = _fb._safe_int
fetch_all_state_commercial_rates = _fb.fetch_all_state_commercial_rates
fetch_bls_ppi_series = _fb.fetch_bls_ppi_series

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("refresh_federal_benchmarks")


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
            nat_wage = national_wage_23821
            ratio = round(wage / nat_wage, 4)
            res_level = "county_23821"
        elif fips in county_238 and national_wage_238 and national_wage_238 > 0:
            wage = county_238[fips]["wage"]
            estabs = county_238[fips]["estabs"]
            emp = county_238[fips]["emp"]
            nat_wage = national_wage_238
            ratio = round(wage / nat_wage, 4)
            res_level = "county_238"
        elif st_fips in state_wages_23821:
            wage = state_wages_23821[st_fips]
            nat_wage = national_wage_23821
            ratio = round(wage / nat_wage, 4)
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
                "national_avg_weekly_wage": round(nat_wage, 2),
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


def fetch_state_commercial_rates(
    session: requests.Session,
    eia_api_key: str | None,
    *,
    max_attempts: int = DEFAULT_EIA_MAX_ATTEMPTS,
    backoff_base: float = DEFAULT_EIA_BACKOFF_BASE,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Fetch latest monthly commercial retail electricity prices ($/kWh) for all U.S. states from EIA.

    Delegates to ``grid_domain.federal_benchmarks.fetch_all_state_commercial_rates`` with
    bounded retries/backoff, Form EIA-861M bulk CSV/Excel fallback, and EPM Table 5.6.A HTML fallback.
    """
    payload, err_msg = fetch_all_state_commercial_rates(
        eia_api_key=eia_api_key or "",
        session=session,
        timeout=30.0,
        retry_status_codes=(400, 403),
        max_attempts=max_attempts,
        backoff_base=backoff_base,
        sleep_fn=sleep_fn,
        include_bulk_861m_fallback=True,
    )
    if payload.get("states"):
        logger.info(
            "Fetched latest monthly EIA commercial electricity prices for %s states/DC (%s).",
            len(payload["states"]),
            payload.get("source") or EIA_RETAIL_SALES_URL,
        )
        return payload

    detail = err_msg or "EIA_API_KEY not set"
    logger.warning(
        "Continuing without EIA commercial retail rates refresh (%s).",
        detail,
    )
    return {**payload, "warning": f"EIA refresh skipped: {detail}"}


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


REQUIRED_BLS_PPI_SERIES: tuple[str, ...] = (
    BLS_PPI_SWITCHGEAR_SERIES,
    BLS_PPI_CONSTRUCTION_INPUTS_SERIES,
)


def validate_county_cost_records(
    county_records: list[dict[str, Any]],
    *,
    max_ratio_delta: float = 0.001,
) -> None:
    """Verify every county record satisfies electrical_avg_weekly_wage / national_avg_weekly_wage == ratio."""
    violations: list[str] = []
    for rec in county_records:
        fips = str(rec.get("county_fips") or "unknown")
        wage = _safe_float(rec.get("electrical_avg_weekly_wage"))
        nat_wage = _safe_float(rec.get("national_avg_weekly_wage"))
        ratio = _safe_float(rec.get("electrical_wage_ratio"))
        if (
            wage is None
            or nat_wage is None
            or ratio is None
            or wage <= 0
            or nat_wage <= 0
            or ratio <= 0
        ):
            violations.append(
                f"{fips} (non-positive or missing wage/ratio: {wage}/{nat_wage} vs {ratio})"
            )
            continue
        expected = wage / nat_wage
        delta = abs(expected - ratio)
        if delta > max_ratio_delta:
            violations.append(
                f"{fips} ({rec.get('resolution_level', '')}: {wage}/{nat_wage}={expected:.4f} vs {ratio:.4f}, delta={delta:.4f})"
            )
    if violations:
        sample = "; ".join(violations[:5])
        raise RuntimeError(
            f"County wage ratio consistency check failed for {len(violations)} row(s) "
            f"(max allowed delta {max_ratio_delta}): {sample}"
        )


def _has_required_ppi_series(ppi_payload: Any) -> bool:
    """Return True when ppi_payload contains valid positive finite ratios for all required series."""
    if not isinstance(ppi_payload, dict):
        return False
    for sid in REQUIRED_BLS_PPI_SERIES:
        entry = ppi_payload.get(sid)
        if not isinstance(entry, dict):
            return False
        ratio = _safe_float(entry.get("ratio"))
        if ratio is None or not math.isfinite(ratio) or ratio <= 0:
            return False
    return True


def _resolve_effective_ppi_data(
    fetched_ppi: dict[str, Any],
    meta_path: Path,
    *,
    strict_ppi: bool = False,
) -> tuple[dict[str, Any], str, str | None]:
    """Validate fetched BLS PPI series, preserving prior snapshot on outage unless strict_ppi is set."""
    if _has_required_ppi_series(fetched_ppi):
        return fetched_ppi, "ok", None

    missing = [
        sid
        for sid in REQUIRED_BLS_PPI_SERIES
        if not isinstance(fetched_ppi.get(sid), dict)
        or (_safe_float(fetched_ppi[sid].get("ratio")) or 0.0) <= 0
    ]
    reason = f"Missing required BLS PPI series ({', '.join(missing)})"

    if strict_ppi:
        raise RuntimeError(f"Strict BLS PPI gate failed: {reason}.")

    if meta_path.exists():
        try:
            existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            existing_ppi = existing_meta.get("bls_ppi") if isinstance(existing_meta, dict) else None
            if _has_required_ppi_series(existing_ppi):
                logger.warning(
                    "Preserving existing BLS PPI snapshot from %s (%d series) because live fetch was incomplete: %s",
                    meta_path,
                    len(existing_ppi),
                    reason,
                )
                return existing_ppi, "fallback_preserved", f"{reason}; preserved prior snapshot."
        except (OSError, json.JSONDecodeError, ValueError):
            pass

    logger.warning(
        "BLS PPI refresh incomplete (%s) and no valid prior snapshot exists at %s.",
        reason,
        meta_path,
    )
    return fetched_ppi, "unavailable", reason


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
    parser.add_argument(
        "--strict-ppi",
        action="store_true",
        help="Exit non-zero if required BLS PPI series (PCU335313335313, WPUSI012011) are missing.",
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

    validate_county_cost_records(county_records, max_ratio_delta=0.001)

    meta_path = args.data_dir / METADATA_FILENAME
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
    effective_ppi_data, ppi_refresh_status, ppi_fallback_reason = _resolve_effective_ppi_data(
        ppi_data,
        meta_path,
        strict_ppi=args.strict_ppi,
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
    county_238_nat_wages = [
        _safe_float(r.get("national_avg_weekly_wage"))
        for r in county_records
        if r.get("resolution_level") == "county_238"
    ]
    national_wage_238 = next(
        (round(w, 2) for w in county_238_nat_wages if w is not None and w > 0), None
    )
    dod_acf_populated_count = sum(
        1 for r in county_records if str(r.get("dod_acf", "")).strip() != ""
    )
    metadata: dict[str, Any] = {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "qcew_period": qcew_period,
        "qcew_naics_code": "23821",
        "qcew_national_23821_weekly_wage": national_wage,
        "qcew_national_238_weekly_wage": national_wage_238,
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
        "dod_acf_populated_count": dod_acf_populated_count,
        "ppi_base_year": args.base_year,
        "bls_ppi": effective_ppi_data,
        "ppi_refresh_status": ppi_refresh_status,
        "eia_state_count": len(effective_states),
        "eia_period": eia_period,
        "eia_refresh_status": eia_refresh_status,
        "sources": {
            "bls_qcew": "https://data.bls.gov/cew/data/api/",
            "bls_ppi": "https://api.bls.gov/publicAPI/v2/timeseries/data/",
            "eia_retail_sales": str(effective_rates_payload.get("source") or EIA_RETAIL_SALES_URL),
        },
    }
    if ppi_fallback_reason:
        metadata["ppi_fallback_reason"] = ppi_fallback_reason
    if eia_fallback_reason:
        metadata["eia_fallback_reason"] = eia_fallback_reason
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
