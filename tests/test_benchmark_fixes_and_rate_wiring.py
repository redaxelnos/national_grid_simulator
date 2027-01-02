"""Regression tests for county wage denominators, EIA rate wiring, provenance, and refresh gates."""

from __future__ import annotations

import csv
import gzip
import io
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from grid_domain import federal_benchmarks as fb
from grid_domain.html_briefs import render_comparison_brief_html, render_site_brief_html
from grid_domain.payback import (
    ISO_COMMERCIAL_RATE_PRESETS,
    FinancialAssumptions,
    compute_site_financial_summary,
)
from scripts import refresh_federal_benchmarks as rfb
from shortlist_utils import (
    enrich_dataframe_with_financials,
    export_shortlist_csv,
    export_shortlist_geojson,
    make_site_key,
)
from simulator import site_dossier

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DATA_DIR = _REPO_ROOT / "data"


# ---------------------------------------------------------------------------
# 1. Bundled artifact integrity & NAICS 238 wage denominator alignment
# ---------------------------------------------------------------------------
def test_bundled_county_cost_indices_zero_ratio_mismatches_and_metadata() -> None:
    cost_path = _DATA_DIR / fb.COUNTY_COST_FILENAME
    meta_path = _DATA_DIR / fb.METADATA_FILENAME

    with gzip.open(cost_path, "rt", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == [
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
        rows = list(reader)

    assert len(rows) >= 3000
    mismatches = []
    county_238_nat_wages: set[float] = set()
    for row in rows:
        wage = float(row["electrical_avg_weekly_wage"])
        nat_wage = float(row["national_avg_weekly_wage"])
        ratio = float(row["electrical_wage_ratio"])
        if abs((wage / nat_wage) - ratio) > 0.001:
            mismatches.append((row["county_fips"], wage, nat_wage, ratio))
        if row["resolution_level"] == "county_238":
            county_238_nat_wages.add(nat_wage)

    assert mismatches == [], f"Found {len(mismatches)} ratio mismatches: {mismatches[:5]}"
    assert len(county_238_nat_wages) == 1

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["qcew_national_238_weekly_wage"] == next(iter(county_238_nat_wages))
    assert "dod_acf_populated_count" in meta
    assert isinstance(meta["dod_acf_populated_count"], int)
    assert fb.BLS_PPI_SWITCHGEAR_SERIES in meta["bls_ppi"]
    assert fb.BLS_PPI_CONSTRUCTION_INPUTS_SERIES in meta["bls_ppi"]


def test_build_county_cost_table_aligns_county_238_denominator() -> None:
    rows_23821 = [
        {
            "area_fips": "US000",
            "own_code": "5",
            "size_code": "0",
            "disclosure_code": "",
            "avg_wkly_wage": "1740.00",
            "qtrly_estabs": "80000",
            "month3_emplvl": "1000000",
        },
        {
            "area_fips": "48000",
            "own_code": "5",
            "size_code": "0",
            "disclosure_code": "",
            "avg_wkly_wage": "1653.00",
            "qtrly_estabs": "5000",
            "month3_emplvl": "90000",
        },
        {
            "area_fips": "48201",
            "own_code": "5",
            "size_code": "0",
            "disclosure_code": "",
            "avg_wkly_wage": "1800.00",
            "qtrly_estabs": "400",
            "month3_emplvl": "12000",
        },
        {
            "area_fips": "48001",
            "own_code": "5",
            "size_code": "0",
            "disclosure_code": "N",
            "avg_wkly_wage": "0",
            "qtrly_estabs": "0",
            "month3_emplvl": "0",
        },
    ]
    rows_238 = [
        {
            "area_fips": "US000",
            "own_code": "5",
            "size_code": "0",
            "disclosure_code": "",
            "avg_wkly_wage": "1546.00",
            "qtrly_estabs": "400000",
            "month3_emplvl": "4000000",
        },
        {
            "area_fips": "48001",
            "own_code": "5",
            "size_code": "0",
            "disclosure_code": "",
            "avg_wkly_wage": "1236.80",
            "qtrly_estabs": "25",
            "month3_emplvl": "180",
        },
    ]

    with patch.object(
        rfb,
        "_fetch_qcew_industry_slice",
        side_effect=[(rows_23821, 2026, 2), (rows_238, 2026, 2)],
    ):
        records, period, nat_23821 = rfb.build_county_cost_table(MagicMock(), {})

    assert period == "2026 Q2"
    assert nat_23821 == 1740.0
    by_fips = {r["county_fips"]: r for r in records}
    assert by_fips["48201"]["resolution_level"] == "county_23821"
    assert by_fips["48201"]["national_avg_weekly_wage"] == 1740.0
    assert by_fips["48001"]["resolution_level"] == "county_238"
    assert by_fips["48001"]["national_avg_weekly_wage"] == 1546.0
    assert by_fips["48001"]["electrical_wage_ratio"] == pytest.approx(1236.80 / 1546.0, abs=1e-4)
    # Passes ratio consistency gate
    rfb.validate_county_cost_records(records, max_ratio_delta=0.001)


# ---------------------------------------------------------------------------
# 2. Refresh anomaly gates (ratio math & BLS PPI preservation / strict mode)
# ---------------------------------------------------------------------------
def test_validate_county_cost_records_fails_on_ratio_mismatch() -> None:
    bad_records = [
        {
            "county_fips": "48001",
            "resolution_level": "county_238",
            "electrical_avg_weekly_wage": 1236.80,
            "national_avg_weekly_wage": 1740.00,  # mismatched denominator
            "electrical_wage_ratio": 0.8000,
        }
    ]
    with pytest.raises(RuntimeError, match="County wage ratio consistency check failed"):
        rfb.validate_county_cost_records(bad_records, max_ratio_delta=0.001)


def test_refresh_preserves_prior_bls_ppi_on_empty_response(tmp_path: Path) -> None:
    prior_ppi = {
        fb.BLS_PPI_SWITCHGEAR_SERIES: {
            "series_id": fb.BLS_PPI_SWITCHGEAR_SERIES,
            "latest_value": 414.894,
            "latest_period": "2026-11",
            "base_year": 2024,
            "base_average": 322.648,
            "ratio": 1.2859,
        },
        fb.BLS_PPI_CONSTRUCTION_INPUTS_SERIES: {
            "series_id": fb.BLS_PPI_CONSTRUCTION_INPUTS_SERIES,
            "latest_value": 382.338,
            "latest_period": "2026-11",
            "base_year": 2024,
            "base_average": 328.522,
            "ratio": 1.1638,
        },
    }
    meta_path = tmp_path / fb.METADATA_FILENAME
    meta_path.write_text(
        json.dumps({"bls_ppi": prior_ppi, "qcew_period": "2026 Q2"}, indent=2) + "\n",
        encoding="utf-8",
    )

    fake_counties = [
        {
            "county_fips": f"{i:05d}",
            "state_abbr": "TX",
            "county_name": f"County {i}",
            "resolution_level": "county_238" if i == 1 else "county_23821",
            "qcew_period": "2026 Q2",
            "electrical_avg_weekly_wage": 1546.0 if i == 1 else 1740.0,
            "national_avg_weekly_wage": 1546.0 if i == 1 else 1740.0,
            "electrical_wage_ratio": 1.0,
            "electrical_establishments": 10,
            "electrical_employment": 100,
            "dod_acf": "",
        }
        for i in range(1, 2505)
    ]

    with (
        patch.object(
            rfb,
            "build_county_cost_table",
            return_value=(fake_counties, "2026 Q2", 1740.0),
        ),
        patch.object(rfb, "fetch_bls_ppi_series", return_value={}),
        patch.object(
            rfb,
            "fetch_state_commercial_rates",
            return_value={
                "generated_at": "2027-01-02 00:00 UTC",
                "source": rfb.EIA_RETAIL_SALES_URL,
                "sector": "COM",
                "frequency": "monthly",
                "states": {
                    "TX": {
                        "state_abbr": "TX",
                        "state_name": "Texas",
                        "period": "2026-10",
                        "price_cents_kwh": 9.2,
                        "price_usd_kwh": 0.092,
                    }
                },
            },
        ),
        patch("sys.argv", ["refresh_federal_benchmarks.py", "--data-dir", str(tmp_path)]),
    ):
        rc = rfb.main()

    assert rc == 0
    written_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert written_meta["ppi_refresh_status"] == "fallback_preserved"
    assert written_meta["bls_ppi"] == prior_ppi
    assert written_meta["qcew_national_238_weekly_wage"] == 1546.0
    assert written_meta["dod_acf_populated_count"] == 0


def test_refresh_strict_ppi_exits_nonzero_on_missing_series(tmp_path: Path) -> None:
    fake_counties = [
        {
            "county_fips": f"{i:05d}",
            "state_abbr": "TX",
            "county_name": f"County {i}",
            "resolution_level": "county_23821",
            "qcew_period": "2026 Q2",
            "electrical_avg_weekly_wage": 1740.0,
            "national_avg_weekly_wage": 1740.0,
            "electrical_wage_ratio": 1.0,
            "electrical_establishments": 10,
            "electrical_employment": 100,
            "dod_acf": "",
        }
        for i in range(1, 2505)
    ]

    with (
        patch.object(
            rfb,
            "build_county_cost_table",
            return_value=(fake_counties, "2026 Q2", 1740.0),
        ),
        patch.object(rfb, "fetch_bls_ppi_series", return_value={}),
        patch(
            "sys.argv",
            ["refresh_federal_benchmarks.py", "--data-dir", str(tmp_path), "--strict-ppi"],
        ),
        pytest.raises(RuntimeError, match="Strict BLS PPI gate failed"),
    ):
        rfb.main()


# ---------------------------------------------------------------------------
# 3. Non-silent PPI & DoD ACF fallback status in resolve_county_cost_index
# ---------------------------------------------------------------------------
def _write_temp_benchmark_artifacts(
    tmp_path: Path, *, dod_acf: str, bls_ppi: dict[str, object]
) -> None:
    cost_path = tmp_path / fb.COUNTY_COST_FILENAME
    with gzip.open(cost_path, "wt", encoding="utf-8", newline="") as gz:
        writer = csv.DictWriter(
            gz,
            fieldnames=[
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
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "county_fips": "48201",
                "state_abbr": "TX",
                "county_name": "Harris County (TX)",
                "resolution_level": "county_23821",
                "qcew_period": "2026 Q2",
                "electrical_avg_weekly_wage": "1740.0",
                "national_avg_weekly_wage": "1740.0",
                "electrical_wage_ratio": "1.0",
                "electrical_establishments": "100",
                "electrical_employment": "1000",
                "dod_acf": dod_acf,
            }
        )
    (tmp_path / fb.METADATA_FILENAME).write_text(
        json.dumps({"qcew_period": "2026 Q2", "bls_ppi": bls_ppi}), encoding="utf-8"
    )
    (tmp_path / fb.STATE_RATES_FILENAME).write_text(json.dumps({"states": {}}), encoding="utf-8")


def test_resolve_county_cost_index_downgrades_to_fallback_when_ppi_or_dod_missing(
    tmp_path: Path,
) -> None:
    # Case A: Empty bls_ppi and missing dod_acf
    dir_empty = tmp_path / "empty_ppi"
    dir_empty.mkdir()
    _write_temp_benchmark_artifacts(dir_empty, dod_acf="", bls_ppi={})
    res_empty = fb.resolve_county_cost_index("48201", data_dir=dir_empty, allow_live_api=False)
    assert res_empty.status == "FALLBACK"
    assert fb.BLS_PPI_SWITCHGEAR_SERIES in res_empty.notes
    assert fb.BLS_PPI_CONSTRUCTION_INPUTS_SERIES in res_empty.notes
    assert "DoD Area Cost Factor" in res_empty.notes

    # Case B: Valid PPI but missing dod_acf
    full_ppi = {
        fb.BLS_PPI_SWITCHGEAR_SERIES: {"ratio": 1.2859},
        fb.BLS_PPI_CONSTRUCTION_INPUTS_SERIES: {"ratio": 1.1638},
    }
    dir_no_dod = tmp_path / "no_dod"
    dir_no_dod.mkdir()
    _write_temp_benchmark_artifacts(dir_no_dod, dod_acf="", bls_ppi=full_ppi)
    res_no_dod = fb.resolve_county_cost_index("48201", data_dir=dir_no_dod, allow_live_api=False)
    assert res_no_dod.status == "FALLBACK"
    assert "DoD Area Cost Factor" in res_no_dod.notes

    # Case C: Direct county QCEW + both PPI series + DoD ACF -> VERIFIED
    dir_full = tmp_path / "full_verified"
    dir_full.mkdir()
    _write_temp_benchmark_artifacts(dir_full, dod_acf="0.94", bls_ppi=full_ppi)
    res_full = fb.resolve_county_cost_index("48201", data_dir=dir_full, allow_live_api=False)
    assert res_full.status == "VERIFIED"
    assert "Fallback components" not in res_full.notes


# ---------------------------------------------------------------------------
# 4. Comparison panel & HTML briefs wire offline federal_intel (EIA rates)
# ---------------------------------------------------------------------------
def test_comparison_panel_and_briefs_use_bundled_eia_rates_offline() -> None:
    expected_eia = {
        "ERCO": ("48201000100", "TX", 0.0920),
        "AZPS": ("04013000100", "AZ", 0.1166),
        "FPL": ("12086000100", "FL", 0.1179),
        "MISO": ("17031000100", "IL", 0.1476),
    }

    basket = [
        {
            "site_title": f"{iso} Finalist ({st})",
            "site_name": f"{iso} Finalist ({st})",
            "site_iso_code": iso,
            "state_abbr": st,
            "tract_geoid": tract,
            "dist_miles": 2.5,
            "trans_dist_miles": 0.8,
            "real_grid_stress": 65.0,
            "is_j40_dac": True,
            "is_30c_eligible": True,
            "source_lat": 35.0,
            "source_lon": -95.0,
        }
        for iso, (tract, st, _rate) in expected_eia.items()
    ]

    # Verify evaluate_site_federal_intelligence(allow_live_api=False) + compute_site_financial_summary
    rfp_by_key = {}
    for site in basket:
        intel = fb.evaluate_site_federal_intelligence(site, allow_live_api=False)
        rfp_by_key[make_site_key(site)] = intel
        fin = compute_site_financial_summary(site, assumptions=None, federal_intel=intel)
        iso = site["site_iso_code"]
        _, _, expected_rate = expected_eia[iso]
        assert fin["utility_cost_kwh"] == pytest.approx(expected_rate, abs=1e-4)
        assert fin["utility_cost_kwh"] != pytest.approx(ISO_COMMERCIAL_RATE_PRESETS[iso], abs=1e-3)
        assert fin["tariff_source"] == "EIA API v2 Retail Sales"
        assert fin["tariff_vintage"] == "2026-10"

    # Verify render_site_brief_html passes rfp_intel when financials is omitted
    tx_site = basket[0]
    tx_intel = rfp_by_key[make_site_key(tx_site)]
    with patch(
        "grid_domain.html_briefs.compute_site_financial_summary",
        wraps=compute_site_financial_summary,
    ) as spy_site_fin:
        html_single = render_site_brief_html(tx_site, financials=None, rfp_intel=tx_intel)
    assert spy_site_fin.call_count == 1
    assert spy_site_fin.call_args.kwargs["federal_intel"] is tx_intel
    assert "$0.09" in html_single

    # Verify render_comparison_brief_html passes matching rfp_intel_by_key when financials_list is omitted
    with patch(
        "grid_domain.html_briefs.compute_site_financial_summary",
        wraps=compute_site_financial_summary,
    ) as spy_cmp_fin:
        html_cmp = render_comparison_brief_html(
            basket,
            financials_list=None,
            site_key_fn=make_site_key,
            rfp_intel_by_key=rfp_by_key,
        )
    assert spy_cmp_fin.call_count == len(basket)
    for call_item, site in zip(spy_cmp_fin.call_args_list, basket, strict=True):
        assert call_item.kwargs["federal_intel"] is rfp_by_key[make_site_key(site)]
    assert "ERCO Finalist (TX)" in html_cmp


def test_render_comparison_panel_passes_cached_federal_intel_before_financials(monkeypatch) -> None:
    captured_fins: list[dict[str, object]] = []
    real_compute = compute_site_financial_summary

    def _spy_compute(site, assumptions=None, *, federal_intel=None):
        res = real_compute(site, assumptions=assumptions, federal_intel=federal_intel)
        captured_fins.append(res)
        return res

    monkeypatch.setattr(site_dossier, "compute_site_financial_summary", _spy_compute)

    fake_st = MagicMock()
    fake_st.session_state = {}
    fake_st.columns.side_effect = lambda spec: [
        MagicMock() for _ in range(spec if isinstance(spec, int) else len(spec))
    ]
    fake_st.tabs.side_effect = lambda labels: [MagicMock() for _ in labels]
    fake_st.button.return_value = False
    monkeypatch.setattr(site_dossier, "st", fake_st)
    monkeypatch.setattr(site_dossier, "render_heading", lambda *a, **k: None)
    monkeypatch.setattr(site_dossier, "render_accessible_table", lambda *a, **k: None)

    basket = [
        {
            "site_title": "TX Hub",
            "site_iso_code": "ERCO",
            "tract_geoid": "48201000100",
            "dist_miles": 2.5,
            "trans_dist_miles": 0.5,
            "real_grid_stress": 60.0,
            "is_j40_dac": True,
            "is_30c_eligible": True,
            "source_lat": 29.76,
            "source_lon": -95.36,
        },
        {
            "site_title": "AZ Hub",
            "site_iso_code": "AZPS",
            "tract_geoid": "04013000100",
            "dist_miles": 2.5,
            "trans_dist_miles": 0.5,
            "real_grid_stress": 60.0,
            "is_j40_dac": True,
            "is_30c_eligible": True,
            "source_lat": 33.45,
            "source_lon": -112.07,
        },
    ]

    site_dossier._render_comparison_panel(basket, "ERCO")

    assert len(captured_fins) == 2
    assert captured_fins[0]["utility_cost_kwh"] == pytest.approx(0.0920, abs=1e-4)
    assert captured_fins[0]["tariff_source"] == "EIA API v2 Retail Sales"
    assert captured_fins[1]["utility_cost_kwh"] == pytest.approx(0.1166, abs=1e-4)
    assert captured_fins[1]["tariff_source"] == "EIA API v2 Retail Sales"


# ---------------------------------------------------------------------------
# 5. Shortlist enrichment & exports match single-site EIA rates for all 51 states
# ---------------------------------------------------------------------------
def test_shortlist_exports_match_single_site_eia_rates_for_all_states() -> None:
    _, state_rates, _ = fb.load_local_federal_artifacts()
    assert len(state_rates) == 51
    abbr_to_fips = {abbr: fips for fips, abbr in fb.STATE_FIPS_TO_ABBR.items()}

    rows = []
    for idx, (st_abbr, _rec) in enumerate(sorted(state_rates.items())):
        st_fips = abbr_to_fips[st_abbr]
        rows.append(
            {
                "site_name": f"Site {st_abbr}",
                "site_title": f"Site {st_abbr}",
                "status": "EV Desert (>2.0 mi)",
                "site_iso_code": "ERCO",
                # Alternate between state_abbr and tract_geoid resolution paths
                "state_abbr": st_abbr if idx % 2 == 0 else "",
                "tract_geoid": f"{st_fips}001000100",
                "dist_miles": 2.5,
                "trans_dist_miles": 0.5,
                "real_grid_stress": 60.0,
                "is_j40_dac": True,
                "is_30c_eligible": True,
                "source_lat": 35.0,
                "source_lon": -95.0,
            }
        )

    df = pd.DataFrame(rows)
    enriched = enrich_dataframe_with_financials(df, assumptions=None)

    for idx, row in enumerate(rows):
        intel = fb.evaluate_site_federal_intelligence(row, allow_live_api=False)
        single = compute_site_financial_summary(row, assumptions=None, federal_intel=intel)
        assert float(enriched.loc[idx, "utility_cost_kwh"]) == pytest.approx(
            float(single["utility_cost_kwh"]), abs=1e-4
        )
        assert enriched.loc[idx, "utility_rate_source"] == "EIA API v2 Retail Sales"

    # Verify CSV and GeoJSON exports carry the EIA rate and provenance columns
    csv_text = export_shortlist_csv(enriched).decode("utf-8")
    csv_rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(csv_rows) == 51
    assert "Utility Rate ($/kWh)" in csv_rows[0]
    assert "Utility Rate Source" in csv_rows[0]
    assert "Cost Index Status" in csv_rows[0]

    fc = json.loads(export_shortlist_geojson(enriched).decode("utf-8"))
    assert len(fc["features"]) == 51
    tx_feat = next(f for f in fc["features"] if f["properties"]["site_title"] == "Site TX")
    assert tx_feat["properties"]["utility_cost_kwh"] == pytest.approx(0.0920, abs=1e-4)
    assert tx_feat["properties"]["utility_rate_source"] == "EIA API v2 Retail Sales"


def test_shortlist_enrichment_preserves_manual_overrides_and_non_silent_fallback() -> None:
    df = pd.DataFrame(
        [
            {
                "site_name": "TX Site",
                "site_title": "TX Site",
                "site_iso_code": "ERCO",
                "tract_geoid": "48201000100",
                "dist_miles": 2.5,
                "real_grid_stress": 60.0,
                "is_j40_dac": True,
                "is_30c_eligible": True,
            },
            {
                "site_name": "Unknown State Site",
                "site_title": "Unknown State Site",
                "site_iso_code": "PJM",
                "tract_geoid": "",
                "dist_miles": 2.5,
                "real_grid_stress": 60.0,
                "is_j40_dac": False,
                "is_30c_eligible": False,
            },
        ]
    )

    # Default (apply_county_cost_index=False): TX still uses EIA rate, Unknown falls back to ISO preset
    enriched_default = enrich_dataframe_with_financials(df, assumptions=None)
    assert enriched_default.loc[0, "utility_cost_kwh"] == pytest.approx(0.0920, abs=1e-4)
    assert enriched_default.loc[0, "utility_rate_source"] == "EIA API v2 Retail Sales"
    assert enriched_default.loc[1, "utility_cost_kwh"] == pytest.approx(
        ISO_COMMERCIAL_RATE_PRESETS["PJM"], abs=1e-4
    )
    assert enriched_default.loc[1, "utility_rate_source"] == "ISO Commercial Preset"

    # With apply_county_cost_index=True: TX cost_index_status is FALLBACK (no DoD ACF), Unknown is UNAVAILABLE
    enriched_cci = enrich_dataframe_with_financials(
        df, assumptions=FinancialAssumptions(apply_county_cost_index=True)
    )
    assert enriched_cci.loc[0, "cost_index_status"] == "FALLBACK"
    assert enriched_cci.loc[1, "cost_index_status"] == "UNAVAILABLE"

    # Explicit user overrides preserved (including utility_cost_kwh and demand_charge_kw_mo=0.0)
    enriched_override = enrich_dataframe_with_financials(
        df,
        assumptions=FinancialAssumptions(utility_cost_kwh=0.22, demand_charge_kw_mo=0.0),
    )
    assert all(
        float(v) == pytest.approx(0.22, abs=1e-4) for v in enriched_override["utility_cost_kwh"]
    )
    assert all(v == "User Override" for v in enriched_override["utility_rate_source"])
