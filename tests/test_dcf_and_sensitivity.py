"""Unit, AppTest, export parity, and WCAG contrast tests for multi-year DCF and sensitivity matrix."""

from __future__ import annotations

import csv
import io
import math
import sys
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from grid_domain.html_briefs import render_site_brief_html  # noqa: E402
from grid_domain.payback import (  # noqa: E402
    ACTIVE_DOSSIER_ASSUMPTIONS_STATE_KEY,
    FinancialAssumptions,
    calculate_dcf_metrics,
    calculate_npv_sensitivity_matrix,
    compute_site_financial_summary,
)
from shortlist_utils import (  # noqa: E402
    DEFAULT_WEIGHTS,
    compute_suitability_scores,
    enrich_dataframe_with_financials,
    export_shortlist_csv,
)


def _relative_luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))

    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.722 * 0.0 + 0.0722 * _lin(b)


def _contrast_ratio(fg: str, bg: str) -> float:
    l1 = _relative_luminance(fg)
    l2 = _relative_luminance(bg)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def test_dcf_schedule_ramp_npv_irr_and_breakeven_accuracy() -> None:
    dcf = calculate_dcf_metrics(
        ports=8,
        power_kw=350.0,
        net_capex=364000.0,
        utilization_pct=18.0,
        retail_price_kwh=0.45,
        utility_cost_kwh=0.15,
        monthly_om_per_port=250.0,
        demand_charge_kw_mo=0.0,
        discount_rate_pct=8.0,
        analysis_horizon_years=5,
        year1_ramp_pct=50.0,
    )

    assert dcf["horizon_years"] == 5
    assert len(dcf["schedule"]) == 6  # Y0..Y5
    assert dcf["schedule"][0]["label"] == "Y0"
    assert math.isclose(dcf["schedule"][0]["net_cash_flow"], -364000.0)
    assert math.isclose(dcf["schedule"][1]["utilization_pct"], 9.0)
    assert math.isclose(dcf["schedule"][2]["utilization_pct"], 13.5)
    assert math.isclose(dcf["schedule"][3]["utilization_pct"], 18.0)
    assert math.isclose(dcf["schedule"][4]["utilization_pct"], 18.0)
    assert math.isclose(dcf["schedule"][5]["utilization_pct"], 18.0)

    # Verify discounted cash flows sum to NPV
    recomputed_npv = sum(row["net_cash_flow"] / ((1.08) ** row["year"]) for row in dcf["schedule"])
    assert math.isclose(dcf["npv"], recomputed_npv, rel_tol=1e-9, abs_tol=1e-6)
    assert dcf["is_dcf_viable"] is True
    assert dcf["discounted_payback_years"] is not None
    assert 0.0 < dcf["discounted_payback_years"] <= 5.0

    # Verify IRR solves NPV(IRR) == 0
    assert dcf["irr_pct"] is not None and dcf["irr_pct"] > 8.0
    irr_dec = dcf["irr_pct"] / 100.0
    npv_at_irr = sum(
        row["net_cash_flow"] / ((1.0 + irr_dec) ** row["year"]) for row in dcf["schedule"]
    )
    assert math.isclose(npv_at_irr, 0.0, abs_tol=1e-3)

    # Verify breakeven utilization yields NPV == 0
    be_u = dcf["breakeven_utilization_pct"]
    assert be_u is not None and 0.0 < be_u < 18.0
    be_dcf = calculate_dcf_metrics(
        ports=8,
        power_kw=350.0,
        net_capex=364000.0,
        utilization_pct=be_u,
        retail_price_kwh=0.45,
        utility_cost_kwh=0.15,
        monthly_om_per_port=250.0,
        demand_charge_kw_mo=0.0,
        discount_rate_pct=8.0,
        analysis_horizon_years=5,
        year1_ramp_pct=50.0,
    )
    assert math.isclose(be_dcf["npv"], 0.0, abs_tol=1e-2)


def test_dcf_non_viable_zero_noi_and_edge_cases() -> None:
    # Negative NOI -> unrecoverable CAPEX, None for IRR and discounted payback
    neg = calculate_dcf_metrics(
        ports=4,
        power_kw=150.0,
        net_capex=350000.0,
        utilization_pct=15.0,
        retail_price_kwh=0.10,
        utility_cost_kwh=0.25,
        monthly_om_per_port=250.0,
    )
    assert neg["npv"] < 0.0
    assert neg["is_dcf_viable"] is False
    assert neg["irr_pct"] is None
    assert neg["discounted_payback_years"] is None
    assert neg["breakeven_utilization_pct"] is None

    # Zero NOI -> unrecoverable CAPEX, None for IRR and discounted payback
    zero_noi = calculate_dcf_metrics(
        ports=4,
        power_kw=150.0,
        net_capex=350000.0,
        utilization_pct=15.0,
        retail_price_kwh=0.15,
        utility_cost_kwh=0.15,
        monthly_om_per_port=0.0,
    )
    assert math.isclose(zero_noi["npv"], -350000.0)
    assert zero_noi["is_dcf_viable"] is False
    assert zero_noi["irr_pct"] is None
    assert zero_noi["discounted_payback_years"] is None

    # Positive NOI that still fails to recover huge CAPEX within horizon
    unrecovered = calculate_dcf_metrics(
        ports=4,
        power_kw=150.0,
        net_capex=5_000_000.0,
        utilization_pct=12.0,
        retail_price_kwh=0.45,
        utility_cost_kwh=0.15,
        monthly_om_per_port=250.0,
        analysis_horizon_years=5,
    )
    assert unrecovered["npv"] < 0.0
    assert unrecovered["irr_pct"] is None
    assert unrecovered["discounted_payback_years"] is None

    # Zero net CAPEX with positive NOI -> 0.0 discounted payback, None IRR
    zero_capex = calculate_dcf_metrics(
        ports=4,
        power_kw=150.0,
        net_capex=0.0,
        utilization_pct=15.0,
        retail_price_kwh=0.45,
        utility_cost_kwh=0.15,
        monthly_om_per_port=250.0,
    )
    assert zero_capex["npv"] > 0.0
    assert zero_capex["irr_pct"] is None
    assert zero_capex["discounted_payback_years"] == 0.0

    # 10-year horizon has 11 schedule entries (Y0..Y10)
    ten_yr = calculate_dcf_metrics(
        ports=4,
        power_kw=150.0,
        net_capex=350000.0,
        utilization_pct=15.0,
        retail_price_kwh=0.45,
        utility_cost_kwh=0.15,
        monthly_om_per_port=250.0,
        analysis_horizon_years=10,
        discount_rate_pct=0.0,
    )
    assert ten_yr["horizon_years"] == 10
    assert len(ten_yr["schedule"]) == 11
    assert ten_yr["schedule"][-1]["label"] == "Y10"


def test_sensitivity_matrix_dimensions_base_case_and_monotonicity() -> None:
    base_dcf = calculate_dcf_metrics(
        ports=4,
        power_kw=150.0,
        net_capex=360000.0,
        utilization_pct=18.0,
        retail_price_kwh=0.45,
        utility_cost_kwh=0.15,
        monthly_om_per_port=250.0,
        demand_charge_kw_mo=15.0,
        discount_rate_pct=8.0,
        analysis_horizon_years=5,
        year1_ramp_pct=50.0,
    )
    matrix = calculate_npv_sensitivity_matrix(
        ports=4,
        power_kw=150.0,
        net_capex=360000.0,
        base_utilization_pct=18.0,
        base_retail_price_kwh=0.45,
        utility_cost_kwh=0.15,
        monthly_om_per_port=250.0,
        demand_charge_kw_mo=15.0,
        discount_rate_pct=8.0,
        analysis_horizon_years=5,
        year1_ramp_pct=50.0,
    )

    assert len(matrix["utilization_values"]) == 5
    assert len(matrix["retail_price_values"]) == 5
    assert len(matrix["cells"]) == 5
    assert all(len(row) == 5 for row in matrix["cells"])
    assert matrix["total_cell_count"] == 25

    base_cell = matrix["cells"][matrix["base_row_index"]][matrix["base_col_index"]]
    assert base_cell["is_base_case"] is True
    assert math.isclose(base_cell["npv"], base_dcf["npv"], rel_tol=1e-9, abs_tol=1e-6)

    # Monotonic across retail price (left to right)
    for row in matrix["cells"]:
        npvs = [c["npv"] for c in row]
        assert npvs == sorted(npvs)
        for c in row:
            assert c["status_label"] in {"Viable", "Negative NPV"}

    # Monotonic across utilization (top to bottom) when retail > utility
    for col_idx in range(5):
        if matrix["retail_price_values"][col_idx] > 0.15:
            col_npvs = [matrix["cells"][r][col_idx]["npv"] for r in range(5)]
            assert col_npvs == sorted(col_npvs)


def test_shortlist_csv_and_summary_dcf_parity() -> None:
    df = pd.DataFrame(
        [
            {
                "site_name": "PJM Plaza Alpha",
                "site_title": "PJM Plaza Alpha",
                "status": "EV Desert (>2.0 mi)",
                "dist_miles": 4.8,
                "trans_dist_miles": 0.4,
                "real_grid_stress": 42.0,
                "is_j40_dac": True,
                "is_30c_eligible": True,
                "tract_geoid": "42091201402",
                "source_lat": 40.0984,
                "source_lon": -75.3821,
                "nearest_charger": "King of Prussia DCFC",
                "site_iso_code": "PJM",
            },
            {
                "site_name": "CAISO Stress Site",
                "site_title": "CAISO Stress Site",
                "status": "Well-Served",
                "dist_miles": 0.5,
                "trans_dist_miles": 3.0,
                "real_grid_stress": 105.0,
                "is_j40_dac": False,
                "is_30c_eligible": False,
                "tract_geoid": "06019001407",
                "source_lat": 37.2,
                "source_lon": -119.5,
                "nearest_charger": "Fresno DCFC",
                "site_iso_code": "CISO",
            },
        ]
    )
    ranked = compute_suitability_scores(df, DEFAULT_WEIGHTS)
    assumptions = FinancialAssumptions.from_mapping(
        {
            "ports": 6,
            "power_kw": 350,
            "utilization_pct": 18.0,
            "retail_price_kwh": 0.48,
            "utility_cost_kwh": 0.15,
            "discount_rate_pct": 9.5,
            "analysis_horizon_years": 7,
            "year1_ramp_pct": 60.0,
        }
    )

    enriched = enrich_dataframe_with_financials(ranked, assumptions=assumptions)
    for idx, row in enriched.iterrows():
        single = compute_site_financial_summary(ranked.loc[idx].to_dict(), assumptions=assumptions)
        assert math.isclose(float(row["npv"]), float(single["npv"]), rel_tol=1e-6, abs_tol=0.01)
        if single["irr_pct"] is None:
            assert pd.isna(row["irr_pct"])
        else:
            assert math.isclose(
                float(row["irr_pct"]), float(single["irr_pct"]), rel_tol=1e-6, abs_tol=0.01
            )
        if single["discounted_payback_years"] is None:
            assert pd.isna(row["discounted_payback_years"])
        else:
            assert math.isclose(
                float(row["discounted_payback_years"]),
                float(single["discounted_payback_years"]),
                rel_tol=1e-6,
                abs_tol=0.01,
            )

    csv_text = export_shortlist_csv(ranked, financial_assumptions=assumptions).decode("utf-8")
    reader = csv.DictReader(io.StringIO(csv_text))
    headers = reader.fieldnames or []
    assert "NPV ($)" in headers
    assert "IRR (%)" in headers
    assert "Discounted Payback (yrs)" in headers
    rows = list(reader)
    assert len(rows) == 2
    assert float(rows[0]["NPV ($)"]) == float(enriched.iloc[0]["npv"])


def test_dossier_apptest_dcf_controls_tables_and_session_state() -> None:
    script = """
import streamlit as st
from grid_domain.dossier import render_site_dossier

site = {
    "site_title": "Interstate 76 Service Plaza",
    "source_lon": -75.3821,
    "source_lat": 40.0984,
    "nearest_charger": "King of Prussia DCFC",
    "status": "EV Desert (>2.0 mi)",
    "dist_miles": 2.4,
    "trans_dist_miles": 0.6,
    "real_grid_stress": 38.0,
    "tract_geoid": "42091201402",
    "j40_status": "Yes (CEJST v1.0 DAC)",
    "section_30c_status": "Yes (Eligible 30C Tract)",
    "is_j40_dac": True,
    "is_30c_eligible": True,
}
render_site_dossier(
    selected_site=site,
    site_type="candidate",
    iso_loads={"PJM": (58.0, True, "EIA-930")},
)
"""
    at = AppTest.from_string(script, default_timeout=20)
    at.run()
    assert not at.exception

    all_md = "\n".join(m.value for m in at.markdown)
    all_captions = "\n".join(c.value for c in at.caption)

    assert "Net Present Value (NPV)" in all_md
    assert "Discounted Payback" in all_md
    assert "Breakeven Utilization" in all_md
    assert "5-Year DCF Cash-Flow Schedule" in all_md
    assert "NPV Sensitivity Matrix (Utilization vs Retail Price)" in all_md
    assert (
        "excludes time-of-use interval simulation and dcf discounting" not in all_captions.lower()
    )
    assert "WACC" in all_captions

    ramp_input = next(n for n in at.number_input if "Year-1 Ramp" in n.label)
    horizon_input = next(n for n in at.number_input if "Analysis Horizon" in n.label)
    wacc_input = next(n for n in at.number_input if "WACC" in n.label)

    assert math.isclose(ramp_input.value, 50.0)
    assert horizon_input.value == 5
    assert math.isclose(wacc_input.value, 8.0)

    # Adjust horizon to 8 years and WACC to 10% -> persists to session state and updates schedule
    horizon_input.set_value(8).run()
    wacc_input = next(n for n in at.number_input if "WACC" in n.label)
    wacc_input.set_value(10.0).run()
    assert not at.exception

    updated_md = "\n".join(m.value for m in at.markdown)
    assert "8-Year DCF Cash-Flow Schedule" in updated_md
    assert "Y8" in updated_md

    saved = at.session_state[ACTIVE_DOSSIER_ASSUMPTIONS_STATE_KEY]
    assert saved["analysis_horizon_years"] == 8
    assert math.isclose(saved["discount_rate_pct"], 10.0)
    assert math.isclose(saved["year1_ramp_pct"], 50.0)


def test_html_site_brief_includes_dcf_schedule_sensitivity_and_updated_disclaimer() -> None:
    site = {
        "site_title": "Interstate 76 Service Plaza",
        "status": "EV Desert (>2.0 mi)",
        "dist_miles": 2.4,
        "trans_dist_miles": 0.6,
        "real_grid_stress": 38.0,
        "is_j40_dac": True,
        "is_30c_eligible": True,
        "j40_status": "Yes (CEJST v1.0 DAC)",
        "section_30c_status": "Yes (Eligible 30C Tract)",
        "tract_geoid": "42091201402",
        "source_lat": 40.0984,
        "source_lon": -75.3821,
        "site_iso_code": "PJM",
        "site_iso_name": "PJM Interconnection",
        "site_load_display": "58.0% (Live EIA)",
    }
    assumptions = FinancialAssumptions(
        ports=8,
        power_kw=350,
        utilization_pct=18.0,
        retail_price_kwh=0.45,
        utility_cost_kwh=0.15,
        discount_rate_pct=8.0,
        analysis_horizon_years=6,
        year1_ramp_pct=50.0,
    )
    doc = render_site_brief_html(site, assumptions=assumptions, generated_at="2027-01-01 23:55 UTC")
    assert "6-Year DCF Cash-Flow Schedule" in doc
    assert "NPV Sensitivity Matrix (Utilization vs. Retail Price)" in doc
    assert "Net Present Value (6Y NPV)" in doc
    assert "IRR / Discounted Payback" in doc
    assert "Y0" in doc and "Y6" in doc
    assert "exclude discounted cash-flow" not in doc.lower()
    assert "discounted cash-flow (DCF) schedule at 8.0% WACC" in doc


def test_sensitivity_matrix_color_pairs_meet_wcag_aa() -> None:
    # Dark-surface dossier cells
    dark_pairs = [
        ("#4edea3", "#133124"),  # Viable cell
        ("#ffb4ab", "#4a151b"),  # Negative NPV cell
        ("#a5d6ff", "#1f2937"),  # Base case cell
        ("#c9d1d9", "#161b22"),  # Headers
        ("#58a6ff", "#161b22"),  # Active base axis header
    ]
    for fg, bg in dark_pairs:
        ratio = _contrast_ratio(fg, bg)
        assert ratio >= 4.5, f"Dark pair {fg} on {bg} contrast {ratio:.2f}:1 < 4.5:1"

    # Light-surface HTML brief cells
    light_pairs = [
        ("#065f46", "#ecfdf5"),  # Viable cell
        ("#991b1b", "#fef2f2"),  # Negative NPV cell
        ("#0c4a6e", "#e0f2fe"),  # Base case cell
        ("#0f172a", "#f8fafc"),  # Row header
    ]
    for fg, bg in light_pairs:
        ratio = _contrast_ratio(fg, bg)
        assert ratio >= 4.5, f"Light pair {fg} on {bg} contrast {ratio:.2f}:1 < 4.5:1"
