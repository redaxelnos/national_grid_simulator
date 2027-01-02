import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import national_grid_simulator as ngs  # noqa: E402


def test_all_iso_footprints_have_commercial_rate_presets():
    for key, data in ngs.ISO_FOOTPRINTS.items():
        code = data["code"]
        assert code in ngs.ISO_COMMERCIAL_RATE_PRESETS, f"Missing rate preset for {key} ({code})"
        assert code in ngs.ISO_DEMAND_CHARGE_PRESETS, f"Missing demand preset for {key} ({code})"
        defaults = ngs.estimate_national_site_defaults(dist_miles=2.0, iso_code=code)
        assert defaults["utility_rate_kwh"] == ngs.ISO_COMMERCIAL_RATE_PRESETS[code]
        assert defaults["utility_rate_kwh"] > 0.0
        assert defaults["demand_charge_kw_mo"] == ngs.ISO_DEMAND_CHARGE_PRESETS[code]
        assert defaults["demand_charge_kw_mo"] > 0.0
        assert defaults["retail_price_kwh"] > defaults["utility_rate_kwh"]
        assert 5.0 <= defaults["utilization_pct"] <= 35.0
        assert (
            ngs.MIN_PEAK_COINCIDENCE_PCT
            <= defaults["peak_coincidence_pct"]
            <= ngs.MAX_PEAK_COINCIDENCE_PCT
        )


def test_estimate_national_site_defaults_iso_rates_and_gap_sensitivity():
    caiso_lat, caiso_lon = ngs.ISO_FOOTPRINTS["CISO"]["center"]
    caiso_code = ngs.get_iso_for_point(caiso_lon, caiso_lat)[0][0]
    bpa_lat, bpa_lon = ngs.ISO_FOOTPRINTS["NW_BPAT"]["center"]
    bpa_code = ngs.get_iso_for_point(bpa_lon, bpa_lat)[0][0]

    caiso_defaults = ngs.estimate_national_site_defaults(dist_miles=2.5, iso_code=caiso_code)
    bpa_defaults = ngs.estimate_national_site_defaults(dist_miles=2.5, iso_code=bpa_code)
    assert caiso_defaults["utility_rate_kwh"] > bpa_defaults["utility_rate_kwh"]
    assert caiso_defaults["demand_charge_kw_mo"] > bpa_defaults["demand_charge_kw_mo"]

    near = ngs.estimate_national_site_defaults(dist_miles=0.2, iso_code="PJM")
    far = ngs.estimate_national_site_defaults(dist_miles=4.5, iso_code="PJM")
    assert far["utilization_pct"] > near["utilization_pct"]
    assert 5.0 <= near["utilization_pct"] <= 35.0
    assert 5.0 <= far["utilization_pct"] <= 35.0
    assert far["peak_coincidence_pct"] >= near["peak_coincidence_pct"]

    # Unknown ISO and NaN/None distance fall back cleanly
    fallback = ngs.estimate_national_site_defaults(dist_miles=None, iso_code="UNKNOWN_ISO")
    assert fallback["utility_rate_kwh"] == ngs.DEFAULT_NATIONAL_UTILITY_RATE_KWH
    assert fallback["demand_charge_kw_mo"] == ngs.DEFAULT_NATIONAL_DEMAND_CHARGE_KW
    assert 5.0 <= fallback["utilization_pct"] <= 35.0
    assert (
        ngs.MIN_PEAK_COINCIDENCE_PCT
        <= fallback["peak_coincidence_pct"]
        <= ngs.MAX_PEAK_COINCIDENCE_PCT
    )


def test_calculate_national_section_30c_credit_rules():
    assert math.isclose(
        ngs.calculate_national_section_30c_credit(
            400000.0, 4, pwa_met=True, is_j40_dac=True, apply_credit=True
        ),
        120000.0,
    )
    assert math.isclose(
        ngs.calculate_national_section_30c_credit(
            400000.0, 4, pwa_met=False, is_j40_dac=True, apply_credit=True
        ),
        24000.0,
    )
    # Per-port $100,000 cap
    assert math.isclose(
        ngs.calculate_national_section_30c_credit(
            2000000.0, 4, pwa_met=True, is_j40_dac=True, apply_credit=True
        ),
        400000.0,
    )
    # Disabled toggle or non-J40 site forces $0
    assert (
        ngs.calculate_national_section_30c_credit(
            400000.0, 4, pwa_met=True, is_j40_dac=True, apply_credit=False
        )
        == 0.0
    )
    assert (
        ngs.calculate_national_section_30c_credit(
            400000.0, 4, pwa_met=True, is_j40_dac=False, apply_credit=True
        )
        == 0.0
    )


def test_calculate_payback_metrics_viable_and_non_viable():
    viable = ngs.calculate_payback_metrics(
        ports=4,
        power_kw=150.0,
        net_capex=350000.0,
        utilization_pct=16.0,
        retail_price_kwh=0.45,
        utility_cost_kwh=0.14,
        monthly_om_per_port=250.0,
    )
    assert viable["is_viable"] is True
    assert viable["annual_noi"] > 0.0
    assert viable["simple_payback_years"] is not None and viable["simple_payback_years"] > 0.0
    assert viable["five_year_roi_pct"] is not None

    # Retail below blended utility -> non-viable, no division by zero
    non_viable = ngs.calculate_payback_metrics(
        ports=4,
        power_kw=150.0,
        net_capex=350000.0,
        utilization_pct=16.0,
        retail_price_kwh=0.10,
        utility_cost_kwh=0.26,
        monthly_om_per_port=250.0,
    )
    assert non_viable["is_viable"] is False
    assert non_viable["annual_noi"] < 0.0
    assert non_viable["simple_payback_years"] is None

    # Zero NOI -> non-viable, no division by zero
    zero_noi = ngs.calculate_payback_metrics(
        ports=4,
        power_kw=150.0,
        net_capex=350000.0,
        utilization_pct=16.0,
        retail_price_kwh=0.15,
        utility_cost_kwh=0.15,
        monthly_om_per_port=0.0,
    )
    assert zero_noi["annual_noi"] == 0.0
    assert zero_noi["is_viable"] is False
    assert zero_noi["simple_payback_years"] is None


def test_calculate_payback_metrics_demand_charges_and_peak_coincidence():
    baseline = ngs.calculate_payback_metrics(
        ports=4,
        power_kw=150.0,
        net_capex=400000.0,
        utilization_pct=16.0,
        retail_price_kwh=0.50,
        utility_cost_kwh=0.15,
        monthly_om_per_port=250.0,
    )
    assert baseline["annual_demand_cost"] == 0.0
    assert baseline["annual_fixed_utility_cost"] == 0.0
    assert math.isclose(baseline["effective_utility_cost_kwh"], 0.15)

    with_demand = ngs.calculate_payback_metrics(
        ports=4,
        power_kw=150.0,
        net_capex=400000.0,
        utilization_pct=16.0,
        retail_price_kwh=0.50,
        utility_cost_kwh=0.15,
        monthly_om_per_port=250.0,
        demand_charge_kw_mo=22.0,
        peak_coincidence_pct=70.0,
        monthly_fixed_utility_charge=500.0,
    )
    assert math.isclose(with_demand["billed_peak_kw"], 420.0)
    assert math.isclose(with_demand["annual_demand_cost"], 420.0 * 22.0 * 12.0)
    assert math.isclose(with_demand["annual_fixed_utility_cost"], 6000.0)
    assert with_demand["annual_operating_cost"] > baseline["annual_operating_cost"]
    assert with_demand["annual_noi"] < baseline["annual_noi"]
    assert with_demand["is_viable"] is True
    assert with_demand["simple_payback_years"] > baseline["simple_payback_years"]
    assert with_demand["effective_utility_cost_kwh"] > 0.15
    assert math.isclose(with_demand["load_factor_pct"], (16.0 / 70.0) * 100.0)

    # Lowering peak coincidence factor (peak shaving) improves NOI and blended utility cost
    shaved = ngs.calculate_payback_metrics(
        ports=4,
        power_kw=150.0,
        net_capex=400000.0,
        utilization_pct=16.0,
        retail_price_kwh=0.50,
        utility_cost_kwh=0.15,
        monthly_om_per_port=250.0,
        demand_charge_kw_mo=22.0,
        peak_coincidence_pct=45.0,
        monthly_fixed_utility_charge=500.0,
    )
    assert shaved["billed_peak_kw"] < with_demand["billed_peak_kw"]
    assert shaved["annual_demand_cost"] < with_demand["annual_demand_cost"]
    assert shaved["effective_utility_cost_kwh"] < with_demand["effective_utility_cost_kwh"]
    assert shaved["annual_noi"] > with_demand["annual_noi"]
    assert shaved["load_factor_pct"] > with_demand["load_factor_pct"]

    # High demand charge drives NOI <= 0 -> non-viable, simple_payback_years is None
    demand_crushed = ngs.calculate_payback_metrics(
        ports=4,
        power_kw=150.0,
        net_capex=400000.0,
        utilization_pct=16.0,
        retail_price_kwh=0.50,
        utility_cost_kwh=0.15,
        monthly_om_per_port=250.0,
        demand_charge_kw_mo=75.0,
        peak_coincidence_pct=80.0,
    )
    assert demand_crushed["annual_noi"] <= 0.0
    assert demand_crushed["is_viable"] is False
    assert demand_crushed["simple_payback_years"] is None


def test_dossier_payback_demand_charge_controls_and_active_hub_apptest():
    from streamlit.testing.v1 import AppTest

    candidate_script = """
from grid_domain.dossier import render_site_dossier

site = {
    "site_title": "CAISO Test Fuel Station",
    "source_lon": -119.5,
    "source_lat": 37.2,
    "nearest_charger": "Fresno DCFC",
    "target_lon": -119.6,
    "target_lat": 37.25,
    "status": "EV Desert (>2.0 mi)",
    "dist_miles": 2.8,
    "trans_dist_miles": 1.1,
    "real_grid_stress": 94.3,
    "is_j40_dac": True,
    "is_30c_eligible": True,
    "j40_status": "Yes (CEJST v1.0 DAC)",
    "section_30c_status": "Yes (Eligible 30C Tract)",
}
render_site_dossier(
    selected_site=site,
    site_type="candidate",
    iso_loads={"CISO": (78.4, True, "EIA-930")},
)
"""
    at = AppTest.from_string(candidate_script, default_timeout=20)
    at.run()
    assert not at.exception

    all_md = "\n".join(m.value for m in at.markdown)
    assert "Billed Monthly Peak Demand:" in all_md
    assert "Demand $" in all_md
    assert "Effective Blended Utility Cost:" in all_md
    assert "Blended Utility:" in all_md

    util_input = next(n for n in at.number_input if "Utility Cost" in n.label)
    assert "CISO" in util_input.label
    assert math.isclose(util_input.value, 0.26, abs_tol=1e-6)

    demand_input = next(n for n in at.number_input if "Demand Charge" in n.label)
    assert "CISO" in demand_input.label
    assert math.isclose(demand_input.value, ngs.ISO_DEMAND_CHARGE_PRESETS["CISO"], abs_tol=1e-6)

    coincidence_input = next(n for n in at.number_input if "Peak Coincidence" in n.label)
    assert ngs.MIN_PEAK_COINCIDENCE_PCT <= coincidence_input.value <= ngs.MAX_PEAK_COINCIDENCE_PCT

    # Lower peak coincidence to simulate peak shaving
    coincidence_input.set_value(35.0).run()
    assert not at.exception
    assert "210.0 kW" in "\n".join(m.value for m in at.markdown)

    # Raise demand charge until annual NOI is negative -> non-viable warning
    demand_input = next(n for n in at.number_input if "Demand Charge" in n.label)
    demand_input.set_value(95.0).run()
    assert not at.exception
    assert "Not viable" in "\n".join(m.value for m in at.markdown)
    assert "Demand charges" in "\n".join(w.value for w in at.warning)

    # Active charger hub dossier remains unchanged
    hub_script = """
from grid_domain.dossier import render_site_dossier

hub = {
    "site_title": "Fresno DCFC",
    "lat": 37.25,
    "lon": -119.6,
    "ev_network": "Electrify America",
    "ports": 6,
    "ports_display": "6 DCFC ports",
    "site_iso_code": "CISO",
    "site_iso_name": "CAISO (California ISO)",
    "site_load_display": "78.4% (Live EIA)",
}
render_site_dossier(selected_site=hub, site_type="charger")
"""
    at_hub = AppTest.from_string(hub_script, default_timeout=20)
    at_hub.run()
    assert not at_hub.exception
    hub_md = "\n".join(m.value for m in at_hub.markdown)
    assert "Verified active load profile" in hub_md
    assert "Billed Monthly Peak Demand:" not in hub_md
    assert not any("Demand Charge" in n.label for n in at_hub.number_input)


def test_streamlit_national_drawer_candidate_and_charger():
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    import pandas as pd
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    sample_candidates = pd.DataFrame(
        [
            {
                "site_name": "CAISO Test Fuel Station",
                "source_lon": -119.5,
                "source_lat": 37.2,
                "nearest_charger": "Fresno DCFC",
                "target_lon": -119.6,
                "target_lat": 37.25,
                "dist_miles": 2.8,
                "trans_dist_miles": 1.1,
            }
        ]
    )
    sample_chargers = pd.DataFrame(
        [
            {
                "station_name": "Fresno DCFC",
                "ports": 6,
                "lon": -119.6,
                "lat": 37.25,
            }
        ]
    )

    def _fake_read_sql(query, conn, params=None):
        if "FROM fuel_stations" in query:
            return sample_candidates.copy()
        return sample_chargers.copy()

    fake_conn = MagicMock()
    fake_cursor = MagicMock()
    fake_cursor.fetchall.return_value = []
    fake_conn.cursor.return_value = fake_cursor

    candidate_selection = SimpleNamespace(
        selection={
            "objects": {
                "candidate_sites": [
                    {
                        "site_title": "CAISO Test Fuel Station",
                        "source_lon": -119.5,
                        "source_lat": 37.2,
                        "status": "EV Desert (>2.0 mi)",
                        "j40_status": "Yes (Priority Funding Eligible)",
                        "is_j40_dac": True,
                        "dist_miles": 2.8,
                        "trans_dist_miles": 1.1,
                        "real_grid_stress": 94.3,
                    }
                ]
            }
        }
    )

    st.cache_data.clear()
    st.cache_resource.clear()

    with (
        patch("psycopg2.connect", return_value=fake_conn),
        patch("pandas.read_sql", side_effect=_fake_read_sql),
        patch("streamlit_folium.st_folium", return_value={}),
        patch("streamlit.pydeck_chart", return_value=candidate_selection),
    ):
        at = AppTest.from_file(str(REPO_ROOT / "national_grid_simulator.py"), default_timeout=30)
        at.secrets["DATABASE_URL"] = "postgresql://test:test@localhost:5432/test"
        at.secrets["EIA_API_KEY"] = "test-eia-key"
        at.run()
        assert not at.exception

        import html

        all_markdown = html.unescape("\n".join(m.value for m in at.markdown))
        assert "Dynamic CAPEX, Payback & Federal RFP Model" in all_markdown
        assert "Section 30C Credit (Planning Estimate):" in all_markdown
        assert "Net Project CAPEX (Est.):" in all_markdown
        assert "Annual Energy Dispensed:" in all_markdown
        assert "Billed Monthly Peak Demand:" in all_markdown
        assert "Gross Annual Revenue:" in all_markdown
        assert "Annual Utility & O&M Costs:" in all_markdown
        assert "Demand $" in all_markdown
        assert "Effective Blended Utility Cost:" in all_markdown
        assert "Annual Net Operating Income (NOI):" in all_markdown
        assert "Simple Payback Period:" in all_markdown
        assert "5-Year Cumulative ROI:" in all_markdown

        # Verify CAISO utility rate ($0.26/kWh) and demand charge ($22.00/kW-mo) presets pre-filled
        util_cost_input = next(n for n in at.number_input if "Utility Cost" in n.label)
        assert "CISO" in util_cost_input.label
        assert math.isclose(util_cost_input.value, 0.26, abs_tol=1e-6)

        demand_input = next(n for n in at.number_input if "Demand Charge" in n.label)
        assert "CISO" in demand_input.label
        assert math.isclose(demand_input.value, ngs.ISO_DEMAND_CHARGE_PRESETS["CISO"], abs_tol=1e-6)

        coincidence_input = next(n for n in at.number_input if "Peak Coincidence" in n.label)
        assert (
            ngs.MIN_PEAK_COINCIDENCE_PCT <= coincidence_input.value <= ngs.MAX_PEAK_COINCIDENCE_PCT
        )

        # Toggle architecture, stress-test high demand charge -> non-viable warning
        arch_select = next(s for s in at.selectbox if s.label == "Infrastructure Architecture")
        arch_select.select("Prefabricated Skid (Tesla PSU / NEVI)").run()
        assert not at.exception

        demand_input = next(n for n in at.number_input if "Demand Charge" in n.label)
        demand_input.set_value(85.0).run()
        assert not at.exception
        assert "Not viable" in "\n".join(m.value for m in at.markdown)
        assert "Demand charges" in "\n".join(w.value for w in at.warning)

        # Reset demand charge and set retail price below volumetric utility cost
        demand_input = next(n for n in at.number_input if "Demand Charge" in n.label)
        demand_input.set_value(22.0).run()
        retail_input = next(n for n in at.number_input if "Retail Price" in n.label)
        retail_input.set_value(0.10).run()
        assert not at.exception

        assert "Not viable" in "\n".join(m.value for m in at.markdown)
        assert "Not viable" in "\n".join(w.value for w in at.warning)

    # Verify active charger anchor hub keeps existing operational status panel
    charger_selection = SimpleNamespace(
        selection={
            "objects": {
                "charger_core": [
                    {
                        "site_title": "Fresno DCFC",
                        "lon": -119.6,
                        "lat": 37.25,
                        "ev_network": "Electrify America",
                        "ports": 6,
                    }
                ]
            }
        }
    )

    with (
        patch("psycopg2.connect", return_value=fake_conn),
        patch("pandas.read_sql", side_effect=_fake_read_sql),
        patch("streamlit_folium.st_folium", return_value={}),
        patch("streamlit.pydeck_chart", return_value=charger_selection),
    ):
        at_charger = AppTest.from_file(
            str(REPO_ROOT / "national_grid_simulator.py"), default_timeout=30
        )
        at_charger.secrets["DATABASE_URL"] = "postgresql://test:test@localhost:5432/test"
        at_charger.secrets["EIA_API_KEY"] = "test-eia-key"
        at_charger.run()
        assert not at_charger.exception

        charger_md = "\n".join(m.value for m in at_charger.markdown)
        assert "Verified active load profile" in charger_md
        assert "Annual Energy Dispensed:" not in charger_md
        assert "Billed Monthly Peak Demand:" not in charger_md


def test_compute_site_financial_summary_matches_default_dossier_across_isos():
    from grid_domain.capex import ARCHITECTURE_MODULAR, calculate_capex
    from grid_domain.payback import (
        DEFAULT_DOSSIER_PORTS,
        DEFAULT_DOSSIER_POWER_KW,
        DEFAULT_MONTHLY_OM_PER_PORT,
        FinancialAssumptions,
        compute_site_financial_summary,
    )

    for iso_code, dist_miles, stress_score, is_dac in (
        ("PJM", 3.5, 72.0, True),
        ("CISO", 2.8, 94.3, True),
        ("MISO", 4.6, 55.0, False),
        ("ERCO", 1.9, 64.0, True),
    ):
        site = {
            "site_title": f"{iso_code} Candidate",
            "site_iso_code": iso_code,
            "dist_miles": dist_miles,
            "real_grid_stress": stress_score,
            "is_j40_dac": is_dac,
            "is_30c_eligible": is_dac,
        }
        summary = compute_site_financial_summary(site, assumptions=None)

        # Mirror default Site Dossier math
        capex = calculate_capex(
            ports=DEFAULT_DOSSIER_PORTS,
            power_kw=DEFAULT_DOSSIER_POWER_KW,
            stress_score=stress_score,
            architecture=ARCHITECTURE_MODULAR,
            pwa_met=True,
            is_30c_eligible=is_dac,
            tract_verified=True,
        )
        tax_credit = ngs.calculate_national_section_30c_credit(
            gross_capex=float(capex.gross_capex),
            ports=DEFAULT_DOSSIER_PORTS,
            pwa_met=True,
            is_j40_dac=is_dac,
            apply_credit=True,
        )
        net_capex = max(0.0, float(capex.gross_capex) - tax_credit)
        defaults = ngs.estimate_national_site_defaults(dist_miles=dist_miles, iso_code=iso_code)
        dossier_pb = ngs.calculate_payback_metrics(
            ports=DEFAULT_DOSSIER_PORTS,
            power_kw=float(DEFAULT_DOSSIER_POWER_KW),
            net_capex=net_capex,
            utilization_pct=float(defaults["utilization_pct"]),
            retail_price_kwh=float(defaults["retail_price_kwh"]),
            utility_cost_kwh=float(defaults["utility_rate_kwh"]),
            monthly_om_per_port=DEFAULT_MONTHLY_OM_PER_PORT,
            demand_charge_kw_mo=float(defaults["demand_charge_kw_mo"]),
            peak_coincidence_pct=float(defaults["peak_coincidence_pct"]),
        )

        assert math.isclose(summary["demand_charge_kw_mo"], defaults["demand_charge_kw_mo"])
        assert math.isclose(summary["peak_coincidence_pct"], defaults["peak_coincidence_pct"])
        assert summary["annual_demand_cost"] > 0.0
        assert math.isclose(summary["annual_noi"], round(float(dossier_pb["annual_noi"]), 2))
        expected_pb = (
            round(float(dossier_pb["simple_payback_years"]), 2)
            if dossier_pb["is_viable"] and dossier_pb["simple_payback_years"] is not None
            else None
        )
        assert summary["simple_payback_years"] == expected_pb
        assert math.isclose(
            summary["five_year_roi_pct"], round(float(dossier_pb["five_year_roi_pct"]), 1)
        )

        # Explicit demand_charge_kw_mo=0.0 override must still evaluate energy-only tariffs
        energy_only = compute_site_financial_summary(
            site, assumptions=FinancialAssumptions(demand_charge_kw_mo=0.0)
        )
        assert energy_only["demand_charge_kw_mo"] == 0.0
        assert energy_only["annual_demand_cost"] == 0.0
        assert energy_only["annual_noi"] > summary["annual_noi"]


def test_dac_only_tracts_receive_zero_section_30c_credit_and_shortlist_parity():
    """Justice40 DAC tracts with is_30c_eligible=False/None/missing must receive $0 Section 30C credit."""
    import pandas as pd
    import pytest

    from grid_domain.payback import compute_site_financial_summary
    from shortlist_utils import FINANCIAL_EXPORT_COLUMNS, enrich_dataframe_with_financials

    tract_df = pd.read_csv(REPO_ROOT / "data" / "tract_eligibility.csv.gz", dtype={"geoid": str})
    dac_only_geoids = ("01003011202", "01003011502", "01007010002")
    subset = tract_df[tract_df["geoid"].isin(dac_only_geoids)].set_index("geoid")
    assert set(subset.index) == set(dac_only_geoids)
    for geoid in dac_only_geoids:
        assert bool(subset.loc[geoid, "is_j40_dac"]) is True
        assert bool(subset.loc[geoid, "is_30c_eligible"]) is False

    rows = [
        {
            "site_name": f"DAC Only {geoid}",
            "site_title": f"DAC Only {geoid}",
            "tract_geoid": geoid,
            "site_iso_code": "MISO",
            "dist_miles": 3.2,
            "trans_dist_miles": 0.7,
            "real_grid_stress": 70.0,
            "is_j40_dac": True,
            "is_30c_eligible": False,
            "source_lat": 30.65,
            "source_lon": -87.75,
        }
        for geoid in dac_only_geoids
    ]
    rows.extend(
        [
            {
                "site_name": "DAC Missing 30C None",
                "site_title": "DAC Missing 30C None",
                "tract_geoid": "01003011202",
                "site_iso_code": "PJM",
                "dist_miles": 2.5,
                "trans_dist_miles": 0.8,
                "real_grid_stress": 65.0,
                "is_j40_dac": True,
                "is_30c_eligible": None,
                "source_lat": 40.44,
                "source_lon": -79.99,
            },
            {
                "site_name": "Non-DAC 30C Eligible",
                "site_title": "Non-DAC 30C Eligible",
                "tract_geoid": "06019001407",
                "site_iso_code": "CISO",
                "dist_miles": 2.8,
                "trans_dist_miles": 1.1,
                "real_grid_stress": 80.0,
                "is_j40_dac": False,
                "is_30c_eligible": True,
                "source_lat": 37.20,
                "source_lon": -119.50,
            },
        ]
    )

    df = pd.DataFrame(rows)
    enriched = enrich_dataframe_with_financials(df, assumptions=None)

    for idx, row in enumerate(rows):
        summary = compute_site_financial_summary(row, assumptions=None)
        if row["is_30c_eligible"] is True:
            assert summary["eligible_for_30c"] is True
            assert summary["section_30c_credit"] > 0.0
            assert summary["net_capex"] < summary["gross_capex"]
        else:
            assert summary["eligible_for_30c"] is False
            assert summary["section_30c_credit"] == 0.0
            assert summary["net_capex"] == summary["gross_capex"]

        for col in FINANCIAL_EXPORT_COLUMNS:
            val = enriched.loc[idx, col]
            exp = summary[col]
            if exp is None:
                assert pd.isna(val)
            else:
                assert float(val) == pytest.approx(float(exp), rel=1e-6, abs=1e-2)

    # Also verify missing is_30c_eligible key in site dict defaults to False (never falls back to is_j40_dac)
    omitted_site = {
        "site_title": "DAC Omitted Key",
        "site_iso_code": "MISO",
        "dist_miles": 3.0,
        "real_grid_stress": 60.0,
        "is_j40_dac": True,
    }
    omitted_summary = compute_site_financial_summary(omitted_site, assumptions=None)
    assert omitted_summary["eligible_for_30c"] is False
    assert omitted_summary["section_30c_credit"] == 0.0


def test_dossier_and_federal_benchmarks_restrict_30c_to_is_30c_eligible():
    """Dossier UI and federal benchmark talking points must gate Section 30C strictly on is_30c_eligible."""
    from streamlit.testing.v1 import AppTest

    from grid_domain.federal_benchmarks import evaluate_site_federal_intelligence

    dac_only_site = {
        "site_title": "Baldwin County DAC-Only Station",
        "tract_geoid": "01003011202",
        "source_lat": 30.65,
        "source_lon": -87.75,
        "dist_miles": 3.1,
        "is_j40_dac": True,
        "is_30c_eligible": False,
    }
    dac_only_intel = evaluate_site_federal_intelligence(dac_only_site, allow_live_api=False)
    assert not any("IRS Section 30C" in pt for pt in dac_only_intel.justification_bullets)

    omitted_30c_site = {k: v for k, v in dac_only_site.items() if k != "is_30c_eligible"}
    omitted_intel = evaluate_site_federal_intelligence(omitted_30c_site, allow_live_api=False)
    assert not any("IRS Section 30C" in pt for pt in omitted_intel.justification_bullets)

    non_dac_30c_site = {
        **dac_only_site,
        "is_j40_dac": False,
        "is_30c_eligible": True,
    }
    non_dac_intel = evaluate_site_federal_intelligence(non_dac_30c_site, allow_live_api=False)
    assert any("IRS Section 30C" in pt for pt in non_dac_intel.justification_bullets)

    script = """
import streamlit as st
from grid_domain.dossier import render_site_dossier

site = {
    "site_title": "Baldwin County DAC-Only Station",
    "source_lon": -87.75,
    "source_lat": 30.65,
    "nearest_charger": "Mobile DCFC",
    "status": "EV Desert (>2.0 mi)",
    "dist_miles": 3.1,
    "trans_dist_miles": 0.9,
    "real_grid_stress": 72.0,
    "tract_geoid": "01003011202",
    "j40_status": "Yes (CEJST v1.0 DAC)",
    "section_30c_status": "No (Ineligible Tract)",
    "is_j40_dac": True,
    "is_30c_eligible": False,
}
render_site_dossier(
    selected_site=site,
    site_type="candidate",
    iso_loads={"MISO": (62.0, True, "EIA-930")},
)
"""
    at = AppTest.from_string(script, default_timeout=20)
    at.run()
    assert not at.exception

    all_md = "\n".join(m.value for m in at.markdown)
    assert "Justice40 DAC Status: Yes (CEJST v1.0 DAC)" in all_md
    assert "IRS Section 30C Status: No (Ineligible Tract)" in all_md
    assert "- $0" in all_md

    sec_30c_cb = next(c for c in at.checkbox if "Section 30C" in c.label)
    assert "Justice40 DAC" not in sec_30c_cb.label
    assert sec_30c_cb.value is False

    # Manually enabling the checkbox on an ineligible tract still yields $0 and shows the updated banner
    sec_30c_cb.set_value(True).run()
    assert not at.exception
    all_md_after = "\n".join(m.value for m in at.markdown)
    all_info_after = "\n".join(i.value for i in at.info)
    assert "- $0" in all_md_after
    assert (
        "Site is not verified as an eligible Section 30C tract (Section 30C planning credit = $0)."
        in all_info_after
    )
    assert "Justice40 DAC" not in all_info_after


def test_resolve_commercial_electricity_rate_precedence_and_retail_derivation():
    """Shared commercial rate resolver applies user override > EIA state > ISO > national default."""
    import pytest

    from grid_domain.payback import (
        DEFAULT_NATIONAL_UTILITY_RATE_KWH,
        ISO_COMMERCIAL_RATE_PRESETS,
        FinancialAssumptions,
        compute_site_financial_summary,
        derive_default_retail_price_kwh,
        resolve_commercial_electricity_rate,
    )

    # 1. Explicit user override takes precedence and drives default retail price
    override = resolve_commercial_electricity_rate(
        iso_code="CISO",
        state_abbr="CA",
        tract_geoid="06019001407",
        utility_cost_kwh=0.31,
        retail_price_kwh=None,
    )
    assert override.utility_cost_kwh == pytest.approx(0.31, abs=1e-6)
    assert override.retail_price_kwh == pytest.approx(0.56, abs=1e-6)
    assert override.rate_source == "User Override"

    # 2. Bundled EIA state rate via tract_geoid (AL and CA) overrides ISO preset
    al_rate = resolve_commercial_electricity_rate(
        iso_code="MISO",
        tract_geoid="01003011202",
    )
    assert al_rate.rate_source == "EIA API v2 Retail Sales"
    assert al_rate.utility_cost_kwh == pytest.approx(0.1624, abs=1e-4)
    assert al_rate.retail_price_kwh == derive_default_retail_price_kwh(al_rate.utility_cost_kwh)

    ca_rate = resolve_commercial_electricity_rate(
        iso_code="CISO",
        tract_geoid="06019001407",
    )
    assert ca_rate.rate_source == "EIA API v2 Retail Sales"
    assert ca_rate.utility_cost_kwh == pytest.approx(0.2760, abs=1e-4)
    assert ca_rate.retail_price_kwh == pytest.approx(0.53, abs=1e-4)

    # 3. ISO preset fallback when no state_abbr or tract_geoid is provided
    iso_fallback = resolve_commercial_electricity_rate(iso_code="PJM")
    assert iso_fallback.rate_source == "ISO Commercial Preset"
    assert iso_fallback.utility_cost_kwh == pytest.approx(
        ISO_COMMERCIAL_RATE_PRESETS["PJM"], abs=1e-6
    )

    # 4. National default fallback when ISO and state are unknown
    nat_fallback = resolve_commercial_electricity_rate(iso_code="UNKNOWN")
    assert nat_fallback.rate_source == "National Default"
    assert nat_fallback.utility_cost_kwh == pytest.approx(
        DEFAULT_NATIONAL_UTILITY_RATE_KWH, abs=1e-6
    )

    # 5. Verified federal_intel.tariff overrides bundled EIA rate unless user override is set
    site = {
        "site_title": "CA Tariff Override Site",
        "site_iso_code": "CISO",
        "tract_geoid": "06019001407",
        "dist_miles": 2.5,
        "real_grid_stress": 60.0,
        "is_30c_eligible": True,
    }
    verified_intel = {
        "tariff": {
            "status": "VERIFIED",
            "source": "OpenEI URDB v8",
            "vintage": "2026-12",
            "energy_rate_kwh": 0.34,
            "demand_charge_kw": 25.0,
            "fixed_monthly_charge": 150.0,
        }
    }
    summary_verified = compute_site_financial_summary(
        site, assumptions=None, federal_intel=verified_intel
    )
    assert summary_verified["utility_cost_kwh"] == pytest.approx(0.34, abs=1e-4)
    assert summary_verified["retail_price_kwh"] == pytest.approx(0.59, abs=1e-4)
    assert summary_verified["tariff_source"] == "OpenEI URDB v8"
    assert summary_verified["tariff_vintage"] == "2026-12"

    summary_user_override = compute_site_financial_summary(
        site,
        assumptions=FinancialAssumptions(utility_cost_kwh=0.18, retail_price_kwh=0.52),
        federal_intel=verified_intel,
    )
    assert summary_user_override["utility_cost_kwh"] == pytest.approx(0.18, abs=1e-4)
    assert summary_user_override["retail_price_kwh"] == pytest.approx(0.52, abs=1e-4)
