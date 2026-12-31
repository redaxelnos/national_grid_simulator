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
        defaults = ngs.estimate_national_site_defaults(dist_miles=2.0, iso_code=code)
        assert defaults["utility_rate_kwh"] == ngs.ISO_COMMERCIAL_RATE_PRESETS[code]
        assert defaults["utility_rate_kwh"] > 0.0
        assert defaults["retail_price_kwh"] > defaults["utility_rate_kwh"]
        assert 5.0 <= defaults["utilization_pct"] <= 35.0


def test_estimate_national_site_defaults_iso_rates_and_gap_sensitivity():
    caiso_lat, caiso_lon = ngs.ISO_FOOTPRINTS["CISO"]["center"]
    caiso_code = ngs.get_iso_for_point(caiso_lon, caiso_lat)[0][0]
    bpa_lat, bpa_lon = ngs.ISO_FOOTPRINTS["NW_BPAT"]["center"]
    bpa_code = ngs.get_iso_for_point(bpa_lon, bpa_lat)[0][0]

    caiso_defaults = ngs.estimate_national_site_defaults(dist_miles=2.5, iso_code=caiso_code)
    bpa_defaults = ngs.estimate_national_site_defaults(dist_miles=2.5, iso_code=bpa_code)
    assert caiso_defaults["utility_rate_kwh"] > bpa_defaults["utility_rate_kwh"]

    near = ngs.estimate_national_site_defaults(dist_miles=0.2, iso_code="PJM")
    far = ngs.estimate_national_site_defaults(dist_miles=4.5, iso_code="PJM")
    assert far["utilization_pct"] > near["utilization_pct"]
    assert 5.0 <= near["utilization_pct"] <= 35.0
    assert 5.0 <= far["utilization_pct"] <= 35.0

    # Unknown ISO and NaN/None distance fall back cleanly
    fallback = ngs.estimate_national_site_defaults(dist_miles=None, iso_code="UNKNOWN_ISO")
    assert fallback["utility_rate_kwh"] == ngs.DEFAULT_NATIONAL_UTILITY_RATE_KWH
    assert 5.0 <= fallback["utilization_pct"] <= 35.0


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
        assert "Dynamic CAPEX & Payback Calculator" in all_markdown
        assert "Section 30C Credit (Planning Estimate):" in all_markdown
        assert "Net Project CAPEX (Est.):" in all_markdown
        assert "Annual Energy Dispensed:" in all_markdown
        assert "Gross Annual Revenue:" in all_markdown
        assert "Annual Utility & O&M Costs:" in all_markdown
        assert "Annual Net Operating Income (NOI):" in all_markdown
        assert "Simple Payback Period:" in all_markdown
        assert "5-Year Cumulative ROI:" in all_markdown

        # Verify CAISO utility rate preset ($0.26/kWh) pre-filled
        util_cost_input = next(n for n in at.number_input if "Utility Cost" in n.label)
        assert "CISO" in util_cost_input.label
        assert math.isclose(util_cost_input.value, 0.26, abs_tol=1e-6)

        # Toggle architecture, Section 30C, and set retail price below utility cost
        arch_select = next(s for s in at.selectbox if s.label == "Infrastructure Architecture")
        arch_select.select("Prefabricated Skid (Tesla PSU / NEVI)").run()
        assert not at.exception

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
