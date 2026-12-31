"""Unit tests for grid_domain.payback and UI contract tests for grid_domain.dossier."""

from __future__ import annotations

import ast
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import grid_domain  # noqa: E402
import national_grid_simulator as ngs  # noqa: E402
from grid_domain import payback  # noqa: E402


# ---------------------------------------------------------
# Unit Tests: grid_domain/payback.py
# ---------------------------------------------------------
def test_payback_module_has_no_streamlit_imports():
    source = (REPO_ROOT / "grid_domain" / "payback.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module.split(".")[0])
    assert "streamlit" not in imported_modules


def test_payback_exports_are_shared_across_package_and_simulator():
    exported_names = [
        "ISO_COMMERCIAL_RATE_PRESETS",
        "ISO_DEMAND_CHARGE_PRESETS",
        "DEFAULT_NATIONAL_UTILITY_RATE_KWH",
        "DEFAULT_NATIONAL_DEMAND_CHARGE_KW",
        "DEFAULT_PEAK_COINCIDENCE_PCT",
        "MIN_PEAK_COINCIDENCE_PCT",
        "MAX_PEAK_COINCIDENCE_PCT",
        "DEFAULT_MONTHLY_FIXED_UTILITY_CHARGE",
        "DEFAULT_RETAIL_PRICE_KWH",
        "DEFAULT_MONTHLY_OM_PER_PORT",
        "estimate_national_site_defaults",
        "calculate_national_section_30c_credit",
        "calculate_payback_metrics",
    ]
    for name in exported_names:
        assert hasattr(payback, name)
        assert getattr(grid_domain, name) is getattr(payback, name)
        assert getattr(ngs, name) is getattr(payback, name)


def test_payback_edge_cases_and_division_by_zero_guards():
    # Zero net CAPEX with positive NOI -> 0.0 payback years and None ROI (no division by zero)
    zero_capex = payback.calculate_payback_metrics(
        ports=4,
        power_kw=150.0,
        net_capex=0.0,
        utilization_pct=15.0,
        retail_price_kwh=0.45,
        utility_cost_kwh=0.15,
        monthly_om_per_port=250.0,
    )
    assert zero_capex["is_viable"] is True
    assert zero_capex["simple_payback_years"] == 0.0
    assert zero_capex["five_year_roi_pct"] is None

    # Zero ports -> zero NOI -> non-viable, simple_payback_years is None
    zero_ports = payback.calculate_payback_metrics(
        ports=0,
        power_kw=150.0,
        net_capex=200000.0,
        utilization_pct=15.0,
        retail_price_kwh=0.45,
        utility_cost_kwh=0.15,
        monthly_om_per_port=250.0,
    )
    assert zero_ports["annual_noi"] == 0.0
    assert zero_ports["is_viable"] is False
    assert zero_ports["simple_payback_years"] is None
    assert zero_ports["billed_peak_kw"] == 0.0
    assert zero_ports["load_factor_pct"] == 0.0
    assert zero_ports["effective_utility_cost_kwh"] is None

    # Negative, NaN, and infinite demand/coincidence/fixed inputs are safely guarded
    guarded = payback.calculate_payback_metrics(
        ports=4,
        power_kw=150.0,
        net_capex=350000.0,
        utilization_pct=15.0,
        retail_price_kwh=0.45,
        utility_cost_kwh=0.15,
        monthly_om_per_port=250.0,
        demand_charge_kw_mo=float("nan"),
        peak_coincidence_pct=float("inf"),
        monthly_fixed_utility_charge=-100.0,
    )
    assert guarded["annual_demand_cost"] == 0.0
    assert guarded["annual_fixed_utility_cost"] == 0.0
    assert math.isclose(
        guarded["billed_peak_kw"], 600.0 * (payback.DEFAULT_PEAK_COINCIDENCE_PCT / 100.0)
    )
    assert math.isclose(guarded["effective_utility_cost_kwh"], 0.15)

    # Zero utilization produces zero billed peak and None effective utility rate (no div-by-zero)
    zero_util = payback.calculate_payback_metrics(
        ports=4,
        power_kw=150.0,
        net_capex=350000.0,
        utilization_pct=0.0,
        retail_price_kwh=0.45,
        utility_cost_kwh=0.15,
        monthly_om_per_port=250.0,
        demand_charge_kw_mo=22.0,
        peak_coincidence_pct=70.0,
    )
    assert zero_util["billed_peak_kw"] == 0.0
    assert zero_util["annual_demand_cost"] == 0.0
    assert zero_util["load_factor_pct"] == 0.0
    assert zero_util["effective_utility_cost_kwh"] is None
    assert zero_util["is_viable"] is False
    assert zero_util["simple_payback_years"] is None

    # NaN / negative distance defaults cleanly
    nan_defaults = payback.estimate_national_site_defaults(dist_miles=float("nan"), iso_code="ciso")
    assert nan_defaults["iso_code"] == "CISO"
    assert math.isclose(nan_defaults["utility_rate_kwh"], 0.26)
    assert math.isclose(
        nan_defaults["demand_charge_kw_mo"], payback.ISO_DEMAND_CHARGE_PRESETS["CISO"]
    )
    assert 5.0 <= nan_defaults["utilization_pct"] <= 35.0
    assert (
        payback.MIN_PEAK_COINCIDENCE_PCT
        <= nan_defaults["peak_coincidence_pct"]
        <= payback.MAX_PEAK_COINCIDENCE_PCT
    )

    # Section 30C handles zero ports and negative CAPEX safely
    assert (
        payback.calculate_national_section_30c_credit(
            gross_capex=-50000.0, ports=4, pwa_met=True, is_j40_dac=True, apply_credit=True
        )
        == 0.0
    )
    assert (
        payback.calculate_national_section_30c_credit(
            gross_capex=500000.0, ports=0, pwa_met=True, is_j40_dac=True, apply_credit=True
        )
        == 0.0
    )


# ---------------------------------------------------------
# UI Contract Tests: grid_domain/dossier.py
# ---------------------------------------------------------
def test_dossier_candidate_tract_lookup_and_no_debug_caption():
    script = """
import sys
from pathlib import Path
import pandas as pd
import streamlit as st
from grid_domain.dossier import render_site_dossier
from tract_lookup import TractLookupResult, format_30c_status, format_j40_status

calls = []
def _fake_verify(lat, lon, enabled):
    calls.append((lat, lon, enabled))
    return TractLookupResult(
        verified=True,
        unverified_mode=False,
        geoid="06019001407",
        tract_name="Census Tract 14.07",
        is_j40_dac=True,
        is_30c_eligible=True,
        dataset_vintage="CEJST v1.0 / IRS 30C",
        source="U.S. Census Geocoder",
    )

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
    "tract_geoid": "Unverified",
    "j40_status": "Unverified (Click site to verify)",
    "section_30c_status": "Unverified (Click site to verify)",
    "is_j40_dac": False,
    "is_30c_eligible": False,
    "suitability_score": 88.4,
    "shortlist_rank": 1,
}

render_site_dossier(
    selected_site=site,
    site_type="candidate",
    focus_point=(37.2, -119.5),
    tract_table_available=False,
    live_lookup_enabled=True,
    verify_tract_fn=_fake_verify,
    format_j40_fn=format_j40_status,
    format_30c_fn=format_30c_status,
    iso_loads={"CISO": (78.4, True, "EIA-930")},
)
st.session_state["verify_calls"] = calls
"""
    at = AppTest.from_string(script, default_timeout=20)
    at.run()
    assert not at.exception

    assert len(at.session_state["verify_calls"]) == 1
    assert at.session_state["verify_calls"][0] == (37.2, -119.5, True)

    all_md = "\n".join(m.value for m in at.markdown)
    all_captions = "\n".join(c.value for c in at.caption)
    all_buttons = [b.label for b in at.button]

    assert "Suitability Score: 88.4 / 100 (#1)" in all_md
    assert "06019001407" in all_md
    assert "Justice40 DAC Status: Yes (CEJST v1.0 DAC)" in all_md
    assert "IRS Section 30C Status: Yes (Eligible 30C Tract)" in all_md
    assert "Local Grid Oversight" in all_md
    assert "Dynamic CAPEX & Payback Calculator" in all_md
    assert "Section 30C Credit (Planning Estimate):" in all_md
    assert "Arc target sanity check:" not in all_captions
    assert "Arc target sanity check:" not in all_md
    assert any("Zoom to Detail" in lbl for lbl in all_buttons)
    assert any("Reset ISO View" in lbl for lbl in all_buttons)

    # Verify Section 30C checkbox was pre-filled True from verified tract eligibility
    sec_30c_cb = next(c for c in at.checkbox if "Section 30C" in c.label)
    assert sec_30c_cb.value is True

    # Verify demand-charge and peak-coincidence controls render with CAISO defaults & update live
    demand_input = next(n for n in at.number_input if "Demand Charge" in n.label)
    assert "CISO" in demand_input.label
    assert math.isclose(demand_input.value, payback.ISO_DEMAND_CHARGE_PRESETS["CISO"], abs_tol=1e-6)
    coincidence_input = next(n for n in at.number_input if "Peak Coincidence" in n.label)
    assert (
        payback.MIN_PEAK_COINCIDENCE_PCT
        <= coincidence_input.value
        <= payback.MAX_PEAK_COINCIDENCE_PCT
    )
    assert "regional heuristic" in all_captions.lower()
    assert "Effective Blended Utility Cost:" in all_md
    assert "Blended Utility:" in all_md

    # Lowering peak coincidence updates billed peak demand live
    coincidence_input.set_value(40.0).run()
    assert not at.exception
    updated_md = "\n".join(m.value for m in at.markdown)
    assert "240.0 kW" in updated_md

    # High demand charge triggers non-viable warning
    demand_input = next(n for n in at.number_input if "Demand Charge" in n.label)
    demand_input.set_value(95.0).run()
    assert not at.exception
    assert "Not viable" in "\n".join(m.value for m in at.markdown)
    assert "Not viable" in "\n".join(w.value for w in at.warning)


def test_dossier_active_hub_and_hexagon_contracts():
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
    hub_captions = "\n".join(c.value for c in at_hub.caption)
    assert "Electrify America" in hub_md
    assert "6 DCFC ports" in hub_md
    assert "78.4% (Live EIA)" in hub_md
    assert "Verified active load profile" in hub_md
    assert "Unknown Charger" not in hub_md
    assert "Dynamic CAPEX & Payback Calculator" not in hub_md
    assert "Billed Monthly Peak Demand:" not in hub_md
    assert not any("Demand Charge" in n.label for n in at_hub.number_input)
    assert "Arc target sanity check:" not in hub_captions

    hex_script = """
from grid_domain.dossier import render_site_dossier

hex_bin = {
    "position": [-119.5, 37.2],
    "points": [{"id": 1}, {"id": 2}, {"id": 3}],
}
render_site_dossier(selected_site=hex_bin, site_type="hexagon", focus_point=(37.2, -119.5))
"""
    at_hex = AppTest.from_string(hex_script, default_timeout=20)
    at_hex.run()
    assert not at_hex.exception

    hex_md = "\n".join(m.value for m in at_hex.markdown)
    hex_buttons = [b.label for b in at_hex.button]
    assert "Aggregated Hexagon Bin (3 points)" in hex_md
    assert any("Zoom to Bin" in lbl for lbl in hex_buttons)
    assert any("Reset ISO View" in lbl for lbl in hex_buttons)


# ---------------------------------------------------------
# End-to-End AppTest: Keyboard Navigation, Synced Selector & Live Lookup
# ---------------------------------------------------------
def test_simulator_keyboard_navigation_synced_selector_and_tract_lookup():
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
                "ev_network": "Electrify America",
                "ports": 6,
                "lon": -119.6,
                "lat": 37.25,
            }
        ]
    )

    def _fake_read_sql(query, conn, params=None):
        if "census_tracts_eligibility" in query:
            raise RuntimeError('relation "census_tracts_eligibility" does not exist')
        if "FROM fuel_stations" in query:
            return sample_candidates.copy()
        return sample_chargers.copy()

    class _FakeCursor:
        def __init__(self) -> None:
            self.description: list[tuple[str]] | None = None
            self._rows: list[tuple] = []

        def __enter__(self) -> _FakeCursor:
            return self

        def __exit__(self, *args: object) -> bool:
            return False

        def execute(self, query: str, params=None) -> None:
            if "information_schema.columns" in query:
                self.description = [("column_name",)]
                self._rows = [("ev_network",), ("ev_dc_fast_num",)]
                return
            if "FROM fuel_stations" not in query and "transmission_lines" in query:
                self.description = [("voltage",), ("geom_json",)]
                self._rows = []
                return
            df_res = _fake_read_sql(query, None, params=params)
            self.description = [(col,) for col in df_res.columns]
            self._rows = [tuple(row) for row in df_res.itertuples(index=False, name=None)]

        def fetchall(self) -> list[tuple]:
            return list(self._rows)

        def close(self) -> None:
            return None

    fake_conn = MagicMock()
    fake_conn.closed = 0
    fake_conn.cursor.side_effect = lambda: _FakeCursor()

    st.cache_data.clear()
    st.cache_resource.clear()

    empty_map_selection = SimpleNamespace(selection={"objects": {}})

    with (
        patch("psycopg2.connect", return_value=fake_conn),
        patch("pandas.read_sql", side_effect=_fake_read_sql),
        patch("streamlit_folium.st_folium", return_value={}),
        patch("streamlit.pydeck_chart", return_value=empty_map_selection),
        patch(
            "tract_lookup.fetch_tract_geoid",
            return_value=("06019001407", "Tract 14.07", "U.S. Census Geocoder"),
        ) as fetch_tract_mock,
        patch(
            "tract_lookup.load_eligibility_table",
            return_value={
                "06019001407": {
                    "is_j40_dac": True,
                    "is_30c_eligible": True,
                    "dataset_vintage": "CEJST v1.0 / IRS 30C",
                }
            },
        ),
    ):
        at = AppTest.from_file(str(REPO_ROOT / "national_grid_simulator.py"), default_timeout=30)
        at.secrets["DATABASE_URL"] = "postgresql://test:test@localhost:5432/test"
        at.secrets["EIA_API_KEY"] = "test-eia-key"
        at.run()
        assert not at.exception

        # Keyboard map navigation controls exist and operate cleanly
        button_labels = [b.label for b in at.button]
        assert any("Pan North" in lbl for lbl in button_labels)
        assert any("Zoom In" in lbl for lbl in button_labels)
        assert any("Reset View" in lbl for lbl in button_labels)

        # Select candidate site via synced keyboard selector (no pointer click on map)
        site_selector = next(s for s in at.selectbox if "Site Selector" in s.label)
        candidate_opt = next(
            opt for opt in site_selector.options if "CAISO Test Fuel Station" in opt
        )
        site_selector.select(candidate_opt).run()
        assert not at.exception

        all_md = "\n".join(m.value for m in at.markdown)
        all_captions = "\n".join(c.value for c in at.caption)
        assert "CAISO Test Fuel Station" in all_md
        assert "06019001407" in all_md
        assert "Yes (CEJST v1.0 DAC)" in all_md
        assert "Yes (Eligible 30C Tract)" in all_md
        assert "Dynamic CAPEX & Payback Calculator" in all_md
        assert "Arc target sanity check:" not in all_captions

        # Now select active hub via synced keyboard selector
        site_selector = next(s for s in at.selectbox if "Site Selector" in s.label)
        charger_opt = next(opt for opt in site_selector.options if "Fresno DCFC" in opt)
        site_selector.select(charger_opt).run()
        assert not at.exception

        hub_md = "\n".join(m.value for m in at.markdown)
        assert "Fresno DCFC" in hub_md
        assert "Electrify America" in hub_md
        assert "**Active Fast-Charging Ports:** `6`" in hub_md
        assert "Verified active load profile" in hub_md
        assert "Unknown Charger" not in hub_md
        assert "Annual Energy Dispensed:" not in hub_md
        assert fetch_tract_mock.call_count >= 1
