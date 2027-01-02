"""Unit tests for grid_domain.payback and UI contract tests for grid_domain.dossier."""

from __future__ import annotations

import ast
import html
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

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
    assert "Dynamic CAPEX, Payback & Federal RFP Model" in html.unescape(all_md)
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
    assert "tariff basis:" in all_captions.lower()
    assert (
        "tariff basis: eia" in all_captions.lower()
        or "tariff basis: iso preset (ciso)" in all_captions.lower()
    )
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
# End-to-End AppTest Helpers & Contract Tests
# ---------------------------------------------------------
class _FakeCursor:
    def __init__(self, handler):
        self._handler = handler
        self.description = None
        self._rows = []

    def execute(self, query, params=None):
        self.description, self._rows = self._handler(query, params)

    def fetchall(self):
        return list(self._rows)

    def close(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _FakeConn:
    def __init__(self, handler):
        self._handler = handler
        self.closed = 0
        self.autocommit = True

    def cursor(self):
        return _FakeCursor(self._handler)

    def rollback(self):
        return None

    def close(self):
        self.closed = 1


def _make_fake_connect(
    sample_candidates: pd.DataFrame,
    sample_chargers: pd.DataFrame,
    *,
    raise_missing_tract_table: bool = True,
):
    def _handler(query, params=None):
        if "information_schema.columns" in query:
            return [("column_name",)], [("ev_network",), ("ev_dc_fast_num",)]
        if "census_tracts_eligibility" in query and raise_missing_tract_table:
            raise RuntimeError('relation "census_tracts_eligibility" does not exist')
        if "FROM fuel_stations" in query:
            cols = [(c,) for c in sample_candidates.columns]
            rows = [tuple(r) for r in sample_candidates.itertuples(index=False, name=None)]
            return cols, rows
        if "FROM ev_chargers" in query:
            cols = [(c,) for c in sample_chargers.columns]
            rows = [tuple(r) for r in sample_chargers.itertuples(index=False, name=None)]
            return cols, rows
        if "FROM transmission_lines" in query:
            return [("voltage",), ("geojson",)], []
        return [], []

    def _connect(*args, **kwargs):
        return _FakeConn(_handler)

    return _connect


def test_dossier_candidate_reads_canonical_rank_from_compute_suitability_scores():
    base_script = """
import pandas as pd
import streamlit as st
from grid_domain.dossier import render_site_dossier
from shortlist_utils import compute_suitability_scores

candidates = pd.DataFrame(
    [
        {
            "site_name": "Alpha Corridor Plaza",
            "site_title": "Alpha Corridor Plaza",
            "source_lon": -119.5,
            "source_lat": 37.2,
            "nearest_charger": "Fresno DCFC",
            "target_lon": -119.6,
            "target_lat": 37.25,
            "status": "EV Desert (>2.0 mi)",
            "dist_miles": 4.2,
            "trans_dist_miles": 0.4,
            "real_grid_stress": 32.0,
            "is_j40_dac": True,
            "is_30c_eligible": True,
            "tract_geoid": "06019001407",
            "j40_status": "Yes (CEJST v1.0 DAC)",
            "section_30c_status": "Yes (Eligible 30C Tract)",
        },
        {
            "site_name": "Beta Highway Stop",
            "site_title": "Beta Highway Stop",
            "source_lon": -119.4,
            "source_lat": 37.1,
            "nearest_charger": "Fresno DCFC",
            "target_lon": -119.6,
            "target_lat": 37.25,
            "status": "Moderate Gap",
            "dist_miles": 1.1,
            "trans_dist_miles": 2.3,
            "real_grid_stress": 75.0,
            "is_j40_dac": False,
            "is_30c_eligible": False,
            "tract_geoid": "06019001408",
            "j40_status": "No (Not CEJST v1.0 DAC)",
            "section_30c_status": "No (Ineligible Tract)",
        },
    ]
)
ranked_df = compute_suitability_scores(candidates)
assert "rank" in ranked_df.columns
assert "shortlist_rank" not in ranked_df.columns
"""

    scenarios = [
        (
            """
row1 = ranked_df.iloc[0].to_dict()
st.session_state["expected_score"] = float(row1["suitability_score"])
render_site_dossier(
    selected_site=row1,
    site_type="candidate",
    ranked_df=ranked_df,
    iso_loads={"CISO": (74.0, True, "EIA-930")},
)
""",
            "(#1)",
            None,
        ),
        (
            """
row2 = ranked_df.iloc[1].to_dict()
st.session_state["expected_score"] = float(row2["suitability_score"])
stripped_row2 = {
    "site_title": row2["site_title"],
    "source_lat": row2["source_lat"],
    "source_lon": row2["source_lon"],
    "dist_miles": row2["dist_miles"],
}
render_site_dossier(
    selected_site=stripped_row2,
    site_type="candidate",
    ranked_df=ranked_df,
    iso_loads={"CISO": (74.0, True, "EIA-930")},
)
""",
            "(#2)",
            None,
        ),
        (
            """
override_site = ranked_df.iloc[0].to_dict()
st.session_state["expected_score"] = float(override_site["suitability_score"])
override_site["rank"] = 4
override_site["shortlist_rank"] = 99
render_site_dossier(
    selected_site=override_site,
    site_type="candidate",
    iso_loads={"CISO": (74.0, True, "EIA-930")},
)
""",
            "(#4)",
            "(#99)",
        ),
        (
            """
nan_rank_site = ranked_df.iloc[0].to_dict()
st.session_state["expected_score"] = float(nan_rank_site["suitability_score"])
nan_rank_site["rank"] = float("nan")
nan_rank_site["shortlist_rank"] = 7
render_site_dossier(
    selected_site=nan_rank_site,
    site_type="candidate",
    iso_loads={"CISO": (74.0, True, "EIA-930")},
)
""",
            "(#7)",
            None,
        ),
    ]

    for snippet, expected_suffix, forbidden_suffix in scenarios:
        at = AppTest.from_string(base_script + snippet, default_timeout=20)
        at.run()
        assert not at.exception
        all_md = "\n".join(m.value for m in at.markdown)
        expected_score = at.session_state["expected_score"]
        assert f"Suitability Score: {expected_score:.1f} / 100 {expected_suffix}" in all_md
        if forbidden_suffix:
            assert forbidden_suffix not in all_md


def test_dossier_active_hub_defensive_enrichment_from_chargers_df():
    script = """
import pandas as pd
from grid_domain.dossier import render_site_dossier
from simulator.map_rendering import CHARGER_CORE_LAYER_COLUMNS

full_hub = {
    "station_name": "Fresno SuperHub",
    "site_title": "Fresno SuperHub",
    "lat": 37.25,
    "lon": -119.6,
    "ev_network": "Electrify America",
    "ports": 8,
    "ports_display": "8 DCFC ports",
    "site_iso_code": "CISO",
    "site_iso_name": "CAISO (California ISO)",
    "site_load_display": "78.4% (Live EIA)",
    "status": "Active DC Fast-Charging Hub",
    "dist_miles": 0.0,
    "dist_miles_str": "0.00",
    "trans_dist_miles_str": "0.00",
    "stress_display": "Active Hub",
    "color_core": [86, 227, 159, 255],
    "insight": "Operational corridor anchor serving Highway 99.",
}
chargers_df = pd.DataFrame([full_hub])
stripped_hub = {col: full_hub[col] for col in CHARGER_CORE_LAYER_COLUMNS}
assert "ev_network" not in stripped_hub
assert "ports_display" not in stripped_hub
assert "ports" not in stripped_hub
assert "insight" not in stripped_hub

render_site_dossier(
    selected_site=stripped_hub,
    site_type="charger",
    chargers_df=chargers_df,
)
"""
    at = AppTest.from_string(script, default_timeout=20)
    at.run()
    assert not at.exception

    hub_md = "\n".join(m.value for m in at.markdown)
    assert "Fresno SuperHub" in hub_md
    assert "**Operating Network:** `Electrify America`" in hub_md
    assert "**Active Fast-Charging Ports:** `8 DCFC ports`" in hub_md
    assert "**Executive Insight:** Operational corridor anchor serving Highway 99." in hub_md
    assert "Unspecified Network" not in hub_md
    assert "Port count not reported" not in hub_md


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

    st.cache_data.clear()
    st.cache_resource.clear()

    empty_map_selection = SimpleNamespace(selection={"objects": {}})

    with (
        patch(
            "psycopg2.connect", side_effect=_make_fake_connect(sample_candidates, sample_chargers)
        ),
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
        assert "(#1)" in all_md
        assert "06019001407" in all_md
        assert "Yes (CEJST v1.0 DAC)" in all_md
        assert "Yes (Eligible 30C Tract)" in all_md
        assert "Dynamic CAPEX, Payback & Federal RFP Model" in html.unescape(all_md)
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


def test_simulator_charger_core_map_click_hydrates_full_hub_telemetry_and_parity():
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

    # Mock a 3D map click carrying ONLY the 12 allowlisted charger_core columns
    stripped_charger_click = {
        "lon": -119.6,
        "lat": 37.25,
        "color_core": [86, 227, 159, 255],
        "site_title": "Fresno DCFC",
        "status": "Active DC Fast-Charging Hub",
        "dist_miles_str": "0.00",
        "trans_dist_miles_str": "0.00",
        "stress_display": "Active Hub",
        "site_iso_name": "CAISO (California ISO)",
        "site_iso_code": "CISO",
        "site_load_display": "70.0% (Fallback Baseline)",
        "dist_miles": 0.0,
    }
    assert set(stripped_charger_click.keys()) == set(ngs.CHARGER_CORE_LAYER_COLUMNS)
    assert len(stripped_charger_click) == 12

    charger_click_selection = SimpleNamespace(
        selection={"objects": {"charger_core": [stripped_charger_click]}}
    )
    empty_selection = SimpleNamespace(selection={"objects": {}})

    st.cache_data.clear()
    st.cache_resource.clear()

    with (
        patch(
            "psycopg2.connect", side_effect=_make_fake_connect(sample_candidates, sample_chargers)
        ),
        patch(
            "simulator.fetch_real_time_grid_load",
            return_value=(70.0, False, "Baseline Fallback (CISO, EIA-930 offline)"),
        ),
        patch(
            "simulator.data_access.fetch_real_time_grid_load",
            return_value=(70.0, False, "Baseline Fallback (CISO, EIA-930 offline)"),
        ),
        patch("streamlit_folium.st_folium", return_value={}),
        patch("streamlit.pydeck_chart", return_value=charger_click_selection),
    ):
        at_map = AppTest.from_file(
            str(REPO_ROOT / "national_grid_simulator.py"), default_timeout=30
        )
        at_map.secrets["DATABASE_URL"] = "postgresql://test:test@localhost:5432/test"
        at_map.secrets["EIA_API_KEY"] = "test-eia-key"
        at_map.run()
        assert not at_map.exception

        map_hub_md = "\n".join(m.value for m in at_map.markdown)
        assert "Fresno DCFC" in map_hub_md
        assert "**Operating Network:** `Electrify America`" in map_hub_md
        assert "**Active Fast-Charging Ports:** `6`" in map_hub_md
        assert "**Executive Insight:**" in map_hub_md
        assert "Unspecified Network" not in map_hub_md
        assert "Port count not reported" not in map_hub_md

        # Stale map click must NOT overwrite a newer keyboard selection
        site_selector = next(s for s in at_map.selectbox if "Site Selector" in s.label)
        candidate_opt = next(
            opt for opt in site_selector.options if "CAISO Test Fuel Station" in opt
        )
        site_selector.select(candidate_opt).run()
        assert not at_map.exception

        cand_md = "\n".join(m.value for m in at_map.markdown)
        assert "CAISO Test Fuel Station" in cand_md
        assert "Suitability Score:" in cand_md
        assert "(#1)" in cand_md
        assert "Dynamic CAPEX, Payback & Federal RFP Model" in html.unescape(cand_md)

    # Verify map click telemetry matches keyboard selection telemetry identically
    st.cache_data.clear()
    st.cache_resource.clear()
    with (
        patch(
            "psycopg2.connect", side_effect=_make_fake_connect(sample_candidates, sample_chargers)
        ),
        patch(
            "simulator.fetch_real_time_grid_load",
            return_value=(70.0, False, "Baseline Fallback (CISO, EIA-930 offline)"),
        ),
        patch(
            "simulator.data_access.fetch_real_time_grid_load",
            return_value=(70.0, False, "Baseline Fallback (CISO, EIA-930 offline)"),
        ),
        patch("streamlit_folium.st_folium", return_value={}),
        patch("streamlit.pydeck_chart", return_value=empty_selection),
    ):
        at_kb = AppTest.from_file(str(REPO_ROOT / "national_grid_simulator.py"), default_timeout=30)
        at_kb.secrets["DATABASE_URL"] = "postgresql://test:test@localhost:5432/test"
        at_kb.secrets["EIA_API_KEY"] = "test-eia-key"
        at_kb.run()
        assert not at_kb.exception

        site_selector = next(s for s in at_kb.selectbox if "Site Selector" in s.label)
        charger_opt = next(opt for opt in site_selector.options if "Fresno DCFC" in opt)
        site_selector.select(charger_opt).run()
        assert not at_kb.exception

        kb_hub_md = "\n".join(m.value for m in at_kb.markdown)

    telemetry_prefixes = (
        "**Operating Network:**",
        "**Active Fast-Charging Ports:**",
        "**Coordinates:**",
        "**Balancing Authority:**",
        "**Regional Grid Load",
        "**Executive Insight:**",
    )
    map_telemetry = [
        line for line in map_hub_md.splitlines() if line.startswith(telemetry_prefixes)
    ]
    kb_telemetry = [line for line in kb_hub_md.splitlines() if line.startswith(telemetry_prefixes)]
    assert len(map_telemetry) == 6
    assert map_telemetry == kb_telemetry


def test_dossier_session_assumptions_preserve_other_iso_defaults_in_exports():
    from shortlist_utils import enrich_dataframe_with_financials

    script = """
import streamlit as st
from grid_domain.dossier import render_site_dossier

site = {
    "site_title": "CAISO Portfolio Test Station",
    "source_lon": -119.5,
    "source_lat": 37.2,
    "nearest_charger": "Fresno DCFC",
    "status": "EV Desert (>2.0 mi)",
    "dist_miles": 2.8,
    "trans_dist_miles": 1.1,
    "real_grid_stress": 94.3,
    "tract_geoid": "06019001407",
    "j40_status": "Yes (CEJST v1.0 DAC)",
    "section_30c_status": "Yes (Eligible 30C Tract)",
    "is_j40_dac": True,
    "is_30c_eligible": True,
}
render_site_dossier(
    selected_site=site,
    site_type="candidate",
    iso_loads={"CISO": (78.4, True, "EIA-930")},
)
"""
    at = AppTest.from_string(script, default_timeout=20)
    at.run()
    assert not at.exception

    # Update portfolio-level port count inside CISO dossier
    ports_input = next(n for n in at.number_input if n.label == "Active Ports")
    ports_input.set_value(6).run()
    assert not at.exception

    saved = at.session_state[payback.ACTIVE_DOSSIER_ASSUMPTIONS_STATE_KEY]
    assert saved["ports"] == 6
    assert saved["power_kw"] == 150
    assert saved["utilization_pct"] is None
    assert saved["retail_price_kwh"] is None
    assert saved["utility_cost_kwh"] is None
    assert saved["demand_charge_kw_mo"] is None
    assert saved["peak_coincidence_pct"] is None
    assert "monthly_fixed_utility_charge" not in saved

    # Verify other ISO sites inherit ports=6 while keeping their own regional tariff defaults
    other_sites = pd.DataFrame(
        [
            {
                "site_name": "PJM Finalist",
                "site_title": "PJM Finalist",
                "site_iso_code": "PJM",
                "dist_miles": 3.2,
                "real_grid_stress": 68.0,
                "is_j40_dac": True,
                "is_30c_eligible": True,
                "source_lat": 40.44,
                "source_lon": -79.99,
            },
            {
                "site_name": "MISO Finalist",
                "site_title": "MISO Finalist",
                "site_iso_code": "MISO",
                "dist_miles": 4.4,
                "real_grid_stress": 52.0,
                "is_j40_dac": False,
                "is_30c_eligible": False,
                "source_lat": 41.88,
                "source_lon": -87.63,
            },
            {
                "site_name": "ERCOT Finalist",
                "site_title": "ERCOT Finalist",
                "site_iso_code": "ERCO",
                "dist_miles": 1.8,
                "real_grid_stress": 60.0,
                "is_j40_dac": True,
                "is_30c_eligible": True,
                "source_lat": 30.27,
                "source_lon": -97.74,
            },
        ]
    )

    enriched = enrich_dataframe_with_financials(other_sites, assumptions=saved)
    for idx, iso_code in enumerate(("PJM", "MISO", "ERCO")):
        summary = payback.compute_site_financial_summary(
            other_sites.iloc[idx].to_dict(), assumptions=saved
        )
        assert summary["ports"] == 6
        assert math.isclose(
            summary["utility_cost_kwh"], payback.ISO_COMMERCIAL_RATE_PRESETS[iso_code]
        )
        assert math.isclose(
            summary["demand_charge_kw_mo"], payback.ISO_DEMAND_CHARGE_PRESETS[iso_code]
        )
        assert math.isclose(
            float(enriched.loc[idx, "annual_noi"]), float(summary["annual_noi"]), abs_tol=1e-2
        )
