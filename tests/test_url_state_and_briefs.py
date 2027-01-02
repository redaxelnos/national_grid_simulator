"""Unit and UI contract tests for URL query sync, financial exports, and HTML briefs."""

from __future__ import annotations

import csv
import io
import json
import math
import sys
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from grid_domain import (  # noqa: E402
    ACTIVE_DOSSIER_ASSUMPTIONS_STATE_KEY,
    ARCHITECTURE_PREFAB,
    CONTROL_CUSTOM_BOUNDARY,
    CONTROL_SELECT_REGION,
    CONTROL_UPLOAD_CUSTOM_SITES,
    VISUAL_MODES,
    FinancialAssumptions,
    compute_site_financial_summary,
    render_comparison_brief_html,
    render_site_brief_html,
)
from shortlist_utils import (  # noqa: E402
    COMPARISON_BASKET_STATE_KEY,
    DEFAULT_WEIGHTS,
    FINANCIAL_EXPORT_COLUMNS,
    INTERNAL_RENDER_COLUMNS,
    MAX_COMPARISON_SITES,
    compute_comparison_best_flags,
    compute_suitability_scores,
    enrich_dataframe_with_financials,
    export_shortlist_csv,
    export_shortlist_geojson,
    make_site_key,
)
from simulator.url_state import (  # noqa: E402
    MAX_SHARE_URL_LENGTH,
    URL_WARNINGS_STATE_KEY,
    build_share_query_params,
    build_share_url,
    hydrate_session_from_query_params,
    parse_url_query_params,
    resolve_pending_url_selections,
    sync_state_to_query_params,
)


def _sample_candidates_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "site_name": "Corridor Hub A",
                "site_title": "Corridor Hub A",
                "status": "EV Desert (>2.0 mi)",
                "dist_miles": 6.5,
                "trans_dist_miles": 0.3,
                "real_grid_stress": 82.0,
                "stress_score_str": "82.0",
                "is_j40_dac": True,
                "is_30c_eligible": True,
                "j40_status": "Yes (CEJST v1.0 DAC)",
                "section_30c_status": "Yes (Eligible 30C Tract)",
                "tract_geoid": "42003010100",
                "source_lat": 40.4406,
                "source_lon": -79.9959,
                "nearest_charger": "Downtown DCFC",
                "target_lat": 40.4500,
                "target_lon": -79.9900,
                "site_iso_code": "PJM",
                "site_iso_name": "PJM Interconnection",
                "site_load_display": "74.2% (Live EIA)",
                "insight": "High impact EV desert near transmission",
                "pillar_color": [255, 45, 85, 230],
            },
            {
                "site_name": "Metro Station B",
                "site_title": "Metro Station B",
                "status": "Well-Served",
                "dist_miles": 0.8,
                "trans_dist_miles": 3.5,
                "real_grid_stress": 102.5,
                "stress_score_str": "102.5",
                "is_j40_dac": False,
                "is_30c_eligible": False,
                "j40_status": "No",
                "section_30c_status": "No",
                "tract_geoid": "42003020200",
                "source_lat": 40.5000,
                "source_lon": -80.0500,
                "nearest_charger": "North DCFC",
                "target_lat": 40.5020,
                "target_lon": -80.0510,
                "site_iso_code": "PJM",
                "site_iso_name": "PJM Interconnection",
                "site_load_display": "74.2% (Live EIA)",
                "insight": "High grid stress requires upgrade",
                "pillar_color": [0, 229, 255, 160],
            },
        ]
    )


# ---------------------------------------------------------
# 1. URL Query Parameter Round-Trip, Validation & Guardrails
# ---------------------------------------------------------
def test_url_query_params_round_trip_all_fields():
    ranked = compute_suitability_scores(_sample_candidates_df(), DEFAULT_WEIGHTS)
    site_a_key = make_site_key(ranked.iloc[0].to_dict())
    site_b_key = make_site_key(ranked.iloc[1].to_dict())

    params = build_share_query_params(
        iso_key="PJM",
        visual_mode=VISUAL_MODES[1],
        j40_filter=True,
        weights={"ev_desert": 60.0, "grid_proximity": 25.0, "justice40": 15.0},
        focus_point=(40.4406, -79.9959),
        selected_site_key=site_a_key,
        pinned_site_keys=[site_a_key, site_b_key],
    )
    share_url = build_share_url(params)
    assert len(share_url) < MAX_SHARE_URL_LENGTH
    assert share_url.startswith("?")

    parsed = parse_url_query_params(params)
    assert parsed.warnings == []
    assert parsed.iso_key == "PJM"
    assert parsed.iso_explicit is True
    assert parsed.visual_mode == VISUAL_MODES[1]
    assert parsed.j40_filter is True
    assert parsed.weights == {"ev_desert": 60.0, "grid_proximity": 25.0, "justice40": 15.0}
    assert parsed.focus_point == (40.4406, -79.9959)
    assert parsed.selected_site_key == site_a_key
    assert parsed.pinned_site_keys == [site_a_key, site_b_key]


def test_url_query_params_accepts_iso_code_aliases_and_case_insensitivity():
    parsed = parse_url_query_params(
        {
            "iso": "erco",
            "vm": "STRESS",
            "j40": "true",
            "w_ev": "50",
            "w_gr": "30",
            "w_j40": "20",
        }
    )
    assert parsed.warnings == []
    assert parsed.iso_key == "ERCOT"
    assert parsed.visual_mode == VISUAL_MODES[1]
    assert parsed.j40_filter is True
    assert parsed.weights == {"ev_desert": 50.0, "grid_proximity": 30.0, "justice40": 20.0}


def test_url_query_params_invalid_values_fallback_safely_with_warnings():
    too_many_pins = ";".join(f"site {i}|40.{i:05d}|-80.{i:05d}" for i in range(7))
    parsed = parse_url_query_params(
        {
            "iso": "UNKNOWN_REGION",
            "vm": "invalid_mode",
            "j40": "maybe",
            "w_ev": "not_a_number",
            "w_gr": "150",
            "w_j40": "-10",
            "focus": "95.0,-200.0",
            "site": "malformed_without_pipes",
            "pins": f"bad_key;{too_many_pins}",
        }
    )

    assert parsed.iso_key == "PJM"
    assert parsed.iso_explicit is False
    assert parsed.visual_mode == VISUAL_MODES[0]
    assert parsed.j40_filter is False
    assert parsed.weights == dict(DEFAULT_WEIGHTS)
    assert parsed.focus_point is None
    assert parsed.selected_site_key is None
    assert len(parsed.pinned_site_keys) == MAX_COMPARISON_SITES
    assert len(parsed.warnings) >= 8


def test_url_length_guardrail_stays_under_2000_chars():
    long_pins = [f"{'x' * 220}_{i}|40.12345|-79.12345" for i in range(MAX_COMPARISON_SITES)]
    params = build_share_query_params(
        iso_key="PJM",
        visual_mode=VISUAL_MODES[1],
        j40_filter=True,
        weights=DEFAULT_WEIGHTS,
        focus_point=(40.4406, -79.9959),
        selected_site_key=long_pins[0],
        pinned_site_keys=long_pins,
    )
    share_url = build_share_url(params, base_url="https://example.streamlit.app")
    assert len(share_url) <= MAX_SHARE_URL_LENGTH


def test_hydrate_resolve_and_sync_lifecycle():
    ranked = compute_suitability_scores(_sample_candidates_df(), DEFAULT_WEIGHTS)
    site_a_key = make_site_key(ranked.iloc[0].to_dict())
    missing_key = "nonexistent station|41.00000|-75.00000"

    session_state: dict = {COMPARISON_BASKET_STATE_KEY: []}
    incoming_qp = {
        "iso": "CISO",
        "vm": "stress",
        "j40": "1",
        "w_ev": "70",
        "w_gr": "20",
        "w_j40": "10",
        "focus": "37.20000,-119.50000",
        "site": site_a_key,
        "pins": f"{site_a_key};{missing_key}",
    }

    parsed = hydrate_session_from_query_params(incoming_qp, session_state)
    assert parsed is not None
    assert session_state["selection_mode_radio"] == CONTROL_SELECT_REGION
    assert session_state["selected_iso_key"] == "CISO"
    assert session_state["visual_engine_mode"] == VISUAL_MODES[1]
    assert session_state["j40_filter"] is True
    assert session_state["weight_ev_desert"] == 70
    assert session_state["weight_grid_proximity"] == 20
    assert session_state["weight_justice40"] == 10
    assert session_state["lod_focus_point"] == (37.2, -119.5)

    # Second hydration call is a no-op so user edits are preserved
    session_state["weight_ev_desert"] = 55
    assert hydrate_session_from_query_params(incoming_qp, session_state) is None
    assert session_state["weight_ev_desert"] == 55

    # Resolve pending site & pins against loaded ranked_df
    resolve_warnings = resolve_pending_url_selections(session_state, ranked, pd.DataFrame())
    assert len(session_state[COMPARISON_BASKET_STATE_KEY]) == 1
    assert session_state[COMPARISON_BASKET_STATE_KEY][0]["site_title"] == "Corridor Hub A"
    assert session_state["nat_keyboard_site_selector"].startswith("candidate:Corridor Hub A:")
    assert session_state["national_site_source"] == "selector"
    assert any("not found" in w for w in resolve_warnings)
    assert any("not found" in w for w in session_state[URL_WARNINGS_STATE_KEY])

    # Sync back to query_params removes stale keys when cleared
    qp_target: dict[str, str] = {"iso": "CISO", "focus": "37.20000,-119.50000", "pins": site_a_key}
    new_params = build_share_query_params(
        iso_key="PJM",
        visual_mode=VISUAL_MODES[0],
        j40_filter=False,
        weights=DEFAULT_WEIGHTS,
        focus_point=None,
        selected_site_key=None,
        pinned_site_keys=[],
    )
    sync_state_to_query_params(qp_target, new_params)
    assert qp_target["iso"] == "PJM"
    assert "focus" not in qp_target
    assert "pins" not in qp_target


# ---------------------------------------------------------
# 2. Financial Summary & CSV / GeoJSON Export Enrichment
# ---------------------------------------------------------
def test_vectorized_financial_enrichment_matches_single_site_summary():
    ranked = compute_suitability_scores(_sample_candidates_df(), DEFAULT_WEIGHTS)
    custom_assumptions = FinancialAssumptions(
        ports=6,
        power_kw=350,
        architecture=ARCHITECTURE_PREFAB,
        apply_30c=True,
        pwa_met=False,
        monthly_om_per_port=300.0,
        utilization_pct=18.5,
        retail_price_kwh=0.52,
        utility_cost_kwh=0.16,
    )
    enriched = enrich_dataframe_with_financials(ranked, assumptions=custom_assumptions)

    for idx, row in enriched.iterrows():
        single = compute_site_financial_summary(
            ranked.loc[idx].to_dict(), assumptions=custom_assumptions
        )
        for col in FINANCIAL_EXPORT_COLUMNS:
            expected = single[col]
            actual = row[col]
            if expected is None:
                assert pd.isna(actual)
            else:
                assert math.isclose(float(actual), float(expected), rel_tol=1e-6, abs_tol=1e-2)


def test_csv_and_geojson_include_financial_columns_and_preserve_formula_neutralization():
    df = _sample_candidates_df()
    df.loc[0, "site_title"] = '=HYPERLINK("https://evil.example","Hub A")'
    df.loc[0, "site_name"] = '=HYPERLINK("https://evil.example","Hub A")'
    ranked = compute_suitability_scores(df, DEFAULT_WEIGHTS)

    csv_text = export_shortlist_csv(ranked).decode("utf-8")
    reader = csv.DictReader(io.StringIO(csv_text))
    headers = reader.fieldnames or []
    rows = list(reader)

    expected_csv_headers = [
        "Gross CAPEX ($)",
        "Section 30C Credit ($)",
        "Net CAPEX ($)",
        "Annual NOI ($/yr)",
        "Simple Payback (yrs)",
        "5-Year ROI (%)",
    ]
    for header in expected_csv_headers:
        assert header in headers

    assert rows[0]["Site Name"].startswith("'=")
    assert float(rows[0]["Gross CAPEX ($)"]) > 0
    assert float(rows[0]["Section 30C Credit ($)"]) > 0
    assert float(rows[0]["Net CAPEX ($)"]) < float(rows[0]["Gross CAPEX ($)"])
    assert float(rows[0]["Annual NOI ($/yr)"]) > 0
    assert float(rows[0]["Simple Payback (yrs)"]) > 0

    fc = json.loads(export_shortlist_geojson(ranked).decode("utf-8"))
    assert len(fc["features"]) == 2
    props0 = fc["features"][0]["properties"]
    for col in FINANCIAL_EXPORT_COLUMNS:
        assert col in props0
        assert props0[col] is not None
    for forbidden in INTERNAL_RENDER_COLUMNS:
        assert forbidden not in props0


# ---------------------------------------------------------
# 3. Print-Ready HTML Financial Briefs & Escaping
# ---------------------------------------------------------
def test_site_brief_html_is_self_contained_print_ready_and_escaped():
    malicious_site = {
        "site_title": '<script>alert("xss")</script> Station',
        "status": "EV Desert (>2.0 mi)",
        "ev_network": '<img src=x onerror="alert(1)">',
        "insight": 'High value " onclick="steal()" corridor',
        "nearest_charger": "<b>Anchor</b> Hub",
        "dist_miles": 5.2,
        "trans_dist_miles": 0.4,
        "real_grid_stress": 105.0,
        "is_j40_dac": True,
        "is_30c_eligible": True,
        "j40_status": "Yes (CEJST v1.0 DAC)",
        "section_30c_status": "Yes (Eligible 30C Tract)",
        "tract_geoid": "42003010100",
        "source_lat": 40.4406,
        "source_lon": -79.9959,
        "site_iso_code": "PJM",
        "site_iso_name": "PJM Interconnection",
        "site_load_display": "88.0% (Live EIA)",
    }

    html_doc = render_site_brief_html(malicious_site, generated_at="2026-12-30 20:00 UTC")
    assert "<!DOCTYPE html>" in html_doc
    assert "@page" in html_doc
    assert "@media print" in html_doc
    assert "break-inside: avoid" in html_doc
    assert '<link rel="stylesheet"' not in html_doc
    assert "<script" not in html_doc
    assert "<img " not in html_doc
    assert "&lt;script&gt;alert(&#34;xss&#34;)&lt;/script&gt;" in html_doc
    assert "&lt;img src=x onerror=&#34;alert(1)&#34;&gt;" in html_doc
    assert "Critical Transmission Constraint" in html_doc
    assert "Heuristic Planning Disclaimer" in html_doc
    assert "Gross Project CAPEX" in html_doc
    assert "IRS Section 30C Credit" in html_doc
    assert "Annual Net Operating Income (NOI)" in html_doc


def test_comparison_brief_html_renders_all_sites_and_escapes_html():
    ranked = compute_suitability_scores(_sample_candidates_df(), DEFAULT_WEIGHTS)
    sites = ranked.to_dict(orient="records")
    sites[0]["site_title"] = "Hub <script>evil()</script> & Co"
    best_flags = compute_comparison_best_flags(sites)

    html_doc = render_comparison_brief_html(
        sites,
        primary_iso_code="PJM",
        best_flags=best_flags,
        site_key_fn=make_site_key,
        generated_at="2026-12-30 20:00 UTC",
    )
    assert "<!DOCTYPE html>" in html_doc
    assert "@media print" in html_doc
    assert "<script>" not in html_doc
    assert "Hub &lt;script&gt;evil()&lt;/script&gt; &amp; Co" in html_doc
    assert "Metro Station B" in html_doc
    assert "Side-by-Side CAPEX &amp; 5-Year Pro-Forma Financial Matrix" in html_doc
    assert "Grid Stress Alerts" in html_doc
    assert "Heuristic Planning Disclaimer" in html_doc


def test_html_briefs_include_responsive_reflow_and_semantic_primitives():
    import re

    ranked = compute_suitability_scores(_sample_candidates_df(), DEFAULT_WEIGHTS)
    sites = ranked.to_dict(orient="records")
    best_flags = compute_comparison_best_flags(sites)

    site_html = render_site_brief_html(sites[0], generated_at="2026-12-30 20:00 UTC")
    comp_html = render_comparison_brief_html(
        sites,
        primary_iso_code="PJM",
        best_flags=best_flags,
        site_key_fn=make_site_key,
        generated_at="2026-12-30 20:00 UTC",
    )

    for label, doc, min_tables in (
        ("site", site_html, 3),
        ("comparison", comp_html, 2),
    ):
        assert "@media (max-width: 720px)" in doc, label
        assert "@media (max-width: 480px)" in doc, label
        assert "@media print" in doc, label
        assert ".sr-only" in doc, label
        assert ".table-scroll" in doc, label
        assert "<div>&bull;" not in doc, f"{label} brief must not use div bullets"

        table_count = len(re.findall(r"<table\b", doc))
        caption_count = len(re.findall(r"<caption\b", doc))
        scroll_regions = re.findall(
            r'<div class="table-scroll" tabindex="0" role="region" aria-label="[^"]+">',
            doc,
        )
        assert table_count >= min_tables, label
        assert caption_count == table_count, f"{label}: every table needs a <caption>"
        assert len(scroll_regions) == table_count, f"{label}: every table needs .table-scroll"

        th_tags = re.findall(r"<th\b[^>]*>", doc)
        assert th_tags, label
        for th_tag in th_tags:
            assert 'scope="col"' in th_tag, f"{label}: missing scope='col' on {th_tag}"

    # Comparison brief semantic alert list and text best-cell indicators
    assert '<ul class="alert-list">' in comp_html
    assert "<li><strong>Corridor Hub A</strong>" in comp_html
    assert "<li><strong>Metro Station B</strong>" in comp_html
    assert ".best-badge" in comp_html
    assert "background: #ecfdf5;" in comp_html
    assert "color: #065f46;" in comp_html
    assert '<span class="best-badge" aria-hidden="true">Best</span>' in comp_html
    assert '<span class="sr-only"> (Best in column)</span>' in comp_html
    best_cell_count = len(re.findall(r'class="[^"]*\bbest-cell\b[^"]*"', comp_html))
    best_sr_count = comp_html.count('<span class="sr-only"> (Best in column)</span>')
    assert best_cell_count > 0
    assert best_sr_count == best_cell_count


# ---------------------------------------------------------
# 4. Streamlit AppTest UI Contract Tests
# ---------------------------------------------------------
def test_apptest_dossier_exports_html_brief_and_saves_assumptions():
    script = """
import streamlit as st
from grid_domain.dossier import render_site_dossier

site = {
    "site_title": "PJM Corridor Station",
    "source_lon": -79.9959,
    "source_lat": 40.4406,
    "nearest_charger": "Downtown DCFC",
    "status": "EV Desert (>2.0 mi)",
    "dist_miles": 4.2,
    "trans_dist_miles": 0.5,
    "real_grid_stress": 82.0,
    "tract_geoid": "42003010100",
    "j40_status": "Yes (CEJST v1.0 DAC)",
    "section_30c_status": "Yes (Eligible 30C Tract)",
    "is_j40_dac": True,
    "is_30c_eligible": True,
    "suitability_score": 91.5,
    "shortlist_rank": 1,
}

render_site_dossier(
    selected_site=site,
    site_type="candidate",
    iso_loads={"PJM": (74.2, True, "EIA-930")},
)
"""
    at = AppTest.from_string(script, default_timeout=20)
    at.run()
    assert not at.exception
    assert ACTIVE_DOSSIER_ASSUMPTIONS_STATE_KEY in at.session_state
    assumptions = at.session_state[ACTIVE_DOSSIER_ASSUMPTIONS_STATE_KEY]
    assert assumptions["ports"] == 4
    assert assumptions["power_kw"] == 150


def test_apptest_share_link_control_warns_for_custom_modes():
    for mode in (CONTROL_SELECT_REGION, CONTROL_CUSTOM_BOUNDARY, CONTROL_UPLOAD_CUSTOM_SITES):
        script = f"""
from simulator.url_state import build_share_query_params, render_share_link_control

params = build_share_query_params(
    iso_key="PJM",
    visual_mode="Spatial Distance (Charger Gap)",
    j40_filter=True,
    weights={{"ev_desert": 50.0, "grid_proximity": 30.0, "justice40": 20.0}},
    include_iso={mode == CONTROL_SELECT_REGION!r},
)
render_share_link_control(params, input_mode={mode!r})
"""
        at = AppTest.from_string(script, default_timeout=20)
        at.run()
        assert not at.exception
        warnings_text = " ".join(w.value for w in at.warning)
        if mode in (CONTROL_CUSTOM_BOUNDARY, CONTROL_UPLOAD_CUSTOM_SITES):
            assert "cannot fit in a URL" in warnings_text
        else:
            assert warnings_text == ""


def test_site_and_comparison_html_briefs_surface_demand_charges_and_dynamic_disclaimers():
    df = _sample_candidates_df()
    df.loc[1, "site_iso_code"] = "CISO"
    df.loc[1, "site_iso_name"] = "CAISO (California ISO)"
    ranked = compute_suitability_scores(df, DEFAULT_WEIGHTS)
    sites = ranked.to_dict(orient="records")
    best_flags = compute_comparison_best_flags(sites)

    # 1. Single-site brief with active regional ISO demand charge (PJM = $15.00/kW-mo)
    pjm_site = next(s for s in sites if s["site_iso_code"] == "PJM")
    pjm_fin = compute_site_financial_summary(pjm_site, assumptions=None)
    site_html = render_site_brief_html(pjm_site, pjm_fin, generated_at="2027-01-02 00:00 UTC")
    assert "Demand Charge / Peak Coincidence" in site_html
    assert "$15.00/kW-mo" in site_html
    assert "Annual Demand Cost" in site_html
    assert f"${round(pjm_fin['annual_demand_cost']):,}/yr" in site_html
    assert "Annual Operating Cost (Energy + Demand + O&amp;M)" in site_html
    assert (
        "Utility peak demand charges are included in the pro-forma totals at $15.00/kW-mo"
        in site_html
    )
    assert "exclude utility peak demand charges" not in site_html.lower()

    # 2. Single-site brief with explicit $0.00/kW-mo demand charge override
    zero_assumptions = FinancialAssumptions(demand_charge_kw_mo=0.0)
    site_zero_html = render_site_brief_html(
        pjm_site, assumptions=zero_assumptions, generated_at="2027-01-02 00:00 UTC"
    )
    assert "$0.00/kW-mo" in site_zero_html
    assert "Utility peak demand charges are set to $0.00/kW-mo" in site_zero_html

    # 3. Comparison brief across PJM ($15/kW-mo) and CISO ($22/kW-mo) with active demand charges
    comp_html = render_comparison_brief_html(
        sites,
        primary_iso_code="PJM",
        best_flags=best_flags,
        site_key_fn=make_site_key,
        generated_at="2027-01-02 00:00 UTC",
    )
    assert "Util. / Tariff &amp; Demand" in comp_html
    assert "$15.00/kW-mo" in comp_html
    assert "$22.00/kW-mo" in comp_html
    assert "$18.50/kW-mo avg" in comp_html
    assert "Utility peak demand charges are included in modeled operating costs" in comp_html
    assert "exclude dcf discounting, peak demand charges" not in comp_html.lower()

    # 4. Comparison brief with explicit $0.00/kW-mo override
    comp_zero_html = render_comparison_brief_html(
        sites,
        assumptions=zero_assumptions,
        primary_iso_code="PJM",
        best_flags=best_flags,
        site_key_fn=make_site_key,
        generated_at="2027-01-02 00:00 UTC",
    )
    assert "$0.00/kW-mo" in comp_zero_html
    assert (
        "Utility peak demand charges are set to $0.00/kW-mo across all compared sites"
        in comp_zero_html
    )
