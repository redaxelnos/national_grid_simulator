"""Unit and UI contract tests for URL query sync, financial exports, and HTML briefs."""

from __future__ import annotations

import csv
import io
import json
import math
import sys
from pathlib import Path

import pandas as pd
import pytest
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
    lookup_row_with_index_by_key,
    make_site_key,
)
from simulator.url_state import (  # noqa: E402
    MAX_SHARE_URL_LENGTH,
    PENDING_URL_PINS_STATE_KEY,
    PENDING_URL_SITE_STATE_KEY,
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

    # Accessible SVG text alternatives & hidden decorative swatches (WCAG 2.2 SC 1.1.1)
    assert 'aria-label="Capital stack bar chart"' not in site_html
    assert 'aria-label="Capital stack comparison chart"' not in comp_html
    assert 'aria-label="Five-year ROI comparison chart"' not in comp_html

    assert 'aria-describedby="site-capex-chart-summary"' in site_html
    assert '<p id="site-capex-chart-summary" class="sr-only">' in site_html
    assert "<title>Capital Stack Allocation for Corridor Hub A</title>" in site_html
    assert "<desc>Capital stack allocation for Corridor Hub A:" in site_html

    assert 'aria-describedby="comparison-capex-chart-summary"' in comp_html
    assert '<ul id="comparison-capex-chart-summary" class="sr-only">' in comp_html
    assert 'aria-describedby="comparison-roi-chart-summary"' in comp_html
    assert '<ul id="comparison-roi-chart-summary" class="sr-only">' in comp_html
    assert "<title>Capital Stack by Finalist (2 Sites)</title>" in comp_html
    assert "<title>5-Year Cumulative ROI and Simple Payback (2 Sites)</title>" in comp_html

    swatch_tags = re.findall(r'<i\b[^>]*class="[^"]*\bchart-swatch\b[^"]*"[^>]*>', comp_html)
    assert len(swatch_tags) == 4
    for swatch_tag in swatch_tags:
        assert 'aria-hidden="true"' in swatch_tag


def test_html_briefs_svg_accessibility_edge_cases_and_escaping():
    import re

    # 1. Site brief: zero Gross CAPEX, zero Section 30C credit, and malicious site_title escaping
    zero_capex_site = {
        "site_title": 'Zero <script>alert("x")</script> & Site',
        "status": "EV Desert (>2.0 mi)",
        "dist_miles": 3.5,
        "trans_dist_miles": 0.4,
        "real_grid_stress": 45.0,
        "is_j40_dac": False,
        "is_30c_eligible": False,
        "source_lat": 40.0,
        "source_lon": -80.0,
    }
    zero_fin = {
        "hardware_cost": 0.0,
        "make_ready_cost": 0.0,
        "civil_cost": 0.0,
        "gross_capex": 0.0,
        "section_30c_credit": 0.0,
        "net_capex": 0.0,
        "annual_noi": 0.0,
        "five_year_net_profit": 0.0,
        "is_viable": False,
        "apply_30c": False,
        "ports": 4,
        "power_kw": 150,
    }
    zero_site_html = render_site_brief_html(
        zero_capex_site,
        financials=zero_fin,
        generated_at="2026-12-30 20:00 UTC",
    )
    escaped_title = "Zero &lt;script&gt;alert(&#34;x&#34;)&lt;/script&gt; &amp; Site"
    assert "<script>" not in zero_site_html
    assert f"<title>Capital Stack Allocation for {escaped_title}</title>" in zero_site_html
    assert f"Capital stack allocation for {escaped_title}:" in zero_site_html
    assert "Hardware $0 (0%)" in zero_site_html
    assert "Make-Ready $0 (0%)" in zero_site_html
    assert "Civil $0 (0%)" in zero_site_html
    assert "Section 30C credit $0 (no credit offset applied)" in zero_site_html

    # 2. Site brief with non-zero CAPEX exposes hw_pct, mr_pct, civ_pct in sr-only summary
    ranked = compute_suitability_scores(_sample_candidates_df(), DEFAULT_WEIGHTS)
    sites = ranked.to_dict(orient="records")
    normal_site_html = render_site_brief_html(sites[0], generated_at="2026-12-30 20:00 UTC")
    sr_match = re.search(
        r'<p id="site-capex-chart-summary" class="sr-only">([^<]+)</p>',
        normal_site_html,
    )
    assert sr_match is not None
    sr_text = sr_match.group(1)
    assert re.search(r"Hardware \$[\d,]+ \(\d+%\)", sr_text)
    assert re.search(r"Make-Ready \$[\d,]+ \(\d+%\)", sr_text)
    assert re.search(r"Civil \$[\d,]+ \(\d+%\)", sr_text)
    assert "Net CAPEX is $" in sr_text
    assert "Section 30C credit $" in sr_text

    # 3. Comparison brief: long untruncated site_title, malicious escaping, zero 30C credit,
    #    and non-viable finalist (payback_str == "Not viable", roi_str == "N/A")
    long_title = 'Very Long Interstate Corridor Hub <script>"&</script> Alpha'
    escaped_long_title = (
        "Very Long Interstate Corridor Hub &lt;script&gt;&#34;&amp;&lt;/script&gt; Alpha"
    )
    non_viable_title = "Unviable Remote Substation Corridor Beta"
    sites[0]["site_title"] = long_title
    sites[1]["site_title"] = non_viable_title

    custom_fins = [
        {
            "hardware_cost": 200000.0,
            "make_ready_cost": 100000.0,
            "civil_cost": 50000.0,
            "gross_capex": 350000.0,
            "section_30c_credit": 100000.0,
            "net_capex": 250000.0,
            "annual_noi": 80000.0,
            "five_year_net_profit": 150000.0,
            "simple_payback_years": 3.125,
            "five_year_roi_pct": 60.0,
            "is_viable": True,
        },
        {
            "hardware_cost": 200000.0,
            "make_ready_cost": 150000.0,
            "civil_cost": 50000.0,
            "gross_capex": 400000.0,
            "section_30c_credit": 0.0,
            "net_capex": 400000.0,
            "annual_noi": -12000.0,
            "five_year_net_profit": -460000.0,
            "simple_payback_years": None,
            "five_year_roi_pct": None,
            "is_viable": False,
        },
    ]
    comp_html = render_comparison_brief_html(
        sites,
        financials_list=custom_fins,
        primary_iso_code="PJM",
        site_key_fn=make_site_key,
        generated_at="2026-12-30 20:00 UTC",
    )
    assert "<script>" not in comp_html

    capex_list_match = re.search(
        r'<ul id="comparison-capex-chart-summary" class="sr-only">(.*?)</ul>',
        comp_html,
        flags=re.DOTALL,
    )
    assert capex_list_match is not None
    capex_list_html = capex_list_match.group(1)
    assert (
        f"<li>{escaped_long_title}: Net CAPEX $250,000, Section 30C credit $100,000, Gross CAPEX $350,000.</li>"
        in capex_list_html
    )
    assert (
        f"<li>{non_viable_title}: Net CAPEX $400,000, Section 30C credit $0 (none applied), Gross CAPEX $400,000.</li>"
        in capex_list_html
    )

    roi_list_match = re.search(
        r'<ul id="comparison-roi-chart-summary" class="sr-only">(.*?)</ul>',
        comp_html,
        flags=re.DOTALL,
    )
    assert roi_list_match is not None
    roi_list_html = roi_list_match.group(1)
    assert (
        f"<li>{escaped_long_title}: 5-year ROI +60.0%, simple payback 3.12 yrs, status: Viable, positive 5-year ROI.</li>"
        in roi_list_html
    )
    assert (
        f"<li>{non_viable_title}: 5-year ROI N/A, simple payback Not viable, status: Non-viable.</li>"
        in roi_list_html
    )

    # Confirm <desc> nodes also include full untruncated escaped titles
    desc_matches = re.findall(r"<desc>(.*?)</desc>", comp_html, flags=re.DOTALL)
    assert len(desc_matches) == 2
    assert escaped_long_title in desc_matches[0]
    assert non_viable_title in desc_matches[0]
    assert escaped_long_title in desc_matches[1]
    assert non_viable_title in desc_matches[1]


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


def test_resolve_pending_url_selections_duplicate_keys_and_non_default_index():
    dup_ranked_df = pd.DataFrame(
        [
            {
                "site_title": "Duplicate Hub",
                "site_name": "Duplicate Hub",
                "source_lat": 40.4406,
                "source_lon": -79.9959,
                "suitability_score": 71.0,
                "rank": 1,
            },
            {
                "site_title": "Duplicate Hub",
                "site_name": "Duplicate Hub",
                "source_lat": 40.4406,
                "source_lon": -79.9959,
                "suitability_score": 96.5,
                "rank": 2,
            },
        ],
        index=[101, 202],
    )
    dup_key = make_site_key(dup_ranked_df.iloc[0].to_dict())

    # lookup_row_with_index_by_key returns the FIRST matching (index_label, row_dict)
    first_match = lookup_row_with_index_by_key(dup_ranked_df, dup_key)
    assert first_match is not None
    idx_label, row_dict = first_match
    assert idx_label == 101
    assert row_dict["suitability_score"] == 71.0
    assert row_dict["rank"] == 1

    # Edge-case safety for None, empty DataFrame, and blank/non-string keys
    assert lookup_row_with_index_by_key(None, dup_key) is None
    assert lookup_row_with_index_by_key(pd.DataFrame(), dup_key) is None
    assert lookup_row_with_index_by_key(dup_ranked_df, "   ") is None

    # Duplicate key with missing titles: pins keep LAST match, pending_site keeps FIRST match
    no_title_ranked = pd.DataFrame(
        [
            {"source_lat": 40.4406, "source_lon": -79.9959, "suitability_score": 60.0},
            {"source_lat": 40.4406, "source_lon": -79.9959, "suitability_score": 88.0},
        ],
        index=["cand-alpha", "cand-beta"],
    )
    unknown_key = make_site_key(no_title_ranked.iloc[0].to_dict())
    assert unknown_key == "unknown site|40.44060|-79.99590"

    session_state: dict = {
        COMPARISON_BASKET_STATE_KEY: [],
        PENDING_URL_PINS_STATE_KEY: [unknown_key],
        PENDING_URL_SITE_STATE_KEY: unknown_key,
    }
    warnings = resolve_pending_url_selections(session_state, no_title_ranked, pd.DataFrame())
    assert warnings == []
    # Pins use keep="last"
    assert len(session_state[COMPARISON_BASKET_STATE_KEY]) == 1
    assert session_state[COMPARISON_BASKET_STATE_KEY][0]["suitability_score"] == 88.0
    # Selected site uses first match and preserves non-default index in fallback title
    expected_id = "candidate:Candidate Site #cand-alpha:40.44060:-79.99590"
    assert session_state["nat_keyboard_site_selector"] == expected_id
    assert session_state["national_site_selected_id"] == expected_id
    assert session_state["national_site_source"] == "selector"


def test_resolve_pending_url_selections_charger_selection_and_missing_titles():
    chargers_df = pd.DataFrame(
        [
            {
                "site_title": "Turnpike Fast Plaza",
                "station_name": "Turnpike Station",
                "lat": 40.12345,
                "lon": -79.54321,
            },
            {
                "site_title": None,
                "station_name": "Station Name Fallback",
                "lat": 41.25000,
                "lon": -80.75000,
            },
            {
                "site_title": "",
                "station_name": None,
                "lat": 42.50000,
                "lon": -81.12500,
            },
        ],
        index=[10, 25, 42],
    )

    # 1. Charger with explicit site_title (uses lat/lon instead of source_lat/source_lon)
    charger_key_1 = make_site_key(chargers_df.iloc[0].to_dict())
    state_1: dict = {PENDING_URL_SITE_STATE_KEY: charger_key_1}
    assert resolve_pending_url_selections(state_1, pd.DataFrame(), chargers_df) == []
    assert state_1["nat_keyboard_site_selector"] == "charger:Turnpike Fast Plaza:40.12345:-79.54321"
    assert state_1["national_site_selected_id"] == "charger:Turnpike Fast Plaza:40.12345:-79.54321"
    assert state_1["national_site_source"] == "selector"

    # 2. Charger with missing site_title falls back to station_name in catalog ID
    charger_key_2 = make_site_key(chargers_df.iloc[1].to_dict())
    assert charger_key_2 == "unknown site|41.25000|-80.75000"
    state_2: dict = {PENDING_URL_SITE_STATE_KEY: charger_key_2}
    assert resolve_pending_url_selections(state_2, None, chargers_df) == []
    assert (
        state_2["nat_keyboard_site_selector"] == "charger:Station Name Fallback:41.25000:-80.75000"
    )

    # 3. Charger with neither site_title nor station_name falls back to Active Hub #{idx}
    charger_key_3 = make_site_key(chargers_df.iloc[2].to_dict())
    state_3: dict = {PENDING_URL_SITE_STATE_KEY: charger_key_3}
    assert resolve_pending_url_selections(state_3, None, chargers_df) == []
    assert state_3["nat_keyboard_site_selector"] == "charger:Active Hub #42:42.50000:-81.12500"

    # 4. None DataFrames emit warnings cleanly without raising
    state_none: dict = {
        COMPARISON_BASKET_STATE_KEY: [],
        PENDING_URL_PINS_STATE_KEY: [charger_key_1],
        PENDING_URL_SITE_STATE_KEY: charger_key_1,
    }
    none_warnings = resolve_pending_url_selections(state_none, None, None)
    assert len(none_warnings) == 2
    assert any("pinned finalist" in w for w in none_warnings)
    assert any("Selected site" in w for w in none_warnings)


def test_resolve_pending_url_selections_never_calls_to_dict_or_iterrows(
    monkeypatch: pytest.MonkeyPatch,
):
    n = 2000
    ranked_df = pd.DataFrame(
        {
            "site_name": [f"Candidate {i:04d}" for i in range(n)],
            "site_title": [f"Candidate {i:04d}" for i in range(n)],
            "source_lat": [35.0 + i * 0.001 for i in range(n)],
            "source_lon": [-100.0 + i * 0.001 for i in range(n)],
            "suitability_score": [float(i % 100) for i in range(n)],
        },
        index=[10_000 + i for i in range(n)],
    )
    chargers_df = pd.DataFrame(
        {
            "site_title": [f"Charger Hub {i:04d}" for i in range(n)],
            "station_name": [f"Charger Hub {i:04d}" for i in range(n)],
            "lat": [30.0 + i * 0.001 for i in range(n)],
            "lon": [-95.0 + i * 0.001 for i in range(n)],
        },
        index=[20_000 + i for i in range(n)],
    )

    pin_positions = (0, 400, 999, 1500, 1999)
    pin_keys = [
        make_site_key(
            {
                "site_title": ranked_df["site_title"].iat[pos],
                "source_lat": ranked_df["source_lat"].iat[pos],
                "source_lon": ranked_df["source_lon"].iat[pos],
            }
        )
        for pos in pin_positions
    ]
    selected_candidate_key = pin_keys[2]
    selected_charger_key = make_site_key(
        {
            "site_title": chargers_df["site_title"].iat[1750],
            "lat": chargers_df["lat"].iat[1750],
            "lon": chargers_df["lon"].iat[1750],
        }
    )

    def _forbid_to_dict(self, *args, **kwargs):
        raise AssertionError("DataFrame.to_dict() must not be called in URL selection resolution")

    def _forbid_iterrows(self, *args, **kwargs):
        raise AssertionError("DataFrame.iterrows() must not be called in URL selection resolution")

    monkeypatch.setattr(pd.DataFrame, "to_dict", _forbid_to_dict)
    monkeypatch.setattr(pd.DataFrame, "iterrows", _forbid_iterrows)

    # Candidate site + 5 pins resolution
    candidate_state: dict = {
        COMPARISON_BASKET_STATE_KEY: [],
        PENDING_URL_PINS_STATE_KEY: pin_keys,
        PENDING_URL_SITE_STATE_KEY: selected_candidate_key,
    }
    assert resolve_pending_url_selections(candidate_state, ranked_df, chargers_df) == []
    assert len(candidate_state[COMPARISON_BASKET_STATE_KEY]) == 5
    assert [s["site_title"] for s in candidate_state[COMPARISON_BASKET_STATE_KEY]] == [
        f"Candidate {pos:04d}" for pos in pin_positions
    ]
    assert candidate_state["nat_keyboard_site_selector"] == (
        "candidate:Candidate 0999:35.99900:-99.00100"
    )

    # Charger site fallback resolution
    charger_state: dict = {
        COMPARISON_BASKET_STATE_KEY: [],
        PENDING_URL_SITE_STATE_KEY: selected_charger_key,
    }
    assert resolve_pending_url_selections(charger_state, ranked_df, chargers_df) == []
    assert charger_state["nat_keyboard_site_selector"] == (
        "charger:Charger Hub 1750:31.75000:-93.25000"
    )
