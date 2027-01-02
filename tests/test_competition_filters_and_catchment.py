"""Unit and AppTest coverage for competition filters, 5-mi/10-mi catchment KPIs, URL state, and exports."""

from __future__ import annotations

import csv
import io
import json

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import grid_domain.dossier as dossier_mod
import shortlist_utils as su
import simulator.data_access as da
import simulator.sidebar as sb
import simulator.url_state as url_state
import tract_eligibility as te

# ---------------------------------------------------------------------------
# 1. Active charger network extraction & dataframe filtering
# ---------------------------------------------------------------------------


def test_extract_available_ev_networks_normalizes_and_detects_missing() -> None:
    df = pd.DataFrame(
        {
            "ev_network": [
                "Tesla",
                "  Electrify America ",
                None,
                "Unspecified Network",
                "Tesla",
                "EVgo",
            ],
            "ports": [12, 8, 4, 2, 16, 6],
        }
    )
    networks, has_data = da.extract_available_ev_networks(df)
    assert has_data is True
    assert networks == ["EVgo", "Electrify America", "Tesla"]

    missing_col_df = pd.DataFrame({"site_name": ["A"], "ports": [8]})
    networks_missing, has_missing = da.extract_available_ev_networks(missing_col_df)
    assert has_missing is False
    assert networks_missing == []

    all_null_df = pd.DataFrame(
        {"ev_network": [None, "", "Unspecified Network"], "ports": [4, 6, 8]}
    )
    networks_null, has_null = da.extract_available_ev_networks(all_null_df)
    assert has_null is False
    assert networks_null == []


def test_filter_active_chargers_filters_by_network_and_min_ports() -> None:
    chargers_df = pd.DataFrame(
        {
            "site_name": ["Hub A", "Hub B", "Hub C", "Hub D", "Hub E"],
            "ev_network": ["Tesla", "Electrify America", "EVgo", "Tesla", None],
            "ports": [12, 4, 8, None, 16],
        }
    )

    # No filters -> unchanged row count
    unfiltered = da.filter_active_chargers(chargers_df)
    assert list(unfiltered["site_name"]) == ["Hub A", "Hub B", "Hub C", "Hub D", "Hub E"]

    # Network filter only (case-insensitive)
    tesla_only = da.filter_active_chargers(chargers_df, selected_networks=("tesla",))
    assert list(tesla_only["site_name"]) == ["Hub A", "Hub D"]

    # Min ports filter only (excludes null ports when min_ports > 0)
    min8 = da.filter_active_chargers(chargers_df, min_ports=8)
    assert list(min8["site_name"]) == ["Hub A", "Hub C", "Hub E"]

    # Combined network + min_ports filter
    combined = da.filter_active_chargers(
        chargers_df,
        selected_networks=("Tesla", "EVgo"),
        min_ports=8,
    )
    assert list(combined["site_name"]) == ["Hub A", "Hub C"]

    # Graceful handling when columns are absent
    minimal_df = pd.DataFrame({"site_name": ["OnlyName"]})
    assert len(da.filter_active_chargers(minimal_df, selected_networks=("Tesla",))) == 0
    assert len(da.filter_active_chargers(minimal_df, min_ports=4)) == 0
    assert len(da.filter_active_chargers(minimal_df)) == 1


# ---------------------------------------------------------------------------
# 2. Spatial SQL parameter alignment & schema fallbacks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("selected_networks", "min_ports"),
    [
        ((), 0),
        (("Tesla",), 0),
        (("Tesla", "Electrify America"), 0),
        ((), 8),
        (("Tesla", "EVgo"), 6),
    ],
)
@pytest.mark.parametrize(
    ("charger_columns", "expect_network_clause", "expect_ports_clause"),
    [
        ({"station_name", "ev_network", "ports", "geom"}, True, True),
        ({"station_name", "ports", "geom"}, False, True),
        ({"station_name", "ev_network", "geom"}, True, False),
        ({"station_name", "geom"}, False, False),
    ],
)
def test_candidates_and_custom_queries_align_placeholders_and_handle_missing_columns(
    selected_networks: tuple[str, ...],
    min_ports: int,
    charger_columns: set[str],
    expect_network_clause: bool,
    expect_ports_clause: bool,
) -> None:
    poly = '{"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1],[0,1],[0,0]]]}'
    cand_sql = te.build_candidates_query(
        include_tracts=True,
        charger_columns=charger_columns,
        selected_networks=selected_networks,
        min_ports=min_ports,
    )
    cand_params = te.build_candidates_query_params(
        poly,
        candidate_limit=None,
        charger_columns=charger_columns,
        selected_networks=selected_networks,
        min_ports=min_ports,
    )
    assert cand_sql.count("%s") == len(cand_params)
    assert "LEFT JOIN LATERAL" in cand_sql
    assert str(te.CATCHMENT_RADIUS_5MI_METERS) in cand_sql
    assert str(te.CATCHMENT_RADIUS_10MI_METERS) in cand_sql
    assert "hubs_5mi" in cand_sql
    assert "ports_5mi" in cand_sql
    assert "top_network_5mi" in cand_sql
    assert "hubs_10mi" in cand_sql
    assert "ports_10mi" in cand_sql
    assert "top_network_10mi" in cand_sql

    if not expect_network_clause:
        assert "e_sub.ev_network" not in cand_sql
        assert "c_sub.ev_network" not in cand_sql
    if not expect_ports_clause:
        assert "e_sub.ports" not in cand_sql
        assert "c_sub.ports" not in cand_sql

    custom_sql = te.build_custom_sites_query(
        include_tracts=True,
        charger_columns=charger_columns,
        selected_networks=selected_networks,
        min_ports=min_ports,
    )
    custom_params = te.build_custom_sites_query_params(
        '[{"site_name":"Test","lat":30.2,"lon":-97.7}]',
        25,
        charger_columns=charger_columns,
        selected_networks=selected_networks,
        min_ports=min_ports,
    )
    assert custom_sql.count("%s") == len(custom_params)
    assert "LEFT JOIN LATERAL" in custom_sql
    assert "hubs_5mi" in custom_sql
    assert "hubs_10mi" in custom_sql


def test_fallback_candidates_query_aligns_placeholders() -> None:
    poly = '{"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1],[0,1],[0,0]]]}'
    full_cols = {"station_name", "ev_network", "ports", "geom"}
    sql = da._build_fallback_candidates_query(
        full_cols,
        selected_networks=("Tesla", "EVgo"),
        min_ports=6,
    )
    _, filter_params = te.build_charger_filter_clauses(
        full_cols,
        selected_networks=("Tesla", "EVgo"),
        min_ports=6,
    )
    fallback_params = (poly, 41, *filter_params, *filter_params)
    assert sql.count("%s") == len(fallback_params)
    assert "hubs_5mi" in sql
    assert "ports_10mi" in sql
    assert "nearest_charger_network" in sql
    assert "nearest_charger_ports" in sql

    no_meta_cols = {"station_name", "geom"}
    sql_no_meta = da._build_fallback_candidates_query(
        no_meta_cols,
        selected_networks=("Tesla",),
        min_ports=6,
    )
    _, filter_params_no_meta = te.build_charger_filter_clauses(
        no_meta_cols,
        selected_networks=("Tesla",),
        min_ports=6,
    )
    fallback_params_no_meta = (poly, 41, *filter_params_no_meta, *filter_params_no_meta)
    assert sql_no_meta.count("%s") == len(fallback_params_no_meta)
    assert "e_sub.ports" not in sql_no_meta
    assert "e_sub.ev_network" not in sql_no_meta


# ---------------------------------------------------------------------------
# 3. Enrichment preserves suitability ranking and normalizes catchment/charger metadata
# ---------------------------------------------------------------------------


def test_enrich_candidate_sites_preserves_ranking_and_normalizes_null_charger_metadata() -> None:
    base_df = pd.DataFrame(
        [
            {
                "site_name": "Site Alpha",
                "source_lon": -97.74,
                "source_lat": 30.27,
                "target_lon": -97.72,
                "target_lat": 30.28,
                "dist_miles": 1.2,
                "trans_dist_miles": 0.4,
                "nearest_charger": "Alpha Supercharger",
                "nearest_charger_network": None,
                "nearest_charger_ports": None,
                "hubs_5mi": 3,
                "ports_5mi": 24,
                "top_network_5mi": "Tesla",
                "hubs_10mi": 7,
                "ports_10mi": 58,
                "top_network_10mi": "Electrify America",
            },
            {
                "site_name": "Site Beta",
                "source_lon": -97.80,
                "source_lat": 30.30,
                "target_lon": -97.79,
                "target_lat": 30.31,
                "dist_miles": 3.5,
                "trans_dist_miles": 0.8,
                "nearest_charger": "Beta Fast Hub",
                "nearest_charger_network": "EVgo",
                "nearest_charger_ports": 8,
                "hubs_5mi": 1,
                "ports_5mi": 8,
                "top_network_5mi": "EVgo",
                "hubs_10mi": 2,
                "ports_10mi": 14,
                "top_network_10mi": "EVgo",
            },
        ]
    )

    enriched, _iso_loads, _primary_iso, _hidden, _tract_warnings = da.enrich_candidate_sites(
        base_df,
        is_stress_mode=False,
        load_fetcher=lambda _iso: (65.0, False, "Test Baseline"),
        basemap_style="Dark Matter",
    )
    assert enriched.loc[0, "nearest_charger_network"] == "Unspecified Network"
    assert enriched.loc[0, "nearest_charger_ports_display"] == "Ports Unreported"
    assert enriched.loc[1, "nearest_charger_network"] == "EVgo"
    assert enriched.loc[1, "nearest_charger_ports_display"] == "8 ports"
    assert enriched.loc[0, "hubs_5mi"] == 3
    assert enriched.loc[0, "ports_10mi"] == 58
    assert enriched.loc[0, "top_network_10mi"] == "Electrify America"

    # Suitability ranking scores must remain identical with or without catchment columns
    without_catchment = enriched.drop(
        columns=[
            "hubs_5mi",
            "ports_5mi",
            "top_network_5mi",
            "hubs_10mi",
            "ports_10mi",
            "top_network_10mi",
        ]
    )
    ranked_with = su.compute_suitability_scores(enriched)
    ranked_without = su.compute_suitability_scores(without_catchment)
    assert list(ranked_with["site_name"]) == list(ranked_without["site_name"])
    assert list(ranked_with["suitability_score"]) == list(ranked_without["suitability_score"])


# ---------------------------------------------------------------------------
# 4. URL state persistence for net and min_ports
# ---------------------------------------------------------------------------


def test_url_state_roundtrip_and_validation_for_competition_filters() -> None:
    params = url_state.build_share_query_params(
        iso_key="ERCOT (Texas)",
        visual_mode="Dark Matter",
        j40_filter=False,
        weights=dict(su.DEFAULT_WEIGHTS),
        selected_networks=("Electrify America", "Tesla", "Tesla"),
        min_ports=8,
    )
    assert params[url_state.URL_PARAM_NETWORKS] == "Electrify America;Tesla"
    assert params[url_state.URL_PARAM_MIN_PORTS] == "8"

    parsed = url_state.parse_url_query_params(params)
    assert list(parsed.selected_networks or []) == ["Electrify America", "Tesla"]
    assert parsed.min_ports == 8
    assert parsed.warnings == []

    session_state: dict[str, object] = {}
    url_state.hydrate_session_from_query_params(params, session_state)
    assert session_state["competition_ev_networks"] == ["Electrify America", "Tesla"]
    assert session_state["competition_min_ports"] == 8

    # Default values omit net and min_ports from URL
    default_params = url_state.build_share_query_params(
        iso_key="ERCOT (Texas)",
        visual_mode="Dark Matter",
        j40_filter=False,
        weights=dict(su.DEFAULT_WEIGHTS),
        selected_networks=(),
        min_ports=0,
    )
    assert url_state.URL_PARAM_NETWORKS not in default_params
    assert url_state.URL_PARAM_MIN_PORTS not in default_params

    # Invalid min_ports triggers a warning and falls back to default (0)
    invalid = url_state.parse_url_query_params({url_state.URL_PARAM_MIN_PORTS: "not_a_number"})
    assert invalid.min_ports == 0
    assert invalid.min_ports_explicit is False
    assert any("min_ports" in w for w in invalid.warnings)


# ---------------------------------------------------------------------------
# 5. Shortlist CSV and GeoJSON exports include catchment columns
# ---------------------------------------------------------------------------


def test_shortlist_csv_and_geojson_exports_include_catchment_columns() -> None:
    df = pd.DataFrame(
        [
            {
                "site_name": "Austin Retail Plaza",
                "source_lat": 30.2672,
                "source_lon": -97.7431,
                "dist_miles": 2.4,
                "trans_dist_miles": 0.6,
                "nearest_charger": "Austin Supercharger",
                "nearest_charger_network": "Tesla",
                "nearest_charger_ports_display": "16 ports",
                "hubs_5mi": 4,
                "ports_5mi": 36,
                "top_network_5mi": "Tesla",
                "hubs_10mi": 11,
                "ports_10mi": 92,
                "top_network_10mi": "Electrify America",
            }
        ]
    )
    ranked = su.compute_suitability_scores(df)

    csv_bytes = su.export_shortlist_csv(ranked)
    csv_text = csv_bytes.decode("utf-8-sig") if isinstance(csv_bytes, bytes) else str(csv_bytes)
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 1
    row = rows[0]
    assert row["5-mi Competing Hubs"] == "4"
    assert row["5-mi Competing Ports"] == "36"
    assert row["5-mi Top Network"] == "Tesla"
    assert row["10-mi Competing Hubs"] == "11"
    assert row["10-mi Competing Ports"] == "92"
    assert row["10-mi Top Network"] == "Electrify America"

    geojson_raw = su.export_shortlist_geojson(ranked)
    geojson_text = (
        geojson_raw.decode("utf-8") if isinstance(geojson_raw, bytes) else str(geojson_raw)
    )
    geojson_obj = json.loads(geojson_text)
    props = geojson_obj["features"][0]["properties"]
    assert props["hubs_5mi"] == 4
    assert props["ports_5mi"] == 36
    assert props["top_network_5mi"] == "Tesla"
    assert props["hubs_10mi"] == 11
    assert props["ports_10mi"] == 92
    assert props["top_network_10mi"] == "Electrify America"


# ---------------------------------------------------------------------------
# 6. Sidebar Competition Filters & Candidate Site Dossier AppTest rendering
# ---------------------------------------------------------------------------


def _sidebar_test_script() -> None:
    import streamlit as st

    import simulator.sidebar as sb_mod

    state = sb_mod.render_sidebar(st_mod=st)
    st.session_state["_rendered_sidebar_state"] = {
        "selected_networks": state.selected_networks,
        "min_ports": state.min_ports,
    }


def test_sidebar_competition_filters_enabled_and_disabled_via_apptest() -> None:
    at = AppTest.from_function(_sidebar_test_script)
    at.session_state["_available_ev_networks"] = ["Tesla", "EVgo", "Electrify America"]
    at.session_state["_ev_network_column_available"] = True
    at.run()
    assert not at.exception

    net_widgets = [w for w in at.sidebar.multiselect if w.label == "EV Network"]
    assert len(net_widgets) == 1
    assert net_widgets[0].disabled is False
    assert set(net_widgets[0].options) >= {"Tesla", "EVgo", "Electrify America"}

    port_sliders = [w for w in at.sidebar.slider if w.label == "Minimum Fast-Charging Ports"]
    assert len(port_sliders) == 1
    assert port_sliders[0].value == 0

    net_widgets[0].select("Tesla").select("EVgo")
    port_sliders[0].set_value(8)
    at.run()
    assert not at.exception
    assert set(at.session_state["_rendered_sidebar_state"]["selected_networks"]) == {
        "EVgo",
        "Tesla",
    }
    assert at.session_state["_rendered_sidebar_state"]["min_ports"] == 8

    # Disabled fallback when ev_network column is absent/null
    at_disabled = AppTest.from_function(_sidebar_test_script)
    at_disabled.session_state["_ev_network_column_available"] = False
    at_disabled.run()
    assert not at_disabled.exception
    disabled_net = [w for w in at_disabled.sidebar.multiselect if w.label == "EV Network"]
    assert len(disabled_net) == 1
    assert disabled_net[0].disabled is True
    assert at_disabled.session_state["_rendered_sidebar_state"]["selected_networks"] == ()


def _dossier_test_script() -> None:
    import streamlit as st

    import grid_domain.dossier as dossier

    site = st.session_state["_test_site"]
    dossier.render_site_dossier(
        selected_site=site,
        site_type="candidate",
        ranked_df=None,
        iso_loads={"ERCO": (72.4, True, "Live EIA-930")},
    )


def test_candidate_dossier_renders_nearest_charger_and_catchment_cards() -> None:
    at = AppTest.from_function(_dossier_test_script)
    at.session_state["_test_site"] = {
        "site_type": "candidate",
        "site_title": "Downtown Austin Plaza",
        "source_lat": 30.2672,
        "source_lon": -97.7431,
        "suitability_score": 88.4,
        "dist_miles": 2.4,
        "trans_dist_miles": 0.6,
        "nearest_charger": "Austin Supercharger",
        "nearest_charger_network": "Tesla",
        "nearest_charger_ports": 16,
        "nearest_charger_ports_display": "16 ports",
        "hubs_5mi": 4,
        "ports_5mi": 36,
        "top_network_5mi": "Tesla",
        "hubs_10mi": 11,
        "ports_10mi": 92,
        "top_network_10mi": "Electrify America",
    }
    at.run()
    assert not at.exception

    markdown_blob = "\n".join(m.value for m in at.markdown)
    caption_blob = "\n".join(c.value for c in at.caption)
    combined = markdown_blob + "\n" + caption_blob

    assert "Austin Supercharger" in combined
    assert "Tesla" in combined
    assert "16 ports" in combined
    assert "Local Competitive Catchment" in combined
    assert "5-mi Radius" in combined
    assert "4 hubs · 36 ports" in combined
    assert "Top: Tesla" in combined
    assert "10-mi Radius" in combined
    assert "11 hubs · 92 ports" in combined
    assert "Top: Electrify America" in combined

    # Null metadata fallback test
    at_null = AppTest.from_function(_dossier_test_script)
    at_null.session_state["_test_site"] = {
        "site_type": "candidate",
        "site_title": "Rural Corridor Site",
        "source_lat": 31.1,
        "source_lon": -98.2,
        "suitability_score": 74.0,
        "dist_miles": 9.1,
        "trans_dist_miles": 1.2,
        "nearest_charger": "Highway Stop Charger",
        "nearest_charger_network": None,
        "nearest_charger_ports": None,
        "hubs_5mi": 0,
        "ports_5mi": 0,
        "top_network_5mi": None,
        "hubs_10mi": 1,
        "ports_10mi": None,
        "top_network_10mi": None,
    }
    at_null.run()
    assert not at_null.exception
    null_blob = "\n".join(m.value for m in at_null.markdown) + "\n".join(
        c.value for c in at_null.caption
    )
    assert "Unspecified Network" in null_blob
    assert "Ports Unreported" in null_blob
    assert "Top: None" in null_blob
    assert "Top: Unspecified Network" in null_blob


def test_catchment_card_html_offline_state() -> None:
    card = dossier_mod._render_catchment_card_html(
        "5-mi Radius",
        None,
        None,
        None,
        is_offline=True,
    )
    assert "Unavailable offline" in card
    assert "PostGIS required" in card
    assert "•" not in card


def test_sidebar_state_defaults_keep_backward_compatibility() -> None:
    assert sb.MAX_MIN_PORTS_FILTER == 24
    assert "Tesla" in sb.DEFAULT_EV_NETWORK_OPTIONS
