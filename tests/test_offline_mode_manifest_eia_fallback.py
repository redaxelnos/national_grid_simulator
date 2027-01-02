"""Unit and integration tests for local offline mode, sidebar manifest UI, and EIA fallback."""

from __future__ import annotations

import io
import json
import os
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

import national_grid_simulator as ngs
from custom_sites import (
    SAMPLE_CUSTOM_SITES_CSV,
    build_buffered_bounding_polygon,
    parse_uploaded_file,
    serialize_custom_points_payload,
    validate_custom_sites,
)
from scripts import refresh_data, refresh_federal_benchmarks
from simulator import data_access, sidebar

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_FILE = str(REPO_ROOT / "national_grid_simulator.py")
DUMMY_EIA_SECRET = "DUMMY_EIA_KEY_DO_NOT_LEAK_4242"


@pytest.fixture(autouse=True)
def _clear_caches():
    st.cache_data.clear()
    st.cache_resource.clear()
    yield
    st.cache_data.clear()
    st.cache_resource.clear()


def _make_response(
    url: str,
    status_code: int,
    *,
    text: str = "",
    content: bytes | None = None,
) -> requests.Response:
    resp = requests.Response()
    resp.status_code = status_code
    resp.url = url
    resp._content = content if content is not None else text.encode("utf-8")
    resp.reason = "OK" if status_code < 400 else "Forbidden" if status_code == 403 else "Error"
    return resp


def _build_minimal_eia_861m_xlsx(rows: list[list[str]]) -> bytes:
    """Create a minimal valid .xlsx workbook in memory using Python stdlib only."""
    shared_strings: list[str] = []
    ss_index: dict[str, int] = {}

    def _ss_id(val: str) -> int:
        if val not in ss_index:
            ss_index[val] = len(shared_strings)
            shared_strings.append(val)
        return ss_index[val]

    def _col_name(idx: int) -> str:
        out = ""
        n = idx + 1
        while n > 0:
            n, rem = divmod(n - 1, 26)
            out = chr(ord("A") + rem) + out
        return out

    sheet_rows_xml: list[str] = []
    for r_idx, row in enumerate(rows, start=1):
        cells_xml: list[str] = []
        for c_idx, val in enumerate(row):
            ref = f"{_col_name(c_idx)}{r_idx}"
            try:
                float(val)
                cells_xml.append(f'<c r="{ref}"><v>{val}</v></c>')
            except ValueError:
                sid = _ss_id(val)
                cells_xml.append(f'<c r="{ref}" t="s"><v>{sid}</v></c>')
        sheet_rows_xml.append(f'<row r="{r_idx}">{"".join(cells_xml)}</row>')

    ss_items = "".join(f"<si><t>{s}</t></si>" for s in shared_strings)
    ss_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"{ss_items}</sst>"
    )
    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"<sheetData>{''.join(sheet_rows_xml)}</sheetData></worksheet>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("xl/sharedStrings.xml", ss_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)
    return buf.getvalue()


# ---------------------------------------------------------
# 1. Offline Mode App Startup & Custom CSV/GeoJSON Scoring
# ---------------------------------------------------------
def test_app_starts_in_offline_mode_without_database_url_and_renders_sample_sites() -> None:
    with (
        patch.dict(os.environ, {"DATABASE_URL": "", "EIA_API_KEY": ""}, clear=False),
        patch.object(
            ngs,
            "fetch_real_time_grid_load",
            return_value=(70.0, False, "Baseline Fallback (PJM)"),
        ),
    ):
        at = AppTest.from_file(APP_FILE, default_timeout=30)
        at.run()

    assert not at.exception, f"Unexpected app exception in offline mode: {at.exception}"
    assert not at.error, f"Unexpected st.error in offline mode: {[e.value for e in at.error]}"

    warnings_text = "\n".join(w.value for w in at.warning)
    assert "Offline Mode" in warnings_text
    assert "DATABASE_URL" in warnings_text

    # Executive KPIs show 8 bundled sample sites and explicit Unavailable offline disclosures
    metric_map = {m.label: m for m in at.metric}
    assert metric_map["Selected Candidate Sites"].value == "8"
    assert metric_map["Existing Active EV Hubs"].value == "N/A"
    assert metric_map["Existing Active EV Hubs"].delta == "Unavailable offline"
    assert metric_map["Avg Distance to Nearest Charger"].value == "N/A"
    assert metric_map["Avg Distance to Nearest Charger"].delta == "Unavailable offline"

    # Sidebar displays manifest timestamp, healthy counts, and federal benchmark periods
    sidebar_captions = "\n".join(c.value for c in at.sidebar.caption)
    sidebar_markdown = "\n".join(m.value for m in at.sidebar.markdown)
    assert "MANIFEST" in sidebar_markdown
    assert "BLS QCEW" in sidebar_captions
    assert "PPI" in sidebar_captions
    assert "EIA Rates" in sidebar_captions


def test_fetch_custom_sites_dataset_scores_csv_and_geojson_offline_without_db_pool() -> None:
    # 1. CSV upload (bundled 8-site sample)
    parsed_csv = parse_uploaded_file(
        SAMPLE_CUSTOM_SITES_CSV.encode("utf-8"),
        "sample_custom_sites.csv",
    )
    validated_csv = validate_custom_sites(
        parsed_csv,
        name_col="site_name",
        lat_col="lat",
        lon_col="lon",
    )
    points_json = serialize_custom_points_payload(validated_csv.valid_df)
    poly_json = json.dumps(
        build_buffered_bounding_polygon(validated_csv.valid_df).__geo_interface__
    )

    with (
        patch.dict(os.environ, {"DATABASE_URL": ""}, clear=False),
        patch.object(data_access, "_get_secret", return_value=None),
        patch.object(
            data_access,
            "create_connection_pool",
            side_effect=AssertionError("create_connection_pool must not be called offline"),
        ),
        patch.object(
            data_access,
            "ThreadedConnectionPool",
            side_effect=AssertionError("ThreadedConnectionPool must not be called offline"),
        ),
    ):
        df, chargers_df, trans_df, _tract_ok, trunc, trans_trunc = (
            data_access.fetch_custom_sites_dataset(points_json, poly_json)
        )

    assert len(df) == 8
    assert chargers_df.empty
    assert trans_df.empty
    assert trunc == []
    assert trans_trunc == []
    assert (df["data_mode"] == "offline").all()
    assert df["dist_miles"].isna().all()
    assert df["trans_dist_miles"].isna().all()
    assert (df["nearest_charger"] == "Unavailable offline").all()
    assert df["state_commercial_rate_usd_kwh"].notna().all()
    assert df["county_wage_ratio"].notna().all()

    # Verify enrich_candidate_sites preserves Unavailable offline labels without fabricating distances
    enriched, _, _, _, _ = data_access.enrich_candidate_sites(
        df,
        is_stress_mode=False,
        tract_table_available=False,
        load_fetcher=lambda _iso: (70.0, False, "Baseline Fallback"),
    )
    assert (enriched["dist_miles_str"] == "Unavailable offline").all()
    assert (enriched["trans_dist_miles_str"] == "Unavailable offline").all()
    assert (enriched["nearest_charger"] == "Unavailable offline").all()
    assert all("0.00 mi" not in text for text in enriched["insight"])

    # 2. GeoJSON upload with known tract_geoid verified against data/tract_eligibility.csv.gz
    geojson_payload = json.dumps(
        {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"site_name": "Autauga Plaza"},
                    "geometry": {"type": "Point", "coordinates": [-86.6441, 32.5349]},
                },
                {
                    "type": "Feature",
                    "properties": {"site_name": "Pittsburgh Hub"},
                    "geometry": {"type": "Point", "coordinates": [-79.9840, 40.4515]},
                },
            ],
        }
    ).encode("utf-8")
    parsed_geo = parse_uploaded_file(geojson_payload, "sites.geojson")
    validated_geo = validate_custom_sites(
        parsed_geo,
        name_col="site_name",
        lat_col=parsed_geo.preferred_lat_col or "geojson_lat",
        lon_col=parsed_geo.preferred_lon_col or "geojson_lon",
    )
    geo_points = json.loads(serialize_custom_points_payload(validated_geo.valid_df))
    geo_points[0]["tract_geoid"] = "01001020100"
    geo_points_json = json.dumps(geo_points)
    geo_poly_json = json.dumps(
        build_buffered_bounding_polygon(validated_geo.valid_df).__geo_interface__
    )

    with (
        patch.dict(os.environ, {"DATABASE_URL": ""}, clear=False),
        patch.object(data_access, "_get_secret", return_value=None),
    ):
        geo_df, _, _, geo_tract_ok, _, _ = data_access.fetch_custom_sites_dataset(
            geo_points_json, geo_poly_json
        )

    assert len(geo_df) == 2
    assert geo_tract_ok is True
    assert bool(geo_df.iloc[0]["is_30c_eligible"]) is True
    assert geo_df.iloc[0]["county_fips"] == "01001"
    assert np.isnan(geo_df.iloc[0]["dist_miles"])


# ---------------------------------------------------------
# 2. Sidebar Manifest Freshness UI & Malformed File Guardrails
# ---------------------------------------------------------
def test_sidebar_manifest_freshness_reads_valid_manifest_and_metadata(tmp_path: Path) -> None:
    manifest_file = tmp_path / "data_manifest.json"
    manifest_file.write_text(
        json.dumps(
            {
                "generated_at": "2027-01-01T12:00:00+00:00",
                "sources_checked": 6,
                "sources_healthy": 4,
                "datasets": [
                    {"source": "carto_basemap_tiles", "status": "ok"},
                    {"source": "eia_930_hourly_grid_load", "status": "waf_blocked"},
                    {"source": "eia_commercial_retail_electricity_rates", "status": "waf_blocked"},
                    {"source": "nlr_afdc_alt_fuel_stations_v1", "status": "ok"},
                    {"source": "federal_county_cost_benchmarks_artifact", "status": "ok"},
                    {"source": "supabase_postgis_transmission_lines", "status": "ok"},
                ],
            }
        ),
        encoding="utf-8",
    )
    meta_file = tmp_path / "federal_cost_metadata.json"
    meta_file.write_text(
        json.dumps(
            {
                "generated_at": "2027-01-01 06:36 UTC",
                "qcew_period": "2026 Q2",
                "county_count": 3115,
                "bls_ppi": {
                    "PCU335313335313": {"latest_period": "2026-11"},
                },
                "eia_state_count": 51,
                "eia_period": "2026-10",
            }
        ),
        encoding="utf-8",
    )

    fake_st = MagicMock()
    summary = sidebar.render_sidebar_manifest_freshness(
        st_mod=fake_st,
        manifest_path=manifest_file,
        metadata_path=meta_file,
    )

    assert summary["sources_healthy"] == 4
    assert summary["sources_checked"] == 6
    assert summary["sources_waf_blocked"] == 2
    assert summary["qcew_period"] == "2026 Q2"
    assert summary["ppi_period"] == "2026-11"
    assert summary["eia_period"] == "2026-10"
    assert "2027-01-01 12:00 UTC" in summary["manifest_generated_at"]
    fake_st.sidebar.markdown.assert_called()
    fake_st.sidebar.caption.assert_called()


def test_sidebar_manifest_freshness_handles_missing_and_malformed_files(tmp_path: Path) -> None:
    fake_st = MagicMock()

    missing_summary = sidebar.render_sidebar_manifest_freshness(
        st_mod=fake_st,
        manifest_path=tmp_path / "does_not_exist.json",
        metadata_path=tmp_path / "also_missing.json",
    )
    assert missing_summary["manifest_status"] == "missing"
    assert missing_summary["metadata_status"] == "missing"

    bad_manifest = tmp_path / "bad_manifest.json"
    bad_manifest.write_text("{not valid json!!!", encoding="utf-8")
    bad_meta = tmp_path / "bad_meta.json"
    bad_meta.write_text("[]", encoding="utf-8")

    malformed_summary = sidebar.render_sidebar_manifest_freshness(
        st_mod=fake_st,
        manifest_path=bad_manifest,
        metadata_path=bad_meta,
    )
    assert malformed_summary["manifest_status"] == "malformed"
    assert malformed_summary["metadata_status"] == "malformed"
    assert malformed_summary["manifest_error"] is not None


# ---------------------------------------------------------
# 3. EIA Bulk Fallback, Backoff, Snapshot Preservation & WAF
# ---------------------------------------------------------
def test_eia_403_triggers_bulk_861m_csv_fallback_without_leaking_key() -> None:
    all_states = sorted(refresh_federal_benchmarks.STATE_FIPS_TO_ABBR.values())
    csv_lines = ["Year,Month,State,Commercial Price"]
    for idx, st_abbr in enumerate(all_states):
        csv_lines.append(f"2026,11,{st_abbr},{12.5 + (idx % 5):.2f}")
    bulk_csv_body = "\n".join(csv_lines) + "\n"

    requested_urls: list[str] = []

    def _fake_get(url: str, **_kwargs) -> requests.Response:
        requested_urls.append(url)
        if "api.eia.gov" in url:
            return _make_response(url, 403, text=f"Access Denied for key {DUMMY_EIA_SECRET}")
        if url.endswith("sales_revenue.csv"):
            return _make_response(url, 200, text=bulk_csv_body)
        return _make_response(url, 404, text="Not Found")

    session = MagicMock(spec=requests.Session)
    session.get.side_effect = _fake_get

    payload = refresh_federal_benchmarks.fetch_state_commercial_rates(
        session,
        DUMMY_EIA_SECRET,
        max_attempts=2,
        backoff_base=0.0,
        sleep_fn=lambda _s: None,
    )

    assert len(payload["states"]) == len(all_states)
    assert payload["states"]["PA"]["period"] == "2026-11"
    assert "sales_revenue.csv" in payload["source"]
    assert any("api.eia.gov" in u for u in requested_urls)
    assert any("sales_revenue.csv" in u for u in requested_urls)
    assert DUMMY_EIA_SECRET not in json.dumps(payload)


def test_eia_403_triggers_bulk_861m_xlsx_fallback() -> None:
    all_states = sorted(refresh_federal_benchmarks.STATE_FIPS_TO_ABBR.values())
    xlsx_rows = [["Year", "Month", "State", "Commercial Price"]]
    for idx, st_abbr in enumerate(all_states):
        xlsx_rows.append(["2026", "12", st_abbr, f"{13.25 + (idx % 4):.2f}"])
    xlsx_bytes = _build_minimal_eia_861m_xlsx(xlsx_rows)

    def _fake_get(url: str, **_kwargs) -> requests.Response:
        if "api.eia.gov" in url or url.endswith(".csv"):
            return _make_response(url, 403, text="Akamai Access Denied")
        if url.endswith("sales_revenue.xlsx"):
            return _make_response(url, 200, content=xlsx_bytes)
        return _make_response(url, 404, text="Not Found")

    session = MagicMock(spec=requests.Session)
    session.get.side_effect = _fake_get

    payload = refresh_federal_benchmarks.fetch_state_commercial_rates(
        session,
        DUMMY_EIA_SECRET,
        max_attempts=2,
        backoff_base=0.0,
        sleep_fn=lambda _s: None,
    )

    assert len(payload["states"]) == len(all_states)
    assert payload["states"]["OH"]["period"] == "2026-12"
    assert "sales_revenue.xlsx" in payload["source"]


def test_request_with_backoff_retries_transient_503_with_bounded_backoff() -> None:
    sleeps: list[float] = []
    responses = [
        _make_response("https://example.test", 503, text="Service Unavailable"),
        _make_response("https://example.test", 503, text="Service Unavailable"),
        _make_response("https://example.test", 200, text="ok"),
    ]
    session = MagicMock(spec=requests.Session)
    session.get.side_effect = responses

    resp = refresh_federal_benchmarks._request_with_backoff(
        session,
        "https://example.test",
        max_attempts=3,
        backoff_base=0.5,
        sleep_fn=sleeps.append,
    )

    assert resp.status_code == 200
    assert session.get.call_count == 3
    assert sleeps == [0.5, 1.0]


def test_refresh_federal_benchmarks_preserves_snapshot_and_records_fallback_reason(
    tmp_path: Path,
) -> None:
    existing_snapshot = {
        "generated_at": "2026-12-15 06:00 UTC",
        "source": "https://api.eia.gov/v2/electricity/retail-sales/data/",
        "sector": "COM",
        "frequency": "monthly",
        "states": {
            "PA": {
                "state_abbr": "PA",
                "state_name": "Pennsylvania",
                "period": "2026-10",
                "price_cents_kwh": 11.45,
                "price_usd_kwh": 0.1145,
                "units": "cents per kilowatt-hour",
            }
        },
    }
    rates_path = tmp_path / "state_commercial_rates.json"
    original_text = json.dumps(existing_snapshot, indent=2) + "\n"
    rates_path.write_text(original_text, encoding="utf-8")

    fake_counties = [
        {
            "county_fips": f"{i:05d}",
            "state_abbr": "PA",
            "county_name": f"County {i}",
            "resolution_level": "county_23821",
            "qcew_period": "2026 Q2",
            "electrical_avg_weekly_wage": 1700.0,
            "national_avg_weekly_wage": 1740.0,
            "electrical_wage_ratio": 0.977,
            "electrical_establishments": 10,
            "electrical_employment": 100,
            "dod_acf": "",
        }
        for i in range(1, 2505)
    ]

    with (
        patch.object(
            refresh_federal_benchmarks,
            "build_county_cost_table",
            return_value=(fake_counties, "2026 Q2", 1740.0),
        ),
        patch.object(
            refresh_federal_benchmarks,
            "fetch_bls_ppi_series",
            return_value={"PCU335313335313": {"latest_period": "2026-11", "ratio": 1.28}},
        ),
        patch.object(
            refresh_federal_benchmarks,
            "fetch_state_commercial_rates",
            return_value={
                "generated_at": "2027-01-01 06:36 UTC",
                "source": refresh_federal_benchmarks.EIA_RETAIL_SALES_URL,
                "sector": "COM",
                "frequency": "monthly",
                "states": {},
                "warning": "EIA refresh skipped: HTTP 403 (Akamai WAF)",
            },
        ),
        patch("sys.argv", ["refresh_federal_benchmarks.py", "--data-dir", str(tmp_path)]),
    ):
        rc = refresh_federal_benchmarks.main()

    assert rc == 0
    assert rates_path.read_text(encoding="utf-8") == original_text
    meta = json.loads((tmp_path / "federal_cost_metadata.json").read_text(encoding="utf-8"))
    assert meta["eia_refresh_status"] == "fallback_preserved"
    assert meta["eia_state_count"] == 1
    assert meta["eia_period"] == "2026-10"
    assert "HTTP 403" in meta["eia_fallback_reason"]


def test_refresh_data_classifies_eia_403_as_waf_blocked_and_allows_strict_manifest_write(
    tmp_path: Path,
) -> None:
    resp_403 = _make_response(
        "https://api.eia.gov/v2/electricity/rto/region-data/data/",
        403,
        text="Access Denied",
    )
    with (
        patch.dict(os.environ, {"EIA_API_KEY": DUMMY_EIA_SECRET}, clear=False),
        patch("scripts.refresh_data.requests.get", return_value=resp_403),
    ):
        eia_930 = refresh_data.check_eia_api()
        eia_retail = refresh_data.check_eia_retail_sales_api()

    assert eia_930["status"] == "waf_blocked"
    assert eia_930["http_status"] == 403
    assert DUMMY_EIA_SECRET not in json.dumps(eia_930)

    assert eia_retail["status"] == "waf_blocked"
    assert eia_retail["http_status"] == 403
    assert DUMMY_EIA_SECRET not in json.dumps(eia_retail)

    # In --strict mode, waf_blocked on EIA must NOT block writing data_manifest.json
    # when all non-WAF sources are healthy.
    with (
        patch.object(refresh_data, "REPO_ROOT", tmp_path),
        patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": ""}, clear=False),
        patch.object(
            refresh_data,
            "check_carto_tiles",
            return_value={"source": "carto_basemap_tiles", "status": "ok", "record_count": 3},
        ),
        patch.object(refresh_data, "check_eia_api", return_value=eia_930),
        patch.object(refresh_data, "check_eia_retail_sales_api", return_value=eia_retail),
        patch.object(
            refresh_data,
            "check_afdc_api",
            return_value={
                "source": "nlr_afdc_alt_fuel_stations_v1",
                "status": "ok",
                "record_count": 1,
            },
        ),
        patch.object(
            refresh_data,
            "check_local_federal_artifacts",
            return_value={
                "source": "federal_county_cost_benchmarks_artifact",
                "status": "ok",
                "record_count": 3115,
            },
        ),
        patch.object(
            refresh_data,
            "check_postgis",
            return_value={
                "source": "supabase_postgis_transmission_lines",
                "status": "ok",
                "record_count": 1000,
            },
        ),
    ):
        rc = refresh_data.main(["--strict"])

    assert rc == 0
    manifest_path = tmp_path / "data_manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["sources_checked"] == 6
    assert manifest["sources_healthy"] == 4
    assert manifest["sources_waf_blocked"] == 2
