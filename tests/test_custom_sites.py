"""Unit and integration tests for Upload Custom Sites mode and PostGIS enrichment."""

from __future__ import annotations

import csv
import io
import json
import tomllib
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import psycopg2
import pytest
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

import national_grid_simulator as ngs
import simulator.sidebar as sb
from custom_sites import (
    ADDRESS_FORMAT_FULL_ADDRESS,
    ADDRESS_FORMAT_MULTI_COLUMN,
    AUTO_GENERATE_SITE_NAME,
    CENSUS_BATCH_BENCHMARK,
    CENSUS_BATCH_GEOCODER_URL,
    CONUS_BOUNDS,
    LOCATION_INPUT_ADDRESSES,
    LOCATION_INPUT_COORDINATES,
    MAX_CUSTOM_UPLOAD_BYTES,
    MAX_CUSTOM_UPLOAD_SITES,
    MAX_NOMINATIM_FALLBACK_ROWS,
    NOMINATIM_FALLBACK_DELAY_SECONDS,
    SAMPLE_CUSTOM_SITES_CSV,
    _split_full_address,
    build_buffered_bounding_polygon,
    build_geocoded_parsed_upload,
    compute_upload_fingerprint,
    detect_column_mapping,
    export_geocoded_sites_csv,
    export_validation_issues_csv,
    geocode_address_batch,
    parse_uploaded_file,
    serialize_custom_points_payload,
    validate_custom_sites,
)
from grid_domain import CONTROL_SELECT_REGION, CONTROL_UPLOAD_CUSTOM_SITES
from shortlist_utils import (
    DEFAULT_WEIGHTS,
    compute_suitability_scores,
    export_shortlist_csv,
    export_shortlist_geojson,
)
from tract_eligibility import build_custom_sites_query

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _clear_streamlit_caches():
    st.cache_data.clear()
    st.cache_resource.clear()
    yield
    st.cache_data.clear()
    st.cache_resource.clear()


# ---------------------------------------------------------
# 1. File Parsing & Size Guardrails
# ---------------------------------------------------------
def test_parse_sample_csv_and_detect_columns() -> None:
    parsed = parse_uploaded_file(SAMPLE_CUSTOM_SITES_CSV.encode("utf-8"), "sample_custom_sites.csv")
    assert parsed.error is None
    assert parsed.file_format == "csv"
    assert parsed.total_rows == 8
    assert parsed.row_numbers == list(range(2, 10))

    mapping = detect_column_mapping(list(parsed.df.columns))
    assert mapping == {"site_name": "site_name", "lat": "lat", "lon": "lon"}


def test_parse_csv_with_utf8_bom_and_whitespace_headers() -> None:
    csv_text = "\ufeff Location Name , Latitude , Longitude \nColumbus Plaza,39.9612,-82.9988\n"
    parsed = parse_uploaded_file(csv_text.encode("utf-8"), "sites.csv")
    assert parsed.error is None
    assert list(parsed.df.columns) == ["Location Name", "Latitude", "Longitude"]

    mapping = detect_column_mapping(list(parsed.df.columns))
    assert mapping["site_name"] == "Location Name"
    assert mapping["lat"] == "Latitude"
    assert mapping["lon"] == "Longitude"


def test_parse_rejects_oversized_file_over_10mb() -> None:
    oversized = b"a" * (MAX_CUSTOM_UPLOAD_BYTES + 1)
    parsed = parse_uploaded_file(oversized, "huge.csv")
    assert parsed.error is not None
    assert "10 MB" in parsed.error


def test_streamlit_config_enforces_max_upload_size_cap() -> None:
    config_path = REPO_ROOT / ".streamlit" / "config.toml"
    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    server_cfg = config.get("server", {})
    assert "maxUploadSize" in server_cfg
    max_upload_mb = server_cfg["maxUploadSize"]
    assert isinstance(max_upload_mb, int)
    assert 0 < max_upload_mb <= MAX_CUSTOM_UPLOAD_BYTES // (1024 * 1024)


def test_read_and_parse_uploaded_file_skips_getvalue_when_oversized() -> None:
    oversized_upload = MagicMock()
    oversized_upload.name = "huge.csv"
    oversized_upload.size = MAX_CUSTOM_UPLOAD_BYTES + 1
    oversized_upload.getvalue.side_effect = AssertionError("getvalue() must not be called")

    file_bytes, parsed = ngs._read_and_parse_uploaded_file(oversized_upload)
    assert file_bytes is None
    assert parsed.error is not None
    assert "10 MB" in parsed.error
    oversized_upload.getvalue.assert_not_called()


def test_read_and_parse_uploaded_file_handles_missing_size_and_valid_uploads() -> None:
    class _UploadWithoutSize:
        name = "sample.csv"

        def getvalue(self) -> bytes:
            return SAMPLE_CUSTOM_SITES_CSV.encode("utf-8")

    file_bytes, parsed = ngs._read_and_parse_uploaded_file(_UploadWithoutSize())
    assert file_bytes is not None
    assert parsed.error is None
    assert parsed.total_rows == 8

    valid_upload = MagicMock()
    valid_upload.name = "exact_cap.csv"
    valid_upload.size = MAX_CUSTOM_UPLOAD_BYTES
    valid_upload.getvalue.return_value = SAMPLE_CUSTOM_SITES_CSV.encode("utf-8")

    exact_bytes, exact_parsed = ngs._read_and_parse_uploaded_file(valid_upload)
    assert exact_bytes is not None
    assert exact_parsed.error is None
    valid_upload.getvalue.assert_called_once()


def test_parse_empty_and_malformed_files() -> None:
    empty_csv = parse_uploaded_file(b"   \n", "empty.csv")
    assert empty_csv.error is not None

    header_only = parse_uploaded_file(b"site_name,lat,lon\n", "header_only.csv")
    assert header_only.error is not None

    bad_json = parse_uploaded_file(b"{not valid json", "broken.geojson")
    assert bad_json.error is not None
    assert "Malformed GeoJSON" in bad_json.error

    unsupported_geojson = parse_uploaded_file(
        json.dumps({"type": "Polygon", "coordinates": []}).encode("utf-8"),
        "poly.geojson",
    )
    assert unsupported_geojson.error is not None
    assert "Unsupported GeoJSON type" in unsupported_geojson.error


def test_parse_geojson_feature_collection_single_feature_and_point() -> None:
    # FeatureCollection with valid Point (3D coord), null properties, and non-Point Polygon
    fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"title": "Columbus Hub"},
                "geometry": {"type": "Point", "coordinates": [-82.9988, 39.9612, 275.0]},
            },
            {
                "type": "Feature",
                "properties": {"title": "Bad Polygon"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[-83, 40], [-82, 40], [-82, 41], [-83, 40]]],
                },
            },
            {
                "type": "Feature",
                "properties": None,
                "geometry": {"type": "Point", "coordinates": [-81.5190, 41.0814]},
            },
        ],
    }
    parsed = parse_uploaded_file(json.dumps(fc).encode("utf-8"), "sites.geojson")
    assert parsed.error is None
    assert parsed.file_format == "geojson"
    assert parsed.total_rows == 3
    assert len(parsed.df) == 2
    assert len(parsed.pre_parse_issues) == 1
    assert parsed.pre_parse_issues[0]["row_number"] == 2
    assert "Polygon" in parsed.pre_parse_issues[0]["reason"]

    mapping = detect_column_mapping(
        list(parsed.df.columns),
        preferred_lat=parsed.preferred_lat_col,
        preferred_lon=parsed.preferred_lon_col,
    )
    assert mapping["site_name"] == "title"
    result = validate_custom_sites(parsed, mapping["site_name"], mapping["lat"], mapping["lon"])
    assert result.valid_count == 2
    assert result.skipped_count == 1
    assert list(result.valid_df["site_name"]) == ["Columbus Hub", "Custom Site 3"]

    # Standalone Point geometry
    single_point = {"type": "Point", "coordinates": [-79.9840, 40.4515]}
    parsed_pt = parse_uploaded_file(json.dumps(single_point).encode("utf-8"), "single.geojson")
    assert parsed_pt.error is None
    assert len(parsed_pt.df) == 1
    pt_map = detect_column_mapping(
        list(parsed_pt.df.columns),
        preferred_lat=parsed_pt.preferred_lat_col,
        preferred_lon=parsed_pt.preferred_lon_col,
    )
    assert pt_map["site_name"] == AUTO_GENERATE_SITE_NAME
    pt_res = validate_custom_sites(parsed_pt, pt_map["site_name"], pt_map["lat"], pt_map["lon"])
    assert pt_res.valid_count == 1
    assert pt_res.valid_df.iloc[0]["site_name"] == "Custom Site 1"


# ---------------------------------------------------------
# 2. Row Validation, Swapped Coords, CONUS Bounds & 5k Cap
# ---------------------------------------------------------
def test_validate_flags_blank_swapped_nonfinite_and_out_of_conus_while_preserving_valid() -> None:
    csv_text = "\n".join(
        [
            "location_id,latitude,lng",
            "Columbus Retail Plaza,39.9612,-82.9988",  # row 2: valid
            "Blank Lat,, -81.5190",  # row 3: missing lat
            "Swapped Coords,-82.9988,39.9612",  # row 4: swapped lat/lon
            "Outside CONUS London,51.5074,-0.1278",  # row 5: outside CONUS
            "Non Numeric,abc,-80.0",  # row 6: non-numeric
            "Infinite Coord,inf,-80.0",  # row 7: non-finite
            "Akron West Crossing,41.0814,-81.5190",  # row 8: valid
            ",40.4515,-79.9840",  # row 9: valid with blank name -> auto-named
        ]
    )
    parsed = parse_uploaded_file(csv_text.encode("utf-8"), "mixed.csv")
    mapping = detect_column_mapping(list(parsed.df.columns))
    assert mapping == {"site_name": "location_id", "lat": "latitude", "lon": "lng"}

    result = validate_custom_sites(parsed, mapping["site_name"], mapping["lat"], mapping["lon"])
    assert result.valid_count == 3
    assert result.skipped_count == 5
    assert list(result.valid_df["site_name"]) == [
        "Columbus Retail Plaza",
        "Akron West Crossing",
        "Custom Site 9",
    ]

    issues_by_row = {
        int(row["row_number"]): row["reason"] for row in result.issues_df.to_dict(orient="records")
    }
    assert set(issues_by_row.keys()) == {3, 4, 5, 6, 7}
    assert "Missing latitude" in issues_by_row[3]
    assert "swapped" in issues_by_row[4].lower()
    assert "continental U.S." in issues_by_row[5]
    assert "Non-numeric" in issues_by_row[6]
    assert "Non-numeric" in issues_by_row[7]

    # Exportable CSV error report
    report_bytes = export_validation_issues_csv(result.issues_df)
    report_df = pd.read_csv(io.BytesIO(report_bytes))
    assert len(report_df) == 5
    assert "Row Number" in report_df.columns
    assert "Validation Issue" in report_df.columns


def test_export_validation_issues_csv_neutralizes_formula_injection_and_preserves_negatives() -> (
    None
):
    issues_df = pd.DataFrame(
        [
            {
                "row_number": 2,
                "site_name": "=1+1",
                "latitude": "+2+2",
                "longitude": "@SUM(1,1)",
                "reason": "-2+3",
                "=Extra": "safe",
            },
            {
                "row_number": 3,
                "site_name": "\t=HYPERLINK(1,2)",
                "latitude": "\r=CMD()",
                "longitude": "-79.9959",
                "reason": "  =SUM(2,3)",
                "=Extra": None,
            },
            {
                "row_number": 4,
                "site_name": "Safe Site\n=SUM(3,4)",
                "latitude": "40.4406",
                "longitude": " \t-80.0",
                "reason": "Row note\r\n  +1+1",
                "=Extra": float("nan"),
            },
        ]
    )

    csv_text = export_validation_issues_csv(issues_df).decode("utf-8")
    reader = csv.DictReader(io.StringIO(csv_text))
    headers = reader.fieldnames or []
    rows = list(reader)

    assert headers == [
        "Row Number",
        "Site Name",
        "Latitude Value",
        "Longitude Value",
        "Validation Issue",
        "'=Extra",
    ]
    assert len(rows) == 3

    # Original DataFrame must remain unmutated
    assert issues_df.iloc[0]["site_name"] == "=1+1"

    assert rows[0]["Row Number"] == "2"
    assert rows[0]["Site Name"] == "'=1+1"
    assert rows[0]["Latitude Value"] == "'+2+2"
    assert rows[0]["Longitude Value"] == "'@SUM(1,1)"
    assert rows[0]["Validation Issue"] == "'-2+3"
    assert rows[0]["'=Extra"] == "safe"

    assert rows[1]["Row Number"] == "3"
    assert rows[1]["Site Name"] == "'\t=HYPERLINK(1,2)"
    assert rows[1]["Latitude Value"] == "'\r'=CMD()"
    assert rows[1]["Longitude Value"] == "-79.9959"
    assert rows[1]["Validation Issue"] == "'  =SUM(2,3)"
    assert rows[1]["'=Extra"] == ""

    assert rows[2]["Row Number"] == "4"
    assert rows[2]["Site Name"] == "Safe Site\n'=SUM(3,4)"
    assert rows[2]["Latitude Value"] == "40.4406"
    assert rows[2]["Longitude Value"] == "' \t-80.0"
    assert rows[2]["Validation Issue"] == "Row note\r\n'  +1+1"
    assert rows[2]["'=Extra"] == ""


def test_export_validation_issues_csv_end_to_end_reproduction() -> None:
    csv_input = 'site_name,latitude,longitude\n=1+1,+2+2,"@SUM(1,1)"\nSafe Site,40.4406,-79.9959\n'
    parsed = parse_uploaded_file(csv_input.encode("utf-8"), "candidate_sites.csv")
    mapping = detect_column_mapping(list(parsed.df.columns))
    validation = validate_custom_sites(
        parsed,
        name_col=mapping["site_name"],
        lat_col=mapping["lat"],
        lon_col=mapping["lon"],
    )
    exported = export_validation_issues_csv(validation.issues_df).decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(exported)))
    assert len(rows) == 1
    assert rows[0]["Site Name"] == "'=1+1"
    assert rows[0]["Latitude Value"] == "'+2+2"
    assert rows[0]["Longitude Value"] == "'@SUM(1,1)"

    assert export_validation_issues_csv(None) == b""
    assert export_validation_issues_csv(pd.DataFrame()) == b""


def test_validate_enforces_5000_site_cap() -> None:
    rows = ["site_name,lat,lon"] + [
        f"Site {i},{39.5 + (i % 100) * 0.01:.4f},{-83.5 + (i // 100) * 0.01:.4f}"
        for i in range(MAX_CUSTOM_UPLOAD_SITES + 25)
    ]
    parsed = parse_uploaded_file("\n".join(rows).encode("utf-8"), "large.csv")
    result = validate_custom_sites(parsed, "site_name", "lat", "lon")
    assert result.valid_count == MAX_CUSTOM_UPLOAD_SITES
    assert result.capped_count == 25
    assert any("5,000-site cap" in w for w in result.warnings)


def test_validate_same_lat_lon_column_warns_cleanly() -> None:
    parsed = parse_uploaded_file(SAMPLE_CUSTOM_SITES_CSV.encode("utf-8"), "sample.csv")
    result = validate_custom_sites(parsed, "site_name", "lat", "lat")
    assert result.valid_count == 0
    assert any("same column" in w.lower() for w in result.warnings)


def test_buffered_bounding_polygon_single_and_multi_point() -> None:
    single = pd.DataFrame([{"site_name": "Solo", "lat": 40.4515, "lon": -79.9840}])
    poly_single = build_buffered_bounding_polygon(single)
    assert poly_single is not None
    assert poly_single.is_valid
    assert poly_single.area > 0
    minx, miny, maxx, maxy = poly_single.bounds
    assert minx < -79.9840 < maxx
    assert miny < 40.4515 < maxy
    assert minx >= CONUS_BOUNDS[0] and maxx <= CONUS_BOUNDS[2]
    assert miny >= CONUS_BOUNDS[1] and maxy <= CONUS_BOUNDS[3]

    assert (
        build_buffered_bounding_polygon(pd.DataFrame(columns=["site_name", "lat", "lon"])) is None
    )


def test_upload_fingerprint_changes_with_content() -> None:
    fp1 = compute_upload_fingerprint(b"a,b\n1,2\n", "one.csv")
    fp2 = compute_upload_fingerprint(b"a,b\n3,4\n", "one.csv")
    assert fp1 != fp2


# ---------------------------------------------------------
# 3. PostGIS Parameterized CTE Query & SQL Injection Safety
# ---------------------------------------------------------
def test_build_custom_sites_query_contract_and_read_only_guardrails() -> None:
    sql_with_tracts = build_custom_sites_query(
        include_tracts=True,
        charger_columns={"station_name", "ports", "ev_network", "geom"},
    )
    assert "WITH uploaded_points AS" in sql_with_tracts
    assert "jsonb_to_recordset(%s::jsonb)" in sql_with_tracts
    assert "ST_SetSRID(ST_MakePoint(p.lon, p.lat), 4326)" in sql_with_tracts
    assert "LIMIT %s" in sql_with_tracts
    assert "FROM ev_chargers e_sub" in sql_with_tracts
    assert "FROM transmission_lines t_sub" in sql_with_tracts
    assert "LEFT JOIN LATERAL" in sql_with_tracts
    assert "FROM census_tracts_eligibility t_elig" in sql_with_tracts
    assert "ST_Intersects(c.geom, t_elig.geom)" in sql_with_tracts
    assert "e_sub.ports AS nearest_charger_ports" in sql_with_tracts
    assert "e_sub.ev_network AS nearest_charger_network" in sql_with_tracts

    # Must never read from or mutate fuel_stations or perform DML
    upper_sql = sql_with_tracts.upper()
    assert "FUEL_STATIONS" not in upper_sql
    for dml_kw in ("INSERT ", "UPDATE ", "DELETE ", "DROP ", "ALTER ", "TRUNCATE "):
        assert dml_kw not in upper_sql

    # Fallback without tracts table
    sql_no_tracts = build_custom_sites_query(include_tracts=False, charger_columns=set())
    assert "census_tracts_eligibility" not in sql_no_tracts
    assert "NULL::text AS tract_geoid" in sql_no_tracts


def test_serialize_custom_points_payload_handles_sql_injection_strings() -> None:
    malicious_df = pd.DataFrame(
        [
            {
                "site_name": "'; DROP TABLE fuel_stations; --",
                "lat": 39.9612,
                "lon": -82.9988,
            }
        ]
    )
    payload_str = serialize_custom_points_payload(malicious_df)
    decoded = json.loads(payload_str)
    assert len(decoded) == 1
    assert decoded[0]["site_name"] == "'; DROP TABLE fuel_stations; --"
    assert decoded[0]["lat"] == 39.9612
    assert decoded[0]["lon"] == -82.9988


# ---------------------------------------------------------
# 4. Downstream Enrichment, Shortlist Ranking & Exports
# ---------------------------------------------------------
def test_custom_sites_pipeline_integrates_with_enrichment_scoring_and_exports() -> None:
    postgis_enriched = pd.DataFrame(
        [
            {
                "site_name": "Columbus Retail Plaza",
                "source_lon": -82.9988,
                "source_lat": 39.9612,
                "nearest_charger": "Columbus Fast Charge",
                "nearest_charger_ports": 8,
                "nearest_charger_network": "Tesla",
                "target_lon": -82.9500,
                "target_lat": 39.9800,
                "dist_miles": 14.2,
                "trans_dist_miles": 1.1,
                "tract_geoid": "39049003700",
                "is_j40_dac": True,
                "j40_basis": "CEJST v1.0 DAC (Energy)",
                "is_30c_eligible": True,
                "section_30c_basis": "Low-Income Community (NMTC)",
                "dataset_vintage": "CEJST v1.0",
            },
            {
                "site_name": "Toledo Industrial Park",
                "source_lon": -83.5379,
                "source_lat": 41.6528,
                "nearest_charger": "Toledo Plaza DCFC",
                "nearest_charger_ports": 4,
                "nearest_charger_network": "Electrify America",
                "target_lon": -83.5100,
                "target_lat": 41.6600,
                "dist_miles": 3.5,
                "trans_dist_miles": 2.8,
                "tract_geoid": "39095000100",
                "is_j40_dac": False,
                "j40_basis": "Not Designated (CEJST v1.0)",
                "is_30c_eligible": False,
                "section_30c_basis": "Ineligible (Urban, Non-LIC)",
                "dataset_vintage": "CEJST v1.0",
            },
        ]
    )

    fake_load_fetcher = lambda _code: (68.4, True, "EIA-930 PJM (2026-12-29T18)")  # noqa: E731
    enriched, iso_loads, _metric_label, metric_val, tract_warnings = ngs.enrich_candidate_sites(
        df=postgis_enriched,
        is_stress_mode=False,
        j40_filter=False,
        tract_table_available=True,
        load_fetcher=fake_load_fetcher,
    )
    assert tract_warnings == []
    assert len(enriched) == 2
    assert metric_val == 2
    assert "PJM" in iso_loads

    ranked = compute_suitability_scores(enriched, DEFAULT_WEIGHTS)
    assert list(ranked["rank"]) == [1, 2]
    assert ranked.iloc[0]["site_title"] == "Columbus Retail Plaza"
    assert ranked.iloc[0]["suitability_score"] > ranked.iloc[1]["suitability_score"]

    csv_bytes = export_shortlist_csv(ranked)
    assert b"Columbus Retail Plaza" in csv_bytes
    assert b"Suitability Score (0-100)" in csv_bytes

    geojson_bytes = export_shortlist_geojson(ranked)
    fc = json.loads(geojson_bytes.decode("utf-8"))
    assert fc["type"] == "FeatureCollection"
    assert len(fc["features"]) == 2
    assert fc["features"][0]["properties"]["site_title"] == "Columbus Retail Plaza"


# ---------------------------------------------------------
# 5. End-to-End Streamlit AppTest for Upload Custom Sites
# ---------------------------------------------------------
def test_fetch_custom_sites_dataset_uses_parameterized_query_and_merges_target_hubs() -> None:
    captured_calls: list[tuple[str, tuple]] = []

    custom_rows = pd.DataFrame(
        [
            {
                "site_name": "Columbus Retail Plaza",
                "source_lon": -82.9988,
                "source_lat": 39.9612,
                "nearest_charger": "Columbus Fast Charge",
                "nearest_charger_ports": 8,
                "nearest_charger_network": "Tesla",
                "target_lon": -82.9500,
                "target_lat": 39.9800,
                "dist_miles": 14.2,
                "trans_dist_miles": 1.1,
                "tract_geoid": "39049003700",
                "is_j40_dac": True,
                "j40_basis": "CEJST v1.0 DAC",
                "is_30c_eligible": True,
                "section_30c_basis": "LIC",
                "dataset_vintage": "CEJST v1.0",
            }
        ]
    )
    nearby_chargers = pd.DataFrame(
        [
            {
                "station_name": "Nearby Regional Hub",
                "ports": 6,
                "ev_network": "EVgo",
                "lon": -83.0200,
                "lat": 39.9500,
            }
        ]
    )

    class _FakeCursor:
        def __init__(self) -> None:
            self.description: list[tuple[str]] | None = None
            self._rows: list[tuple] = []

        def __enter__(self) -> _FakeCursor:
            return self

        def __exit__(self, *args: object) -> bool:
            return False

        def execute(self, sql: str, params=None) -> None:
            if "information_schema.columns" in sql:
                self.description = [("column_name",)]
                self._rows = [("station_name",), ("ports",), ("ev_network",)]
                return
            captured_calls.append((sql, params))
            if "jsonb_to_recordset" in sql:
                self.description = [(col,) for col in custom_rows.columns]
                self._rows = [tuple(row) for row in custom_rows.itertuples(index=False, name=None)]
            else:
                self.description = [(col,) for col in nearby_chargers.columns]
                self._rows = [
                    tuple(row) for row in nearby_chargers.itertuples(index=False, name=None)
                ]

        def fetchall(self) -> list[tuple]:
            return list(self._rows)

    class _FakeConn:
        closed = 0
        autocommit = True

        def cursor(self) -> _FakeCursor:
            return _FakeCursor()

        def rollback(self) -> None:
            return None

    class _FakePool:
        maxconn = 4

        def getconn(self) -> _FakeConn:
            return _FakeConn()

        def putconn(self, conn: _FakeConn, close: bool = False) -> None:
            return None

    points_json = serialize_custom_points_payload(
        pd.DataFrame([{"site_name": "Columbus Retail Plaza", "lat": 39.9612, "lon": -82.9988}])
    )
    poly_json = json.dumps(
        build_buffered_bounding_polygon(
            pd.DataFrame([{"site_name": "Columbus Retail Plaza", "lat": 39.9612, "lon": -82.9988}])
        ).__geo_interface__
    )

    with patch.object(ngs, "get_db_pool", return_value=_FakePool()):
        df, chargers_df, trans_df, tract_ok, trunc, trans_trunc = ngs.fetch_custom_sites_dataset(
            points_json, poly_json
        )

    assert trans_df.empty
    assert trans_trunc == []
    assert tract_ok is True
    assert trunc == []
    assert len(df) == 1
    assert len(chargers_df) == 2  # nearby hub + merged nearest target charger
    custom_calls = [
        (sql, params) for sql, params in captured_calls if "jsonb_to_recordset(%s::jsonb)" in sql
    ]
    assert len(custom_calls) == 1
    first_sql, first_params = custom_calls[0]
    assert "fuel_stations" not in first_sql.lower()
    assert first_params == (points_json, MAX_CUSTOM_UPLOAD_SITES)


def test_app_selection_mode_includes_upload_custom_sites_and_shows_prompt() -> None:
    app_path = str(REPO_ROOT / "national_grid_simulator.py")
    at = AppTest.from_file(app_path, default_timeout=30)
    at.secrets["DATABASE_URL"] = "postgresql://mock"
    at.secrets["EIA_API_KEY"] = "mock"

    with (
        patch.object(
            ngs,
            "fetch_regional_dataset",
            return_value=(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), True, [], []),
        ),
        patch.object(ngs, "fetch_real_time_grid_load", return_value=(68.4, True, "EIA-930 PJM")),
    ):
        at.run()
        assert not at.exception

        mode_radio = next(r for r in at.sidebar.radio if r.label == "Selection Mode")
        assert CONTROL_UPLOAD_CUSTOM_SITES in mode_radio.options

        mode_radio.set_value(CONTROL_UPLOAD_CUSTOM_SITES).run()
        assert not at.exception
        assert any("Upload a CSV or GeoJSON file" in info.value for info in at.info)


def _make_mock_db_pool_and_conn():
    fake_cursor = MagicMock()
    fake_cursor.__enter__.return_value = fake_cursor
    fake_cursor.fetchall.return_value = [("station_name",), ("ports",), ("ev_network",)]
    fake_db_conn = MagicMock()
    fake_db_conn.__enter__.return_value = fake_db_conn
    fake_db_conn.cursor.return_value = fake_cursor

    fake_pool = MagicMock()
    fake_pool.maxconn = 4
    fake_pool.getconn.side_effect = lambda: MagicMock()
    return fake_pool, fake_db_conn


def test_fetch_iso_and_custom_datasets_rollback_on_missing_tract_table() -> None:
    st.cache_data.clear()
    sample_row = pd.DataFrame(
        [
            {
                "site_name": "Columbus Site",
                "source_lon": -82.9988,
                "source_lat": 39.9612,
                "nearest_charger": "Columbus Fast Charge",
                "nearest_charger_ports": 8,
                "nearest_charger_network": "Tesla",
                "target_lon": -82.9500,
                "target_lat": 39.9800,
                "dist_miles": 1.5,
                "trans_dist_miles": 0.9,
            }
        ]
    )
    nearby_chargers = pd.DataFrame(
        [
            {
                "station_name": "Nearby Hub",
                "ports": 4,
                "ev_network": "EVgo",
                "lon": -83.0200,
                "lat": 39.9500,
            }
        ]
    )
    poly_json = json.dumps(
        build_buffered_bounding_polygon(
            pd.DataFrame([{"site_name": "Columbus Site", "lat": 39.9612, "lon": -82.9988}])
        ).__geo_interface__
    )
    points_json = serialize_custom_points_payload(
        pd.DataFrame([{"site_name": "Columbus Site", "lat": 39.9612, "lon": -82.9988}])
    )

    # 1. fetch_iso_full_dataset falls back on missing census_tracts_eligibility and pre-resolves ISOs
    iso_pool, iso_db_conn = _make_mock_db_pool_and_conn()
    iso_sqls: list[str] = []

    def iso_fetch_df(pool, sql, params=None):
        iso_sqls.append(sql)
        if "census_tracts_eligibility" in sql:
            raise RuntimeError('relation "census_tracts_eligibility" does not exist')
        if "FROM fuel_stations" in sql:
            return sample_row.copy()
        return nearby_chargers.copy()

    with (
        patch.object(ngs, "get_db_pool", return_value=iso_pool),
        patch.object(ngs, "get_db_connection", return_value=iso_db_conn),
        patch("db_pool.fetch_dataframe", side_effect=iso_fetch_df),
    ):
        iso_df, iso_chargers, iso_tract_ok, iso_trunc = ngs.fetch_iso_full_dataset(poly_json)

    assert iso_tract_ok is False
    assert iso_trunc == []
    assert len(iso_sqls) == 3
    assert any("census_tracts_eligibility" in sql for sql in iso_sqls)
    assert any(
        "FROM fuel_stations" in sql and "census_tracts_eligibility" not in sql for sql in iso_sqls
    )
    assert {"site_iso_code", "site_iso_name"}.issubset(iso_df.columns)
    assert {"site_iso_code", "site_iso_name"}.issubset(iso_chargers.columns)

    # 2. fetch_custom_sites_dataset falls back and keeps its return schema
    custom_pool, custom_db_conn = _make_mock_db_pool_and_conn()
    custom_sqls: list[str] = []

    def custom_fetch_df(pool, sql, params=None):
        custom_sqls.append(sql)
        if "census_tracts_eligibility" in sql:
            raise RuntimeError('relation "census_tracts_eligibility" does not exist')
        if "jsonb_to_recordset" in sql:
            return sample_row.copy()
        return nearby_chargers.copy()

    with (
        patch.object(ngs, "get_db_pool", return_value=custom_pool),
        patch.object(ngs, "get_db_connection", return_value=custom_db_conn),
        patch("db_pool.fetch_dataframe", side_effect=custom_fetch_df),
    ):
        custom_df, custom_chargers, _, custom_tract_ok, custom_trunc, _ = (
            ngs.fetch_custom_sites_dataset(points_json, poly_json)
        )

    assert custom_tract_ok is False
    assert custom_trunc == []
    assert len(custom_sqls) == 3
    assert any("census_tracts_eligibility" in sql for sql in custom_sqls)
    assert any(
        "jsonb_to_recordset" in sql and "census_tracts_eligibility" not in sql
        for sql in custom_sqls
    )
    assert "site_iso_code" not in custom_df.columns
    assert "site_iso_code" not in custom_chargers.columns


def test_fetch_iso_and_custom_datasets_reconnect_retries() -> None:
    st.cache_data.clear()
    sample_row = pd.DataFrame(
        [
            {
                "site_name": "Columbus Site",
                "source_lon": -82.9988,
                "source_lat": 39.9612,
                "nearest_charger": "Columbus Fast Charge",
                "target_lon": -82.9500,
                "target_lat": 39.9800,
                "dist_miles": 1.5,
                "trans_dist_miles": 0.9,
            }
        ]
    )
    nearby_chargers = pd.DataFrame(
        [
            {
                "station_name": "Nearby Hub",
                "ports": 4,
                "ev_network": "EVgo",
                "lon": -83.02,
                "lat": 39.95,
            }
        ]
    )
    poly_json = json.dumps(
        build_buffered_bounding_polygon(
            pd.DataFrame([{"site_name": "Columbus Site", "lat": 39.9612, "lon": -82.9988}])
        ).__geo_interface__
    )
    points_json = serialize_custom_points_payload(
        pd.DataFrame([{"site_name": "Columbus Site", "lat": 39.9612, "lon": -82.9988}])
    )

    # 1. OperationalError on attempt 1 -> reset_db_connection + succeeds on attempt 2
    pool1, db_conn1 = _make_mock_db_pool_and_conn()
    iso_attempts = {"count": 0}

    def iso_flaky_fetch_df(pool, sql, params=None):
        if "FROM fuel_stations" in sql:
            iso_attempts["count"] += 1
            if iso_attempts["count"] == 1:
                raise psycopg2.OperationalError("server closed connection")
            return sample_row.copy()
        return nearby_chargers.copy()

    with (
        patch.object(ngs, "get_db_pool", return_value=pool1),
        patch.object(ngs, "get_db_connection", return_value=db_conn1),
        patch.object(ngs, "reset_db_connection") as mock_reset_iso,
        patch("db_pool.fetch_dataframe", side_effect=iso_flaky_fetch_df),
    ):
        iso_df, _, tract_ok, _ = ngs.fetch_iso_full_dataset(poly_json)

    assert len(iso_df) == 1
    assert tract_ok is True
    mock_reset_iso.assert_called_once()

    # 2. InterfaceError on attempt 1 for custom sites -> reset_db_connection + succeeds on attempt 2
    pool2, db_conn2 = _make_mock_db_pool_and_conn()
    custom_attempts = {"count": 0}

    def custom_flaky_fetch_df(pool, sql, params=None):
        if "jsonb_to_recordset" in sql:
            custom_attempts["count"] += 1
            if custom_attempts["count"] == 1:
                raise psycopg2.InterfaceError("connection already closed")
            return sample_row.copy()
        return nearby_chargers.copy()

    with (
        patch.object(ngs, "get_db_pool", return_value=pool2),
        patch.object(ngs, "get_db_connection", return_value=db_conn2),
        patch.object(ngs, "reset_db_connection") as mock_reset_custom,
        patch("db_pool.fetch_dataframe", side_effect=custom_flaky_fetch_df),
    ):
        custom_df, _, _, custom_tract_ok, _, _ = ngs.fetch_custom_sites_dataset(
            points_json, poly_json
        )

    assert len(custom_df) == 1
    assert custom_tract_ok is True
    mock_reset_custom.assert_called_once()

    # 3. Persistent OperationalError exhausts 2 attempts and re-raises
    st.cache_data.clear()
    pool3, db_conn3 = _make_mock_db_pool_and_conn()
    with (
        patch.object(ngs, "get_db_pool", return_value=pool3),
        patch.object(ngs, "get_db_connection", return_value=db_conn3),
        patch.object(ngs, "reset_db_connection") as mock_reset_fail,
        patch("db_pool.fetch_dataframe", side_effect=psycopg2.OperationalError("still down")),
        pytest.raises(psycopg2.OperationalError, match="still down"),
    ):
        ngs.fetch_iso_full_dataset(poly_json)

    assert mock_reset_fail.call_count == 2


# ---------------------------------------------------------
# 6. Session-State Upload Pipeline Caching & Deferred Issues CSV
# ---------------------------------------------------------
class _NullCtx:
    def __enter__(self) -> _NullCtx:
        return self

    def __exit__(self, *args: object) -> bool:
        return False


class _FakeSidebarStreamlit:
    """Minimal Streamlit stub for exercising simulator.sidebar.render_sidebar()."""

    def __init__(
        self,
        *,
        input_mode: str = CONTROL_UPLOAD_CUSTOM_SITES,
        uploaded_file: object | None = None,
        session_state: dict[str, object] | None = None,
        selectbox_overrides: dict[str, object] | None = None,
    ) -> None:
        self.session_state: dict[str, object] = {} if session_state is None else session_state
        self.input_mode = input_mode
        self.uploaded_file = uploaded_file
        self.selectbox_overrides = {} if selectbox_overrides is None else selectbox_overrides
        self.download_buttons: dict[str, dict[str, object]] = {}
        self.errors: list[str] = []
        self.sidebar = self

    def header(self, *args: object, **kwargs: object) -> None:
        return None

    def markdown(self, *args: object, **kwargs: object) -> None:
        return None

    def caption(self, *args: object, **kwargs: object) -> None:
        return None

    def success(self, *args: object, **kwargs: object) -> None:
        return None

    def warning(self, *args: object, **kwargs: object) -> None:
        return None

    def error(self, message: str, *args: object, **kwargs: object) -> None:
        self.errors.append(str(message))

    def dataframe(self, *args: object, **kwargs: object) -> None:
        return None

    def expander(self, *args: object, **kwargs: object) -> _NullCtx:
        return _NullCtx()

    def columns(self, spec: object, **kwargs: object) -> list[_NullCtx]:
        count = spec if isinstance(spec, int) else len(spec)  # type: ignore[arg-type]
        return [_NullCtx() for _ in range(count)]

    def radio(self, label: str, options: list[object], index: int = 0, **kwargs: object) -> object:
        if label == "Selection Mode":
            return self.input_mode
        return options[index]

    def selectbox(
        self, label: str, options: list[object], index: int = 0, **kwargs: object
    ) -> object:
        if label in self.selectbox_overrides:
            return self.selectbox_overrides[label]
        return options[index]

    def checkbox(self, label: str, value: bool = False, **kwargs: object) -> bool:
        return value

    def slider(
        self,
        label: str,
        min_value: float = 0,
        max_value: float = 100,
        value: float = 0,
        **kwargs: object,
    ) -> float:
        return value

    def file_uploader(self, *args: object, **kwargs: object) -> object | None:
        return self.uploaded_file

    def download_button(
        self,
        label: str,
        data: object,
        file_name: str | None = None,
        mime: str | None = None,
        **kwargs: object,
    ) -> bool:
        key = str(kwargs.get("key", label))
        self.download_buttons[key] = {
            "label": label,
            "data": data,
            "file_name": file_name,
            "mime": mime,
            "on_click": kwargs.get("on_click"),
        }
        return False


class _StubUploadedFile:
    def __init__(
        self,
        payload: bytes,
        name: str = "sites.csv",
        *,
        file_id: str | None = "upload-1",
        size: int | None = None,
    ) -> None:
        self._payload = payload
        self.name = name
        if file_id is not None:
            self.file_id = file_id
        self.size = len(payload) if size is None else size
        self.getvalue_calls = 0

    def getvalue(self) -> bytes:
        self.getvalue_calls += 1
        return self._payload


def test_sidebar_upload_pipeline_caches_across_reruns_and_recomputes_on_mapping_change() -> None:
    csv_bytes = (
        b"site_name,alt_name,lat,lon\n"
        b"Columbus Plaza,Alt Columbus,39.9612,-82.9988\n"
        b"Bad Row,Alt Bad,not_a_number,-82.5\n"
    )
    upload = _StubUploadedFile(csv_bytes, name="sites.csv", file_id="file-abc")
    session_state: dict[str, object] = {}

    with (
        patch.object(sb, "parse_uploaded_file", wraps=parse_uploaded_file) as mock_parse,
        patch.object(sb, "compute_upload_fingerprint", wraps=compute_upload_fingerprint) as mock_fp,
        patch.object(sb, "detect_column_mapping", wraps=detect_column_mapping) as mock_detect,
        patch.object(sb, "validate_custom_sites", wraps=validate_custom_sites) as mock_validate,
        patch.object(
            sb, "build_buffered_bounding_polygon", wraps=build_buffered_bounding_polygon
        ) as mock_poly,
        patch.object(
            sb, "serialize_custom_points_payload", wraps=serialize_custom_points_payload
        ) as mock_serialize,
        patch.object(
            sb, "export_validation_issues_csv", wraps=export_validation_issues_csv
        ) as mock_export_issues,
    ):
        st1 = _FakeSidebarStreamlit(uploaded_file=upload, session_state=session_state)
        state1 = sb.render_sidebar(st_mod=st1)

        # Second rerun with the exact same upload and column mapping hits both caches
        st2 = _FakeSidebarStreamlit(uploaded_file=upload, session_state=session_state)
        state2 = sb.render_sidebar(st_mod=st2)

        assert upload.getvalue_calls == 1
        assert mock_fp.call_count == 1
        assert mock_parse.call_count == 1
        assert mock_detect.call_count == 1
        assert mock_validate.call_count == 1
        assert mock_poly.call_count == 1
        assert mock_serialize.call_count == 1
        assert mock_export_issues.call_count == 0
        assert state2.custom_points_json == state1.custom_points_json
        assert state2.custom_validation_result is state1.custom_validation_result
        assert state2.active_polygon == state1.active_polygon

        # Changing the Site Name column mapping reuses parse cache but recomputes validation
        st3 = _FakeSidebarStreamlit(
            uploaded_file=upload,
            session_state=session_state,
            selectbox_overrides={"Site Name Column": "alt_name"},
        )
        state3 = sb.render_sidebar(st_mod=st3)

        assert upload.getvalue_calls == 1
        assert mock_fp.call_count == 1
        assert mock_parse.call_count == 1
        assert mock_detect.call_count == 1
        assert mock_validate.call_count == 2
        assert mock_poly.call_count == 2
        assert mock_serialize.call_count == 2
        assert mock_export_issues.call_count == 0
        assert state3.custom_points_json is not None
        assert "Alt Columbus" in state3.custom_points_json

        # Deferred download button callable runs export_validation_issues_csv only on click
        issue_btn_keys = [
            k for k in st3.download_buttons if k.startswith("download_custom_issues_")
        ]
        assert len(issue_btn_keys) == 1
        issue_btn = st3.download_buttons[issue_btn_keys[0]]
        assert issue_btn["on_click"] == "ignore"
        assert callable(issue_btn["data"])
        assert mock_export_issues.call_count == 0

        exported_csv = issue_btn["data"]()
        assert mock_export_issues.call_count == 1
        assert isinstance(exported_csv, bytes)
        assert b"Bad Row" in exported_csv or b"Alt Bad" in exported_csv


def test_sidebar_upload_cache_fallback_without_file_id() -> None:
    csv_bytes = SAMPLE_CUSTOM_SITES_CSV.encode("utf-8")
    upload = _StubUploadedFile(csv_bytes, name="no_id.csv", file_id=None)
    session_state: dict[str, object] = {}

    with (
        patch.object(sb, "parse_uploaded_file", wraps=parse_uploaded_file) as mock_parse,
        patch.object(sb, "validate_custom_sites", wraps=validate_custom_sites) as mock_validate,
        patch.object(
            sb, "serialize_custom_points_payload", wraps=serialize_custom_points_payload
        ) as mock_serialize,
    ):
        st1 = _FakeSidebarStreamlit(uploaded_file=upload, session_state=session_state)
        state1 = sb.render_sidebar(st_mod=st1)

        st2 = _FakeSidebarStreamlit(uploaded_file=upload, session_state=session_state)
        state2 = sb.render_sidebar(st_mod=st2)

    assert mock_parse.call_count == 1
    assert mock_validate.call_count == 1
    assert mock_serialize.call_count == 1
    assert state2.custom_points_json == state1.custom_points_json


def test_sidebar_upload_caches_clear_on_removal_mode_switch_and_error() -> None:
    valid_upload = _StubUploadedFile(
        SAMPLE_CUSTOM_SITES_CSV.encode("utf-8"), name="valid.csv", file_id="valid-1"
    )
    session_state: dict[str, object] = {}

    # Populate both caches
    sb.render_sidebar(
        st_mod=_FakeSidebarStreamlit(uploaded_file=valid_upload, session_state=session_state)
    )
    assert sb.CUSTOM_UPLOAD_PARSE_CACHE_KEY in session_state
    assert sb.CUSTOM_UPLOAD_VALIDATION_CACHE_KEY in session_state

    # 1. Clearing the upload releases both cache entries
    sb.render_sidebar(st_mod=_FakeSidebarStreamlit(uploaded_file=None, session_state=session_state))
    assert sb.CUSTOM_UPLOAD_PARSE_CACHE_KEY not in session_state
    assert sb.CUSTOM_UPLOAD_VALIDATION_CACHE_KEY not in session_state

    # 2. Switching away from Upload Custom Sites mode releases both cache entries
    sb.render_sidebar(
        st_mod=_FakeSidebarStreamlit(uploaded_file=valid_upload, session_state=session_state)
    )
    assert sb.CUSTOM_UPLOAD_PARSE_CACHE_KEY in session_state
    assert sb.CUSTOM_UPLOAD_VALIDATION_CACHE_KEY in session_state

    sb.render_sidebar(
        st_mod=_FakeSidebarStreamlit(
            input_mode=CONTROL_SELECT_REGION, uploaded_file=None, session_state=session_state
        )
    )
    assert sb.CUSTOM_UPLOAD_PARSE_CACHE_KEY not in session_state
    assert sb.CUSTOM_UPLOAD_VALIDATION_CACHE_KEY not in session_state

    # 3. Replacing a valid upload with an oversized or malformed upload clears stale caches
    sb.render_sidebar(
        st_mod=_FakeSidebarStreamlit(uploaded_file=valid_upload, session_state=session_state)
    )
    oversized = _StubUploadedFile(
        b"", name="huge.csv", file_id="huge-1", size=MAX_CUSTOM_UPLOAD_BYTES + 1
    )
    st_err = _FakeSidebarStreamlit(uploaded_file=oversized, session_state=session_state)
    err_state = sb.render_sidebar(st_mod=st_err)
    assert oversized.getvalue_calls == 0
    assert err_state.custom_points_json is None
    assert err_state.custom_validation_result is None
    assert st_err.errors
    assert sb.CUSTOM_UPLOAD_PARSE_CACHE_KEY not in session_state
    assert sb.CUSTOM_UPLOAD_VALIDATION_CACHE_KEY not in session_state

    # Same check for malformed file content
    sb.render_sidebar(
        st_mod=_FakeSidebarStreamlit(uploaded_file=valid_upload, session_state=session_state)
    )
    malformed = _StubUploadedFile(b"{broken json", name="broken.geojson", file_id="bad-1")
    st_bad = _FakeSidebarStreamlit(uploaded_file=malformed, session_state=session_state)
    bad_state = sb.render_sidebar(st_mod=st_bad)
    assert bad_state.custom_points_json is None
    assert bad_state.custom_validation_result is None
    assert st_bad.errors
    assert sb.CUSTOM_UPLOAD_PARSE_CACHE_KEY not in session_state
    assert sb.CUSTOM_UPLOAD_VALIDATION_CACHE_KEY not in session_state
    assert sb.CUSTOM_UPLOAD_GEOCODE_CACHE_KEY not in session_state


# ---------------------------------------------------------
# 7. Address Header Detection, Census Batch Geocoding & Nominatim Fallback
# ---------------------------------------------------------
def test_detect_column_mapping_recognizes_multi_column_and_single_line_addresses() -> None:
    multi = detect_column_mapping(["site_name", "address", "city", "state", "zip"])
    assert multi["site_name"] == "site_name"
    assert multi["street"] == "address"
    assert multi["city"] == "city"
    assert multi["state"] == "state"
    assert multi["zip"] == "zip"
    assert multi["input_mode"] == LOCATION_INPUT_ADDRESSES
    assert multi["address_format"] == ADDRESS_FORMAT_MULTI_COLUMN

    retail = detect_column_mapping(["store_name", "street_addr", "city", "state", "zip_code"])
    assert retail["site_name"] == "store_name"
    assert retail["street"] == "street_addr"
    assert retail["zip"] == "zip_code"
    assert retail["input_mode"] == LOCATION_INPUT_ADDRESSES

    single = detect_column_mapping(["site_name", "full_address"])
    assert single["site_name"] == "site_name"
    assert single["full_address"] == "full_address"
    assert single["input_mode"] == LOCATION_INPUT_ADDRESSES
    assert single["address_format"] == ADDRESS_FORMAT_FULL_ADDRESS

    # When explicit lat/lon columns are also present, default to Coordinates mode
    mixed = detect_column_mapping(["site_name", "lat", "lon", "address", "city", "state", "zip"])
    assert mixed["input_mode"] == LOCATION_INPUT_COORDINATES
    assert mixed["lat"] == "lat"
    assert mixed["lon"] == "lon"

    # Coordinate-only CSV with include_address=True stays in Coordinates mode
    coords_only = detect_column_mapping(["site_name", "lat", "lon"], include_address=True)
    assert coords_only["input_mode"] == LOCATION_INPUT_COORDINATES


def test_split_full_address_parses_single_line_us_addresses() -> None:
    assert _split_full_address("100 E Broad St, Columbus, OH 43215") == (
        "100 E Broad St",
        "Columbus",
        "OH",
        "43215",
    )
    assert _split_full_address("100 E Broad St, Columbus, OH, 43215, USA") == (
        "100 E Broad St",
        "Columbus",
        "OH",
        "43215",
    )
    assert _split_full_address("100 E Broad St, 43215") == (
        "100 E Broad St",
        "",
        "",
        "43215",
    )
    assert _split_full_address("") == ("", "", "", "")


def test_geocode_address_batch_chunks_requests_and_validates_conus_bounds() -> None:
    csv_text = "\n".join(
        [
            "site_name,address,city,state,zip",
            "Columbus Store,100 E Broad St,Columbus,OH,43215",  # row 2: Match (CONUS)
            "Honolulu Store,1000 Bishop St,Honolulu,HI,96813",  # row 3: Match (outside CONUS)
            "New Parcel,4100 Creek Rd,Dayton,OH,45402",  # row 4: No_Match
            "Ambiguous Site,892 Maumee Ave,Toledo,OH,43609",  # row 5: Tie
            "Blank Addr,,Akron,OH,44308",  # row 6: Blank street
        ]
    )
    parsed = parse_uploaded_file(csv_text.encode("utf-8"), "retail.csv")
    posted_chunks: list[dict[str, object]] = []
    progress_updates: list[tuple[int, int, str]] = []

    def fake_post(url: str, *, data=None, files=None, headers=None, timeout=None):
        assert url == CENSUS_BATCH_GEOCODER_URL
        assert data == {"benchmark": CENSUS_BATCH_BENCHMARK}
        _fname, payload_bytes, _mime = files["addressFile"]
        lines = payload_bytes.decode("utf-8").strip().splitlines()
        posted_chunks.append({"count": len(lines), "lines": lines})

        resp = MagicMock()
        resp.raise_for_status.return_value = None
        if len(posted_chunks) == 1:
            resp.text = (
                '"2","100 E Broad St, Columbus, OH, 43215","Match","Exact",'
                '"100 E BROAD ST, COLUMBUS, OH, 43215","-82.9988,39.9612","123","L"\n'
                '"3","1000 Bishop St, Honolulu, HI, 96813","Match","Exact",'
                '"1000 BISHOP ST, HONOLULU, HI, 96813","-157.8583,21.3069","456","R"\n'
            )
        else:
            resp.text = (
                '"4","4100 Creek Rd, Dayton, OH, 45402","No_Match"\n'
                '"5","892 Maumee Ave, Toledo, OH, 43609","Tie"\n'
            )
        return resp

    geo = geocode_address_batch(
        parsed,
        street_col="address",
        city_col="city",
        state_col="state",
        zip_col="zip",
        chunk_size=2,
        http_post=fake_post,
        progress_callback=lambda c, t, m: progress_updates.append((c, t, m)),
    )

    # Blank row 6 is excluded before sending; 4 non-blank rows split into 2 chunks of 2
    assert len(posted_chunks) == 2
    assert [c["count"] for c in posted_chunks] == [2, 2]
    assert geo.matched_count == 2
    assert geo.census_matched_count == 2
    assert geo.nominatim_matched_count == 0
    assert geo.unmatched_count == 3
    assert geo.chunk_errors == []
    assert len(progress_updates) >= 3

    geocoded_parsed = build_geocoded_parsed_upload(parsed, geo, name_col="site_name")
    val = validate_custom_sites(
        geocoded_parsed,
        name_col="site_name",
        lat_col="_geocoded_lat",
        lon_col="_geocoded_lon",
        address_col="_submitted_address",
    )
    assert val.valid_count == 1
    assert val.skipped_count == 4
    assert list(val.valid_df["site_name"]) == ["Columbus Store"]
    assert "address" in val.issues_df.columns

    issues_by_row = {int(r["row_number"]): r for r in val.issues_df.to_dict(orient="records")}
    assert set(issues_by_row.keys()) == {3, 4, 5, 6}
    assert "continental U.S." in issues_by_row[3]["reason"]
    assert "1000 Bishop St" in issues_by_row[3]["address"]
    assert "No_Match" in issues_by_row[4]["reason"]
    assert "4100 Creek Rd" in issues_by_row[4]["address"]
    assert "tie" in issues_by_row[5]["reason"].lower()
    assert "Missing street address" in issues_by_row[6]["reason"]


def test_geocode_address_batch_preserves_matched_chunks_on_chunk_timeout() -> None:
    csv_text = "\n".join(
        [
            "site_name,address,city,state,zip",
            "Site A,100 E Broad St,Columbus,OH,43215",
            "Site B,200 N High St,Columbus,OH,43215",
            "Site C,300 S Main St,Akron,OH,44308",
            "Site D,400 W Market St,Akron,OH,44308",
        ]
    )
    parsed = parse_uploaded_file(csv_text.encode("utf-8"), "partial.csv")
    calls = {"n": 0}

    def flaky_post(url: str, *, data=None, files=None, headers=None, timeout=None):
        calls["n"] += 1
        if calls["n"] == 1:
            resp = MagicMock()
            resp.raise_for_status.return_value = None
            resp.text = (
                '"2","100 E Broad St, Columbus, OH, 43215","Match","Exact",'
                '"100 E BROAD ST, COLUMBUS, OH, 43215","-82.9988,39.9612","1","L"\n'
                '"3","200 N High St, Columbus, OH, 43215","Match","Exact",'
                '"200 N HIGH ST, COLUMBUS, OH, 43215","-83.0010,39.9650","2","R"\n'
            )
            return resp
        raise requests.Timeout("Census API timed out")

    geo = geocode_address_batch(
        parsed,
        street_col="address",
        city_col="city",
        state_col="state",
        zip_col="zip",
        chunk_size=2,
        http_post=flaky_post,
    )

    assert geo.matched_count == 2
    assert geo.unmatched_count == 2
    assert len(geo.chunk_errors) == 1
    assert "chunk 2/2" in geo.chunk_errors[0]
    assert "Previously matched chunks were preserved" in geo.chunk_errors[0]


def test_geocode_address_batch_nominatim_fallback_caps_at_25_and_rate_limits() -> None:
    rows = ["site_name,full_address"] + [
        f"Rural Site {i},{100 + i} County Rd,Dayton,OH 45402" for i in range(30)
    ]
    parsed = parse_uploaded_file("\n".join(rows).encode("utf-8"), "rural.csv")

    def census_no_match(url: str, *, data=None, files=None, headers=None, timeout=None):
        _fname, payload_bytes, _mime = files["addressFile"]
        out_lines = []
        for line in payload_bytes.decode("utf-8").strip().splitlines():
            rec_id = line.split(",")[0]
            out_lines.append(f'"{rec_id}","addr","No_Match"')
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.text = "\n".join(out_lines) + "\n"
        return resp

    nominatim_calls: list[str] = []
    sleeps: list[float] = []

    def fake_nominatim(query: str) -> dict[str, object] | None:
        nominatim_calls.append(query)
        if len(nominatim_calls) <= 10:
            return {"lat": 39.7589, "lon": -84.1916, "label": f"Matched: {query}", "zoom": 14}
        return None

    geo = geocode_address_batch(
        parsed,
        address_format=ADDRESS_FORMAT_FULL_ADDRESS,
        full_address_col="full_address",
        use_nominatim_fallback=True,
        nominatim_geocoder=fake_nominatim,
        http_post=census_no_match,
        sleep_fn=sleeps.append,
    )

    assert len(nominatim_calls) == MAX_NOMINATIM_FALLBACK_ROWS
    assert len(sleeps) == MAX_NOMINATIM_FALLBACK_ROWS - 1
    assert all(s == NOMINATIM_FALLBACK_DELAY_SECONDS for s in sleeps)
    assert geo.census_matched_count == 0
    assert geo.nominatim_matched_count == 10
    assert geo.matched_count == 10
    assert geo.unmatched_count == 20
    assert any("capped at 25 rows" in w and "5 additional" in w for w in geo.warnings)


def test_export_geocoded_sites_and_issues_csv_include_address_and_sanitize() -> None:
    csv_text = "\n".join(
        [
            "site_name,address,city,state,zip",
            "=EV Hub,100 E Broad St,Columbus,OH,43215",
            "Bad Site,+4100 Creek Rd,Dayton,OH,45402",
        ]
    )
    parsed = parse_uploaded_file(csv_text.encode("utf-8"), "export_test.csv")

    def fake_post(url: str, *, data=None, files=None, headers=None, timeout=None):
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.text = (
            '"2","100 E Broad St, Columbus, OH, 43215","Match","Exact",'
            '"100 E BROAD ST, COLUMBUS, OH, 43215","-82.9988,39.9612","1","L"\n'
            '"3","+4100 Creek Rd, Dayton, OH, 45402","No_Match"\n'
        )
        return resp

    geo = geocode_address_batch(
        parsed,
        street_col="address",
        city_col="city",
        state_col="state",
        zip_col="zip",
        http_post=fake_post,
    )
    geocoded_parsed = build_geocoded_parsed_upload(parsed, geo, name_col="site_name")
    val = validate_custom_sites(
        geocoded_parsed,
        name_col="site_name",
        lat_col="_geocoded_lat",
        lon_col="_geocoded_lon",
        address_col="_submitted_address",
    )

    issues_csv = export_validation_issues_csv(val.issues_df).decode("utf-8")
    issue_rows = list(csv.DictReader(io.StringIO(issues_csv)))
    assert len(issue_rows) == 1
    assert issue_rows[0]["Submitted Address"].startswith("'+4100 Creek Rd")
    assert "No_Match" in issue_rows[0]["Validation Issue"]

    geocoded_csv_bytes = export_geocoded_sites_csv(val.valid_df, geo)
    geo_rows = list(csv.DictReader(io.StringIO(geocoded_csv_bytes.decode("utf-8"))))
    assert len(geo_rows) == 1
    assert geo_rows[0]["site_name"] == "'=EV Hub"
    assert geo_rows[0]["lat"] == "39.9612"
    assert geo_rows[0]["lon"] == "-82.9988"
    assert geo_rows[0]["geocode_source"] == "Census"

    # Re-uploading the exported geocoded CSV auto-detects Coordinates mode
    re_parsed = parse_uploaded_file(geocoded_csv_bytes, "export_test_geocoded.csv")
    re_mapping = detect_column_mapping(list(re_parsed.df.columns), include_address=True)
    assert re_mapping["input_mode"] == LOCATION_INPUT_COORDINATES
    assert re_mapping["lat"] == "lat"
    assert re_mapping["lon"] == "lon"


class _FakeAddressSidebarStreamlit(_FakeSidebarStreamlit):
    """Extended Streamlit stub supporting buttons, progress bars, radio, and checkbox overrides."""

    def __init__(
        self,
        *,
        clicked_buttons: set[str] | None = None,
        checkbox_overrides: dict[str, bool] | None = None,
        radio_overrides: dict[str, object] | None = None,
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.clicked_buttons = set() if clicked_buttons is None else set(clicked_buttons)
        self.checkbox_overrides = {} if checkbox_overrides is None else checkbox_overrides
        self.radio_overrides = {} if radio_overrides is None else radio_overrides
        self.infos: list[str] = []
        self.successes: list[str] = []
        self.warnings: list[str] = []
        self.progress_calls: list[tuple[int, str]] = []
        self.radio_defaults: dict[str, object] = {}

    def info(self, message: str, *args: object, **kwargs: object) -> None:
        self.infos.append(str(message))

    def success(self, message: str, *args: object, **kwargs: object) -> None:
        self.successes.append(str(message))

    def warning(self, message: str, *args: object, **kwargs: object) -> None:
        self.warnings.append(str(message))

    def segmented_control(
        self, label: str, options: list[object], default: object = None, **kwargs: object
    ) -> object:
        self.radio_defaults[label] = default if default in options else options[0]
        if label in self.radio_overrides:
            return self.radio_overrides[label]
        return self.radio_defaults[label]

    def radio(self, label: str, options: list[object], index: int = 0, **kwargs: object) -> object:
        self.radio_defaults[label] = options[index]
        if label == "Selection Mode":
            return self.input_mode
        if label in self.radio_overrides:
            return self.radio_overrides[label]
        return options[index]

    def checkbox(self, label: str, value: bool = False, **kwargs: object) -> bool:
        if label in self.checkbox_overrides:
            return self.checkbox_overrides[label]
        return value

    def button(self, label: str, *args: object, **kwargs: object) -> bool:
        return label in self.clicked_buttons

    def progress(self, value: int, text: str = "") -> _FakeAddressSidebarStreamlit:
        self.progress_calls.append((value, text))
        return self

    def empty(self) -> None:
        return None


def test_sidebar_address_upload_auto_selects_mode_geocodes_caches_and_exports() -> None:
    addr_csv = (
        b"site_name,address,city,state,zip\n"
        b"Columbus Retail,100 E Broad St,Columbus,OH,43215\n"
        b"Dayton Parcel B,4100 Creek Rd,Dayton,OH,45402\n"
    )
    upload = _StubUploadedFile(addr_csv, name="ohio_retail.csv", file_id="addr-1")
    session_state: dict[str, object] = {}

    def fake_census_post(url: str, *, data=None, files=None, headers=None, timeout=None):
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.text = (
            '"2","100 E Broad St, Columbus, OH, 43215","Match","Exact",'
            '"100 E BROAD ST, COLUMBUS, OH, 43215","-82.9988,39.9612","1","L"\n'
            '"3","4100 Creek Rd, Dayton, OH, 45402","No_Match"\n'
        )
        return resp

    with patch("custom_sites.requests.post", side_effect=fake_census_post) as mock_post:
        # 1. Initial upload auto-selects Street Addresses and does not call Census until button click
        st1 = _FakeAddressSidebarStreamlit(uploaded_file=upload, session_state=session_state)
        state1 = sb.render_sidebar(st_mod=st1)
        assert st1.radio_defaults["Location Input"] == LOCATION_INPUT_ADDRESSES
        assert state1.custom_points_json is None
        assert state1.custom_validation_result is None
        assert mock_post.call_count == 0
        assert any("Geocode Sites" in msg for msg in st1.infos)

        # 2. Clicking Geocode Sites runs batch geocoding, updates progress, and caches result
        st2 = _FakeAddressSidebarStreamlit(
            uploaded_file=upload,
            session_state=session_state,
            clicked_buttons={"Geocode Sites"},
        )
        state2 = sb.render_sidebar(st_mod=st2)
        assert mock_post.call_count == 1
        assert len(st2.progress_calls) >= 2
        assert sb.CUSTOM_UPLOAD_GEOCODE_CACHE_KEY in session_state
        assert state2.custom_validation_result is not None
        assert state2.custom_validation_result.valid_count == 1
        assert state2.custom_validation_result.skipped_count == 1
        assert state2.active_polygon is not None
        assert state2.custom_points_json is not None
        assert "Columbus Retail" in state2.custom_points_json
        assert any("1 valid sites ready" in msg for msg in st2.successes)

        # Download Geocoded Sites (CSV) and Download Validation Report (CSV) both present
        geo_dl_keys = [k for k in st2.download_buttons if k.startswith("download_geocoded_sites_")]
        issue_dl_keys = [k for k in st2.download_buttons if k.startswith("download_custom_issues_")]
        assert len(geo_dl_keys) == 1
        assert len(issue_dl_keys) == 1
        geo_bytes = st2.download_buttons[geo_dl_keys[0]]["data"]()
        issue_bytes = st2.download_buttons[issue_dl_keys[0]]["data"]()
        assert b"Columbus Retail" in geo_bytes and b"39.9612" in geo_bytes
        assert b"4100 Creek Rd" in issue_bytes and b"Submitted Address" in issue_bytes

        # 3. Subsequent rerun hits geocode cache without calling Census API again
        st3 = _FakeAddressSidebarStreamlit(uploaded_file=upload, session_state=session_state)
        state3 = sb.render_sidebar(st_mod=st3)
        assert mock_post.call_count == 1
        assert state3.custom_points_json == state2.custom_points_json

        # 4. Clearing upload removes geocode cache
        st4 = _FakeAddressSidebarStreamlit(uploaded_file=None, session_state=session_state)
        sb.render_sidebar(st_mod=st4)
        assert sb.CUSTOM_UPLOAD_GEOCODE_CACHE_KEY not in session_state


def test_sidebar_geojson_keeps_coordinates_mode_and_skips_geocoding() -> None:
    fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"site_name": "Columbus Hub", "address": "100 E Broad St"},
                "geometry": {"type": "Point", "coordinates": [-82.9988, 39.9612]},
            }
        ],
    }
    upload = _StubUploadedFile(
        json.dumps(fc).encode("utf-8"), name="sites.geojson", file_id="geo-1"
    )
    session_state: dict[str, object] = {}

    with patch("custom_sites.requests.post") as mock_post:
        st_geo = _FakeAddressSidebarStreamlit(uploaded_file=upload, session_state=session_state)
        state = sb.render_sidebar(st_mod=st_geo)

    assert st_geo.radio_defaults["Location Input"] == LOCATION_INPUT_COORDINATES
    assert mock_post.call_count == 0
    assert state.custom_validation_result is not None
    assert state.custom_validation_result.valid_count == 1
