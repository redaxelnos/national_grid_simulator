import json
import os
from unittest.mock import patch

import psycopg2
import pytest
import requests
from requests.adapters import HTTPAdapter

from scripts import refresh_data

DUMMY_EIA_SECRET = "DUMMY_EIA_SECRET_MARKER_98765"
DUMMY_DB_PASSWORD = "DUMMY_DB_PASSWORD_54321"
DUMMY_DB_URL = f"postgresql://grid_admin:{DUMMY_DB_PASSWORD}@db.internal.example:5432/grid_prod?sslmode=require"


def _make_response(url: str, status_code: int, body: bytes = b"{}") -> requests.Response:
    resp = requests.Response()
    resp.status_code = status_code
    resp.url = url
    resp._content = body
    resp.reason = "OK" if status_code < 400 else "Internal Server Error"
    return resp


def _fake_send_http_500_for_eia(self, request, **kwargs):
    if "api.eia.gov" in request.url:
        return _make_response(request.url, 500, b'{"error": "server error"}')
    return _make_response(request.url, 200, b"")


def test_check_eia_api_http_500_does_not_leak_api_key_or_query():
    with (
        patch.dict(os.environ, {"EIA_API_KEY": DUMMY_EIA_SECRET}, clear=False),
        patch.object(HTTPAdapter, "send", _fake_send_http_500_for_eia),
    ):
        entry = refresh_data.check_eia_api()

    assert entry["status"] == "error"
    assert entry["http_status"] == 500
    assert entry["error"] == "EIA-930 API returned HTTP 500"
    serialized = json.dumps(entry)
    assert DUMMY_EIA_SECRET not in serialized
    assert "api_key=" not in serialized


@pytest.mark.parametrize(
    ("exc", "expected_error"),
    [
        (
            requests.HTTPError(
                f"502 Bad Gateway for url: https://api.eia.gov/v2/?api_key={DUMMY_EIA_SECRET}",
                response=None,
            ),
            "EIA-930 request failed (HTTPError)",
        ),
        (
            requests.Timeout(
                f"Timed out fetching https://api.eia.gov/v2/?api_key={DUMMY_EIA_SECRET}"
            ),
            "EIA-930 request failed (Timeout)",
        ),
        (
            requests.ConnectionError(
                f"Connection failed for https://api.eia.gov/v2/?api_key={DUMMY_EIA_SECRET}"
            ),
            "EIA-930 request failed (ConnectionError)",
        ),
    ],
)
def test_check_eia_api_request_exceptions_use_fixed_summary(exc, expected_error):
    with (
        patch.dict(os.environ, {"EIA_API_KEY": DUMMY_EIA_SECRET}, clear=False),
        patch("scripts.refresh_data.requests.get", side_effect=exc),
    ):
        entry = refresh_data.check_eia_api()

    assert entry["status"] == "error"
    assert entry["error"] == expected_error
    serialized = json.dumps(entry)
    assert DUMMY_EIA_SECRET not in serialized
    assert "api_key=" not in serialized


@pytest.mark.parametrize(
    ("exc", "expected_error"),
    [
        (
            psycopg2.OperationalError(
                f'connection to server at "db.internal.example" (10.0.0.5), port 5432 failed: '
                f"password authentication failed for user grid_admin ({DUMMY_DB_URL})"
            ),
            "PostGIS check failed (OperationalError)",
        ),
        (
            ValueError(f"invalid connection URI: {DUMMY_DB_URL}"),
            "PostGIS check failed (ValueError)",
        ),
    ],
)
def test_check_postgis_errors_do_not_leak_dsn_or_credentials(exc, expected_error):
    with (
        patch.dict(os.environ, {"DATABASE_URL": DUMMY_DB_URL}, clear=False),
        patch("scripts.refresh_data.psycopg2.connect", side_effect=exc),
    ):
        entry = refresh_data.check_postgis()

    assert entry["status"] == "error"
    assert entry["error"] == expected_error
    serialized = json.dumps(entry)
    assert DUMMY_DB_URL not in serialized
    assert DUMMY_DB_PASSWORD not in serialized
    assert "db.internal.example" not in serialized
    assert "grid_admin" not in serialized
    assert "5432" not in serialized


def test_check_carto_tiles_connection_error_uses_fixed_summary():
    exc = requests.ConnectionError(
        "Failed to reach https://basemaps.cartocdn.com/tile.png?token=secret_tile_tok"
    )
    with patch("scripts.refresh_data.requests.head", side_effect=exc):
        entry = refresh_data.check_carto_tiles()

    assert entry["status"] == "error"
    assert entry["error"] == "CARTO tile request failed (ConnectionError)"
    assert "secret_tile_tok" not in json.dumps(entry)
    assert "?" not in entry["error"]


def test_sanitize_manifest_redacts_secrets_and_strips_query_strings():
    with patch.dict(
        os.environ,
        {"EIA_API_KEY": DUMMY_EIA_SECRET, "DATABASE_URL": DUMMY_DB_URL},
        clear=False,
    ):
        dirty = {
            "healthy_url": "https://basemaps.cartocdn.com/rastertiles/voyager/4/4/6.png",
            "eia_base": "https://api.eia.gov/v2/electricity/rto/region-data/data/",
            "datasets": [
                {
                    "error": (
                        f"500 Server Error for url: "
                        f"https://api.eia.gov/v2/electricity/rto/region-data/data/"
                        f"?api_key={DUMMY_EIA_SECRET}&length=2"
                    )
                },
                {
                    "error": f"Unable to connect to {DUMMY_DB_URL} with pass {DUMMY_DB_PASSWORD}",
                },
                {
                    "url": "https://example.com/resource?other_secret=abc123&mode=test",
                },
            ],
        }
        cleaned = refresh_data.sanitize_manifest(dirty)

    assert cleaned["healthy_url"] == "https://basemaps.cartocdn.com/rastertiles/voyager/4/4/6.png"
    assert cleaned["eia_base"] == "https://api.eia.gov/v2/electricity/rto/region-data/data/"
    assert cleaned["datasets"][2]["url"] == "https://example.com/resource"
    serialized = json.dumps(cleaned)
    assert DUMMY_EIA_SECRET not in serialized
    assert DUMMY_DB_URL not in serialized
    assert DUMMY_DB_PASSWORD not in serialized
    assert "api_key=" not in serialized
    assert "other_secret=" not in serialized


def test_main_http_500_local_proof_does_not_leak_eia_secret(tmp_path):
    run_dir = tmp_path
    with (
        patch.object(refresh_data, "REPO_ROOT", run_dir),
        patch.dict(
            os.environ,
            {"EIA_API_KEY": DUMMY_EIA_SECRET, "DATABASE_URL": ""},
            clear=False,
        ),
        patch.object(HTTPAdapter, "send", _fake_send_http_500_for_eia),
    ):
        rc = refresh_data.main()

    assert rc == 0
    raw_manifest = (run_dir / "data_manifest.json").read_text(encoding="utf-8")
    assert DUMMY_EIA_SECRET not in raw_manifest
    assert "api_key=" not in raw_manifest

    manifest = json.loads(raw_manifest)
    by_source = {d["source"]: d for d in manifest["datasets"]}
    assert by_source["carto_basemap_tiles"]["status"] == "ok"
    assert by_source["eia_930_hourly_grid_load"]["status"] == "error"
    assert by_source["eia_930_hourly_grid_load"]["http_status"] == 500
    assert by_source["eia_930_hourly_grid_load"]["error"] == "EIA-930 API returned HTTP 500"
    assert by_source["supabase_postgis_transmission_lines"]["status"] == "skipped_missing_secret"


def test_main_partial_failure_with_eia_and_postgis_errors_redacts_all_secrets(tmp_path):
    db_exc = psycopg2.OperationalError(f"FATAL: password authentication failed for {DUMMY_DB_URL}")
    with (
        patch.object(refresh_data, "REPO_ROOT", tmp_path),
        patch.dict(
            os.environ,
            {"EIA_API_KEY": DUMMY_EIA_SECRET, "DATABASE_URL": DUMMY_DB_URL},
            clear=False,
        ),
        patch.object(HTTPAdapter, "send", _fake_send_http_500_for_eia),
        patch("scripts.refresh_data.psycopg2.connect", side_effect=db_exc),
    ):
        rc = refresh_data.main()

    assert rc == 0
    raw_manifest = (tmp_path / "data_manifest.json").read_text(encoding="utf-8")
    assert DUMMY_EIA_SECRET not in raw_manifest
    assert DUMMY_DB_URL not in raw_manifest
    assert DUMMY_DB_PASSWORD not in raw_manifest
    assert "db.internal.example" not in raw_manifest
    assert "api_key=" not in raw_manifest

    manifest = json.loads(raw_manifest)
    by_source = {d["source"]: d for d in manifest["datasets"]}
    assert by_source["eia_930_hourly_grid_load"]["error"] == "EIA-930 API returned HTTP 500"
    assert (
        by_source["supabase_postgis_transmission_lines"]["error"]
        == "PostGIS check failed (OperationalError)"
    )


def test_main_defense_in_depth_scrubs_leaked_dataset_fields(tmp_path):
    leaked_entry = {
        "source": "eia_930_hourly_grid_load",
        "url": f"https://api.eia.gov/v2/electricity/rto/region-data/data/?api_key={DUMMY_EIA_SECRET}",
        "status": "error",
        "error": f"leaked {DUMMY_EIA_SECRET} and {DUMMY_DB_URL}",
    }
    ok_carto = {
        "source": "carto_basemap_tiles",
        "url": "https://basemaps.cartocdn.com/rastertiles/voyager/4/4/6.png",
        "status": "ok",
        "record_count": 3,
    }
    skipped_db = {
        "source": "supabase_postgis_transmission_lines",
        "status": "skipped_missing_secret",
        "record_count": None,
    }
    with (
        patch.object(refresh_data, "REPO_ROOT", tmp_path),
        patch.dict(
            os.environ,
            {"EIA_API_KEY": DUMMY_EIA_SECRET, "DATABASE_URL": DUMMY_DB_URL},
            clear=False,
        ),
        patch.object(refresh_data, "check_carto_tiles", return_value=ok_carto),
        patch.object(refresh_data, "check_eia_api", return_value=leaked_entry),
        patch.object(refresh_data, "check_postgis", return_value=skipped_db),
    ):
        rc = refresh_data.main()

    assert rc == 0
    raw_manifest = (tmp_path / "data_manifest.json").read_text(encoding="utf-8")
    assert DUMMY_EIA_SECRET not in raw_manifest
    assert DUMMY_DB_URL not in raw_manifest
    assert DUMMY_DB_PASSWORD not in raw_manifest
    assert "api_key=" not in raw_manifest
