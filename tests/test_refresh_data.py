import json
import os
import re
import stat
import subprocess
from pathlib import Path
from unittest.mock import patch

import psycopg2
import pytest
import requests
from requests.adapters import HTTPAdapter

from scripts import refresh_data

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_REFRESH_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "data-refresh.yml"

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
    assert entry["record_count"] == 0
    assert "secret_tile_tok" not in json.dumps(entry)
    assert "?" not in entry["error"]


def test_check_carto_tiles_probes_all_style_map_slugs():
    probed_urls: list[str] = []

    def _fake_head(url: str, timeout: int):
        probed_urls.append(url)
        return _make_response(url, 200, b"")

    with patch("scripts.refresh_data.requests.head", side_effect=_fake_head):
        entry = refresh_data.check_carto_tiles()

    assert entry["status"] == "ok"
    assert entry["http_status"] == 200
    assert entry["record_count"] == 3
    assert probed_urls == [
        "https://basemaps.cartocdn.com/rastertiles/light_all/4/4/6.png",
        "https://basemaps.cartocdn.com/rastertiles/voyager/4/4/6.png",
        "https://basemaps.cartocdn.com/rastertiles/dark_all/4/4/6.png",
    ]
    assert set(entry["styles"]) == {"light_all", "voyager", "dark_all"}
    assert all(item["status"] == "ok" for item in entry["styles"].values())


def test_check_carto_tiles_fails_when_single_style_returns_404():
    def _fake_head(url: str, timeout: int):
        status = 404 if "/dark_all/" in url else 200
        return _make_response(url, status, b"")

    with patch("scripts.refresh_data.requests.head", side_effect=_fake_head):
        entry = refresh_data.check_carto_tiles()

    assert entry["status"] == "error"
    assert entry["http_status"] == 404
    assert entry["record_count"] == 2
    assert entry["styles"]["voyager"]["status"] == "ok"
    assert entry["styles"]["light_all"]["status"] == "ok"
    assert entry["styles"]["dark_all"]["status"] == "error"
    assert entry["styles"]["dark_all"]["http_status"] == 404
    assert "404" in entry["error"]
    assert "dark_all" in entry["error"]
    assert "?" not in entry["error"]


def test_check_carto_tiles_fails_when_single_style_raises_timeout():
    def _fake_head(url: str, timeout: int):
        if "/light_all/" in url:
            raise requests.Timeout(f"Timed out fetching {url}?token=secret_tok")
        return _make_response(url, 200, b"")

    with patch("scripts.refresh_data.requests.head", side_effect=_fake_head):
        entry = refresh_data.check_carto_tiles()

    assert entry["status"] == "error"
    assert entry["record_count"] == 2
    assert entry["styles"]["light_all"]["status"] == "error"
    assert "Timeout" in entry["error"]
    assert "light_all" in entry["error"]
    assert "secret_tok" not in json.dumps(entry)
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
        rc = refresh_data.main(["--allow-partial"])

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
        rc = refresh_data.main(["--allow-partial"])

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
        rc = refresh_data.main(["--allow-partial"])

    assert rc == 0
    raw_manifest = (tmp_path / "data_manifest.json").read_text(encoding="utf-8")
    assert DUMMY_EIA_SECRET not in raw_manifest
    assert DUMMY_DB_URL not in raw_manifest
    assert DUMMY_DB_PASSWORD not in raw_manifest
    assert "api_key=" not in raw_manifest


def _patch_all_checks_ok():
    return (
        patch.object(
            refresh_data,
            "check_carto_tiles",
            return_value={"source": "carto_basemap_tiles", "status": "ok", "record_count": 3},
        ),
        patch.object(
            refresh_data,
            "check_eia_api",
            return_value={"source": "eia_930_hourly_grid_load", "status": "ok", "record_count": 2},
        ),
        patch.object(
            refresh_data,
            "check_eia_retail_sales_api",
            return_value={
                "source": "eia_commercial_retail_electricity_rates",
                "status": "ok",
                "record_count": 2,
            },
        ),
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
                "record_count": 3100,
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
    )


@pytest.mark.parametrize("argv", [[], ["--strict"]])
def test_strict_mode_fails_on_missing_secrets_and_preserves_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    existing_manifest = '{"sources_healthy": 6, "sentinel": "preserve-me"}\n'
    manifest_path = tmp_path / "data_manifest.json"
    manifest_path.write_text(existing_manifest, encoding="utf-8")

    with (
        patch.object(refresh_data, "REPO_ROOT", tmp_path),
        patch.dict(
            os.environ,
            {
                "EIA_API_KEY": "",
                "DATABASE_URL": "",
                "NREL_API_KEY": "",
                "AFDC_API_KEY": "",
                "DATA_GOV_API_KEY": "",
                "GITHUB_STEP_SUMMARY": "",
            },
            clear=False,
        ),
        patch.object(
            refresh_data,
            "check_carto_tiles",
            return_value={"source": "carto_basemap_tiles", "status": "ok", "record_count": 3},
        ),
        patch.object(
            refresh_data,
            "check_local_federal_artifacts",
            return_value={
                "source": "federal_county_cost_benchmarks_artifact",
                "status": "ok",
                "record_count": 3100,
            },
        ),
    ):
        rc = refresh_data.main(argv)

    captured = capsys.readouterr()
    assert rc == 1
    assert manifest_path.read_text(encoding="utf-8") == existing_manifest
    assert "Strict verification failed" in captured.err
    assert "EIA_API_KEY" in captured.err
    assert "DATABASE_URL" in captured.err


@pytest.mark.parametrize(
    ("eia_val", "db_val", "nrel_val"),
    [
        (
            "YOUR_EIA_API_KEY_HERE",
            "postgresql://USER:PASSWORD@db.example:5432/grid",
            "YOUR_NREL_KEY",
        ),
        (
            "placeholder-eia-key",
            "postgresql://YOUR_USER:your_pass@db.example:5432/grid",
            "REPLACE_ME",
        ),
        ("   ", "   ", "CHANGEME"),
    ],
)
def test_strict_mode_rejects_placeholder_credentials(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    eia_val: str,
    db_val: str,
    nrel_val: str,
) -> None:
    manifest_path = tmp_path / "data_manifest.json"
    original_content = '{"sentinel": "unchanged"}\n'
    manifest_path.write_text(original_content, encoding="utf-8")

    with (
        patch.object(refresh_data, "REPO_ROOT", tmp_path),
        patch.dict(
            os.environ,
            {
                "EIA_API_KEY": eia_val,
                "DATABASE_URL": db_val,
                "NREL_API_KEY": nrel_val,
                "AFDC_API_KEY": "",
                "DATA_GOV_API_KEY": "",
                "GITHUB_STEP_SUMMARY": "",
            },
            clear=False,
        ),
        patch.object(
            refresh_data,
            "check_carto_tiles",
            return_value={"source": "carto_basemap_tiles", "status": "ok", "record_count": 3},
        ),
        patch.object(
            refresh_data,
            "check_local_federal_artifacts",
            return_value={
                "source": "federal_county_cost_benchmarks_artifact",
                "status": "ok",
                "record_count": 3100,
            },
        ),
        patch("scripts.refresh_data.requests.get") as mock_get,
        patch("scripts.refresh_data.psycopg2.connect") as mock_connect,
    ):
        rc = refresh_data.main(["--strict"])

    captured = capsys.readouterr()
    assert rc == 1
    assert manifest_path.read_text(encoding="utf-8") == original_content
    assert "skipped_missing_secret" in captured.err
    mock_get.assert_not_called()
    mock_connect.assert_not_called()


def test_strict_mode_succeeds_and_writes_manifest_when_all_sources_ok(tmp_path: Path) -> None:
    summary_file = tmp_path / "step_summary.md"
    p1, p2, p3, p4, p5, p6 = _patch_all_checks_ok()
    with (
        patch.object(refresh_data, "REPO_ROOT", tmp_path),
        patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": ""}, clear=False),
        p1,
        p2,
        p3,
        p4,
        p5,
        p6,
    ):
        rc = refresh_data.main(["--strict", "--summary-file", str(summary_file)])

    assert rc == 0
    manifest = json.loads((tmp_path / "data_manifest.json").read_text(encoding="utf-8"))
    assert manifest["sources_checked"] == 6
    assert manifest["sources_healthy"] == 6
    summary_text = summary_file.read_text(encoding="utf-8")
    assert "## Data Refresh Verification Summary" in summary_text
    assert "**Result**: PASSED" in summary_text
    assert "6/6" in summary_text


def test_dry_run_opt_in_exits_zero_without_overwriting_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest_path = tmp_path / "data_manifest.json"
    original_content = '{"sentinel": "dry-run-unchanged"}\n'
    manifest_path.write_text(original_content, encoding="utf-8")

    with (
        patch.object(refresh_data, "REPO_ROOT", tmp_path),
        patch.dict(
            os.environ,
            {
                "EIA_API_KEY": "",
                "DATABASE_URL": "",
                "NREL_API_KEY": "",
                "AFDC_API_KEY": "",
                "DATA_GOV_API_KEY": "",
                "GITHUB_STEP_SUMMARY": "",
            },
            clear=False,
        ),
        patch.object(
            refresh_data,
            "check_carto_tiles",
            return_value={"source": "carto_basemap_tiles", "status": "ok", "record_count": 3},
        ),
        patch.object(
            refresh_data,
            "check_local_federal_artifacts",
            return_value={
                "source": "federal_county_cost_benchmarks_artifact",
                "status": "ok",
                "record_count": 3100,
            },
        ),
    ):
        rc = refresh_data.main(["--dry-run"])

    captured = capsys.readouterr()
    assert rc == 0
    assert manifest_path.read_text(encoding="utf-8") == original_content
    assert "Dry-run complete" in captured.out


def test_step_summary_written_on_strict_failure_and_redacts_secrets(tmp_path: Path) -> None:
    summary_file = tmp_path / "summary.md"
    leaked_entry = {
        "source": "eia_930_hourly_grid_load",
        "url": f"https://api.eia.gov/v2/?api_key={DUMMY_EIA_SECRET}",
        "status": "error",
        "error": f"Failed with {DUMMY_EIA_SECRET} and {DUMMY_DB_URL}",
    }
    p1, _, p3, p4, p5, p6 = _patch_all_checks_ok()
    with (
        patch.object(refresh_data, "REPO_ROOT", tmp_path),
        patch.dict(
            os.environ,
            {
                "EIA_API_KEY": DUMMY_EIA_SECRET,
                "DATABASE_URL": DUMMY_DB_URL,
                "GITHUB_STEP_SUMMARY": "",
            },
            clear=False,
        ),
        p1,
        patch.object(refresh_data, "check_eia_api", return_value=leaked_entry),
        p3,
        p4,
        p5,
        p6,
    ):
        rc = refresh_data.main(["--strict", "--summary-file", str(summary_file)])

    assert rc == 1
    assert not (tmp_path / "data_manifest.json").exists()
    summary_text = summary_file.read_text(encoding="utf-8")
    assert "**Result**: FAILED" in summary_text
    assert "`eia_930_hourly_grid_load`" in summary_text
    assert DUMMY_EIA_SECRET not in summary_text
    assert DUMMY_DB_URL not in summary_text
    assert DUMMY_DB_PASSWORD not in summary_text
    assert "api_key=" not in summary_text


def test_data_refresh_workflow_defaults_to_strict_and_supports_allow_partial_opt_in(
    tmp_path: Path,
) -> None:
    workflow_text = DATA_REFRESH_WORKFLOW_PATH.read_text(encoding="utf-8")

    # Verify workflow_dispatch input allow_partial defaults to false
    assert re.search(
        r"workflow_dispatch:\s*\n\s+inputs:\s*\n\s+allow_partial:\s*\n"
        r"(?:\s+\w+:[^\n]*\n)*?\s+default:\s*false\b",
        workflow_text,
    ), "Expected workflow_dispatch.inputs.allow_partial with default: false"
    assert re.search(
        r"allow_partial:\s*\n(?:\s+\w+:[^\n]*\n)*?\s+type:\s*boolean\b",
        workflow_text,
    ), "Expected allow_partial input type: boolean"

    # Extract the Verify step block without external YAML deps
    step_match = re.search(
        r"- name: Verify upstream endpoints and update data_manifest\.json\n(.*?)(?=\n\s+- name:|\Z)",
        workflow_text,
        re.DOTALL,
    )
    assert step_match is not None, "Expected verify step in data-refresh.yml"
    step_block = step_match.group(1)
    assert "shell: bash" in step_block
    assert "ALLOW_PARTIAL: ${{ inputs.allow_partial }}" in step_block

    run_match = re.search(r"run:\s*\|\n((?:[ \t]+[^\n]*(?:\n|$)|\n)*)", step_block)
    assert run_match is not None, "Expected multi-line run block in verify step"
    raw_lines = run_match.group(1).splitlines()
    non_empty = [line for line in raw_lines if line.strip()]
    min_indent = min(len(line) - len(line.lstrip(" ")) for line in non_empty)
    verify_run_script = "\n".join(line[min_indent:] if line.strip() else "" for line in raw_lines)

    assert "${{ inputs." not in verify_run_script
    assert "--strict" in verify_run_script
    assert "--allow-partial" in verify_run_script
    assert "GITHUB_STEP_SUMMARY" in verify_run_script

    # Execute the workflow's bash script with a stubbed python to verify CLI dispatch
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    args_file = tmp_path / "args.json"
    python_stub = bin_dir / "python"
    python_stub.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "with open(os.environ['STUB_ARGS_FILE'], 'w', encoding='utf-8') as f:\n"
        "    json.dump(sys.argv[1:], f)\n",
        encoding="utf-8",
    )
    python_stub.chmod(python_stub.stat().st_mode | stat.S_IXUSR)

    base_env = os.environ.copy()
    base_env["PATH"] = f"{bin_dir}:{base_env.get('PATH', '')}"
    base_env["STUB_ARGS_FILE"] = str(args_file)
    base_env["GITHUB_STEP_SUMMARY"] = str(tmp_path / "step_summary.md")

    # Scheduled / default dispatch (ALLOW_PARTIAL empty or false) -> --strict
    for allow_val in ("", "false"):
        env = base_env.copy()
        env["ALLOW_PARTIAL"] = allow_val
        res = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", verify_run_script],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr
        captured = json.loads(args_file.read_text(encoding="utf-8"))
        assert captured[:2] == ["scripts/refresh_data.py", "--strict"]
        assert "--summary-file" in captured

    # Manual allow_partial=true -> --allow-partial
    env = base_env.copy()
    env["ALLOW_PARTIAL"] = "true"
    res = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", verify_run_script],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    captured = json.loads(args_file.read_text(encoding="utf-8"))
    assert captured[:2] == ["scripts/refresh_data.py", "--allow-partial"]
    assert "--summary-file" in captured
