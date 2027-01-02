"""Data contract, PostGIS gate, and fallback-remediation tests for national_grid_simulator."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "data_manifest.json"


def test_manifest_v2_registers_all_seven_canonical_datasets() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 2
    assert manifest["contract_version"] == "2.0"
    assert manifest["repository"] == "redaxelnos/national_grid_simulator"

    dataset_ids = {entry["dataset_id"] for entry in manifest["datasets"]}
    expected = {
        "county_cost_indices",
        "state_commercial_rates",
        "tract_eligibility",
        "transmission_lines",
        "cejst_tracts",
        "fuel_stations",
        "ev_chargers",
    }
    assert expected.issubset(dataset_ids)

    by_id = {entry["dataset_id"]: entry for entry in manifest["datasets"]}
    assert by_id["tract_eligibility"]["refresh_policy"] == "static_archive"
    assert by_id["transmission_lines"]["provenance_status"] == "degraded"
    assert by_id["cejst_tracts"]["provenance_status"] == "missing"

    for postgis_id in ("transmission_lines", "cejst_tracts", "fuel_stations", "ev_chargers"):
        assert "postgis_check" in by_id[postgis_id]
        assert by_id[postgis_id]["postgis_check"]["min_rows"] >= 1


def test_contract_validator_flags_known_postgis_degraded_and_missing_loudly() -> None:
    pdc = pytest.importorskip("portfolio_data_contract")
    # Default validation MUST fail loudly on declared degraded/missing PostGIS tables
    # and the 2018-10-31 transmission_lines SLA breach, while all local files pass SHA-256 + SLA.
    report = pdc.verify_manifest(MANIFEST_PATH, repo_root=REPO_ROOT)
    assert not report.ok
    error_text = "\n".join(report.errors)
    assert "transmission_lines" in error_text
    assert "cejst_tracts" in error_text
    for healthy_id in (
        "county_cost_indices",
        "state_commercial_rates",
        "tract_eligibility",
        "fuel_stations",
        "ev_chargers",
    ):
        assert f"dataset '{healthy_id}'" not in error_text


def test_cli_validate_data_contract_fails_loudly_on_unremediated_postgis_tables() -> None:
    pytest.importorskip("portfolio_data_contract")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "portfolio_data_contract.cli",
            "--manifest",
            str(MANIFEST_PATH),
            "--repo-root",
            str(REPO_ROOT),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    combined = proc.stdout + proc.stderr
    assert "transmission_lines" in combined
    assert "cejst_tracts" in combined


def test_federal_benchmarks_remediates_silent_fallbacks() -> None:
    source = (REPO_ROOT / "grid_domain" / "federal_benchmarks.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    # Planned stations must NOT assign ports = 4 anywhere in executable code
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id == "ports"
                    and isinstance(node.value, ast.Constant)
                    and node.value.value == 4
                ):
                    raise AssertionError("federal_benchmarks.py still assigns synthetic ports = 4")

    # Must NOT spoof refresh vintage with datetime.now(UTC) on missing timestamps
    assert 'datetime.now(UTC).strftime("%Y-%m-%d")' not in source
    assert "Unavailable" in source
    # PPI fallback must NOT be labeled VERIFIED when a ratio is missing
    assert "FALLBACK" in source


def test_payback_and_data_access_tag_degraded_provenance() -> None:
    payback_src = (REPO_ROOT / "grid_domain" / "payback.py").read_text(encoding="utf-8")
    assert "degraded_preset_fallback" in payback_src

    data_access_src = (REPO_ROOT / "simulator" / "data_access.py").read_text(encoding="utf-8")
    assert "STATE_CENTROID_FALLBACK_PROVENANCE" in data_access_src

    app_src = (REPO_ROOT / "national_grid_simulator.py").read_text(encoding="utf-8")
    assert "_render_contract_provenance_banner" in app_src
    assert "portfolio_data_contract.runtime" in app_src


def test_ci_and_data_contract_workflows_isolate_main_pushes_and_split_postgis_gates() -> None:
    import yaml

    ci_wf = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text("utf-8"))
    dc_wf = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "data-contract-check.yml").read_text("utf-8")
    )

    for wf_name, wf in (("ci.yml", ci_wf), ("data-contract-check.yml", dc_wf)):
        triggers = wf.get("on", wf.get(True, {}))
        assert "merge_group" in triggers, f"{wf_name} missing merge_group trigger"
        concurrency = wf.get("concurrency") or {}
        group = str(concurrency.get("group", ""))
        assert "github.sha" in group, f"{wf_name} concurrency.group must isolate pushes by SHA"
        assert "pull_request" in group, (
            f"{wf_name} concurrency.group must scope ref grouping to PRs"
        )
        assert concurrency.get("cancel-in-progress") == "${{ github.event_name == 'pull_request' }}"

    jobs = dc_wf.get("jobs") or {}
    assert "validate-offline-contract" in jobs
    assert "validate-postgis-health" in jobs

    offline_steps = "\n".join(
        str(step.get("run", "")) for step in jobs["validate-offline-contract"].get("steps") or []
    )
    assert "--check-postgis" not in offline_steps
    assert "validate-data-contract" in offline_steps

    postgis_job = jobs["validate-postgis-health"]
    postgis_if = str(postgis_job.get("if", ""))
    assert "schedule" in postgis_if
    assert "workflow_dispatch" in postgis_if
    postgis_steps = "\n".join(str(step.get("run", "")) for step in postgis_job.get("steps") or [])
    assert "--check-postgis" in postgis_steps
    assert "transmission_lines" in postgis_steps
    assert "cejst_tracts" in postgis_steps
