import json
import os
import re
import stat
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "refresh-census-tracts.yml"
REFRESH_STEP_NAME = "Refresh and validate national CEJST & IRS 30C tracts"
STATES_FIPS_PATTERN = re.compile(r"^[0-9]{2}( [0-9]{2})*$")


def _parse_workflow_steps(workflow_text: str) -> list[dict[str, object]]:
    """Parse GitHub Actions steps (name, shell, env, run) without external YAML deps."""
    lines = workflow_text.splitlines()
    steps: list[dict[str, object]] = []
    in_steps = False
    steps_indent = 0
    current_step: dict[str, object] | None = None
    step_item_indent = 0

    idx = 0
    while idx < len(lines):
        line = lines[idx]
        stripped = line.strip()
        indent = len(line) - len(line.lstrip(" "))

        if not stripped or stripped.startswith("#"):
            idx += 1
            continue

        if not in_steps:
            if stripped == "steps:":
                in_steps = True
                steps_indent = indent
            idx += 1
            continue

        if indent <= steps_indent:
            break

        if stripped.startswith("- "):
            current_step = {"env": {}}
            steps.append(current_step)
            step_item_indent = indent
            key_part = stripped[2:].strip()
            if ":" in key_part:
                key, val = key_part.split(":", 1)
                current_step[key.strip()] = val.strip()
            idx += 1
            continue

        if current_step is None or indent <= step_item_indent:
            idx += 1
            continue

        if stripped == "env:":
            env_indent = indent
            env_map = current_step["env"]
            assert isinstance(env_map, dict)
            idx += 1
            while idx < len(lines):
                env_line = lines[idx]
                env_stripped = env_line.strip()
                env_line_indent = len(env_line) - len(env_line.lstrip(" "))
                if not env_stripped or env_stripped.startswith("#"):
                    idx += 1
                    continue
                if env_line_indent <= env_indent:
                    break
                key, val = env_stripped.split(":", 1)
                env_map[key.strip()] = val.strip()
                idx += 1
            continue

        if stripped.startswith("run:"):
            run_indent = indent
            after_colon = stripped[len("run:") :].strip()
            if after_colon in {"|", "|-", "|+", ">", ">-", ">+"}:
                block_lines: list[str] = []
                block_indent: int | None = None
                idx += 1
                while idx < len(lines):
                    raw_line = lines[idx]
                    if not raw_line.strip():
                        block_lines.append("")
                        idx += 1
                        continue
                    raw_indent = len(raw_line) - len(raw_line.lstrip(" "))
                    if raw_indent <= run_indent:
                        break
                    if block_indent is None:
                        block_indent = raw_indent
                    block_lines.append(raw_line[block_indent:])
                    idx += 1
                current_step["run"] = "\n".join(block_lines).rstrip("\n")
                continue
            current_step["run"] = after_colon
            idx += 1
            continue

        if ":" in stripped:
            key, val = stripped.split(":", 1)
            current_step[key.strip()] = val.strip()

        idx += 1

    return steps


def _get_refresh_step() -> dict[str, object]:
    steps = _parse_workflow_steps(WORKFLOW_PATH.read_text(encoding="utf-8"))
    for step in steps:
        if step.get("name") == REFRESH_STEP_NAME:
            return step
    raise AssertionError(f"Step {REFRESH_STEP_NAME!r} not found in {WORKFLOW_PATH}")


def _run_refresh_step_script(
    tmp_path: Path,
    *,
    database_url: str,
    dry_run: str = "false",
    states: str = "",
) -> tuple[subprocess.CompletedProcess[str], list[str] | None]:
    """Execute the workflow's actual bash run block against a stubbed python executable."""
    step = _get_refresh_step()
    script = step["run"]
    assert isinstance(script, str)

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    args_file = tmp_path / "python_args.json"
    python_stub = bin_dir / "python"
    python_stub.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "with open(os.environ['STUB_ARGS_FILE'], 'w', encoding='utf-8') as f:\n"
        "    json.dump(sys.argv[1:], f)\n",
        encoding="utf-8",
    )
    python_stub.chmod(python_stub.stat().st_mode | stat.S_IXUSR)

    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
    env["STUB_ARGS_FILE"] = str(args_file)
    env["DATABASE_URL"] = database_url
    env["DRY_RUN"] = dry_run
    env["STATES"] = states

    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", script],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    captured_args = (
        json.loads(args_file.read_text(encoding="utf-8")) if args_file.exists() else None
    )
    return result, captured_args


def test_workflow_run_blocks_contain_no_inline_input_expressions() -> None:
    steps = _parse_workflow_steps(WORKFLOW_PATH.read_text(encoding="utf-8"))
    run_steps = [step for step in steps if isinstance(step.get("run"), str)]
    assert run_steps, "Expected at least one step with a run block"

    for step in run_steps:
        run_script = step["run"]
        assert isinstance(run_script, str)
        assert "${{ inputs." not in run_script, (
            f"Step {step.get('name')!r} interpolates GitHub Actions inputs directly in run:"
        )


def test_refresh_step_binds_inputs_to_env_and_uses_bash() -> None:
    step = _get_refresh_step()

    assert step.get("shell") == "bash"
    env = step.get("env")
    assert isinstance(env, dict)
    assert env.get("DATABASE_URL") == "${{ secrets.DATABASE_URL }}"
    assert env.get("DRY_RUN") == "${{ inputs.dry_run }}"
    assert env.get("STATES") == "${{ inputs.states }}"

    run_script = step.get("run")
    assert isinstance(run_script, str)
    assert "^[0-9]{2}( [0-9]{2})*$" in run_script
    assert "read -r -a state_args" in run_script
    assert '"${state_args[@]}"' in run_script


@pytest.mark.parametrize(
    ("states_input", "expected_args"),
    [
        ("42", ["scripts/refresh_postgis_tracts.py", "--states", "42"]),
        ("06 42", ["scripts/refresh_postgis_tracts.py", "--states", "06", "42"]),
        ("01 12 36 48", ["scripts/refresh_postgis_tracts.py", "--states", "01", "12", "36", "48"]),
    ],
)
def test_valid_states_pass_validation_and_split_into_args(
    tmp_path: Path, states_input: str, expected_args: list[str]
) -> None:
    assert STATES_FIPS_PATTERN.fullmatch(states_input) is not None

    result, captured_args = _run_refresh_step_script(
        tmp_path,
        database_url="postgresql://user:pass@localhost:5432/grid",
        dry_run="false",
        states=states_input,
    )

    assert result.returncode == 0, result.stderr
    assert captured_args == expected_args


def test_empty_states_skips_validation_and_runs_full_refresh(tmp_path: Path) -> None:
    result, captured_args = _run_refresh_step_script(
        tmp_path,
        database_url="postgresql://user:pass@localhost:5432/grid",
        dry_run="false",
        states="",
    )

    assert result.returncode == 0, result.stderr
    assert captured_args == ["scripts/refresh_postgis_tracts.py", "--min-rows", "70000"]


@pytest.mark.parametrize(
    ("database_url", "dry_run"),
    [
        ("postgresql://user:pass@localhost:5432/grid", "true"),
        ("", "true"),
    ],
)
def test_dry_run_mode_runs_only_with_explicit_opt_in(
    tmp_path: Path, database_url: str, dry_run: str
) -> None:
    result, captured_args = _run_refresh_step_script(
        tmp_path,
        database_url=database_url,
        dry_run=dry_run,
        states="",
    )

    assert result.returncode == 0, result.stderr
    assert captured_args == [
        "scripts/refresh_postgis_tracts.py",
        "--dry-run",
        "--states",
        "42",
        "--counties",
        "42003",
        "--min-rows",
        "350",
    ]


@pytest.mark.parametrize(
    ("database_url", "dry_run"),
    [
        ("", "false"),
        ("", ""),
        ("   ", "false"),
        ("postgresql://USER:PASSWORD@db.example:5432/grid", "false"),
        ("postgresql://YOUR_USER:secret@db.example:5432/grid", "false"),
        ("postgresql://placeholder:secret@db.example:5432/grid", ""),
    ],
)
def test_live_run_fails_fast_when_database_url_missing_or_placeholder(
    tmp_path: Path, database_url: str, dry_run: str
) -> None:
    result, captured_args = _run_refresh_step_script(
        tmp_path,
        database_url=database_url,
        dry_run=dry_run,
        states="",
    )

    assert result.returncode == 1
    assert "DATABASE_URL" in result.stderr
    assert "dry_run=true" in result.stderr
    if database_url.strip():
        assert database_url not in result.stderr
    assert captured_args is None


@pytest.mark.parametrize(
    "invalid_states",
    [
        " ",
        "   ",
        " 42",
        "42 ",
        "42  06",
        "4",
        "420",
        "PA",
        "42,06",
        "42\t06",
        "42\n06",
        "42; touch pwned",
        "$(touch pwned)",
        "`touch pwned`",
        "42 && touch pwned",
        "42 | touch pwned",
    ],
)
def test_invalid_states_fail_fast_without_running_python_or_injection(
    tmp_path: Path, invalid_states: str
) -> None:
    assert STATES_FIPS_PATTERN.fullmatch(invalid_states) is None

    result, captured_args = _run_refresh_step_script(
        tmp_path,
        database_url="postgresql://user:pass@localhost:5432/grid",
        dry_run="false",
        states=invalid_states,
    )

    assert result.returncode != 0
    assert "Invalid states input" in result.stderr
    assert captured_args is None
    assert not (tmp_path / "pwned").exists()


def test_refresh_workflows_mint_github_app_token_and_keep_github_token_read_only() -> None:
    app_token_pin_re = re.compile(r"actions/create-github-app-token@[0-9a-f]{40}\b")
    checkout_pin_re = re.compile(r"actions/checkout@[0-9a-f]{40}\b")
    setup_python_pin_re = re.compile(r"actions/setup-python@[0-9a-f]{40}\b")
    pr_pin = "peter-evans/create-pull-request@e5b5aa8e18f676760a46ca8f5678522165749f77"

    for wf_name in (
        "data-refresh.yml",
        "refresh-census-tracts.yml",
        "refresh-federal-benchmarks.yml",
    ):
        wf_text = (REPO_ROOT / ".github" / "workflows" / wf_name).read_text(encoding="utf-8")
        assert not re.search(r"^\s*contents:\s*write\b", wf_text, re.MULTILINE)
        assert not re.search(r"^\s*pull-requests:\s*write\b", wf_text, re.MULTILINE)
        assert checkout_pin_re.search(wf_text), f"Missing SHA-pinned checkout action in {wf_name}"
        assert setup_python_pin_re.search(wf_text), (
            f"Missing SHA-pinned setup-python action in {wf_name}"
        )
        assert not re.search(r"actions/(?:checkout|setup-python)@v\d+", wf_text), (
            f"Unpinned tag found for checkout/setup-python in {wf_name}"
        )
        assert app_token_pin_re.search(wf_text), f"Missing SHA-pinned app token action in {wf_name}"
        assert "vars.DATA_REFRESH_APP_ID" in wf_text
        assert "secrets.DATA_REFRESH_APP_PRIVATE_KEY" in wf_text
        assert "permission-contents: write" in wf_text
        assert "permission-pull-requests: write" in wf_text
        assert pr_pin in wf_text
        assert "token: ${{ steps.app-token.outputs.token }}" in wf_text
        assert wf_text.index("actions/create-github-app-token@") < wf_text.index(pr_pin)

        steps = _parse_workflow_steps(wf_text)
        for step in steps:
            run_script = step.get("run")
            if isinstance(run_script, str):
                assert "${{ inputs." not in run_script, (
                    f"Step {step.get('name')!r} in {wf_name} interpolates inputs directly in run:"
                )
                assert "${{ github.event.inputs." not in run_script, (
                    f"Step {step.get('name')!r} in {wf_name} interpolates "
                    "github.event.inputs directly in run:"
                )

    # Confirm refresh-census-tracts.yml keeps token minting only in commit-vintage-metadata.
    census_text = WORKFLOW_PATH.read_text(encoding="utf-8")
    etl_section, commit_section = census_text.split("  commit-vintage-metadata:", maxsplit=1)
    assert "actions/create-github-app-token@" not in etl_section
    assert "peter-evans/create-pull-request@" not in etl_section
    assert "actions/create-github-app-token@" in commit_section
    assert pr_pin in commit_section

    # Confirm refresh-federal-benchmarks.yml keeps token minting only in commit-federal-benchmarks.
    benchmarks_text = (
        REPO_ROOT / ".github" / "workflows" / "refresh-federal-benchmarks.yml"
    ).read_text(encoding="utf-8")
    fetch_section, commit_benchmarks_section = benchmarks_text.split(
        "  commit-federal-benchmarks:", maxsplit=1
    )
    assert "actions/create-github-app-token@" not in fetch_section
    assert "peter-evans/create-pull-request@" not in fetch_section
    assert "actions/create-github-app-token@" in commit_benchmarks_section
    assert pr_pin in commit_benchmarks_section
    assert "actions/download-artifact@9000827ccba6bdab643e8b6fd33ac0654aef8333" in (
        commit_benchmarks_section
    )


def test_refresh_workflows_have_pr_failure_annotation_and_artifact_fallback() -> None:
    pr_pin = "peter-evans/create-pull-request@e5b5aa8e18f676760a46ca8f5678522165749f77"
    upload_pin = "actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9"

    expected_paths = {
        "data-refresh.yml": ("data_manifest.json",),
        "refresh-census-tracts.yml": ("data/census_tracts_metadata.json",),
        "refresh-federal-benchmarks.yml": (
            "data/county_cost_indices.csv.gz",
            "data/state_commercial_rates.json",
            "data/federal_cost_metadata.json",
        ),
    }

    commit_job_markers = {
        "refresh-census-tracts.yml": "  commit-vintage-metadata:",
        "refresh-federal-benchmarks.yml": "  commit-federal-benchmarks:",
    }

    for wf_name, paths in expected_paths.items():
        wf_text = (REPO_ROOT / ".github" / "workflows" / wf_name).read_text(encoding="utf-8")
        marker = commit_job_markers.get(wf_name)
        section = wf_text.split(marker, maxsplit=1)[1] if marker else wf_text
        assert "id: create-pr" in section
        assert "::error" in section
        assert "Allow GitHub Actions to create and approve pull requests" in section
        assert "steps.create-pr.outcome == 'failure'" in section
        assert upload_pin in section
        assert "retention-days: 7" in section
        for expected_path in paths:
            assert expected_path in section
        assert section.index(pr_pin) < section.index(upload_pin)


def test_refresh_federal_benchmarks_workflow_hardening_and_env_binding() -> None:
    wf_path = REPO_ROOT / ".github" / "workflows" / "refresh-federal-benchmarks.yml"
    wf_text = wf_path.read_text(encoding="utf-8")

    assert 'python-version: "3.11"' in wf_text
    assert "cache: pip" in wf_text
    assert "cache-dependency-path: requirements.txt" in wf_text
    assert "pip install -c requirements.txt requests psycopg2-binary" in wf_text
    assert "pip install --upgrade pip" not in wf_text
    assert "pip install -r requirements.txt" not in wf_text
    assert "git push" not in wf_text
    assert 'branch: "automated/refresh-federal-benchmarks"' in wf_text
    assert "delete-branch: true" in wf_text
    assert "add-paths:" in wf_text

    steps = _parse_workflow_steps(wf_text)
    fetch_step = next(
        (
            step
            for step in steps
            if step.get("name") == "Fetch BLS QCEW, BLS PPI, and EIA Commercial Retail Rates"
        ),
        None,
    )
    assert fetch_step is not None
    assert fetch_step.get("shell") == "bash"
    env = fetch_step.get("env")
    assert isinstance(env, dict)
    assert env.get("PUSH_POSTGIS") == "${{ inputs.push_postgis }}"
    assert env.get("DATABASE_URL") == "${{ secrets.DATABASE_URL }}"

    run_script = fetch_step.get("run")
    assert isinstance(run_script, str)
    assert '"${PUSH_POSTGIS:-}"' in run_script
    assert "${{ inputs." not in run_script
    assert "${{ github.event.inputs." not in run_script


def test_all_workflows_pin_actions_by_sha_and_avoid_unpinned_pip_installs() -> None:
    sha_pin_re = re.compile(r"^[^@\s]+@[0-9a-f]{40}$")
    pip_cmd_re = re.compile(r"^\s*(?:python3?\s+-m\s+|uv\s+)?pip3?\s+install\b(.*)$")
    uses_re = re.compile(r"^\s*(?:-\s*)?uses:\s*([^\s#]+)")

    workflow_files = sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml"))
    assert workflow_files

    for wf_path in workflow_files:
        wf_text = wf_path.read_text(encoding="utf-8")
        for line_no, raw_line in enumerate(wf_text.splitlines(), start=1):
            uses_match = uses_re.match(raw_line)
            if uses_match:
                ref = uses_match.group(1)
                if not ref.startswith("./"):
                    assert sha_pin_re.match(ref), f"{wf_path.name}:{line_no} unpinned uses: {ref}"

            pip_match = pip_cmd_re.match(raw_line.strip())
            if pip_match:
                args = pip_match.group(1).split()
                if any(
                    tok in {"-r", "--requirement", "-c", "--constraint"}
                    or tok.startswith(("-r", "-c", "--requirement=", "--constraint="))
                    for tok in args
                ):
                    continue
                pkgs = [tok for tok in args if not tok.startswith("-")]
                assert pkgs, f"{wf_path.name}:{line_no} bare pip install: {raw_line.strip()}"
                for pkg in pkgs:
                    assert "==" in pkg, (
                        f"{wf_path.name}:{line_no} unpinned pip install: {raw_line.strip()}"
                    )


@pytest.mark.parametrize(
    ("push_postgis", "database_url", "expected_args"),
    [
        (
            "true",
            "postgresql://user:pass@localhost:5432/grid",
            ["scripts/refresh_federal_benchmarks.py", "--base-year", "2024", "--push-postgis"],
        ),
        (
            "true",
            "",
            ["scripts/refresh_federal_benchmarks.py", "--base-year", "2024"],
        ),
        (
            "false",
            "postgresql://user:pass@localhost:5432/grid",
            ["scripts/refresh_federal_benchmarks.py", "--base-year", "2024"],
        ),
        (
            "",
            "postgresql://user:pass@localhost:5432/grid",
            ["scripts/refresh_federal_benchmarks.py", "--base-year", "2024"],
        ),
    ],
)
def test_refresh_federal_benchmarks_fetch_step_push_postgis_env(
    tmp_path: Path, push_postgis: str, database_url: str, expected_args: list[str]
) -> None:
    wf_path = REPO_ROOT / ".github" / "workflows" / "refresh-federal-benchmarks.yml"
    steps = _parse_workflow_steps(wf_path.read_text(encoding="utf-8"))
    fetch_step = next(
        step
        for step in steps
        if step.get("name") == "Fetch BLS QCEW, BLS PPI, and EIA Commercial Retail Rates"
    )
    script = fetch_step["run"]
    assert isinstance(script, str)

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    args_file = tmp_path / "python_args.json"
    python_stub = bin_dir / "python"
    python_stub.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "with open(os.environ['STUB_ARGS_FILE'], 'w', encoding='utf-8') as f:\n"
        "    json.dump(sys.argv[1:], f)\n",
        encoding="utf-8",
    )
    python_stub.chmod(python_stub.stat().st_mode | stat.S_IXUSR)

    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
    env["STUB_ARGS_FILE"] = str(args_file)
    env["PUSH_POSTGIS"] = push_postgis
    env["DATABASE_URL"] = database_url

    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", script],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(args_file.read_text(encoding="utf-8")) == expected_args
