"""Regression tests for FIPS validation and refresh-census-tracts workflow safety."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import refresh_postgis_tracts as rpt  # noqa: E402

WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "refresh-census-tracts.yml"


def _extract_run_blocks(workflow_text: str) -> list[str]:
    """Extract all step `run:` command bodies from a GitHub Actions workflow file."""
    blocks: list[str] = []
    lines = workflow_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        match = re.match(r"^(\s*)run:\s*(.*)$", line)
        if not match:
            i += 1
            continue
        indent = len(match.group(1))
        rest = match.group(2).strip()
        if rest in ("|", "|-", "|+", ">", ">-", ">+"):
            body_lines: list[str] = []
            i += 1
            while i < len(lines):
                next_line = lines[i]
                if next_line.strip() == "":
                    body_lines.append("")
                    i += 1
                    continue
                next_indent = len(next_line) - len(next_line.lstrip(" "))
                if next_indent <= indent:
                    break
                body_lines.append(next_line)
                i += 1
            blocks.append("\n".join(body_lines))
        else:
            blocks.append(rest)
            i += 1
    return blocks


def test_validate_state_fips_accepts_valid_codes() -> None:
    assert rpt.validate_state_fips(None) is None
    assert rpt.validate_state_fips([]) == []
    assert rpt.validate_state_fips(["42"]) == ["42"]
    assert rpt.validate_state_fips(["06", "42", "48"]) == ["06", "42", "48"]


@pytest.mark.parametrize(
    "bad_state",
    [
        "",
        "6",
        "420",
        "PA",
        " 42",
        "42 ",
        "42\n",
        "42' OR '1'='1",
        "42;id",
        "$(id)",
        "../42",
        "\u0664\u0662",  # Arabic-Indic digits 42
    ],
)
def test_validate_state_fips_rejects_invalid_codes(bad_state: str) -> None:
    with pytest.raises(ValueError, match="Invalid state FIPS code"):
        rpt.validate_state_fips([bad_state])


def test_validate_county_fips_accepts_valid_codes() -> None:
    assert rpt.validate_county_fips(None) is None
    assert rpt.validate_county_fips([]) == []
    assert rpt.validate_county_fips(["42003"]) == ["42003"]
    assert rpt.validate_county_fips(["06037", "42003"]) == ["06037", "42003"]


@pytest.mark.parametrize(
    "bad_county",
    [
        "",
        "42",
        "4200",
        "420030",
        "4200A",
        " 42003",
        "42003\n",
        "42003' OR 1=1--",
        "\u0664\u0662\u0660\u0660\u0663",  # Arabic-Indic digits 42003
    ],
)
def test_validate_county_fips_rejects_invalid_codes(bad_county: str) -> None:
    with pytest.raises(ValueError, match="Invalid county FIPS code"):
        rpt.validate_county_fips([bad_county])


def test_build_prefix_where_valid_inputs() -> None:
    assert rpt._build_prefix_where("GEOID10", None) == "1=1"
    assert rpt._build_prefix_where("GEOID10", []) == "1=1"
    assert rpt._build_prefix_where("GEOID10", ["42", "06"]) == (
        "GEOID10 LIKE '42%' OR GEOID10 LIKE '06%'"
    )
    assert rpt._build_prefix_where("tract", ["42003"]) == "tract LIKE '42003%'"


@pytest.mark.parametrize(
    "bad_prefix",
    [
        "4",
        "420",
        "4200",
        "420030",
        "42' OR '1'='1",
        "42003' UNION SELECT 1--",
        "42\n",
        "\u0664\u0662",
    ],
)
def test_build_prefix_where_rejects_invalid_prefixes(bad_prefix: str) -> None:
    with pytest.raises(ValueError, match="Invalid FIPS prefix"):
        rpt._build_prefix_where("GEOID10", [bad_prefix])


def test_fetch_functions_reject_invalid_fips_before_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fail_get(*args, **kwargs):  # pragma: no cover - must never be called
        raise AssertionError("requests.get should not be called for invalid FIPS input")

    monkeypatch.setattr(rpt.requests, "get", _fail_get)

    with pytest.raises(ValueError, match="Invalid state FIPS code"):
        rpt.fetch_census_tracts(states=["42/../../etc"])
    with pytest.raises(ValueError, match="Invalid county FIPS code"):
        rpt.fetch_census_tracts(states=["42"], counties=["42003'"])
    with pytest.raises(ValueError, match="Invalid state FIPS code"):
        rpt.fetch_crosswalk(states=["6"])
    with pytest.raises(ValueError, match="Invalid county FIPS code"):
        rpt.fetch_crosswalk(states=["42"], counties=["bad"])


def test_cli_main_rejects_invalid_fips(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["refresh_postgis_tracts.py", "--states", "42' OR '1'='1"])
    with pytest.raises(SystemExit) as exc_info:
        rpt.main()
    assert exc_info.value.code == 2

    monkeypatch.setattr(sys, "argv", ["refresh_postgis_tracts.py", "--counties", "4200"])
    with pytest.raises(SystemExit) as exc_info:
        rpt.main()
    assert exc_info.value.code == 2


def test_refresh_workflow_has_no_inputs_interpolation_in_run_blocks() -> None:
    text = WORKFLOW_PATH.read_text(encoding="utf-8")
    run_blocks = _extract_run_blocks(text)
    assert run_blocks, "Expected at least one run: block in refresh-census-tracts.yml"

    for block in run_blocks:
        assert not re.search(r"\$\{\{[^}]*\binputs\.", block), (
            f"Found direct `${{{{ inputs.* }}}}` interpolation inside run: block:\n{block}"
        )

    assert "INPUT_DRY_RUN: ${{ inputs.dry_run }}" in text
    assert "INPUT_STATES: ${{ inputs.states }}" in text


def test_refresh_workflow_scopes_write_permissions_away_from_database_url() -> None:
    text = WORKFLOW_PATH.read_text(encoding="utf-8")

    # Top-level permissions must not grant contents: write
    top_level = text.split("\njobs:\n", 1)[0]
    assert "contents: write" not in top_level
    assert "contents: read" in top_level

    # Split jobs section and verify DATABASE_URL and contents: write are in separate jobs
    jobs_section = text.split("\njobs:\n", 1)[1]
    job_chunks = re.split(r"(?m)^  ([a-zA-Z0-9_-]+):\s*$", jobs_section)
    jobs: dict[str, str] = {}
    for idx in range(1, len(job_chunks), 2):
        jobs[job_chunks[idx]] = job_chunks[idx + 1]

    assert "refresh-postgis-tracts" in jobs
    assert "commit-vintage-metadata" in jobs
    assert "secrets.DATABASE_URL" in jobs["refresh-postgis-tracts"]
    assert "contents: write" not in jobs["refresh-postgis-tracts"]
    assert "secrets.DATABASE_URL" not in jobs["commit-vintage-metadata"]
    assert "contents: write" in jobs["commit-vintage-metadata"]


@pytest.mark.parametrize(
    ("input_states", "expected_args"),
    [
        ("42", ["42"]),
        ("42 06", ["42", "06"]),
        (" 42  06 ", ["42", "06"]),
        ("\t06   42\t48 ", ["06", "42", "48"]),
    ],
)
def test_workflow_bash_validation_accepts_valid_states(
    input_states: str, expected_args: list[str]
) -> None:
    script = r"""
LC_ALL=C
trimmed_states="${INPUT_STATES#"${INPUT_STATES%%[![:space:]]*}"}"
trimmed_states="${trimmed_states%"${trimmed_states##*[![:space:]]}"}"
if [[ "$trimmed_states" == *$'\n'* || "$trimmed_states" == *$'\r'* ]] || [[ ! "$trimmed_states" =~ ^[0-9]{2}([[:space:]]+[0-9]{2})*$ ]]; then
  exit 1
fi
read -r -a state_args <<< "$trimmed_states"
printf '%s\n' "${state_args[@]}"
"""
    proc = subprocess.run(
        ["bash", "-c", script],
        env={"INPUT_STATES": input_states},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.splitlines() == expected_args


@pytest.mark.parametrize(
    "bad_input_states",
    [
        "4",
        "420",
        "PA",
        "42; echo pwned",
        "42 $(id)",
        "42' OR '1'='1",
        "42\n06",
        "42\r06",
        "\u0664\u0662",
    ],
)
def test_workflow_bash_validation_rejects_invalid_states(bad_input_states: str) -> None:
    script = r"""
LC_ALL=C
trimmed_states="${INPUT_STATES#"${INPUT_STATES%%[![:space:]]*}"}"
trimmed_states="${trimmed_states%"${trimmed_states##*[![:space:]]}"}"
if [[ "$trimmed_states" == *$'\n'* || "$trimmed_states" == *$'\r'* ]] || [[ ! "$trimmed_states" =~ ^[0-9]{2}([[:space:]]+[0-9]{2})*$ ]]; then
  exit 1
fi
"""
    proc = subprocess.run(
        ["bash", "-c", script],
        env={"INPUT_STATES": bad_input_states},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
