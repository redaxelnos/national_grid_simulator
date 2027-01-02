#!/usr/bin/env python3
"""Tests enforcing immutable commit-SHA pinning for GitHub Actions workflows."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS_DIR = ROOT / ".github" / "workflows"

# Matches a YAML key whose value starts a block scalar (e.g., `run: |`, `body: >-`).
BLOCK_SCALAR_START_RE = re.compile(r"^(\s*)(?:-\s+)?[^#\s][^:]*:\s*[|>][0-9+-]*\s*(?:#.*)?$")
USES_LINE_RE = re.compile(r"^(?:-\s+)?uses\s*:\s*(.+)$")
FULL_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
LEGACY_V6_COMMENT_RE = re.compile(r"^v6(?:\b|\.)", re.IGNORECASE)

CONSISTENT_ACTIONS = (
    "actions/checkout",
    "actions/setup-python",
)


def _split_value_and_comment(raw_value: str) -> tuple[str, str]:
    """Split a YAML scalar value and any trailing inline `# ...` comment."""
    stripped = raw_value.strip()
    if not stripped or stripped.startswith("#"):
        return "", ""
    parts = re.split(r"\s+#", stripped, maxsplit=1)
    value = parts[0].strip()
    comment = parts[1].strip() if len(parts) > 1 else ""
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1].strip()
    return value, comment


def extract_remote_workflow_uses(content: str) -> list[tuple[int, str, str]]:
    """Return `(line_no, uses_value, inline_comment)` for remote `uses:` entries.

    Ignores comment-only lines, YAML block scalars (such as `run: |`), and local
    reusable/composite actions whose path starts with `./`.
    """
    entries: list[tuple[int, str, str]] = []
    block_scalar_indent: int | None = None

    for line_no, line in enumerate(content.splitlines(), start=1):
        stripped = line.strip()
        indent = len(line) - len(line.lstrip(" "))

        if block_scalar_indent is not None:
            if not stripped or indent > block_scalar_indent:
                continue
            block_scalar_indent = None

        if not stripped or stripped.startswith("#"):
            continue

        block_match = BLOCK_SCALAR_START_RE.match(line)
        if block_match:
            block_scalar_indent = len(block_match.group(1))
            continue

        uses_match = USES_LINE_RE.match(stripped)
        if not uses_match:
            continue

        uses_value, comment = _split_value_and_comment(uses_match.group(1))
        if not uses_value or uses_value.startswith("./"):
            continue

        entries.append((line_no, uses_value, comment))

    return entries


def find_unpinned_uses(content: str) -> list[tuple[int, str, str]]:
    """Return `(line_no, uses_value, reason)` for remote `uses:` not pinned to a 40-char SHA."""
    violations: list[tuple[int, str, str]] = []
    for line_no, uses_value, _comment in extract_remote_workflow_uses(content):
        if "@" not in uses_value:
            violations.append((line_no, uses_value, "missing '@<commit-sha>' ref"))
            continue
        _action, ref = uses_value.rsplit("@", 1)
        if not FULL_COMMIT_SHA_RE.fullmatch(ref):
            violations.append(
                (
                    line_no,
                    uses_value,
                    f"expected 40-character lowercase hex commit SHA, got {ref!r}",
                )
            )
    return violations


def find_action_consistency_violations(
    workflows: dict[str, str],
    tracked_actions: tuple[str, ...] = CONSISTENT_ACTIONS,
) -> list[str]:
    """Verify tracked actions share a single SHA pin across workflows and do not use v6."""
    pins_by_action: dict[str, dict[str, list[str]]] = {action: {} for action in tracked_actions}
    violations: list[str] = []

    for workflow_name, content in sorted(workflows.items()):
        for line_no, uses_value, comment in extract_remote_workflow_uses(content):
            action, sep, ref = uses_value.rpartition("@")
            if not sep or action not in pins_by_action:
                continue
            location = f"{workflow_name}:{line_no}"
            if ref.lower() == "v6" or ref.lower().startswith("v6."):
                violations.append(f"{location}: legacy v6 tag forbidden ({uses_value})")
            if comment and LEGACY_V6_COMMENT_RE.match(comment):
                violations.append(
                    f"{location}: legacy v6 version comment forbidden ({uses_value} # {comment})"
                )
            pins_by_action[action].setdefault(ref, []).append(location)

    for action, ref_locations in pins_by_action.items():
        if not ref_locations:
            violations.append(f"Expected at least one reference to {action} across workflows")
        elif len(ref_locations) > 1:
            summary = ", ".join(
                f"{ref} ({', '.join(locs)})" for ref, locs in sorted(ref_locations.items())
            )
            violations.append(f"{action} has inconsistent pins across workflows: {summary}")

    return violations


class WorkflowActionPinsTest(unittest.TestCase):
    def _load_workflows(self) -> dict[str, str]:
        workflow_files = sorted(
            [*WORKFLOWS_DIR.glob("*.yml"), *WORKFLOWS_DIR.glob("*.yaml")],
        )
        self.assertTrue(workflow_files, f"No workflow files found under {WORKFLOWS_DIR}")
        return {
            str(path.relative_to(ROOT)): path.read_text(encoding="utf-8") for path in workflow_files
        }

    def test_all_workflows_pin_remote_actions_to_full_commit_sha(self) -> None:
        workflows = self._load_workflows()
        failures: list[str] = []
        total_remote_uses = 0

        for rel_path, content in workflows.items():
            remote_uses = extract_remote_workflow_uses(content)
            total_remote_uses += len(remote_uses)
            for line_no, uses_value, reason in find_unpinned_uses(content):
                failures.append(f"{rel_path}:{line_no} ({uses_value}): {reason}")

        self.assertGreater(total_remote_uses, 0, "Expected at least one remote uses: entry")
        self.assertEqual(
            failures,
            [],
            "Found GitHub Actions steps not pinned to a 40-character lowercase hex SHA:\n"
            + "\n".join(failures),
        )

    def test_checkout_and_setup_python_share_consistent_pins_without_v6(self) -> None:
        workflows = self._load_workflows()
        violations = find_action_consistency_violations(workflows)
        self.assertEqual(
            violations,
            [],
            "Found inconsistent or legacy v6 action pins across workflows:\n"
            + "\n".join(violations),
        )

    def test_validator_accepts_sha_pins_and_ignores_local_actions_comments_and_blocks(
        self,
    ) -> None:
        sample = """
jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      # uses: actions/checkout@v6
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
      - name: Setup Python
        uses: "actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0" # v7.1.0
      - name: Local composite action
        uses: ./.github/actions/custom-check
      - name: Quoted local action
        uses: './.github/actions/other-check'
      - name: Shell script mentioning uses
        run: |
          echo "uses: actions/checkout@v6"
"""
        self.assertEqual(find_unpinned_uses(sample), [])
        self.assertEqual(find_action_consistency_violations({"sample.yml": sample}), [])

    def test_validator_rejects_mutable_tags_short_shas_uppercase_and_missing_ref(self) -> None:
        sample = """
jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v6
      - uses: actions/setup-python@main
      - uses: actions/upload-artifact@cf430e03
      - uses: actions/download-artifact@9000827CCBA6BDAB643E8B6FD33AC0654AEF8333
      - uses: peter-evans/create-pull-request
"""
        violations = find_unpinned_uses(sample)
        self.assertEqual(
            [uses_val for _, uses_val, _ in violations],
            [
                "actions/checkout@v6",
                "actions/setup-python@main",
                "actions/upload-artifact@cf430e03",
                "actions/download-artifact@9000827CCBA6BDAB643E8B6FD33AC0654AEF8333",
                "peter-evans/create-pull-request",
            ],
        )

    def test_consistency_validator_rejects_mismatched_shas_and_v6_regressions(self) -> None:
        workflows = {
            "a.yml": (
                "steps:\n"
                "  - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1\n"
                "  - uses: actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0 # v7.1.0\n"
            ),
            "b.yml": (
                "steps:\n"
                "  - uses: actions/checkout@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa # v6.0.0\n"
                "  - uses: actions/setup-python@v6\n"
            ),
        }
        violations = find_action_consistency_violations(workflows)
        self.assertTrue(any("legacy v6 version comment" in v for v in violations))
        self.assertTrue(any("legacy v6 tag" in v for v in violations))
        self.assertTrue(any("actions/checkout has inconsistent pins" in v for v in violations))
        self.assertTrue(any("actions/setup-python has inconsistent pins" in v for v in violations))


if __name__ == "__main__":
    unittest.main()
