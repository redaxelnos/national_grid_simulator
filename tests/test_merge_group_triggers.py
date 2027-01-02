#!/usr/bin/env python3
"""Tests verifying PR verification workflows declare merge_group triggers."""

from __future__ import annotations

import unittest
from pathlib import Path

WORKFLOWS_DIR = Path(__file__).resolve().parent.parent / ".github" / "workflows"


class MergeGroupTriggersTest(unittest.TestCase):
    def test_pr_verification_workflows_declare_merge_group(self) -> None:
        for wf_name in ("ci.yml", "data-contract-check.yml", "docs-check.yml"):
            text = (WORKFLOWS_DIR / wf_name).read_text(encoding="utf-8")
            self.assertRegex(text, r"(?m)^  merge_group:\s*$", f"{wf_name} missing merge_group:")
            self.assertIn(
                "cancel-in-progress: ${{ github.event_name == 'pull_request' }}",
                text,
                f"{wf_name} must restrict cancel-in-progress to pull_request events",
            )


if __name__ == "__main__":
    unittest.main()
