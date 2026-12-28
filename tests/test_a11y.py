import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import a11y_helpers


def test_decorative_icon_hides_emoji_from_assistive_tech():
    rendered = a11y_helpers.decorative_icon("🎯")
    assert 'aria-hidden="true"' in rendered
    assert "🎯" in rendered


def test_build_summary_html_has_region_and_live_attributes():
    markup = a11y_helpers.build_summary_html(
        "3D National Grid Telemetry Map Summary",
        "Governing jurisdiction: PJM. Showing 10 sites.",
    )
    assert 'role="region"' in markup
    assert 'aria-live="polite"' in markup
    assert "Governing jurisdiction: PJM." in markup


def test_build_accessible_table_html_renders_caption_and_scope():
    df = pd.DataFrame(
        [
            {
                "site_title": "Hub 1",
                "status": "Prime Interconnection",
                "insight": "Ready to Build: High-voltage corridor stable (0.4mi).",
            }
        ]
    )
    markup = a11y_helpers.build_accessible_table_html(
        df,
        caption="National Candidate Sites",
        columns=["site_title", "status", "insight"],
        column_labels={"site_title": "Site Name", "status": "Classification", "insight": "Executive Insight"},
    )
    assert "<caption>National Candidate Sites</caption>" in markup
    assert '<th scope="col">Executive Insight</th>' in markup
    assert "Ready to Build" in markup


def test_national_grid_simulator_surfaces_insight_and_hides_emojis():
    source = (REPO_ROOT / "national_grid_simulator.py").read_text(encoding="utf-8")
    assert 'id="charger_core"' in source
    assert "Executive Insight:" in source
    assert "render_viz_summary(" in source
    assert "render_accessible_table(" in source
    assert "nat_keyboard_site_selector" in source
