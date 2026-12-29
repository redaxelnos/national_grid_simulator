import ast
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd

import a11y_helpers

REPO_ROOT = Path(__file__).resolve().parents[1]


def _read_simulator_sources() -> list[tuple[Path, str]]:
    files = [
        REPO_ROOT / "national_grid_simulator.py",
        *sorted((REPO_ROOT / "simulator").glob("*.py")),
    ]
    return [(path, path.read_text(encoding="utf-8")) for path in files]


def test_build_heading_html_decouples_semantic_and_visual_levels():
    html_out = a11y_helpers.build_heading_html("Briefing <Panel>", level=2, visual_level=3)
    assert html_out == '<h2 class="a11y-heading a11y-h3">Briefing &lt;Panel&gt;</h2>'


def test_format_markdown_list_removes_unicode_bullets():
    md = a11y_helpers.format_markdown_list(
        ["• **Jurisdiction:** PJM", "• **Basemap:** Voyager"],
        intro="**Active Filter Telemetry Actions:**",
    )
    assert "•" not in md
    assert (
        md
        == "**Active Filter Telemetry Actions:**\n\n- **Jurisdiction:** PJM\n- **Basemap:** Voyager"
    )


def test_live_region_politeness_and_roles():
    fake_placeholder = MagicMock()
    fake_container = MagicMock()
    fake_container.empty.return_value = fake_placeholder

    alert_region = a11y_helpers.mount_live_region(
        "national-alert-status", politeness="assertive", container=fake_container
    )
    alert_region.announce("No sites found within the active boundary.")
    rendered = fake_placeholder.markdown.call_args.args[0]
    assert 'role="alert"' in rendered
    assert 'aria-live="assertive"' in rendered
    assert 'aria-atomic="true"' in rendered


def test_national_grid_simulator_has_no_unicode_bullets_and_uses_helpers():
    sources = _read_simulator_sources()
    combined = "\n".join(text for _, text in sources)

    assert "from a11y_helpers import" in combined
    assert "•" not in combined
    assert "st.subheader(" not in combined
    assert 'mount_live_region("national-alert-status"' in combined
    assert 'mount_live_region("national-kpi-status"' in combined
    assert 'mount_live_region("national-briefing-status"' in combined
    assert 'mount_live_region("national-capex-status"' in combined

    heading_levels = []
    for _, text in sources:
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "render_heading"
            ):
                heading_levels.extend(
                    kw.value.value
                    for kw in node.keywords
                    if kw.arg == "level" and isinstance(kw.value, ast.Constant)
                )
    assert 2 in heading_levels
    assert 3 in heading_levels
    assert 4 in heading_levels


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
        column_labels={
            "site_title": "Site Name",
            "status": "Classification",
            "insight": "Executive Insight",
        },
    )
    assert "<caption>National Candidate Sites</caption>" in markup
    assert '<th scope="col">Executive Insight</th>' in markup
    assert "Ready to Build" in markup


def test_national_grid_simulator_surfaces_insight_and_hides_emojis():
    combined = "\n".join(text for _, text in _read_simulator_sources())
    assert 'id="charger_core"' in combined
    assert "Executive Insight" in combined
    assert "render_viz_summary(" in combined
    assert "render_accessible_table(" in combined
    assert "nat_keyboard_site_selector" in combined
