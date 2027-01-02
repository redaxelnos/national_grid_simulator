import ast
import hashlib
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
    dossier_path = REPO_ROOT / "grid_domain" / "dossier.py"
    all_sources = [*sources, (dossier_path, dossier_path.read_text(encoding="utf-8"))]
    combined = "\n".join(text for _, text in all_sources)

    assert "from a11y_helpers import" in combined
    assert "•" not in combined
    assert "st.subheader(" not in combined
    assert 'mount_live_region("national-alert-status"' in combined
    assert 'mount_live_region("national-kpi-status"' in combined
    assert 'mount_live_region("national-briefing-status"' in combined
    assert 'mount_live_region("national-capex-status"' in combined

    heading_levels = []
    for _, text in all_sources:
        parsed_tree = ast.parse(text)
        for node in ast.walk(parsed_tree):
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
    dossier_source = (REPO_ROOT / "grid_domain" / "dossier.py").read_text(encoding="utf-8")
    combined = "\n".join([*(text for _, text in _read_simulator_sources()), dossier_source])
    assert 'id="charger_core"' in combined
    assert "Executive Insight:" in combined
    assert "render_viz_summary(" in combined
    assert "render_accessible_table(" in combined
    assert "nat_keyboard_site_selector" in combined


def test_a11y_helpers_has_single_inject_and_heading_definitions():
    helper_source = (REPO_ROOT / "a11y_helpers.py").read_text(encoding="utf-8")
    tree = ast.parse(helper_source)
    func_names = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
    assert func_names.count("inject_a11y_styles") == 1
    assert func_names.count("render_heading") == 1

    for theme in ("dark", "light"):
        fake_st = MagicMock()
        orig_st = a11y_helpers.st
        try:
            a11y_helpers.st = fake_st
            a11y_helpers.inject_a11y_styles(theme=theme)
        finally:
            a11y_helpers.st = orig_st
        css = fake_st.markdown.call_args.args[0]
        assert ".a11y-sr-only" in css
        assert ".a11y-h-compact" in css


def test_render_accessible_chart_renders_chart_summary_and_table():
    df = pd.DataFrame(
        {"Deficit (mi)": [2.4, 1.8]},
        index=pd.Index(["Site 1", "Site 2"], name="Site"),
    )
    rendered_charts = []
    summaries = []
    tables = []

    orig_summary = a11y_helpers.render_viz_summary
    orig_table = a11y_helpers.render_accessible_table
    try:
        a11y_helpers.render_viz_summary = lambda title, summary, **kw: summaries.append(
            (title, summary, kw)
        )
        a11y_helpers.render_accessible_table = lambda data, **kw: tables.append((data.copy(), kw))
        a11y_helpers.render_accessible_chart(
            lambda: rendered_charts.append(df.copy()),
            df,
            title="National Deficit Chart",
            summary_text="Site 1 has 2.4 mi deficit.",
            table_caption="National Deficit Data",
            key_prefix="nat_chart",
            expander_label=None,
        )
    finally:
        a11y_helpers.render_viz_summary = orig_summary
        a11y_helpers.render_accessible_table = orig_table

    assert len(rendered_charts) == 1
    assert len(summaries) == 1
    assert len(tables) == 1
    assert "Site" in tables[0][0].columns


def test_queue_and_flush_live_announcement_across_rerun():
    fake_state = {}
    fake_placeholder = MagicMock()
    fake_container = MagicMock()
    fake_container.empty.return_value = fake_placeholder

    orig_st = a11y_helpers.st
    try:
        a11y_helpers.st = MagicMock(session_state=fake_state)
        a11y_helpers.queue_live_announcement(
            "nat_pending_shortlist", "Shortlist updated: 15 sites."
        )
        region = a11y_helpers.mount_live_region(
            "national-shortlist-status", politeness="polite", container=fake_container
        )
        flushed = a11y_helpers.flush_live_announcement(region, "nat_pending_shortlist")
        assert flushed == "Shortlist updated: 15 sites."
        assert "nat_pending_shortlist" not in fake_state
        rendered = fake_placeholder.markdown.call_args.args[0]
        assert 'role="status"' in rendered
        assert "Shortlist updated: 15 sites." in rendered
    finally:
        a11y_helpers.st = orig_st


def test_national_grid_simulator_headings_lists_shortlist_and_live_regions():
    source = "\n".join(text for _, text in _read_simulator_sources())
    assert "render_semantic_list(" in source
    assert 'key_prefix="national_shortlist_a11y_table"' in source
    assert '"rank": "Rank"' in source
    assert '"suitability_score": "Suitability Score"' in source
    assert 'mount_live_region("national-shortlist-status"' in source
    assert 'mount_live_region("national-render-alert-status"' in source
    assert "### 🎯 Ranked Candidate Shortlist" not in source
    assert "### 📡 Regional Telemetry Briefing" not in source


def _import_simulator_submodule(module_name: str):
    """Import a simulator submodule while isolating tests from db_pool."""
    import importlib
    import sys
    from unittest.mock import patch

    with patch.dict(sys.modules, {"db_pool": MagicMock()}):
        return importlib.import_module(module_name)


def test_live_channel_registry_mounts_flushes_and_deduplicates():
    fake_state: dict[str, object] = {}
    placeholders: list[MagicMock] = []

    def _make_empty():
        ph = MagicMock()
        placeholders.append(ph)
        return ph

    fake_container = MagicMock()
    fake_container.empty.side_effect = _make_empty
    orig_st = a11y_helpers.st
    try:
        a11y_helpers.st = MagicMock(session_state=fake_state)
        a11y_helpers.queue_channel_announcement(
            a11y_helpers.SHORTLIST_STATUS_CHANNEL,
            "Pinned 2 site(s) to comparison basket. 2 of 5 finalists pinned.",
        )
        registry = a11y_helpers.mount_and_flush_live_channels(container=fake_container)
        assert (
            registry.shortlist_live.last_message
            == "Pinned 2 site(s) to comparison basket. 2 of 5 finalists pinned."
        )
        assert a11y_helpers.SHORTLIST_STATUS_CHANNEL.state_key not in fake_state

        # First CAPEX announcement fires; identical rerun is deduplicated.
        first = registry.announce(
            a11y_helpers.CAPEX_STATUS_CHANNEL,
            "Site A: Gross CAPEX $500,000, Net Project CAPEX $350,000.",
        )
        second = registry.announce(
            a11y_helpers.CAPEX_STATUS_CHANNEL,
            "Site A: Gross CAPEX $500,000, Net Project CAPEX $350,000.",
        )
        third = registry.announce(
            a11y_helpers.CAPEX_STATUS_CHANNEL,
            "Site A: Gross CAPEX $700,000, Net Project CAPEX $490,000.",
        )
        assert first is True
        assert second is False
        assert third is True
        assert "700,000" in registry.capex_live.last_message
    finally:
        a11y_helpers.st = orig_st


def test_build_heading_html_badge_renders_outside_heading_tag():
    markup = a11y_helpers.build_heading_html(
        "Side-by-Side Site Comparison (2/5 pinned)",
        level=2,
        visual_level=3,
        emoji="⚖️",
        badge_text="2 of 5 finalists pinned",
        badge_class="comparison-count-pill",
    )
    assert '<div class="a11y-heading-row">' in markup
    assert (
        '<h2 class="a11y-heading a11y-h3"><span aria-hidden="true">⚖️</span> '
        "Side-by-Side Site Comparison (2/5 pinned)</h2>" in markup
    )
    assert '<span class="comparison-count-pill">2 of 5 finalists pinned</span></div>' in markup


def test_heading_hierarchy_has_no_orphaned_h4_or_pseudo_headings():
    dossier_path = REPO_ROOT / "grid_domain" / "dossier.py"
    all_sources = [
        *_read_simulator_sources(),
        (dossier_path, dossier_path.read_text(encoding="utf-8")),
    ]
    combined = "\n".join(text for _, text in all_sources)

    assert "Interconnection & Credit Summary" not in combined
    assert "### ⚖️" not in combined
    assert "#### ⚙️" not in combined
    assert "**📈 Utilization" not in combined
    assert 'st.title("⚡' not in combined
    assert "s.sidebar.header(" not in combined
    assert "st.sidebar.header(" not in combined

    heading_levels: set[int] = set()
    for _, text in all_sources:
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "render_heading"
            ):
                for kw in node.keywords:
                    if kw.arg == "level" and isinstance(kw.value, ast.Constant):
                        heading_levels.add(int(kw.value.value))
    assert {1, 2, 3, 4, 5}.issubset(heading_levels)


def test_no_raw_decorative_emojis_in_widget_labels_across_ui_modules():
    decorative_emojis = (
        "⚡",
        "🎯",
        "🔍",
        "🔄",
        "⬇️",
        "⚠️",
        "🌐",
        "📊",
        "🗺️",
        "🕹️",
        "⚖️",
        "🏆",
        "📐",
        "🧠",
        "🧪",
        "♿",
        "🔎",
        "📌",
        "⌨️",
        "✅",
        "🗑️",
    )
    widget_methods = {"button", "download_button", "expander", "form_submit_button"}
    files = [
        REPO_ROOT / "national_grid_simulator.py",
        REPO_ROOT / "a11y_controls.py",
        REPO_ROOT / "simulator" / "site_dossier.py",
        REPO_ROOT / "simulator" / "sidebar.py",
        REPO_ROOT / "grid_domain" / "dossier.py",
    ]
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in widget_methods
                and node.args
            ):
                label_src = ast.unparse(node.args[0])
                for emoji in decorative_emojis:
                    assert emoji not in label_src, (
                        f"Raw decorative emoji {emoji!r} found in {path.name} "
                        f"{node.func.attr} label: {label_src}"
                    )


def test_capex_recalculation_announces_and_deduplicates_on_capex_channel():
    import grid_domain.dossier as dossier_mod

    class _Ctx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def button(self, *args, **kwargs):
            return False

        def markdown(self, *args, **kwargs):
            return None

        def metric(self, *args, **kwargs):
            return None

    fake_state: dict[str, object] = {}
    ports_value = [4]

    fake_st = MagicMock()
    fake_st.session_state = fake_state
    fake_st.columns.side_effect = lambda spec, **kw: [
        _Ctx() for _ in range(spec if isinstance(spec, int) else len(spec))
    ]
    fake_st.tabs.side_effect = lambda labels: [_Ctx() for _ in labels]
    fake_st.number_input.side_effect = lambda label, **kw: (
        ports_value[0] if "Active Ports" in label else kw.get("value", 10.0)
    )
    fake_st.selectbox.side_effect = lambda label, options, **kw: options[0]
    fake_st.checkbox.side_effect = lambda label, **kw: kw.get("value", True)
    fake_st.button.return_value = False
    fake_st.empty.return_value = MagicMock()

    capex_placeholder = MagicMock()
    capex_container = MagicMock()
    capex_container.empty.return_value = capex_placeholder

    orig_dossier_st = dossier_mod.st
    orig_helper_st = a11y_helpers.st
    try:
        dossier_mod.st = fake_st
        a11y_helpers.st = fake_st
        capex_live = a11y_helpers.mount_live_region(
            "national-capex-status", politeness="polite", container=capex_container
        )
        site = {
            "site_title": "I-79 Pilot Plaza",
            "source_lat": 40.44,
            "source_lon": -79.99,
            "dist_miles": 6.5,
            "trans_dist_miles": 0.4,
            "real_grid_stress": 32.0,
            "is_j40_dac": True,
            "is_30c_eligible": True,
            "site_iso_code": "PJM",
            "site_iso_name": "PJM Interconnection",
            "site_load_display": "68.0% (Live EIA)",
        }
        dossier_mod.render_site_dossier(site, "candidate", capex_live=capex_live)
        first_msg = capex_live.last_message
        assert "I-79 Pilot Plaza" in first_msg
        assert "Gross CAPEX" in first_msg
        assert "Section 30C credit" in first_msg
        assert "Net Project CAPEX" in first_msg
        calls_after_first = capex_placeholder.markdown.call_count

        # Unchanged rerun should not re-announce
        dossier_mod.render_site_dossier(site, "candidate", capex_live=capex_live)
        assert capex_placeholder.markdown.call_count == calls_after_first

        # Changing ports triggers a new announcement
        ports_value[0] = 8
        dossier_mod.render_site_dossier(site, "candidate", capex_live=capex_live)
        assert capex_placeholder.markdown.call_count == calls_after_first + 1
        assert "8 x" in capex_live.last_message
    finally:
        dossier_mod.st = orig_dossier_st
        a11y_helpers.st = orig_helper_st


def test_comparison_panel_renders_unique_site_buttons_and_queues_announcements():
    site_dossier = _import_simulator_submodule("simulator.site_dossier")
    button_labels: list[str] = []
    fake_state: dict[str, object] = {}

    class _FakeCol:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def button(self, label, **kwargs):
            button_labels.append(label)
            return label == "Remove Alpha Station"

        def metric(self, *args, **kwargs):
            return None

    def _fake_button(label, **kwargs):
        button_labels.append(label)
        return label == "Remove Alpha Station"

    fake_st = MagicMock()
    fake_st.session_state = fake_state
    fake_st.columns.side_effect = lambda spec, **kw: [
        _FakeCol() for _ in range(spec if isinstance(spec, int) else len(spec))
    ]
    fake_st.tabs.side_effect = lambda labels, **kw: [_FakeCol() for _ in labels]
    fake_st.button.side_effect = _fake_button

    basket = [
        {
            "site_title": "Alpha Station",
            "source_lat": 40.4,
            "source_lon": -79.9,
            "suitability_score": 88.5,
            "dist_miles": 7.1,
            "trans_dist_miles": 0.3,
            "real_grid_stress": 25.0,
        },
        {
            "site_title": "Bravo Plaza",
            "source_lat": 40.5,
            "source_lon": -80.1,
            "suitability_score": 81.2,
            "dist_miles": 5.4,
            "trans_dist_miles": 0.8,
            "real_grid_stress": 40.0,
        },
    ]

    orig_sd_st = site_dossier.st
    orig_helper_st = a11y_helpers.st
    try:
        site_dossier.st = fake_st
        a11y_helpers.st = fake_st
        site_dossier._render_comparison_panel(basket, "PJM")
        assert "Zoom to Alpha Station" in button_labels
        assert "Remove Alpha Station" in button_labels
        assert "Zoom to Bravo Plaza" in button_labels
        assert "Remove Bravo Plaza" in button_labels
        pending = fake_state.get(a11y_helpers.SHORTLIST_STATUS_CHANNEL.state_key, "")
        assert "Removed Alpha Station" in str(pending)
        assert "1 of 5 finalists pinned" in str(pending)
    finally:
        site_dossier.st = orig_sd_st
        a11y_helpers.st = orig_helper_st


def test_accessible_candidates_table_renders_chargers_in_hubs_only_mode():
    site_dossier = _import_simulator_submodule("simulator.site_dossier")
    markdown_outputs: list[str] = []

    class _ExpanderCtx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    fake_st = MagicMock()
    fake_st.expander.return_value = _ExpanderCtx()
    fake_st.markdown.side_effect = lambda body, **kw: markdown_outputs.append(str(body))

    chargers_df = pd.DataFrame(
        [
            {
                "site_title": "Pittsburgh Supercharger",
                "ev_network": "Tesla",
                "ports_display": "12 DCFC ports",
                "lat": 40.4406,
                "lon": -79.9959,
            }
        ]
    )

    orig_sd_st = site_dossier.st
    orig_helper_st = a11y_helpers.st
    try:
        site_dossier.st = fake_st
        a11y_helpers.st = fake_st
        site_dossier.render_accessible_candidates_table(pd.DataFrame(), chargers_df=chargers_df)
        combined_html = "\n".join(markdown_outputs)
        assert "<table" in combined_html
        assert "<caption>Active EV Charging Hubs" in combined_html
        assert '<th scope="col">Hub Name</th>' in combined_html
        assert '<th scope="col">EV Network</th>' in combined_html
        assert "Pittsburgh Supercharger" in combined_html
    finally:
        site_dossier.st = orig_sd_st
        a11y_helpers.st = orig_helper_st


def test_sidebar_upload_validation_announces_and_renders_issues_companion_table():
    sidebar_mod = _import_simulator_submodule("simulator.sidebar")
    from grid_domain import CONTROL_UPLOAD_CUSTOM_SITES

    markdown_outputs: list[str] = []
    fake_state: dict[str, object] = {}

    class _Ctx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _UploadedFile:
        name = "test_sites.csv"

        def __init__(self, payload: bytes) -> None:
            self._payload = payload
            self.size = len(payload)

        def getvalue(self) -> bytes:
            return self._payload

    csv_bytes = b"site_name,latitude,longitude\nValid Site,40.44,-79.99\nBad Site,999.0,-79.99\n"
    uploaded = _UploadedFile(csv_bytes)

    fake_st = MagicMock()
    fake_st.session_state = fake_state
    fake_st.markdown.side_effect = lambda body, **kw: markdown_outputs.append(str(body))
    fake_st.sidebar.radio.side_effect = [
        CONTROL_UPLOAD_CUSTOM_SITES,
        "Grid Stress & Substation Deficit",
        "Comparative (Both Layers)",
    ]
    fake_st.radio.side_effect = lambda label, options, index=0, **kw: options[index]
    fake_st.sidebar.file_uploader.return_value = uploaded
    fake_st.sidebar.selectbox.side_effect = lambda label, options, index=0, **kw: options[index]
    fake_st.selectbox.side_effect = lambda label, options, index=0, **kw: options[index]
    fake_st.sidebar.columns.side_effect = lambda n: [_Ctx() for _ in range(n)]
    fake_st.sidebar.expander.return_value = _Ctx()
    fake_st.sidebar.slider.side_effect = lambda label, *args, **kw: kw.get(
        "value", args[2] if len(args) >= 3 else 50
    )
    fake_st.slider.side_effect = lambda label, *args, **kw: kw.get(
        "value", args[2] if len(args) >= 3 else 50
    )
    fake_st.sidebar.checkbox.side_effect = lambda label, **kw: kw.get("value", False)
    fake_st.checkbox.side_effect = lambda label, **kw: kw.get("value", False)
    fake_st.multiselect.return_value = []

    fake_container = MagicMock()
    fake_container.empty.side_effect = lambda: MagicMock()

    orig_helper_st = a11y_helpers.st
    try:
        a11y_helpers.st = fake_st
        registry = a11y_helpers.mount_and_flush_live_channels(container=fake_container)
        sidebar_mod.render_sidebar(st_mod=fake_st, live_channels=registry)
        assert "1 valid sites ready" in registry.shortlist_live.last_message
        assert "1 row(s) skipped" in registry.shortlist_live.last_message
        combined_html = "\n".join(markdown_outputs)
        assert "<caption>Skipped Custom Site Rows" in combined_html
        assert '<th scope="col">' in combined_html
    finally:
        a11y_helpers.st = orig_helper_st


def test_render_heading_clamps_out_of_range_levels():
    cases = [
        (0, "h1"),
        (-2, "h1"),
        (2, "h2"),
        (7, "h6"),
        (99, "h6"),
    ]
    for raw_level, expected_tag in cases:
        fake_container = MagicMock()
        a11y_helpers.render_heading("Section Title", level=raw_level, container=fake_container)
        fake_container.markdown.assert_called_once()
        rendered, kwargs = (
            fake_container.markdown.call_args.args[0],
            fake_container.markdown.call_args.kwargs,
        )
        assert rendered.startswith(f"<{expected_tag} ")
        assert rendered.endswith(f"</{expected_tag}>")
        assert kwargs.get("unsafe_allow_html") is True


def test_a11y_helpers_matches_synced_checksum():
    checksum_path = REPO_ROOT / "a11y_helpers.sha256"
    expected = checksum_path.read_text(encoding="utf-8").strip().split()[0]
    actual = hashlib.sha256((REPO_ROOT / "a11y_helpers.py").read_bytes()).hexdigest()
    assert actual == expected, (
        f"a11y_helpers.py checksum mismatch: expected {expected}, got {actual}. "
        "Synchronize a11y_helpers.py and a11y_helpers.sha256 across both "
        "national_grid_simulator and econ_dev."
    )


def test_all_dataframe_modules_pair_with_accessible_tables_ast():
    scan_paths = [
        REPO_ROOT / "national_grid_simulator.py",
        *sorted((REPO_ROOT / "simulator").rglob("*.py")),
        *sorted((REPO_ROOT / "grid_domain").rglob("*.py")),
    ]
    dataframe_modules: list[Path] = []
    key_prefixes_by_file: dict[str, set[str]] = {}

    for path in scan_paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        has_dataframe_call = False
        has_accessible_table_call = False
        found_prefixes: set[str] = set()

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr == "dataframe":
                has_dataframe_call = True
            func_name = (
                func.id
                if isinstance(func, ast.Name)
                else func.attr
                if isinstance(func, ast.Attribute)
                else ""
            )
            if func_name in {"render_accessible_table", "render_accessible_candidates_table"}:
                has_accessible_table_call = True
            for kw in node.keywords:
                if (
                    kw.arg == "key_prefix"
                    and isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, str)
                ):
                    found_prefixes.add(kw.value.value)

        rel_path = path.relative_to(REPO_ROOT).as_posix()
        key_prefixes_by_file[rel_path] = found_prefixes
        if has_dataframe_call:
            dataframe_modules.append(path)
            assert has_accessible_table_call, (
                f"{rel_path} calls .dataframe(...) without pairing it with "
                "render_accessible_table (or render_accessible_candidates_table)."
            )

    assert dataframe_modules, "Expected at least one module calling .dataframe("
    assert {
        "comparison_fin_matrix_a11y_table",
        "comparison_grid_matrix_a11y_table",
        "comparison_rfp_a11y_table",
        "comparison_prov_a11y_table",
    }.issubset(key_prefixes_by_file["simulator/site_dossier.py"])
    assert {
        "dossier_prov_a11y_table",
        "dossier_eia_rates_a11y_table",
    }.issubset(key_prefixes_by_file["grid_domain/dossier.py"])


def test_comparison_panel_renders_semantic_html_tables_tabbed_and_fallback():
    site_dossier = _import_simulator_submodule("simulator.site_dossier")

    basket = [
        {
            "site_title": "Alpha Station",
            "source_lat": 40.4,
            "source_lon": -79.9,
            "suitability_score": 88.5,
            "dist_miles": 7.1,
            "trans_dist_miles": 0.3,
            "real_grid_stress": 25.0,
        },
        {
            "site_title": "Bravo Plaza",
            "source_lat": 40.5,
            "source_lon": -80.1,
            "suitability_score": 81.2,
            "dist_miles": 5.4,
            "trans_dist_miles": 0.8,
            "real_grid_stress": 40.0,
        },
    ]

    rfp_df = pd.DataFrame(
        [
            {"Site": "Alpha Station", "Cost Index": "1.04x", "Energy Rate": "$0.14/kWh"},
            {"Site": "Bravo Plaza", "Cost Index": "0.98x", "Energy Rate": "$0.13/kWh"},
        ]
    )
    prov_df = pd.DataFrame(
        [
            {
                "Site": "Alpha Station",
                "Domain": "Tariff",
                "Agency": "EIA",
                "Status": "VERIFIED",
            }
        ]
    )

    def _run_branch(*, with_tabs: bool) -> tuple[list[str], list[str], int]:
        markdown_outputs: list[str] = []
        recorded_prefixes: list[str] = []
        expander_depth = [0]
        max_expander_depth = [0]

        class _Ctx:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def button(self, *args, **kwargs):
                return False

            def metric(self, *args, **kwargs):
                return None

        class _ExpanderCtx:
            def __enter__(self):
                expander_depth[0] += 1
                max_expander_depth[0] = max(max_expander_depth[0], expander_depth[0])
                return self

            def __exit__(self, *args):
                expander_depth[0] -= 1
                return False

        fake_st = MagicMock()
        fake_st.session_state = {}
        fake_st.columns.side_effect = lambda spec, **kw: [
            _Ctx() for _ in range(spec if isinstance(spec, int) else len(spec))
        ]
        if with_tabs:
            fake_st.tabs.side_effect = lambda labels, **kw: [_Ctx() for _ in labels]
        else:
            fake_st.tabs = None
        fake_st.expander.side_effect = lambda *args, **kw: _ExpanderCtx()
        fake_st.button.return_value = False
        fake_st.markdown.side_effect = lambda body, **kw: markdown_outputs.append(str(body))

        orig_sd_st = site_dossier.st
        orig_helper_st = a11y_helpers.st
        orig_render_a11y = site_dossier.render_accessible_table
        orig_rfp_builder = site_dossier._build_rfp_benchmark_dataframes

        def _spy_render_accessible_table(*args, **kwargs):
            recorded_prefixes.append(str(kwargs.get("key_prefix", "")))
            return orig_render_a11y(*args, **kwargs)

        try:
            site_dossier.st = fake_st
            a11y_helpers.st = fake_st
            site_dossier.render_accessible_table = _spy_render_accessible_table
            site_dossier._build_rfp_benchmark_dataframes = lambda b, intel: (
                rfp_df,
                prov_df,
                ["Sample RFP justification"],
            )
            site_dossier._render_comparison_panel(basket, "PJM")
        finally:
            site_dossier.st = orig_sd_st
            a11y_helpers.st = orig_helper_st
            site_dossier.render_accessible_table = orig_render_a11y
            site_dossier._build_rfp_benchmark_dataframes = orig_rfp_builder

        return markdown_outputs, recorded_prefixes, max_expander_depth[0]

    tabbed_html_list, tabbed_prefixes, tabbed_max_depth = _run_branch(with_tabs=True)
    assert tabbed_max_depth == 1, "Comparison tables must not nest st.expander calls"
    assert len(tabbed_prefixes) == len(set(tabbed_prefixes)) == 4
    assert set(tabbed_prefixes) == {
        "comparison_fin_matrix_a11y_table",
        "comparison_grid_matrix_a11y_table",
        "comparison_rfp_a11y_table",
        "comparison_prov_a11y_table",
    }
    tabbed_html = "\n".join(tabbed_html_list)
    assert '<table class="a11y-data-table">' in tabbed_html
    assert 'role="region"' in tabbed_html
    assert '<th scope="col">' in tabbed_html
    assert "<caption>Full CAPEX and 5-Year Pro-Forma Comparison Matrix" in tabbed_html
    assert "<caption>Spatial, Grid Telemetry, and Policy Comparison Matrix" in tabbed_html
    assert "<caption>Federal Cost Index, Tariffs, and Competitive RFP Comparison" in tabbed_html
    assert "<caption>Comparison Data Provenance and Audit Trail" in tabbed_html

    fallback_html_list, fallback_prefixes, fallback_max_depth = _run_branch(with_tabs=False)
    assert fallback_max_depth == 1
    assert len(fallback_prefixes) == len(set(fallback_prefixes)) == 2
    assert set(fallback_prefixes) == {
        "comparison_fin_matrix_a11y_table",
        "comparison_grid_matrix_a11y_table",
    }
    fallback_html = "\n".join(fallback_html_list)
    assert "<caption>Full CAPEX and 5-Year Pro-Forma Comparison Matrix" in fallback_html
    assert "<caption>Spatial, Grid Telemetry, and Policy Comparison Matrix" in fallback_html
    assert '<th scope="col">' in fallback_html


def test_candidate_dossier_provenance_renders_semantic_html_table():
    import grid_domain.dossier as dossier_mod

    markdown_outputs: list[str] = []
    recorded_prefixes: list[str] = []
    expander_depth = [0]
    max_expander_depth = [0]

    class _Ctx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def button(self, *args, **kwargs):
            return False

        def markdown(self, *args, **kwargs):
            return None

        def metric(self, *args, **kwargs):
            return None

    class _ExpanderCtx:
        def __enter__(self):
            expander_depth[0] += 1
            max_expander_depth[0] = max(max_expander_depth[0], expander_depth[0])
            return self

        def __exit__(self, *args):
            expander_depth[0] -= 1
            return False

    fake_st = MagicMock()
    fake_st.session_state = {}
    fake_st.columns.side_effect = lambda spec, **kw: [
        _Ctx() for _ in range(spec if isinstance(spec, int) else len(spec))
    ]
    fake_st.tabs.side_effect = lambda labels: [_Ctx() for _ in labels]
    fake_st.expander.side_effect = lambda *args, **kw: _ExpanderCtx()
    fake_st.number_input.side_effect = lambda label, **kw: kw.get("value", 4)
    fake_st.selectbox.side_effect = lambda label, options, **kw: options[0]
    fake_st.checkbox.side_effect = lambda label, **kw: kw.get("value", True)
    fake_st.button.return_value = False
    fake_st.empty.return_value = MagicMock()
    fake_st.markdown.side_effect = lambda body, **kw: markdown_outputs.append(str(body))

    site = {
        "site_title": "I-79 Pilot Plaza",
        "source_lat": 40.44,
        "source_lon": -79.99,
        "dist_miles": 6.5,
        "trans_dist_miles": 0.4,
        "real_grid_stress": 32.0,
        "is_j40_dac": True,
        "is_30c_eligible": True,
        "site_iso_code": "PJM",
        "site_iso_name": "PJM Interconnection",
        "status": "EV Charging Desert",
        "insight": "High corridor traffic with low charger density.",
    }

    orig_dossier_st = dossier_mod.st
    orig_helper_st = a11y_helpers.st
    orig_render_a11y = dossier_mod.render_accessible_table

    def _spy_render_accessible_table(*args, **kwargs):
        recorded_prefixes.append(str(kwargs.get("key_prefix", "")))
        return orig_render_a11y(*args, **kwargs)

    try:
        dossier_mod.st = fake_st
        a11y_helpers.st = fake_st
        dossier_mod.render_accessible_table = _spy_render_accessible_table
        dossier_mod.render_site_dossier(
            site,
            "candidate",
            iso_loads={"PJM": (32.0, False, "2026-01-01T00:00:00Z")},
        )
    finally:
        dossier_mod.st = orig_dossier_st
        a11y_helpers.st = orig_helper_st
        dossier_mod.render_accessible_table = orig_render_a11y

    assert max_expander_depth[0] == 1, "Dossier provenance must not nest st.expander calls"
    assert "dossier_prov_a11y_table" in recorded_prefixes
    combined_html = "\n".join(markdown_outputs)
    assert '<table class="a11y-data-table">' in combined_html
    assert "<caption>Site Dossier Data Provenance and Audit Trail" in combined_html
    assert 'role="region"' in combined_html
    assert '<th scope="col">Domain</th>' in combined_html


def test_eia_rates_cache_tool_renders_paginated_semantic_html_table():
    import grid_domain.dossier as dossier_mod

    markdown_outputs: list[str] = []
    recorded_prefixes: list[str] = []
    pagination_keys: list[str] = []
    expander_depth = [0]
    max_expander_depth = [0]

    class _Ctx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _ExpanderCtx:
        def __enter__(self):
            expander_depth[0] += 1
            max_expander_depth[0] = max(max_expander_depth[0], expander_depth[0])
            return self

        def __exit__(self, *args):
            expander_depth[0] -= 1
            return False

    sample_states = {
        f"S{idx:02d}": {
            "state_abbr": f"S{idx:02d}",
            "state_name": f"State {idx:02d}",
            "period": "2026-01",
            "price_cents_kwh": round(10.0 + idx * 0.25, 2),
            "price_usd_kwh": round(0.10 + idx * 0.0025, 4),
        }
        for idx in range(1, 21)
    }

    fake_st = MagicMock()
    fake_st.session_state = {"eia_51_state_export_payload": {"states": sample_states}}
    fake_st.columns.side_effect = lambda spec, **kw: [
        _Ctx() for _ in range(spec if isinstance(spec, int) else len(spec))
    ]
    fake_st.expander.side_effect = lambda *args, **kw: _ExpanderCtx()
    fake_st.button.return_value = False
    fake_st.download_button.return_value = False
    fake_st.markdown.side_effect = lambda body, **kw: markdown_outputs.append(str(body))

    def _fake_number_input(label, **kw):
        if "key" in kw:
            pagination_keys.append(str(kw["key"]))
        return kw.get("value", 1)

    fake_st.number_input.side_effect = _fake_number_input

    orig_dossier_st = dossier_mod.st
    orig_helper_st = a11y_helpers.st
    orig_render_a11y = dossier_mod.render_accessible_table

    def _spy_render_accessible_table(*args, **kwargs):
        recorded_prefixes.append(str(kwargs.get("key_prefix", "")))
        return orig_render_a11y(*args, **kwargs)

    try:
        dossier_mod.st = fake_st
        a11y_helpers.st = fake_st
        dossier_mod.render_accessible_table = _spy_render_accessible_table
        dossier_mod._render_eia_rates_cache_tool()
    finally:
        dossier_mod.st = orig_dossier_st
        a11y_helpers.st = orig_helper_st
        dossier_mod.render_accessible_table = orig_render_a11y

    assert max_expander_depth[0] == 1, "EIA cache tool must not nest st.expander calls"
    assert recorded_prefixes == ["dossier_eia_rates_a11y_table"]
    assert "dossier_eia_rates_a11y_table_page" in pagination_keys
    combined_html = "\n".join(markdown_outputs)
    assert '<table class="a11y-data-table">' in combined_html
    assert "<caption>EIA 51-State Commercial Electricity Rates Preview" in combined_html
    assert 'role="region"' in combined_html
    assert '<th scope="col">State</th>' in combined_html
    assert '<th scope="col">$/kWh</th>' in combined_html
