"""Unit tests for national_grid_simulator theme, typography, badges, lists, elevation clipping, and dynamic zoom."""

from __future__ import annotations

import ast
import math
import re
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = REPO_ROOT / "national_grid_simulator.py"
CONFIG_PATH = REPO_ROOT / ".streamlit" / "config.toml"


def _load_pure_symbols():
    """Extract ISO_FOOTPRINTS and compute_zoom_for_bounds without running Streamlit top-level UI calls."""
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    ns = {"math": math}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "ISO_FOOTPRINTS":
                    exec(compile(ast.Module(body=[node], type_ignores=[]), str(APP_PATH), "exec"), ns)
        elif isinstance(node, ast.FunctionDef) and node.name == "compute_zoom_for_bounds":
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(APP_PATH), "exec"), ns)
    return ns["ISO_FOOTPRINTS"], ns["compute_zoom_for_bounds"]


def test_streamlit_config_declares_dark_theme_and_preserves_server() -> None:
    assert CONFIG_PATH.is_file(), ".streamlit/config.toml must exist"
    config = tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    assert config.get("server", {}).get("maxMessageSize") == 500
    theme = config.get("theme", {})
    assert theme.get("base") == "dark"
    assert theme.get("backgroundColor") == "#0d1117"
    assert theme.get("secondaryBackgroundColor") == "#161b22"
    assert theme.get("textColor") == "#c9d1d9"
    assert theme.get("primaryColor") == "#58a6ff"


def test_no_stapp_override_or_neon_green_metric_css() -> None:
    src = APP_PATH.read_text(encoding="utf-8")
    assert ".stApp" not in src, "Must not inject .stApp background override CSS"
    assert "#00ff88" not in src, "Must not style metrics or tooltips in glowing neon green (#00ff88)"
    assert "rgba(0,255,136" not in src.replace(" ", "")
    assert "critical_kpi_alert" in src


def test_iso_badge_has_no_literal_backticks_and_readable_typography() -> None:
    src = APP_PATH.read_text(encoding="utf-8")
    assert "(`{code}`)" not in src, "ISO badge must not place Markdown backticks inside HTML span"
    assert "<code>{code}</code>" in src
    assert "font-size: 11px" not in src, "Badge and tooltip typography must be at least 13px"
    assert "font-size: 13px" in src


def test_filter_actions_formatted_as_markdown_list() -> None:
    src = APP_PATH.read_text(encoding="utf-8")
    assert 'filter_actions = [f"- **Governing Jurisdiction:**' in src
    assert "• **Infrastructure Layer:**" not in src
    assert 'st.info("**Active Filter Telemetry Actions:**\\n\\n" + "\\n".join(filter_actions))' in src


def test_pillar_elevations_are_clipped() -> None:
    src = APP_PATH.read_text(encoding="utf-8")
    assert 'df["elevation"] = ((df["real_grid_stress"] - 60.0) * 8.0).clip(40, 400)' in src
    assert 'df["elevation"] = (df["dist_miles"] * 80.0).clip(40, 400)' in src


def test_dynamic_zoom_frames_all_14_iso_presets_and_custom_bounds() -> None:
    iso_footprints, compute_zoom_for_bounds = _load_pure_symbols()
    assert len(iso_footprints) == 14

    miso_zoom = compute_zoom_for_bounds(iso_footprints["MISO"]["bounds"])
    assert 3.0 <= miso_zoom <= 5.5, f"MISO zoom {miso_zoom} should frame the full Midwest footprint"

    for key, info in iso_footprints.items():
        z = compute_zoom_for_bounds(info["bounds"])
        assert 3.0 <= z <= 8.5, f"ISO {key} computed unexpected zoom {z}"

    # Small custom city polygon (~0.2 deg) should zoom in closely
    city_zoom = compute_zoom_for_bounds((-80.1, 40.35, -79.9, 40.55))
    assert 9.5 <= city_zoom <= 12.5, f"City custom box zoom {city_zoom} out of expected range"

    # Degenerate zero-area bounds should safely clamp to max_zoom without raising
    point_zoom = compute_zoom_for_bounds((-80.0, 40.44, -80.0, 40.44))
    assert point_zoom == 14.0

    # Ensure hardcoded zoom=10 / zoom=11 is gone from ViewState
    src = APP_PATH.read_text(encoding="utf-8")
    assert not re.search(r"zoom\s*=\s*10\b", src)
    assert "compute_zoom_for_bounds(active_polygon.bounds)" in src
