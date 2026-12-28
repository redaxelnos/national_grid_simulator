"""Unit tests for national_grid_simulator theme, typography, badges, lists, elevation clipping, dynamic zoom, onboarding manifests, and UI fallback states."""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from grid_domain import ISO_FOOTPRINTS
import national_grid_simulator as ngs

APP_PATH = REPO_ROOT / "national_grid_simulator.py"
SCRIPT_PATH = str(APP_PATH)
CONFIG_PATH = REPO_ROOT / ".streamlit" / "config.toml"


def test_requirements_txt_pins_all_packages_and_includes_numpy() -> None:
    lines = [
        line.strip()
        for line in (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert lines, "requirements.txt must not be empty"
    for line in lines:
        assert "==" in line, f"Unpinned dependency found: {line}"
    pkg_names = {line.split("==", 1)[0].lower() for line in lines}
    assert "numpy" in pkg_names, "numpy must be declared in requirements.txt"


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
    assert theme.get("font") == "sans serif"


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
    assert "font-size: 0.75rem" not in src, "Badge typography must be at least 13px (0.8125rem)"
    assert "font-size: 0.875rem" in src


def test_filter_actions_formatted_as_markdown_list() -> None:
    src = APP_PATH.read_text(encoding="utf-8")
    assert 'filter_actions = [f"- **Balancing Authorities in Selection:**' in src
    assert "• **Infrastructure Layer:**" not in src
    assert 'st.info("**Active Evaluation Settings:**\\n\\n" + "\\n".join(filter_actions))' in src


def test_pillar_elevations_are_clipped() -> None:
    src = APP_PATH.read_text(encoding="utf-8")
    assert 'enriched["elevation"] = (enriched["real_grid_stress"] * 4.0).clip(40.0, 400.0)' in src
    assert 'enriched["elevation"] = (enriched["dist_miles"] * 80.0).clip(40.0, 400.0)' in src

    sample_df = pd.DataFrame([
        {
            "site_name": "Low Site",
            "source_lon": -79.99,
            "source_lat": 40.44,
            "nearest_charger": "Hub A",
            "target_lon": -79.99,
            "target_lat": 40.44,
            "dist_miles": 0.05,
            "trans_dist_miles": 0.01,
        },
        {
            "site_name": "Extreme Site",
            "source_lon": -79.98,
            "source_lat": 40.45,
            "nearest_charger": "Hub B",
            "target_lon": -79.98,
            "target_lat": 40.45,
            "dist_miles": 25.0,
            "trans_dist_miles": 15.0,
        },
    ])
    fake_fetcher = lambda _code: (70.0, False, "Baseline Fallback")  # noqa: E731
    for stress_mode in (True, False):
        enriched, _, _, _ = ngs.enrich_candidate_sites(
            sample_df,
            is_stress_mode=stress_mode,
            load_fetcher=fake_fetcher,
        )
        assert enriched["elevation"].min() >= 40.0
        assert enriched["elevation"].max() <= 400.0


def test_dynamic_zoom_frames_all_14_iso_presets_and_custom_bounds() -> None:
    assert len(ISO_FOOTPRINTS) == 14

    miso_zoom = ngs.compute_zoom_for_bounds(ISO_FOOTPRINTS["MISO"]["bounds"])
    assert 3.0 <= miso_zoom <= 5.5, f"MISO zoom {miso_zoom} should frame the full Midwest footprint"

    for key, info in ISO_FOOTPRINTS.items():
        z = ngs.compute_zoom_for_bounds(info["bounds"])
        assert 3.0 <= z <= 8.5, f"ISO {key} computed unexpected zoom {z}"

    # Small custom city polygon (~0.2 deg) should zoom in closely
    city_zoom = ngs.compute_zoom_for_bounds((-80.1, 40.35, -79.9, 40.55))
    assert 9.5 <= city_zoom <= 12.5, f"City custom box zoom {city_zoom} out of expected range"

    # Degenerate zero-area bounds should safely clamp to max_zoom without raising
    point_zoom = ngs.compute_zoom_for_bounds((-80.0, 40.44, -80.0, 40.44))
    assert point_zoom == 14.0

    # Ensure hardcoded zoom=10 / zoom=11 is gone from ViewState
    src = APP_PATH.read_text(encoding="utf-8")
    assert not re.search(r"zoom\s*=\s*10\b", src)
    assert "compute_zoom_for_bounds(active_polygon.bounds)" in src


def test_secrets_example_documents_required_keys() -> None:
    secrets_example = tomllib.loads(
        (REPO_ROOT / ".streamlit" / "secrets.toml.example").read_text(encoding="utf-8")
    )
    assert "DATABASE_URL" in secrets_example
    assert "EIA_API_KEY" in secrets_example
    assert "NREL_API_KEY" in secrets_example


def test_missing_secrets_renders_eia_fallback_badge_and_db_setup_banner(monkeypatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("EIA_API_KEY", raising=False)

    at = AppTest.from_file(SCRIPT_PATH, default_timeout=30)
    at.run()

    assert not at.exception
    # Visible EIA fallback status badge and warning
    sidebar_md = "\n".join(m.value for m in at.sidebar.markdown)
    assert "FALLBACK LOAD ESTIMATE: 70.0%" in sidebar_md
    assert any("EIA-930 Live Telemetry Fallback Active" in w.value for w in at.warning)

    # Plain-language DB setup banner instead of raw exception
    errors = [e.value for e in at.error]
    assert any("Database Configuration Required" in e for e in errors)
    assert any(".streamlit/secrets.toml.example" in e for e in errors)
    assert not any("KeyError" in e or "Traceback" in e for e in errors)

    # Retry button present
    assert any(b.label == "Retry Connection" for b in at.button)
