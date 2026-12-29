"""Unit tests for Streamlit dark theme config and accessible CSS helpers."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

from a11y_helpers import get_a11y_css
from grid_domain.legends import build_map_legend_html, get_voltage_color
from ui_theme import (
    BASEMAP_PALETTES,
    DEFAULT_BASEMAP_STYLE,
    THEME_TOKENS,
    build_national_tooltip_html,
    get_accessible_css,
    get_basemap_palette,
    get_pydeck_tooltip_style,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _relative_luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))

    def _linearize(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * _linearize(r) + 0.7152 * _linearize(g) + 0.0722 * _linearize(b)


def _contrast_ratio(fg: str, bg: str) -> float:
    l1 = _relative_luminance(fg)
    l2 = _relative_luminance(bg)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def test_streamlit_config_preserves_server_and_declares_dark_theme() -> None:
    config_path = REPO_ROOT / ".streamlit" / "config.toml"
    assert config_path.is_file(), ".streamlit/config.toml must exist"

    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    assert config.get("server", {}).get("maxMessageSize") == 500000

    theme = config.get("theme", {})
    assert theme.get("base") == "dark"
    assert theme.get("backgroundColor") == "#0d1117"
    assert theme.get("secondaryBackgroundColor") == "#161b22"
    assert theme.get("textColor") == "#c9d1d9"
    assert theme.get("primaryColor") == "#1f6feb"
    assert _contrast_ratio(theme["primaryColor"], "#ffffff") >= 3.0
    assert _contrast_ratio(theme["primaryColor"], theme["backgroundColor"]) >= 3.0
    assert _contrast_ratio(theme["primaryColor"], theme["secondaryBackgroundColor"]) >= 3.0


def test_theme_tokens_meet_wcag_aa_contrast() -> None:
    normal_text_pairs = [
        (THEME_TOKENS["text_primary"], THEME_TOKENS["bg_primary"]),
        (THEME_TOKENS["text_primary"], THEME_TOKENS["bg_secondary"]),
        (THEME_TOKENS["text_muted"], THEME_TOKENS["bg_primary"]),
        (THEME_TOKENS["text_muted"], THEME_TOKENS["bg_secondary"]),
        (THEME_TOKENS["text_bright"], THEME_TOKENS["bg_primary"]),
        (THEME_TOKENS["metric_value"], THEME_TOKENS["bg_primary"]),
        (THEME_TOKENS["accent_primary"], THEME_TOKENS["bg_primary"]),
        (THEME_TOKENS["accent_primary"], THEME_TOKENS["bg_secondary"]),
        (THEME_TOKENS["accent_soft"], THEME_TOKENS["bg_primary"]),
        (THEME_TOKENS["badge_fg"], THEME_TOKENS["badge_bg"]),
        (THEME_TOKENS["fallback_badge_fg"], THEME_TOKENS["fallback_badge_bg"]),
        (THEME_TOKENS["live_badge_fg"], THEME_TOKENS["live_badge_bg"]),
        (THEME_TOKENS["focus_ring"], THEME_TOKENS["focus_offset"]),
        (THEME_TOKENS["focus_ring"], THEME_TOKENS["bg_secondary"]),
    ]
    for fg, bg in normal_text_pairs:
        ratio = _contrast_ratio(fg, bg)
        assert ratio >= 4.5, f"Contrast {fg} on {bg} is {ratio:.2f}:1 (< 4.5:1 WCAG AA)"

    non_text_pairs = [
        (THEME_TOKENS["border_subtle"], THEME_TOKENS["bg_primary"]),
        (THEME_TOKENS["border_subtle"], THEME_TOKENS["bg_secondary"]),
        (THEME_TOKENS["focus_ring_light"], "#ffffff"),
        ("#6c757d", "#f8f9fa"),
        ("#6c757d", "#ffffff"),
    ]
    for fg, bg in non_text_pairs:
        ratio = _contrast_ratio(fg, bg)
        assert ratio >= 3.0, f"Non-text contrast {fg} on {bg} is {ratio:.2f}:1 (< 3.0:1 SC 1.4.11)"


def test_basemap_palettes_switch_and_meet_non_text_contrast() -> None:
    assert DEFAULT_BASEMAP_STYLE == "Dark Matter"
    dark = get_basemap_palette("Dark Matter")
    voyager = get_basemap_palette("Voyager")
    positron = get_basemap_palette("Positron")

    assert dark["critical_hex"] == "#FF6B9E"
    assert voyager["critical_hex"] == "#B0003A"
    assert positron["critical_hex"] == "#B0003A"
    assert get_voltage_color(500, "Dark Matter") != get_voltage_color(500, "Voyager")

    for style_name, palette in BASEMAP_PALETTES.items():
        surface = str(palette["surface_hex"])
        for key in ("critical_hex", "moderate_hex", "prime_hex", "hub_hex", "warn_hex", "cyan_hex"):
            ratio = _contrast_ratio(str(palette[key]), surface)
            assert ratio >= 3.0, (
                f"{style_name} {key}={palette[key]} on {surface} is {ratio:.2f}:1 (< 3.0:1)"
            )

    legend_voyager = build_map_legend_html(is_stress_mode=True, basemap_style="Voyager")
    assert "#B0003A" in legend_voyager
    assert "#6e7681" in legend_voyager


def test_a11y_css_borders_and_focus_rings_meet_sc_1411() -> None:
    dark_css = get_a11y_css(theme="dark")
    light_css = get_a11y_css(theme="light")
    assert "#30363d" not in dark_css
    assert "#6e7681" in dark_css
    assert "box-shadow: 0 0 0 2px #0d1117, 0 0 0 4px #58a6ff" in dark_css
    assert "#d1d5db" not in light_css
    assert "#6c757d" in light_css
    assert "#1f6feb" in light_css


def test_accessible_css_omits_stapp_override_and_pixel_fonts() -> None:
    css = get_accessible_css(include_iso_badge=True)
    assert ".stApp" not in css, "Must not override .stApp; Streamlit theme manages base surfaces"
    assert not re.search(r"font-size\s*:\s*\d+(?:\.\d+)?px", css, re.IGNORECASE)
    assert "font-size: 1.75rem" in css
    assert "font-size: 0.875rem" in css
    assert ".iso-badge" in css
    assert ".fallback-badge" in css
    assert ".live-badge" in css
    assert "font-size: 0.75rem" in css
    assert "outline: none" not in css.lower()
    assert ":focus-visible" in css
    assert "--grid-focus-ring" in css
    assert "--grid-focus-offset" in css
    assert "--grid-focus-ring-light" in css


def test_pydeck_tooltip_uses_rem_and_paired_colors() -> None:
    style = get_pydeck_tooltip_style()
    assert style["fontSize"].endswith("rem")
    assert "px" not in style["fontSize"]
    assert style["color"] and style["backgroundColor"]
    assert _contrast_ratio(style["color"], style["backgroundColor"]) >= 4.5

    html = build_national_tooltip_html("PJM Interconnection", "PJM", 82.4)
    assert not re.search(r"font-size\s*:\s*\d+(?:\.\d+)?px", html, re.IGNORECASE)
    assert "font-size: 0.75rem" in html
    assert "font-size: 0.875rem" in html
    assert "color: #c9d1d9" in html
    assert "background: rgba(13, 17, 23, 0.95)" in html


def test_national_grid_simulator_has_no_stapp_override_or_px_font_sizes() -> None:
    src = (REPO_ROOT / "national_grid_simulator.py").read_text(encoding="utf-8")
    assert ".stApp" not in src
    assert "#30363d" not in src
    assert not re.search(r"font-size\s*:\s*\d+(?:\.\d+)?px", src, re.IGNORECASE)
    assert not re.search(r"fontSize[\"']\s*:\s*[\"']\d+(?:\.\d+)?px", src, re.IGNORECASE)
    assert "inject_accessible_theme" in src
    assert '["Dark Matter", "Voyager", "Positron"]' in src
    assert "tooltip=False" in src
    assert 'tooltip={"html"' not in src
