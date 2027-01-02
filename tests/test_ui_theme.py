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
    get_accessible_css,
    get_basemap_palette,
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
    assert config.get("server", {}).get("maxMessageSize") == 25

    theme = config.get("theme", {})
    assert theme.get("base") == "dark"
    assert theme.get("backgroundColor") == "#0d1117"
    assert theme.get("secondaryBackgroundColor") == "#161b22"
    assert theme.get("textColor") == "#c9d1d9"
    assert theme.get("primaryColor") == "#58a6ff"
    assert theme.get("primaryColor") == THEME_TOKENS["accent_primary"]
    assert _contrast_ratio(theme["primaryColor"], theme["backgroundColor"]) >= 4.5
    assert _contrast_ratio(theme["primaryColor"], theme["secondaryBackgroundColor"]) >= 4.5
    assert _contrast_ratio(THEME_TOKENS["bg_primary"], theme["primaryColor"]) >= 4.5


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
        (THEME_TOKENS["fallback_badge_light_fg"], THEME_TOKENS["fallback_badge_light_bg"]),
        (THEME_TOKENS["live_badge_fg"], THEME_TOKENS["live_badge_bg"]),
        (THEME_TOKENS["live_badge_light_fg"], THEME_TOKENS["live_badge_light_bg"]),
        (THEME_TOKENS["stale_badge_fg"], THEME_TOKENS["stale_badge_bg"]),
        (THEME_TOKENS["stale_badge_light_fg"], THEME_TOKENS["stale_badge_light_bg"]),
        (THEME_TOKENS["refreshing_badge_fg"], THEME_TOKENS["refreshing_badge_bg"]),
        (THEME_TOKENS["refreshing_badge_light_fg"], THEME_TOKENS["refreshing_badge_light_bg"]),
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
    assert ".stale-badge" in css
    assert ".refreshing-badge" in css
    assert "font-size: 0.75rem" in css
    assert "outline: none" not in css.lower()
    assert ":focus-visible" in css
    assert "--grid-focus-ring" in css
    assert "--grid-focus-offset" in css
    assert "--grid-focus-ring-light" in css
    assert 'button[kind="primary"]' in css
    assert '[data-testid="stBaseButton-primary"]' in css
    assert "color: var(--grid-bg-primary);" in css
    assert "background-color: var(--grid-accent-primary);" in css
    assert _contrast_ratio(THEME_TOKENS["bg_primary"], THEME_TOKENS["accent_primary"]) >= 4.5
    assert _contrast_ratio(THEME_TOKENS["bg_primary"], THEME_TOKENS["accent_soft"]) >= 4.5


def test_national_grid_simulator_has_no_stapp_override_or_px_font_sizes() -> None:
    files = [
        REPO_ROOT / "national_grid_simulator.py",
        *sorted((REPO_ROOT / "simulator").glob("*.py")),
    ]
    src = "\n".join(path.read_text(encoding="utf-8") for path in files)
    assert ".stApp" not in src
    assert "#30363d" not in src
    assert not re.search(r"font-size\s*:\s*\d+(?:\.\d+)?px", src, re.IGNORECASE)
    assert not re.search(r"fontSize[\"']\s*:\s*[\"']\d+(?:\.\d+)?px", src, re.IGNORECASE)
    assert "inject_accessible_theme" in src
    assert '["Dark Matter", "Voyager", "Positron"]' in src
    assert "tooltip=build_deck_tooltip(" in src
    assert 'tooltip={"html"' not in src


def test_accessible_css_preserves_folium_light_mode_selectors_after_iframe_retitle() -> None:
    css = get_accessible_css(include_iso_badge=True)
    assert 'iframe[title="streamlit_folium.st_folium"]' in css
    assert 'iframe[data-a11y-folium-map="true"]' in css
    assert 'iframe[title*="Custom Boundary Drawing Map"]' in css
    assert "color-scheme: light;" in css


def _composite_rgba_over_hex(rgba: list[int], bg_hex: str) -> str:
    h = bg_hex.lstrip("#")
    br, bg, bb = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    alpha = rgba[3] / 255.0
    r = round(rgba[0] * alpha + br * (1.0 - alpha))
    g = round(rgba[1] * alpha + bg * (1.0 - alpha))
    b = round(rgba[2] * alpha + bb * (1.0 - alpha))
    return f"#{r:02x}{g:02x}{b:02x}"


def test_basemap_overlays_arcs_boundaries_and_legends_meet_wcag_contrast() -> None:
    import pandas as pd

    from simulator.map_rendering import build_viewport_deck_layers, create_folium_map

    sample_geojson = {
        "type": "Polygon",
        "coordinates": [
            [[-80.1, 40.3], [-79.8, 40.3], [-79.8, 40.6], [-80.1, 40.6], [-80.1, 40.3]]
        ],
    }

    for style_name, palette in BASEMAP_PALETTES.items():
        map_surface = str(palette["surface_hex"])
        legend_bg = str(palette["legend_bg_hex"])
        legend_border = str(palette["legend_border_hex"])
        arc_min_alpha = int(palette["arc_min_alpha"])

        # 1. Pinned ring & Folium boundary stroke >= 3:1 on map surface
        assert _contrast_ratio(str(palette["pinned_ring_hex"]), map_surface) >= 3.0, style_name
        assert _contrast_ratio(str(palette["boundary_stroke_hex"]), map_surface) >= 3.0, style_name

        # 2. Lowest-alpha arcs composite to >= 3:1 against the basemap surface
        for arc_key in (
            "arc_critical_rgba",
            "arc_moderate_rgba",
            "arc_prime_rgba",
            "arc_target_rgba",
        ):
            rgb = list(palette[arc_key])[:3]
            composited = _composite_rgba_over_hex([*rgb, arc_min_alpha], map_surface)
            ratio = _contrast_ratio(composited, map_surface)
            assert ratio >= 3.0, (
                f"{style_name} {arc_key} at min alpha {arc_min_alpha} composites to "
                f"{composited} ({ratio:.2f}:1 < 3.0:1 on {map_surface})"
            )

        # 3. Legend swatches >= 3:1 on legend surface, text >= 4.5:1, border >= 3:1 on chrome & card
        for swatch_key in (
            "critical_hex",
            "moderate_hex",
            "prime_hex",
            "hub_hex",
            "pinned_ring_hex",
        ):
            ratio = _contrast_ratio(str(palette[swatch_key]), legend_bg)
            assert ratio >= 3.0, (
                f"{style_name} legend swatch {swatch_key}={palette[swatch_key]} "
                f"on {legend_bg} is {ratio:.2f}:1 (< 3.0:1)"
            )

        for text_key in ("legend_text_hex", "legend_heading_hex", "legend_muted_hex"):
            ratio = _contrast_ratio(str(palette[text_key]), legend_bg)
            assert ratio >= 4.5, (
                f"{style_name} legend text {text_key}={palette[text_key]} "
                f"on {legend_bg} is {ratio:.2f}:1 (< 4.5:1)"
            )

        assert _contrast_ratio(legend_border, legend_bg) >= 3.0, style_name
        assert _contrast_ratio(legend_border, THEME_TOKENS["bg_primary"]) >= 3.0, style_name

        # 4. Folium boundary renders the basemap-matched stroke
        folium_map = create_folium_map(
            style_name,
            [40.44, -79.99],
            10,
            boundary_geojson=sample_geojson,
        )
        folium_html = folium_map.get_root().render()
        assert str(palette["boundary_stroke_hex"]).lower() in folium_html.lower()

        # 5. PyDeck layers apply basemap-aware pinned ring color and arc_min_alpha
        cand_df = pd.DataFrame(
            [
                {
                    "source_lon": -79.99,
                    "source_lat": 40.44,
                    "target_lon": -79.95,
                    "target_lat": 40.45,
                    "dist_miles": 2.5,
                    "real_grid_stress": 85.0,
                    "suitability_score": 90.0,
                    "elevation": 900.0,
                    "pillar_color": list(palette["critical_rgba"]),
                    "arc_color": list(palette["arc_critical_rgba"]),
                    "arc_target_color": list(palette["arc_target_rgba"]),
                },
                {
                    "source_lon": -79.98,
                    "source_lat": 40.43,
                    "target_lon": -79.95,
                    "target_lat": 40.45,
                    "dist_miles": 1.2,
                    "real_grid_stress": 70.0,
                    "suitability_score": 40.0,
                    "elevation": 600.0,
                    "pillar_color": list(palette["moderate_rgba"]),
                    "arc_color": list(palette["arc_moderate_rgba"]),
                    "arc_target_color": list(palette["arc_target_rgba"]),
                },
            ]
        )
        layers, _ = build_viewport_deck_layers(
            trans_df=pd.DataFrame(),
            candidates_df=cand_df,
            chargers_df=pd.DataFrame(),
            show_transmission=False,
            show_arcs=True,
            show_candidates=True,
            show_chargers=False,
            zoom=10.0,
            render_mode="Bucketed LOD Columns (Fastest)",
            is_stress_mode=True,
            pinned_sites=[{"source_lon": -79.99, "source_lat": 40.44, "site_title": "Pinned A"}],
            basemap_style=style_name,
        )
        arc_layer = next(layer for layer in layers if layer.id == "charger_distance_arcs")
        min_rendered_alpha = min(row["arc_color"][3] for row in arc_layer.data)
        assert min_rendered_alpha >= arc_min_alpha

        pinned_layer = next(layer for layer in layers if layer.id == "pinned_comparison_sites")
        ring_line_rgba = list(pinned_layer.data[0]["ring_line_color"])
        assert ring_line_rgba[:3] == list(palette["pinned_ring_rgba"])[:3]
        assert ring_line_rgba[3] >= 200
        ring_composited = _composite_rgba_over_hex(ring_line_rgba, map_surface)
        assert _contrast_ratio(ring_composited, map_surface) >= 3.0, style_name

        # 6. Legend HTML renders basemap-aware background, text, border, and pinned ring swatch
        legend_html = build_map_legend_html(
            is_stress_mode=True,
            basemap_style=style_name,
            pinned_count=2,
        )
        assert 'role="region"' in legend_html
        assert 'aria-label="Map Legend"' in legend_html
        assert f"background:{legend_bg}" in legend_html
        assert f"border:1px solid {legend_border}" in legend_html
        assert f"color:{palette['legend_text_hex']}" in legend_html
        assert str(palette["pinned_ring_hex"]) in legend_html

    # 7. Omitting basemap_style defaults safely to Dark Matter
    default_legend = build_map_legend_html(is_stress_mode=True, pinned_count=1)
    assert (
        f"background:{BASEMAP_PALETTES[DEFAULT_BASEMAP_STYLE]['legend_bg_hex']}" in default_legend
    )
    assert str(BASEMAP_PALETTES[DEFAULT_BASEMAP_STYLE]["pinned_ring_hex"]) in default_legend


def test_charger_halo_and_core_preserve_palette_alpha_and_meet_wcag_contrast() -> None:
    import pandas as pd

    from simulator.map_rendering import build_viewport_deck_layers

    expected_halo_alphas = {
        "Dark Matter": 180,
        "Voyager": 200,
        "Positron": 200,
    }

    for style_name, palette in BASEMAP_PALETTES.items():
        map_surface = str(palette["surface_hex"])
        hub_rgba = list(palette["hub_rgba"])
        hub_halo_rgba = list(palette["hub_halo_rgba"])
        assert hub_rgba[3] == 255
        assert hub_halo_rgba[3] == expected_halo_alphas[style_name]

        chargers_df = pd.DataFrame(
            [
                {
                    "lon": -79.99,
                    "lat": 40.44,
                    "site_title": "Hub With RGBA",
                    "ev_network": "TestNet",
                    "site_iso_name": "PJM Interconnection",
                    "site_iso_code": "PJM",
                    "site_load_display": "74.2% (Live EIA)",
                    "color_core": list(hub_rgba),
                    "color_halo": list(hub_halo_rgba),
                },
                {
                    "lon": -79.98,
                    "lat": 40.45,
                    "site_title": "Hub Without Alpha",
                    "ev_network": "TestNet",
                    "site_iso_name": "PJM Interconnection",
                    "site_iso_code": "PJM",
                    "site_load_display": "74.2% (Live EIA)",
                    "color_core": list(hub_rgba[:3]),
                    "color_halo": list(hub_halo_rgba[:3]),
                },
            ]
        )

        layers, _ = build_viewport_deck_layers(
            trans_df=pd.DataFrame(),
            candidates_df=pd.DataFrame(),
            chargers_df=chargers_df,
            show_transmission=False,
            show_arcs=False,
            show_candidates=False,
            show_chargers=True,
            zoom=10.0,
            render_mode="Bucketed LOD Columns (Fastest)",
            is_stress_mode=False,
            basemap_style=style_name,
        )

        halo_layer = next(layer for layer in layers if layer.id == "charger_halo")
        core_layer = next(layer for layer in layers if layer.id == "charger_core")

        for row in halo_layer.data:
            rgba = list(row["color_halo"])
            assert rgba[3] == hub_halo_rgba[3], f"{style_name} halo alpha mismatch: {rgba}"
            composited = _composite_rgba_over_hex(rgba, map_surface)
            ratio = _contrast_ratio(composited, map_surface)
            assert ratio >= 3.0, (
                f"{style_name} charger_halo {rgba} composites to {composited} "
                f"({ratio:.2f}:1 < 3.0:1 on {map_surface})"
            )

        for row in core_layer.data:
            rgba = list(row["color_core"])
            assert rgba[3] == hub_rgba[3], f"{style_name} core alpha mismatch: {rgba}"
            composited = _composite_rgba_over_hex(rgba, map_surface)
            ratio = _contrast_ratio(composited, map_surface)
            assert ratio >= 3.0, (
                f"{style_name} charger_core {rgba} composites to {composited} "
                f"({ratio:.2f}:1 < 3.0:1 on {map_surface})"
            )
