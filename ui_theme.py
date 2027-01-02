"""Accessible dark-theme CSS tokens and helpers for National EV Grid Terminal.

Provides WCAG 2.2 Level AA compliant color tokens (SC 1.4.3), relative ``rem``
typography (SC 1.4.4), and explicit two-color ``:focus-visible`` rings
(SC 2.4.7, Techniques C40 and C45) while letting Streamlit's native dark theme
in ``.streamlit/config.toml`` manage base surfaces and alert banners.
"""

from __future__ import annotations

# Verified WCAG 2.2 Level AA dark-surface color tokens.
# Contrast ratios on #0d1117 (bg_primary) / #161b22 (bg_secondary):
#   - text_primary (#c9d1d9): 12.26:1 / 11.21:1 (passes G18 >= 4.5:1)
#   - text_muted (#8b949e):    6.15:1 /  5.62:1 (passes G18 >= 4.5:1)
#   - text_bright (#ffffff):  18.92:1 / 17.30:1 (passes G18 >= 4.5:1)
#   - metric_value (#00ff88): 14.11:1 / 12.90:1 (passes G18 >= 4.5:1 & G145 >= 3.0:1)
#   - accent_primary (#58a6ff): 7.49:1 /  6.85:1 (passes G18 >= 4.5:1)
#   - accent_soft (#a5d6ff):  12.31:1 / 11.25:1 (passes G18 >= 4.5:1)
#   - badge_fg (#58a6ff) on badge_bg (#1f2937): 5.81:1 (passes G18 >= 4.5:1)
#   - fallback_badge_fg (#f5c542) on fallback_badge_bg (#3b2e13): 8.16:1 (passes G18 >= 4.5:1)
#   - live_badge_fg (#3fb950) on live_badge_bg (#133124): 5.54:1 (passes G18 >= 4.5:1)
#   - stale_badge_fg (#ffb347) on stale_badge_bg (#3d240b): 8.10:1 (passes G18 >= 4.5:1)
#   - refreshing_badge_fg (#d1d5db) on refreshing_badge_bg (#1f2937): 9.96:1 (passes G18 >= 4.5:1)
#   - stale_badge_light_fg (#7a3e00) on stale_badge_light_bg (#fff3db): 7.59:1 (passes G18 >= 4.5:1)
#   - refreshing_badge_light_fg (#374151) on refreshing_badge_light_bg (#f3f4f6): 9.37:1 (passes G18 >= 4.5:1)
#   - border_subtle (#6e7681): 4.12:1 on #0d1117 / 3.77:1 on #161b22 (passes SC 1.4.11 >= 3.0:1)
#   - focus_ring (#58a6ff) on focus_offset (#0d1117): 7.49:1 (passes C40 >= 3.0:1)
#   - focus_ring_light (#1f6feb) on #ffffff: 4.63:1 (passes SC 1.4.11 >= 3.0:1)
THEME_TOKENS: dict[str, str] = {
    "bg_primary": "#0d1117",
    "bg_secondary": "#161b22",
    "text_primary": "#c9d1d9",
    "text_muted": "#8b949e",
    "text_bright": "#ffffff",
    "metric_value": "#00ff88",
    "accent_primary": "#58a6ff",
    "accent_soft": "#a5d6ff",
    "border_subtle": "#6e7681",
    "badge_bg": "#1f2937",
    "badge_fg": "#58a6ff",
    "fallback_badge_bg": "#3b2e13",
    "fallback_badge_fg": "#f5c542",
    "fallback_badge_border": "#d29922",
    "fallback_badge_light_bg": "#fff8c5",
    "fallback_badge_light_fg": "#6f4f00",
    "fallback_badge_light_border": "#9a6700",
    "live_badge_bg": "#133124",
    "live_badge_fg": "#3fb950",
    "live_badge_border": "#2ea043",
    "live_badge_light_bg": "#dafbe1",
    "live_badge_light_fg": "#116329",
    "live_badge_light_border": "#1a7f37",
    "stale_badge_bg": "#3d240b",
    "stale_badge_fg": "#ffb347",
    "stale_badge_border": "#f59e0b",
    "stale_badge_light_bg": "#fff3db",
    "stale_badge_light_fg": "#7a3e00",
    "stale_badge_light_border": "#b45309",
    "refreshing_badge_bg": "#1f2937",
    "refreshing_badge_fg": "#d1d5db",
    "refreshing_badge_border": "#8b949e",
    "refreshing_badge_light_bg": "#f3f4f6",
    "refreshing_badge_light_fg": "#374151",
    "refreshing_badge_light_border": "#6b7280",
    "focus_ring": "#58a6ff",
    "focus_offset": "#0d1117",
    "focus_ring_light": "#1f6feb",
}

DEFAULT_BASEMAP_STYLE = "Dark Matter"

# Basemap-aware non-text layer palettes (WCAG 2.2 SC 1.4.11, G207, G209; SC 1.4.3).
# - Dark Matter (#1c1f26): neon overlays (6.16:1 to 12.14:1 contrast) + dark legend (#161b22)
# - Voyager (#f5f3ef) / Positron (#f2f2f2): deep tones (4.64:1 to 7.01:1 contrast) + light legend (#f8f9fa)
BASEMAP_PALETTES: dict[str, dict[str, object]] = {
    "Dark Matter": {
        "surface_hex": "#1c1f26",
        "critical_hex": "#FF6B9E",
        "moderate_hex": "#F5A623",
        "prime_hex": "#56B4E9",
        "hub_hex": "#56E39F",
        "warn_hex": "#FFB300",
        "cyan_hex": "#00E5FF",
        "pinned_ring_hex": "#00ff88",
        "pinned_ring_rgba": [0, 255, 136, 255],
        "boundary_stroke_hex": "#58a6ff",
        "boundary_fill_hex": "#58a6ff",
        "arc_min_alpha": 165,
        "legend_bg_hex": "#161b22",
        "legend_border_hex": "#6e7681",
        "legend_text_hex": "#f0f6fc",
        "legend_heading_hex": "#c9d1d9",
        "legend_muted_hex": "#9fb1c4",
        "legend_swatch_border_hex": "#f0f6fc",
        "critical_rgba": [255, 107, 158, 255],
        "moderate_rgba": [245, 166, 35, 245],
        "prime_rgba": [86, 180, 233, 235],
        "hub_rgba": [86, 227, 159, 255],
        "hub_halo_rgba": [86, 227, 159, 180],
        "arc_critical_rgba": [255, 107, 158, 210],
        "arc_moderate_rgba": [245, 166, 35, 205],
        "arc_prime_rgba": [86, 180, 233, 200],
        "arc_target_rgba": [86, 227, 159, 210],
        "voltage_high_rgba": [255, 107, 158, 240],
        "voltage_mid_rgba": [245, 166, 35, 235],
        "voltage_low_rgba": [86, 180, 233, 230],
    },
    "Voyager": {
        "surface_hex": "#f5f3ef",
        "critical_hex": "#B0003A",
        "moderate_hex": "#9A5B00",
        "prime_hex": "#005A8D",
        "hub_hex": "#006B44",
        "warn_hex": "#8A5300",
        "cyan_hex": "#006478",
        "pinned_ring_hex": "#005F3C",
        "pinned_ring_rgba": [0, 95, 60, 255],
        "boundary_stroke_hex": "#0969da",
        "boundary_fill_hex": "#0969da",
        "arc_min_alpha": 195,
        "legend_bg_hex": "#f8f9fa",
        "legend_border_hex": "#6e7681",
        "legend_text_hex": "#1f2328",
        "legend_heading_hex": "#24292f",
        "legend_muted_hex": "#4b5563",
        "legend_swatch_border_hex": "#1f2328",
        "critical_rgba": [176, 0, 58, 255],
        "moderate_rgba": [154, 91, 0, 245],
        "prime_rgba": [0, 90, 141, 240],
        "hub_rgba": [0, 107, 68, 255],
        "hub_halo_rgba": [0, 107, 68, 200],
        "arc_critical_rgba": [176, 0, 58, 225],
        "arc_moderate_rgba": [154, 91, 0, 225],
        "arc_prime_rgba": [0, 90, 141, 225],
        "arc_target_rgba": [0, 107, 68, 225],
        "voltage_high_rgba": [176, 0, 58, 245],
        "voltage_mid_rgba": [154, 91, 0, 240],
        "voltage_low_rgba": [0, 90, 141, 240],
    },
    "Positron": {
        "surface_hex": "#f2f2f2",
        "critical_hex": "#B0003A",
        "moderate_hex": "#9A5B00",
        "prime_hex": "#005A8D",
        "hub_hex": "#006B44",
        "warn_hex": "#8A5300",
        "cyan_hex": "#006478",
        "pinned_ring_hex": "#005F3C",
        "pinned_ring_rgba": [0, 95, 60, 255],
        "boundary_stroke_hex": "#0969da",
        "boundary_fill_hex": "#0969da",
        "arc_min_alpha": 195,
        "legend_bg_hex": "#f8f9fa",
        "legend_border_hex": "#6e7681",
        "legend_text_hex": "#1f2328",
        "legend_heading_hex": "#24292f",
        "legend_muted_hex": "#4b5563",
        "legend_swatch_border_hex": "#1f2328",
        "critical_rgba": [176, 0, 58, 255],
        "moderate_rgba": [154, 91, 0, 245],
        "prime_rgba": [0, 90, 141, 240],
        "hub_rgba": [0, 107, 68, 255],
        "hub_halo_rgba": [0, 107, 68, 200],
        "arc_critical_rgba": [176, 0, 58, 225],
        "arc_moderate_rgba": [154, 91, 0, 225],
        "arc_prime_rgba": [0, 90, 141, 225],
        "arc_target_rgba": [0, 107, 68, 225],
        "voltage_high_rgba": [176, 0, 58, 245],
        "voltage_mid_rgba": [154, 91, 0, 240],
        "voltage_low_rgba": [0, 90, 141, 240],
    },
}


def get_basemap_palette(basemap_style: str = DEFAULT_BASEMAP_STYLE) -> dict[str, object]:
    """Return contrast-verified map overlay colors for the active basemap style."""
    return BASEMAP_PALETTES.get(basemap_style, BASEMAP_PALETTES[DEFAULT_BASEMAP_STYLE])


def get_accessible_css(include_iso_badge: bool = True) -> str:
    """Return the accessible ``<style>`` block for the dark command terminal."""
    t = THEME_TOKENS
    badge_css = ""
    if include_iso_badge:
        badge_css = """
    .iso-badge {
        background-color: var(--grid-badge-bg);
        color: var(--grid-badge-fg);
        padding: 0.2rem 0.5rem;
        border-radius: 0.25rem;
        font-size: 0.75rem;
        line-height: 1.4;
        font-family: 'Consolas', monospace;
        border: 1px solid var(--grid-border);
        display: inline-block;
        margin: 0.125rem;
        max-width: 100%;
        white-space: normal;
        overflow-wrap: break-word;
    }

    .fallback-badge {
        background-color: var(--grid-fallback-badge-bg);
        color: var(--grid-fallback-badge-fg);
        padding: 0.25rem 0.6rem;
        border-radius: 0.25rem;
        font-size: 0.8rem;
        line-height: 1.4;
        font-family: 'Consolas', monospace;
        border: 1px solid var(--grid-fallback-badge-border);
        display: inline-block;
        margin: 0.2rem 0;
        font-weight: 600;
        max-width: 100%;
        white-space: normal;
        overflow-wrap: break-word;
    }

    .live-badge {
        background-color: var(--grid-live-badge-bg);
        color: var(--grid-live-badge-fg);
        padding: 0.25rem 0.6rem;
        border-radius: 0.25rem;
        font-size: 0.8rem;
        line-height: 1.4;
        font-family: 'Consolas', monospace;
        border: 1px solid var(--grid-live-badge-border);
        display: inline-block;
        margin: 0.2rem 0;
        font-weight: 600;
        max-width: 100%;
        white-space: normal;
        overflow-wrap: break-word;
    }

    .stale-badge {
        background-color: var(--grid-stale-badge-bg);
        color: var(--grid-stale-badge-fg);
        padding: 0.25rem 0.6rem;
        border-radius: 0.25rem;
        font-size: 0.8rem;
        line-height: 1.4;
        font-family: 'Consolas', monospace;
        border: 1px solid var(--grid-stale-badge-border);
        display: inline-block;
        margin: 0.2rem 0;
        font-weight: 600;
        max-width: 100%;
        white-space: normal;
        overflow-wrap: break-word;
    }

    .refreshing-badge {
        background-color: var(--grid-refreshing-badge-bg);
        color: var(--grid-refreshing-badge-fg);
        padding: 0.25rem 0.6rem;
        border-radius: 0.25rem;
        font-size: 0.8rem;
        line-height: 1.4;
        font-family: 'Consolas', monospace;
        border: 1px solid var(--grid-refreshing-badge-border);
        display: inline-block;
        margin: 0.2rem 0;
        font-weight: 600;
        max-width: 100%;
        white-space: normal;
        overflow-wrap: break-word;
    }

    .telemetry-badge-live {
        background-color: rgba(0, 255, 136, 0.14);
        color: var(--grid-metric-value);
        padding: 0.2rem 0.5rem;
        border-radius: 0.25rem;
        font-size: 0.75rem;
        line-height: 1.4;
        font-family: 'Consolas', monospace;
        border: 1px solid rgba(0, 255, 136, 0.55);
        display: inline-block;
        margin: 0.125rem 0;
        font-weight: 600;
        max-width: 100%;
        white-space: normal;
        overflow-wrap: break-word;
    }

    .telemetry-badge-fallback {
        background-color: rgba(255, 179, 0, 0.16);
        color: #ffb300;
        padding: 0.2rem 0.5rem;
        border-radius: 0.25rem;
        font-size: 0.75rem;
        line-height: 1.4;
        font-family: 'Consolas', monospace;
        border: 1px solid rgba(255, 179, 0, 0.6);
        display: inline-block;
        margin: 0.125rem 0;
        font-weight: 600;
        max-width: 100%;
        white-space: normal;
        overflow-wrap: break-word;
    }

    .map-legend {
        background-color: var(--grid-bg-secondary);
        border: 1px solid var(--grid-border);
        border-radius: 0.375rem;
        padding: 0.625rem 0.875rem;
        margin-top: 0.5rem;
        font-size: 0.8125rem;
        line-height: 1.4;
        display: flex;
        flex-wrap: wrap;
        gap: 1rem;
        align-items: center;
    }

    .legend-group {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.625rem;
    }

    .legend-title {
        color: var(--grid-text-muted);
        font-weight: 600;
        text-transform: uppercase;
        font-size: 0.75rem;
        letter-spacing: 0.03125rem;
    }

    .legend-item {
        display: inline-flex;
        align-items: center;
        gap: 0.3125rem;
        color: var(--grid-text-primary);
    }

    .legend-swatch {
        width: 0.6875rem;
        height: 0.6875rem;
        border-radius: 0.125rem;
        display: inline-block;
    }

    .legend-line {
        width: 1rem;
        height: 0.1875rem;
        border-radius: 0.125rem;
        display: inline-block;
    }

    .comparison-count-pill {
        background-color: var(--grid-bg-secondary);
        color: var(--grid-text-muted);
        border: 1px solid var(--grid-border);
        border-radius: 0.25rem;
        padding: 0.2rem 0.55rem;
        font-size: 0.75rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-variant-numeric: tabular-nums;
        display: inline-block;
        vertical-align: middle;
        margin-left: 0.5rem;
    }

    .catchment-card {
        background-color: var(--grid-bg-secondary);
        border: 1px solid var(--grid-border);
        border-radius: 0.375rem;
        padding: 0.75rem 0.875rem;
        margin-top: 0.25rem;
        margin-bottom: 0.5rem;
    }

    .catchment-radius {
        color: var(--grid-accent-primary);
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        margin-bottom: 0.25rem;
    }

    .catchment-kpi {
        color: var(--grid-text-bright);
        font-size: 0.9375rem;
        font-weight: 600;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-variant-numeric: tabular-nums;
        margin-bottom: 0.2rem;
    }

    .catchment-top {
        color: var(--grid-text-muted);
        font-size: 0.8125rem;
        line-height: 1.4;
        overflow-wrap: break-word;
    }

    .comparison-card {
        background-color: var(--grid-bg-secondary);
        border: 1px solid var(--grid-border);
        border-radius: 0.5rem;
        padding: 0.9rem 1rem;
        margin-bottom: 0.5rem;
        color: var(--grid-text-primary);
    }

    .comparison-card-header {
        display: flex;
        align-items: flex-start;
        gap: 0.5rem;
        padding-bottom: 0.65rem;
        margin-bottom: 0.4rem;
        border-bottom: 1px solid var(--grid-border);
    }

    .comparison-rank-badge {
        background-color: var(--grid-badge-bg);
        color: var(--grid-badge-fg);
        border: 1px solid var(--grid-border);
        border-radius: 0.25rem;
        padding: 0.1rem 0.4rem;
        font-size: 0.75rem;
        font-weight: 600;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-variant-numeric: tabular-nums;
        flex-shrink: 0;
    }

    .comparison-site-title {
        color: var(--grid-text-bright);
        font-size: 0.95rem;
        font-weight: 600;
        line-height: 1.3;
        overflow-wrap: anywhere;
    }

    .comparison-metric-row {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        gap: 0.5rem;
        padding: 0.42rem 0;
        border-bottom: 1px solid var(--grid-border);
        font-size: 0.8125rem;
        line-height: 1.35;
    }

    .comparison-metric-row:last-child {
        border-bottom: none;
        padding-bottom: 0;
    }

    .comparison-metric-label {
        color: var(--grid-text-muted);
        flex-shrink: 0;
    }

    .comparison-metric-value {
        color: var(--grid-text-primary);
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-variant-numeric: tabular-nums;
        text-align: right;
        overflow-wrap: anywhere;
    }

    .comparison-metric-best {
        color: var(--grid-metric-value);
        font-weight: 700;
    }
"""

    return f"""
<style>
    :root {{
        --grid-bg-primary: {t["bg_primary"]};
        --grid-bg-secondary: {t["bg_secondary"]};
        --grid-text-primary: {t["text_primary"]};
        --grid-text-muted: {t["text_muted"]};
        --grid-text-bright: {t["text_bright"]};
        --grid-metric-value: {t["metric_value"]};
        --grid-accent-primary: {t["accent_primary"]};
        --grid-accent-soft: {t["accent_soft"]};
        --grid-border: {t["border_subtle"]};
        --grid-badge-bg: {t["badge_bg"]};
        --grid-badge-fg: {t["badge_fg"]};
        --grid-fallback-badge-bg: {t["fallback_badge_bg"]};
        --grid-fallback-badge-fg: {t["fallback_badge_fg"]};
        --grid-fallback-badge-border: {t["fallback_badge_border"]};
        --grid-live-badge-bg: {t["live_badge_bg"]};
        --grid-live-badge-fg: {t["live_badge_fg"]};
        --grid-live-badge-border: {t["live_badge_border"]};
        --grid-stale-badge-bg: {t["stale_badge_bg"]};
        --grid-stale-badge-fg: {t["stale_badge_fg"]};
        --grid-stale-badge-border: {t["stale_badge_border"]};
        --grid-refreshing-badge-bg: {t["refreshing_badge_bg"]};
        --grid-refreshing-badge-fg: {t["refreshing_badge_fg"]};
        --grid-refreshing-badge-border: {t["refreshing_badge_border"]};
        --grid-focus-ring: {t["focus_ring"]};
        --grid-focus-offset: {t["focus_offset"]};
        --grid-focus-ring-light: {t["focus_ring_light"]};
    }}

    :root, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] {{
        color-scheme: dark;
    }}

    [data-testid="stDeckGlJsonChart"],
    [data-testid="stDeckGlJsonChart"] iframe,
    iframe[title="streamlit_folium.st_folium"],
    iframe[data-a11y-folium-map="true"],
    iframe[title*="Custom Boundary Drawing Map"],
    .leaflet-container,
    .leaflet-tile-pane {{
        color-scheme: light;
        filter: none !important;
        mix-blend-mode: normal !important;
        background-color: #ffffff !important;
    }}

    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] > div {{
        font-family: 'Consolas', monospace;
        font-size: 1.75rem;
        line-height: 1.25;
        color: var(--grid-metric-value);
        text-shadow: 0 0 0.5rem rgba(0, 255, 136, 0.3);
        white-space: normal;
        overflow: visible;
        overflow-wrap: anywhere;
    }}

    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] > div,
    [data-testid="stMetricLabel"] p {{
        font-size: 0.875rem;
        line-height: 1.4;
        text-transform: uppercase;
        letter-spacing: 0.0625rem;
        color: var(--grid-text-muted);
        white-space: normal;
        overflow: visible;
        text-overflow: clip;
    }}

    hr {{
        border-color: var(--grid-border);
        margin: 0.5rem 0;
    }}

    /* WCAG 2.2 SC 1.4.3: Primary buttons use dark text (#0d1117) on accent_primary (#58a6ff) = 7.49:1 */
    button[kind="primary"],
    [data-testid="stBaseButton-primary"] {{
        background-color: var(--grid-accent-primary);
        border-color: var(--grid-accent-primary);
        color: var(--grid-bg-primary);
    }}

    button[kind="primary"] *,
    [data-testid="stBaseButton-primary"] * {{
        color: var(--grid-bg-primary);
    }}

    button[kind="primary"]:hover,
    [data-testid="stBaseButton-primary"]:hover {{
        background-color: var(--grid-accent-soft);
        border-color: var(--grid-accent-soft);
        color: var(--grid-bg-primary);
    }}
{badge_css}
    /* WCAG 2.2 SC 2.4.7 & SC 1.4.11 Focus Visible (Techniques C45 + C40 two-color ring, prevents F78) */
    button:focus-visible,
    [role="button"]:focus-visible,
    a:focus-visible,
    input:focus-visible,
    textarea:focus-visible,
    select:focus-visible,
    [role="combobox"]:focus-visible,
    [role="slider"]:focus-visible,
    [data-testid="stExpander"] summary:focus-visible,
    [data-testid="stCheckbox"] label:has(input:focus-visible),
    [data-testid="stRadio"] label:has(input:focus-visible),
    div[data-baseweb="select"]:has(:focus-visible),
    div[data-baseweb="input"]:has(:focus-visible),
    [tabindex]:focus-visible {{
        outline: 2px solid var(--grid-focus-ring) !important;
        outline-offset: 2px !important;
        box-shadow: 0 0 0 2px var(--grid-focus-offset), 0 0 0 4px var(--grid-focus-ring) !important;
        border-radius: 0.25rem;
    }}

    [data-theme="light"] {{
        --grid-fallback-badge-bg: {t["fallback_badge_light_bg"]};
        --grid-fallback-badge-fg: {t["fallback_badge_light_fg"]};
        --grid-fallback-badge-border: {t["fallback_badge_light_border"]};
        --grid-live-badge-bg: {t["live_badge_light_bg"]};
        --grid-live-badge-fg: {t["live_badge_light_fg"]};
        --grid-live-badge-border: {t["live_badge_light_border"]};
        --grid-stale-badge-bg: {t["stale_badge_light_bg"]};
        --grid-stale-badge-fg: {t["stale_badge_light_fg"]};
        --grid-stale-badge-border: {t["stale_badge_light_border"]};
        --grid-refreshing-badge-bg: {t["refreshing_badge_light_bg"]};
        --grid-refreshing-badge-fg: {t["refreshing_badge_light_fg"]};
        --grid-refreshing-badge-border: {t["refreshing_badge_light_border"]};
    }}

    @media (prefers-color-scheme: light) {{
        button:focus-visible,
        [role="button"]:focus-visible,
        a:focus-visible,
        input:focus-visible,
        textarea:focus-visible,
        select:focus-visible,
        [role="combobox"]:focus-visible,
        [role="slider"]:focus-visible,
        [data-testid="stExpander"] summary:focus-visible,
        [data-testid="stCheckbox"] label:has(input:focus-visible),
        [data-testid="stRadio"] label:has(input:focus-visible),
        div[data-baseweb="select"]:has(:focus-visible),
        div[data-baseweb="input"]:has(:focus-visible),
        [tabindex]:focus-visible {{
            outline: 2px solid var(--grid-focus-ring-light) !important;
            outline-offset: 2px !important;
            box-shadow: 0 0 0 2px var(--grid-focus-offset), 0 0 0 4px var(--grid-focus-ring-light) !important;
        }}
    }}
</style>
"""


def inject_accessible_theme(include_iso_badge: bool = True) -> None:
    """Inject the accessible CSS stylesheet into the active Streamlit page."""
    import streamlit as st

    st.markdown(get_accessible_css(include_iso_badge=include_iso_badge), unsafe_allow_html=True)
