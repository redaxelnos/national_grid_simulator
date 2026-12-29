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
#   - focus_ring (#58a6ff) on focus_offset (#0d1117): 7.49:1 (passes C40 >= 3.0:1)
THEME_TOKENS: dict[str, str] = {
    "bg_primary": "#0d1117",
    "bg_secondary": "#161b22",
    "text_primary": "#c9d1d9",
    "text_muted": "#8b949e",
    "text_bright": "#ffffff",
    "metric_value": "#00ff88",
    "accent_primary": "#58a6ff",
    "accent_soft": "#a5d6ff",
    "border_subtle": "#30363d",
    "badge_bg": "#1f2937",
    "badge_fg": "#58a6ff",
    "fallback_badge_bg": "#3b2e13",
    "fallback_badge_fg": "#f5c542",
    "fallback_badge_border": "#d29922",
    "live_badge_bg": "#133124",
    "live_badge_fg": "#3fb950",
    "live_badge_border": "#2ea043",
    "focus_ring": "#58a6ff",
    "focus_offset": "#0d1117",
}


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
        --grid-focus-ring: {t["focus_ring"]};
        --grid-focus-offset: {t["focus_offset"]};
    }}

    :root, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] {{
        color-scheme: dark;
    }}

    [data-testid="stDeckGlJsonChart"],
    [data-testid="stDeckGlJsonChart"] iframe,
    iframe[title="streamlit_folium.st_folium"],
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
{badge_css}
    /* WCAG 2.2 SC 2.4.7 Focus Visible (Techniques C45 + C40 two-color ring) */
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
        box-shadow: 0 0 0 4px var(--grid-focus-offset) !important;
        border-radius: 0.25rem;
    }}
</style>
"""


def inject_accessible_theme(include_iso_badge: bool = True) -> None:
    """Inject the accessible CSS stylesheet into the active Streamlit page."""
    import streamlit as st

    st.markdown(get_accessible_css(include_iso_badge=include_iso_badge), unsafe_allow_html=True)


def get_pydeck_tooltip_style() -> dict[str, str]:
    """Return WCAG-compliant PyDeck tooltip wrapper style with paired colors and rem sizing."""
    return {
        "color": THEME_TOKENS["text_bright"],
        "backgroundColor": THEME_TOKENS["bg_primary"],
        "fontFamily": "Consolas, monospace",
        "fontSize": "0.75rem",
        "lineHeight": "1.4",
    }


def build_national_tooltip_html(
    iso_names_str: str,
    primary_iso_code: str,
    live_region_load: object,
) -> str:
    """Build PyDeck tooltip HTML with rem font sizes and paired foreground/background colors."""
    t = THEME_TOKENS
    return (
        f"<div style='font-family: Consolas, monospace; padding: 0.625rem; font-size: 0.75rem; "
        f"line-height: 1.4; color: {t['text_primary']}; background: rgba(13, 17, 23, 0.95); "
        f"border: 1px solid {t['border_subtle']}; border-radius: 0.375rem; "
        f"box-shadow: 0 0.25rem 0.75rem rgba(0,0,0,0.6);'>"
        f"<b style='font-size: 0.875rem; color: {t['accent_primary']};'>{{site_title}}</b><br/>"
        f"<hr style='margin: 0.375rem 0; border: 0; border-top: 1px solid {t['border_subtle']};'/>"
        f"<span style='color: {t['text_muted']};'>Classification:</span> "
        f"<b style='color: {t['text_bright']};'>{{status}}</b><br/>"
        f"<span style='color: {t['text_muted']};'>Justice40 DAC:</span> "
        f"<b style='color: {t['metric_value']};'>{{j40_status}}</b><br/>"
        f"<span style='color: {t['text_muted']};'>Nearest DCFC:</span> {{dist_miles}} miles<br/>"
        f"<span style='color: {t['text_muted']};'>Transmission Gap:</span> {{trans_dist_miles}} miles<br/>"
        f"<hr style='margin: 0.375rem 0; border: 0; border-top: 1px solid {t['border_subtle']};'/>"
        f"<b style='color: {t['text_primary']};'>Federal Grid Telemetry:</b><br/>"
        f"<span style='color: {t['text_muted']};'>Governing Jurisdiction:</span> "
        f"<b style='color: {t['text_bright']};'>{iso_names_str}</b><br/>"
        f"<span style='color: {t['text_muted']};'>Live Load ({primary_iso_code}):</span> "
        f"<b style='color: {t['text_bright']};'>{live_region_load}%</b><br/>"
        f"<hr style='margin: 0.375rem 0; border: 0; border-top: 1px solid {t['border_subtle']};'/>"
        f"<b style='color: {t['text_primary']};'>Executive Insight:</b><br/>"
        f"<span style='color: {t['accent_soft']}; line-height: 1.4;'>{{insight}}</span>"
        f"</div>"
    )
