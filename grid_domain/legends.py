"""Shared color palette, voltage styling, persistent map legend, and hover tooltips."""

from __future__ import annotations

# High-contrast, color-vision-friendly palette paired with explicit text labels
HEX_CRITICAL = "#FF6B9E"
HEX_MODERATE = "#F5A623"
HEX_PRIME = "#56B4E9"
HEX_ACTIVE_HUB = "#56E39F"

PILLAR_CRITICAL_RGBA = [255, 107, 158, 255]
PILLAR_MODERATE_RGBA = [245, 166, 35, 245]
PILLAR_PRIME_RGBA = [86, 180, 233, 235]

ARC_CRITICAL_RGBA = [255, 107, 158, 210]
ARC_MODERATE_RGBA = [245, 166, 35, 205]
ARC_PRIME_RGBA = [86, 180, 233, 200]
ARC_TARGET_RGBA = [86, 227, 159, 210]

HUB_CORE_RGBA = [86, 227, 159, 255]
HUB_HALO_RGBA = [86, 227, 159, 180]

VOLTAGE_HIGH_RGBA = [255, 107, 158, 195]
VOLTAGE_MID_RGBA = [245, 166, 35, 185]
VOLTAGE_LOW_RGBA = [86, 180, 233, 175]


def get_voltage_color(voltage_kv: float, basemap_style: str = "Dark Matter") -> list[int]:
    """Map transmission line voltage (kV) to the basemap-aware RGBA palette."""
    from ui_theme import get_basemap_palette

    palette = get_basemap_palette(basemap_style)
    val = float(voltage_kv or 0)
    if val >= 500:
        return list(palette["voltage_high_rgba"])
    if val >= 230:
        return list(palette["voltage_mid_rgba"])
    return list(palette["voltage_low_rgba"])


def get_voltage_width(voltage_kv: float) -> float:
    """Map transmission line voltage (kV) to consistent pixel line widths."""
    val = float(voltage_kv or 0)
    if val >= 500:
        return 6.0
    if val >= 230:
        return 4.0
    return 2.0


def build_map_legend_html(
    is_stress_mode: bool,
    show_arcs: bool = True,
    show_candidates: bool = True,
    show_chargers: bool = True,
    show_transmission: bool = True,
    render_mode: str = "Bucketed LOD Columns (Fastest)",
    basemap_style: str = "Dark Matter",
    pinned_count: int = 0,
) -> str:
    """Build an accessible persistent HTML map legend shared by both simulators.

    Always pairs color swatches and line thicknesses with explicit text labels.
    Uses rem typography for WCAG zoom compatibility.
    """
    from ui_theme import get_basemap_palette

    palette = get_basemap_palette(basemap_style)
    hex_critical = str(palette["critical_hex"])
    hex_moderate = str(palette["moderate_hex"])
    hex_prime = str(palette["prime_hex"])
    hex_active_hub = str(palette["hub_hex"])

    is_hex_mode = render_mode == "HexagonLayer (All Points)"
    is_heat_mode = render_mode == "HeatmapLayer (All Points)"
    is_density_mode = is_hex_mode or is_heat_mode

    arc_row = ""
    if show_arcs and show_candidates:
        arc_row = (
            "<div style='display:flex;align-items:center;gap:0.5rem;margin:0.25rem 0;'>"
            "<span style='display:inline-block;width:1.75rem;height:0.2rem;"
            f"background:linear-gradient(90deg,{hex_critical},{hex_active_hub});"
            "border-radius:0.15rem;flex-shrink:0;'></span>"
            "<span>Charger Distance Connection (candidate site to nearest active hub)</span></div>"
        )

    sections: list[str] = []
    title_parts: list[str] = []

    if is_density_mode:
        if show_candidates or show_chargers:
            if show_candidates and show_chargers:
                scope_label = "Candidate Sites + Active Fast-Charging Hubs"
            elif show_candidates:
                scope_label = "Candidate Sites Only"
            else:
                scope_label = "Active Fast-Charging Hubs Only"

            weight_label = (
                "Grid Stress Index weight"
                if is_stress_mode
                else "Nearest Fast Charger distance weight"
            )
            gradient_swatch = (
                "<span style='display:inline-block;width:2rem;height:0.875rem;"
                f"background:linear-gradient(90deg,{hex_prime},{hex_moderate},{hex_critical});"
                "border:1px solid #f0f6fc;border-radius:0.15rem;flex-shrink:0;'></span>"
            )

            if is_hex_mode:
                title_parts.append("3D Hexagon Density")
                sections.append(
                    "<div>"
                    "<div style='font-weight:600;color:#c9d1d9;margin-bottom:0.25rem;'>"
                    f"Aggregated Hexagon Bins — {scope_label}</div>"
                    "<div style='display:flex;align-items:center;gap:0.5rem;margin:0.25rem 0;'>"
                    f"{gradient_swatch}"
                    f"<span>Low to High bin density ({weight_label}; height = elevationValue, color = colorValue)</span>"
                    "</div>"
                    "<div style='color:#9fb1c4;margin:0.25rem 0;'>"
                    "Click a hexagon bin and use <b>Zoom to Bin</b> to inspect individual clickable stations."
                    "</div>"
                    f"{arc_row}"
                    "</div>"
                )
            else:
                title_parts.append("Spatial Heatmap Density")
                sections.append(
                    "<div>"
                    "<div style='font-weight:600;color:#c9d1d9;margin-bottom:0.25rem;'>"
                    f"Continuous Spatial Heatmap — {scope_label}</div>"
                    "<div style='display:flex;align-items:center;gap:0.5rem;margin:0.25rem 0;'>"
                    f"{gradient_swatch}"
                    f"<span>Cool to Warm intensity ({weight_label}; brighter zones indicate higher spatial concentration)</span>"
                    "</div>"
                    f"{arc_row}"
                    "</div>"
                )
    else:
        if show_candidates:
            title_parts.append("Status Tiers")
            if is_stress_mode:
                pillar_heading = "Candidate Sites — Grid Stress Index (0-100)"
                pillar_items = [
                    (
                        hex_critical,
                        "Critical Transmission Constraint (&gt;= 80 — Tall column; utility Make-Ready required)",
                    ),
                    (hex_moderate, "Moderate Upgrade Needed (65\u201379 — Medium column)"),
                    (hex_prime, "Prime Interconnection (&lt; 65 — Short column)"),
                ]
            else:
                pillar_heading = "Candidate Sites — Distance to Nearest Fast Charger"
                pillar_items = [
                    (hex_critical, "EV Charging Desert (&gt;= 2.00 mi — Tall column)"),
                    (hex_moderate, "Moderate Distance Gap (1.00\u20131.99 mi — Medium column)"),
                    (hex_prime, "Well-Served (&lt; 1.00 mi — Short column)"),
                ]

            pillar_html = "".join(
                "<div style='display:flex;align-items:center;gap:0.5rem;margin:0.25rem 0;'>"
                f"<span style='display:inline-block;width:0.875rem;height:0.875rem;background:{hex_c};"
                "border:1px solid #f0f6fc;border-radius:0.15rem;flex-shrink:0;'></span>"
                f"<span>{label}</span></div>"
                for hex_c, label in pillar_items
            )
            candidate_arc_row = arc_row if not show_chargers else ""
            sections.append(
                "<div>"
                f"<div style='font-weight:600;color:#c9d1d9;margin-bottom:0.25rem;'>{pillar_heading}</div>"
                f"{pillar_html}"
                f"{candidate_arc_row}"
                "</div>"
            )

        if show_chargers:
            title_parts.append("Active Fast-Charging Hubs")
            sections.append(
                "<div>"
                "<div style='font-weight:600;color:#c9d1d9;margin-bottom:0.25rem;'>Active Fast-Charging Hubs</div>"
                "<div style='display:flex;align-items:center;gap:0.5rem;margin:0.25rem 0;'>"
                f"<span style='display:inline-block;width:1rem;height:1rem;border:2px solid {hex_active_hub};border-radius:50%;flex-shrink:0;box-sizing:border-box;display:inline-flex;align-items:center;justify-content:center;'>"
                f"<span style='display:block;width:0.375rem;height:0.375rem;background:{hex_active_hub};border-radius:50%;'></span>"
                "</span>"
                "<span>Active DC Fast-Charging Hub (flat green marker + coverage ring)</span>"
                "</div>"
                f"{arc_row}"
                "</div>"
            )

    if show_transmission:
        title_parts.append("Transmission Voltages")
        sections.append(
            "<div>"
            "<div style='font-weight:600;color:#c9d1d9;margin-bottom:0.25rem;'>Transmission Line Voltages (Line Width)</div>"
            f"<div style='display:flex;align-items:center;gap:0.5rem;margin:0.25rem 0;'><span style='display:inline-block;width:1.75rem;height:0.44rem;background:{hex_critical};border-radius:0.15rem;flex-shrink:0;'></span><span>&gt;= 500 kV (thick line)</span></div>"
            f"<div style='display:flex;align-items:center;gap:0.5rem;margin:0.25rem 0;'><span style='display:inline-block;width:1.75rem;height:0.28rem;background:{hex_moderate};border-radius:0.15rem;flex-shrink:0;'></span><span>230\u2013499 kV (medium line)</span></div>"
            f"<div style='display:flex;align-items:center;gap:0.5rem;margin:0.25rem 0;'><span style='display:inline-block;width:1.75rem;height:0.16rem;background:{hex_prime};border-radius:0.15rem;flex-shrink:0;'></span><span>&lt; 230 kV (thin line)</span></div>"
            "</div>"
        )

    if pinned_count > 0:
        title_parts.append("Pinned Finalists")
        sections.append(
            "<div>"
            "<div style='font-weight:600;color:#c9d1d9;margin-bottom:0.25rem;'>Comparison Basket</div>"
            "<div style='display:flex;align-items:center;gap:0.5rem;margin:0.25rem 0;'>"
            "<span style='display:inline-block;width:1rem;height:1rem;border:2.5px solid #00ff88;"
            "border-radius:50%;flex-shrink:0;box-sizing:border-box;'></span>"
            f"<span>Pinned Comparison Finalists ({pinned_count} highlighted ring"
            f"{'s' if pinned_count != 1 else ''})</span>"
            "</div>"
            "</div>"
        )

    if len(title_parts) > 1:
        legend_title = f"Map Legend — {', '.join(title_parts[:-1])} &amp; {title_parts[-1]}"
    elif title_parts:
        legend_title = f"Map Legend — {title_parts[0]}"
    else:
        legend_title = "Map Legend"

    if sections:
        body_html = (
            '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(15rem,1fr));gap:0.875rem;">'
            + "".join(sections)
            + "</div>"
        )
    else:
        body_html = "<div style='color:#9fb1c4;'>No map layers are currently active.</div>"

    return f"""
<div role="region" aria-label="Map Legend" style="background:#161b22;border:1px solid #6e7681;border-radius:0.5rem;padding:0.75rem 1rem;margin-bottom:0.65rem;color:#f0f6fc;font-size:0.8125rem;line-height:1.4;">
  <div style="font-weight:700;margin-bottom:0.5rem;letter-spacing:0.02em;">{legend_title}</div>
  {body_html}
</div>
""".strip()


def build_tooltip_html(include_iso_telemetry: bool = False) -> str:
    """Build a concise, unified hover tooltip for both simulators."""
    iso_rows = ""
    if include_iso_telemetry:
        iso_rows = (
            "<div style='margin-top:0.25rem;'>"
            "<span style='color:#9fb1c4;'>Balancing Authority:</span> "
            "<b style='color:#f0f6fc;'>{site_iso_name}</b> ({site_iso_code})<br/>"
            "<span style='color:#9fb1c4;'>Regional Load:</span> "
            "<b style='color:#f0f6fc;'>{site_load_display}</b>"
            "</div>"
        )

    return (
        "<div style='font-family:system-ui,-apple-system,sans-serif;padding:0.5rem 0.65rem;"
        "font-size:0.8125rem;line-height:1.4;max-width:20rem;'>"
        "<div style='font-weight:700;font-size:0.9rem;color:#79c0ff;margin-bottom:0.2rem;'>{site_title}</div>"
        "<div><span style='color:#9fb1c4;'>Status:</span> <b style='color:#f0f6fc;'>{status}</b></div>"
        "<div><span style='color:#9fb1c4;'>Nearest Fast Charger:</span> <b style='color:#f0f6fc;'>{dist_miles_str} mi</b></div>"
        "<div><span style='color:#9fb1c4;'>Nearest Transmission Line:</span> <b style='color:#f0f6fc;'>{trans_dist_miles_str} mi</b></div>"
        "<div><span style='color:#9fb1c4;'>Grid Stress Index:</span> <b style='color:#f0f6fc;'>{stress_display}</b></div>"
        f"{iso_rows}"
        "<div style='margin-top:0.35rem;color:#9fb1c4;font-style:italic;'>"
        "Click to inspect the full Site Dossier and CAPEX breakdown."
        "</div>"
        "</div>"
    )
