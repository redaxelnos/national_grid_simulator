"""Self-contained, print-ready HTML financial brief generators using Jinja2 autoescaping.

Produces offline-renderable Site Due Diligence Briefs and Multi-Site Comparison Briefs
with inline CSS, print pagination rules, spatial telemetry, grid stress warnings,
CAPEX/payback financial tables, and explicit heuristic disclaimers.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from jinja2 import BaseLoader, Environment, select_autoescape

from grid_domain.metrics import (
    STRESS_CRITICAL_THRESHOLD,
    STRESS_MODERATE_THRESHOLD,
    format_distance,
    format_stress_index,
)
from grid_domain.payback import FinancialAssumptions, compute_site_financial_summary

_JINJA_ENV = Environment(
    loader=BaseLoader(),
    autoescape=select_autoescape(enabled_extensions=("html", "xml"), default_for_string=True),
    trim_blocks=True,
    lstrip_blocks=True,
)

_COMMON_CSS = """
@page {
  size: letter;
  margin: 0.55in;
}
* {
  box-sizing: border-box;
}
body {
  margin: 0;
  padding: 24px;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  color: #111827;
  background: #f8fafc;
  line-height: 1.45;
  font-size: 13px;
}
.report-shell {
  max-width: 960px;
  margin: 0 auto;
  background: #ffffff;
  border: 1px solid #d1d5db;
  border-radius: 10px;
  padding: 28px 32px;
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.06);
}
.report-header {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 16px;
  border-bottom: 2px solid #0f172a;
  padding-bottom: 14px;
  margin-bottom: 18px;
}
.eyebrow {
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #0369a1;
  margin: 0 0 4px 0;
}
h1 {
  margin: 0;
  font-size: 22px;
  line-height: 1.2;
  color: #0f172a;
}
h2 {
  margin: 20px 0 8px 0;
  font-size: 15px;
  color: #0f172a;
  border-bottom: 1px solid #e2e8f0;
  padding-bottom: 4px;
  break-after: avoid;
  page-break-after: avoid;
}
.meta-right {
  text-align: right;
  font-size: 12px;
  color: #475569;
  white-space: nowrap;
}
.badge-row {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 8px;
}
.badge {
  display: inline-block;
  padding: 3px 9px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  border: 1px solid #cbd5e1;
  background: #f1f5f9;
  color: #0f172a;
}
.badge-emerald {
  background: #ecfdf5;
  border-color: #6ee7b7;
  color: #065f46;
}
.badge-amber {
  background: #fffbeb;
  border-color: #fcd34d;
  color: #92400e;
}
.badge-rose {
  background: #fff1f2;
  border-color: #fda4af;
  color: #9f1239;
}
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 10px;
  margin: 14px 0 18px 0;
  break-inside: avoid;
  page-break-inside: avoid;
}
.kpi-card {
  border: 1px solid #e2e8f0;
  border-radius: 8px;
  padding: 10px 12px;
  background: #f8fafc;
}
.kpi-label {
  font-size: 11px;
  color: #475569;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}
.kpi-value {
  font-size: 18px;
  font-weight: 700;
  color: #0f172a;
  margin-top: 3px;
}
.callout {
  border-radius: 8px;
  padding: 10px 14px;
  margin: 12px 0;
  border-left: 4px solid #0284c7;
  background: #f0f9ff;
  color: #0c4a6e;
  break-inside: avoid;
  page-break-inside: avoid;
}
.callout-critical {
  border-left-color: #be123c;
  background: #fff1f2;
  color: #881337;
}
.callout-moderate {
  border-left-color: #d97706;
  background: #fffbeb;
  color: #78350f;
}
.callout-prime {
  border-left-color: #059669;
  background: #ecfdf5;
  color: #064e3b;
}
.section-card {
  margin-bottom: 14px;
  break-inside: avoid;
  page-break-inside: avoid;
}
table {
  width: 100%;
  border-collapse: collapse;
  margin: 8px 0 12px 0;
  font-size: 12.5px;
}
thead {
  display: table-header-group;
}
tr {
  break-inside: avoid;
  page-break-inside: avoid;
}
th, td {
  border: 1px solid #e2e8f0;
  padding: 7px 10px;
  text-align: left;
  vertical-align: top;
}
th {
  background: #f1f5f9;
  color: #0f172a;
  font-weight: 600;
}
td.num, th.num {
  text-align: right;
  font-variant-numeric: tabular-nums;
}
.row-highlight td {
  background: #f8fafc;
  font-weight: 700;
}
.best-cell {
  background: #ecfdf5;
  color: #065f46;
  font-weight: 700;
}
.two-col {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 16px;
}
.disclaimer {
  margin-top: 20px;
  padding: 12px 14px;
  border-radius: 8px;
  border: 1px solid #cbd5e1;
  background: #f8fafc;
  font-size: 11.5px;
  color: #334155;
  break-inside: avoid;
  page-break-inside: avoid;
}
.disclaimer strong {
  color: #0f172a;
}
@media print {
  body {
    background: #ffffff;
    padding: 0;
    font-size: 11.5px;
  }
  .report-shell {
    max-width: 100%;
    border: none;
    border-radius: 0;
    box-shadow: none;
    padding: 0;
  }
  .kpi-card, .badge, .callout, .disclaimer, th, .best-cell {
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }
}
"""

_SITE_BRIEF_TEMPLATE = _JINJA_ENV.from_string(
    """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Site Financial Brief — {{ site_title }}</title>
  <style>{{ common_css }}</style>
</head>
<body>
  <main class="report-shell">
    <header class="report-header">
      <div>
        <p class="eyebrow">National EV Grid Simulator · Site Due Diligence &amp; Financial Brief</p>
        <h1>{{ site_title }}</h1>
        <div class="badge-row">
          <span class="badge">{{ status_label }}</span>
          {% if suitability_label %}
          <span class="badge badge-emerald">{{ suitability_label }}</span>
          {% endif %}
          <span class="badge">{{ iso_name }} ({{ iso_code }})</span>
          {% if ev_network %}
          <span class="badge">Network: {{ ev_network }}</span>
          {% endif %}
        </div>
      </div>
      <div class="meta-right">
        <div><strong>Generated:</strong> {{ generated_at }}</div>
        <div><strong>Coordinates:</strong> {{ coords_label }}</div>
        <div><strong>Tract GEOID:</strong> {{ tract_geoid }}</div>
      </div>
    </header>

    <section class="kpi-grid" aria-label="Headline Financial Summary">
      <div class="kpi-card">
        <div class="kpi-label">Net Project CAPEX</div>
        <div class="kpi-value">{{ net_capex_str }}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Section 30C Credit</div>
        <div class="kpi-value">{{ credit_str }}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Annual NOI</div>
        <div class="kpi-value">{{ annual_noi_str }}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Simple Payback / 5-Yr ROI</div>
        <div class="kpi-value">{{ payback_str }} · {{ roi_str }}</div>
      </div>
    </section>

    <div class="callout {{ stress_callout_class }}" role="note">
      <strong>{{ stress_heading }}:</strong> {{ stress_message }}
    </div>

    {% if insight %}
    <div class="callout" role="note">
      <strong>Executive Insight:</strong> {{ insight }}
    </div>
    {% endif %}

    <section class="section-card">
      <h2>1. Spatial Telemetry &amp; Federal Eligibility</h2>
      <table>
        <thead>
          <tr>
            <th>Telemetry Metric</th>
            <th>Observed Value</th>
            <th>Grid &amp; Policy Context</th>
            <th>Status</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Coordinates</td>
            <td>{{ coords_label }}</td>
            <td>Balancing Authority</td>
            <td>{{ iso_name }} ({{ iso_code }})</td>
          </tr>
          <tr>
            <td>Nearest Active Fast Charger</td>
            <td>{{ dist_miles_str }} mi ({{ nearest_charger }})</td>
            <td>Regional Grid Load</td>
            <td>{{ load_display }}</td>
          </tr>
          <tr>
            <td>Nearest Transmission Line</td>
            <td>{{ trans_dist_str }} mi</td>
            <td>Grid Stress Index</td>
            <td>{{ stress_display }}</td>
          </tr>
          <tr>
            <td>Census Tract GEOID</td>
            <td>{{ tract_geoid }}</td>
            <td>Justice40 DAC Status</td>
            <td>{{ j40_status }}</td>
          </tr>
          <tr>
            <td>Make-Ready Multiplier</td>
            <td>{{ make_ready_mult_str }}x</td>
            <td>IRS Section 30C Eligibility</td>
            <td>{{ section_30c_status }}</td>
          </tr>
        </tbody>
      </table>
    </section>

    <div class="two-col">
      <section class="section-card">
        <h2>2. CAPEX &amp; Section 30C Breakdown</h2>
        <table>
          <thead>
            <tr>
              <th>Line Item</th>
              <th class="num">Estimate</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Configuration</td>
              <td class="num">{{ ports }} &times; {{ power_kw }} kW ({{ total_mw_str }} MW)</td>
            </tr>
            <tr>
              <td>Architecture</td>
              <td class="num">{{ architecture }}</td>
            </tr>
            <tr>
              <td>Civil &amp; Trenching</td>
              <td class="num">{{ civil_cost_str }}</td>
            </tr>
            <tr>
              <td>Utility Make-Ready ({{ make_ready_mult_str }}x)</td>
              <td class="num">{{ make_ready_cost_str }}</td>
            </tr>
            <tr>
              <td>DC Fast-Charging Hardware</td>
              <td class="num">{{ hardware_cost_str }}</td>
            </tr>
            <tr class="row-highlight">
              <td>Gross Project CAPEX</td>
              <td class="num">{{ gross_capex_str }}</td>
            </tr>
            <tr>
              <td>IRS Section 30C Credit ({{ credit_note }})</td>
              <td class="num">- {{ credit_str }}</td>
            </tr>
            <tr class="row-highlight">
              <td>Net Project CAPEX (Est.)</td>
              <td class="num">{{ net_capex_str }}</td>
            </tr>
          </tbody>
        </table>
      </section>

      <section class="section-card">
        <h2>3. 5-Year Payback &amp; Operating Pro Forma</h2>
        <table>
          <thead>
            <tr>
              <th>Operating Metric</th>
              <th class="num">Annual / 5-Year</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Port Utilization Assumption</td>
              <td class="num">{{ util_pct_str }}%</td>
            </tr>
            <tr>
              <td>Retail Charging Price / Utility Cost</td>
              <td class="num">${{ retail_price_str }} / ${{ utility_cost_str }} per kWh</td>
            </tr>
            <tr>
              <td>Monthly O&amp;M per Port</td>
              <td class="num">{{ monthly_om_str }}/mo</td>
            </tr>
            <tr>
              <td>Annual Energy Dispensed</td>
              <td class="num">{{ annual_kwh_str }} kWh/yr</td>
            </tr>
            <tr>
              <td>Gross Annual Revenue</td>
              <td class="num">{{ annual_revenue_str }}/yr</td>
            </tr>
            <tr>
              <td>Annual Energy + O&amp;M Costs</td>
              <td class="num">{{ annual_opex_str }}/yr</td>
            </tr>
            <tr class="row-highlight">
              <td>Annual Net Operating Income (NOI)</td>
              <td class="num">{{ annual_noi_str }}/yr</td>
            </tr>
            <tr class="row-highlight">
              <td>Simple Payback / 5-Year Cumulative ROI</td>
              <td class="num">{{ payback_str }} · {{ roi_str }}</td>
            </tr>
          </tbody>
        </table>
        {% if not is_viable %}
        <div class="callout callout-critical" role="alert">
          <strong>Viability Warning:</strong> Modeled annual NOI ({{ annual_noi_str }}/yr) is zero or negative under current tariff and O&amp;M assumptions.
        </div>
        {% endif %}
      </section>
    </div>

    <footer class="disclaimer">
      <strong>Heuristic Planning Disclaimer:</strong>
      Financial figures in this brief are editable heuristic planning estimates generated from
      {{ ports }} &times; {{ power_kw }} kW ports ({{ architecture }}), {{ util_pct_str }}% port
      utilization, ${{ retail_price_str }}/kWh retail price, ${{ utility_cost_str }}/kWh blended
      commercial utility cost ({{ iso_code }} preset baseline), and {{ monthly_om_str }}/port/month
      O&amp;M. Estimates are not empirically calibrated forecasts and exclude discounted cash-flow
      (DCF) discounting, utility peak demand charges, land lease costs, and site-specific civil
      engineering quotes. IRS Section 30C tax credit eligibility is a planning estimate subject to
      formal census-tract and Prevailing Wage &amp; Apprenticeship (PWA) verification.
    </footer>
  </main>
</body>
</html>
"""
)

_COMPARISON_BRIEF_TEMPLATE = _JINJA_ENV.from_string(
    """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Multi-Site Comparison Financial Brief — {{ region_label }}</title>
  <style>{{ common_css }}</style>
</head>
<body>
  <main class="report-shell">
    <header class="report-header">
      <div>
        <p class="eyebrow">National EV Grid Simulator · Multi-Site Comparison &amp; Financial Brief</p>
        <h1>Finalist Portfolio Review ({{ site_count }} Sites)</h1>
        <div class="badge-row">
          <span class="badge">Region: {{ region_label }}</span>
          <span class="badge">{{ config_summary }}</span>
        </div>
      </div>
      <div class="meta-right">
        <div><strong>Generated:</strong> {{ generated_at }}</div>
        <div><strong>Finalists Compared:</strong> {{ site_count }}</div>
      </div>
    </header>

    {% if stress_warnings %}
    <div class="callout callout-moderate" role="note">
      <strong>Grid Stress Alerts:</strong>
      {% for item in stress_warnings %}
      <div>&bull; <strong>{{ item.site_title }}</strong> ({{ item.stress_display }}): {{ item.message }}</div>
      {% endfor %}
    </div>
    {% endif %}

    <section class="section-card">
      <h2>1. Side-by-Side Spatial &amp; Grid Telemetry</h2>
      <table>
        <thead>
          <tr>
            <th>Rank</th>
            <th>Site Name</th>
            <th class="num">Suitability</th>
            <th>Classification</th>
            <th class="num">EV Desert (mi)</th>
            <th class="num">Trans. Gap (mi)</th>
            <th class="num">Grid Stress</th>
            <th>Justice40 DAC</th>
            <th>Coordinates</th>
          </tr>
        </thead>
        <tbody>
          {% for row in rows %}
          <tr>
            <td>{{ row.rank_label }}</td>
            <td><strong>{{ row.site_title }}</strong></td>
            <td class="num {% if row.best_suitability %}best-cell{% endif %}">{{ row.suitability_str }}</td>
            <td>{{ row.status_label }}</td>
            <td class="num {% if row.best_dist %}best-cell{% endif %}">{{ row.dist_str }}</td>
            <td class="num {% if row.best_trans %}best-cell{% endif %}">{{ row.trans_str }}</td>
            <td class="num {% if row.best_stress %}best-cell{% endif %}">{{ row.stress_str }}</td>
            <td class="{% if row.best_j40 %}best-cell{% endif %}">{{ row.j40_status }}</td>
            <td>{{ row.coords_label }}</td>
          </tr>
          {% endfor %}
        </tbody>
      </table>
    </section>

    <section class="section-card">
      <h2>2. Side-by-Side Financial Summary</h2>
      <table>
        <thead>
          <tr>
            <th>Site Name</th>
            <th class="num">Gross CAPEX</th>
            <th class="num">Section 30C Credit</th>
            <th class="num">Net CAPEX</th>
            <th class="num">Annual NOI</th>
            <th class="num">Simple Payback</th>
            <th class="num">5-Year ROI</th>
            <th class="num">Util. / Tariff</th>
          </tr>
        </thead>
        <tbody>
          {% for row in rows %}
          <tr>
            <td><strong>{{ row.site_title }}</strong></td>
            <td class="num">{{ row.gross_capex_str }}</td>
            <td class="num">{{ row.credit_str }}</td>
            <td class="num {% if row.best_net_capex %}best-cell{% endif %}">{{ row.net_capex_str }}</td>
            <td class="num {% if row.best_noi %}best-cell{% endif %}">{{ row.annual_noi_str }}</td>
            <td class="num {% if row.best_payback %}best-cell{% endif %}">{{ row.payback_str }}</td>
            <td class="num {% if row.best_roi %}best-cell{% endif %}">{{ row.roi_str }}</td>
            <td class="num">{{ row.util_tariff_str }}</td>
          </tr>
          {% endfor %}
        </tbody>
      </table>
    </section>

    <footer class="disclaimer">
      <strong>Heuristic Planning Disclaimer:</strong>
      All CAPEX, IRS Section 30C, annual NOI, simple payback, and 5-year ROI figures are editable
      heuristic planning estimates modeled using {{ config_summary }} and active regional commercial
      electricity rate presets. They are not empirically calibrated forecasts and exclude DCF
      discounting, peak demand charges, land acquisition/lease costs, and formal utility
      interconnection engineering studies.
    </footer>
  </main>
</body>
</html>
"""
)


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return float(default)
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return float(default)
    return parsed if math.isfinite(parsed) else float(default)


def _clean_text(value: Any, default: str = "") -> str:
    if value is None:
        return default
    if isinstance(value, float) and math.isnan(value):
        return default
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return default
    return text


def _fmt_currency(value: Any) -> str:
    num = _safe_float(value, 0.0)
    return f"-${abs(round(num)):,}" if num < 0 else f"${round(num):,}"


def _fmt_coords(lat: Any, lon: Any) -> str:
    lat_val = _safe_float(lat, math.nan)
    lon_val = _safe_float(lon, math.nan)
    if not (math.isfinite(lat_val) and math.isfinite(lon_val)):
        return "N/A"
    return f"{lat_val:.5f}, {lon_val:.5f}"


def _stress_guidance(stress_score: float) -> tuple[str, str, str]:
    if stress_score >= STRESS_CRITICAL_THRESHOLD:
        return (
            "callout-critical",
            "Critical Transmission Constraint",
            "High combined regional load and transmission distance. Utility Make-Ready upgrade "
            "(1.85x multiplier) is modeled.",
        )
    if stress_score >= STRESS_MODERATE_THRESHOLD:
        return (
            "callout-moderate",
            "Moderate Upgrade Needed",
            "Elevated regional load or transmission distance. Moderate Make-Ready upgrade "
            "(1.35x multiplier) is modeled.",
        )
    return (
        "callout-prime",
        "Prime Interconnection",
        "Favorable grid headroom and transmission proximity (1.0x baseline Make-Ready).",
    )


def _default_timestamp(generated_at: str | None) -> str:
    if generated_at:
        return str(generated_at)
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")


def render_site_brief_html(
    site: Mapping[str, Any],
    financials: Mapping[str, Any] | None = None,
    *,
    assumptions: FinancialAssumptions | Mapping[str, Any] | None = None,
    generated_at: str | None = None,
) -> str:
    """Render a standalone, print-ready Site Due Diligence & Financial Brief HTML document."""
    fin = (
        dict(financials)
        if financials is not None
        else compute_site_financial_summary(site, assumptions=assumptions)
    )

    site_title = _clean_text(site.get("site_title") or site.get("site_name"), "Candidate Site")
    status_label = _clean_text(site.get("status"), "Candidate Retrofit Site")
    nearest_charger = _clean_text(site.get("nearest_charger"), "Nearest Active DCFC")
    ev_network = _clean_text(site.get("ev_network"), "")
    insight = _clean_text(site.get("insight"), "")
    tract_geoid = _clean_text(site.get("tract_geoid"), "Unverified")
    j40_status = _clean_text(site.get("j40_status"), "Unverified")
    section_30c_status = _clean_text(site.get("section_30c_status"), "Unverified")
    iso_code = _clean_text(site.get("site_iso_code") or fin.get("iso_code"), "MISO")
    iso_name = _clean_text(site.get("site_iso_name"), iso_code)
    load_display = _clean_text(site.get("site_load_display"), "Baseline")

    lat = site.get("source_lat", site.get("lat"))
    lon = site.get("source_lon", site.get("lon"))
    dist_miles = _safe_float(site.get("dist_miles"), 0.0)
    trans_dist_miles = _safe_float(site.get("trans_dist_miles"), 0.0)
    stress_score = _safe_float(site.get("real_grid_stress"), 50.0)
    stress_class, stress_heading, stress_message = _stress_guidance(stress_score)

    suitability_label = ""
    raw_score = site.get("suitability_score")
    if raw_score is not None:
        score_val = _safe_float(raw_score, math.nan)
        if math.isfinite(score_val):
            raw_rank = site.get("shortlist_rank", site.get("rank"))
            rank_suffix = ""
            if raw_rank is not None:
                try:
                    rank_int = int(raw_rank)
                    rank_suffix = f" (#{rank_int})"
                except (TypeError, ValueError):
                    pass
            suitability_label = f"Suitability Score: {score_val:.1f} / 100{rank_suffix}"

    simple_payback = fin.get("simple_payback_years")
    payback_str = (
        f"{float(simple_payback):.2f} yrs"
        if fin.get("is_viable", True)
        and simple_payback is not None
        and math.isfinite(float(simple_payback))
        else "Not viable"
    )
    raw_roi = fin.get("five_year_roi_pct")
    roi_str = (
        f"{float(raw_roi):+.1f}%"
        if raw_roi is not None and math.isfinite(float(raw_roi))
        else "N/A"
    )

    credit_val = _safe_float(fin.get("section_30c_credit"), 0.0)
    if credit_val > 0:
        credit_note = "30% PWA" if fin.get("pwa_met", True) else "6% Base"
    elif not fin.get("apply_30c", True):
        credit_note = "Not Applied"
    else:
        credit_note = "Ineligible / Unverified"

    return _SITE_BRIEF_TEMPLATE.render(
        common_css=_COMMON_CSS,
        site_title=site_title,
        status_label=status_label,
        suitability_label=suitability_label,
        iso_name=iso_name,
        iso_code=iso_code,
        ev_network=ev_network,
        generated_at=_default_timestamp(generated_at),
        coords_label=_fmt_coords(lat, lon),
        tract_geoid=tract_geoid,
        net_capex_str=_fmt_currency(fin.get("net_capex")),
        credit_str=_fmt_currency(credit_val),
        annual_noi_str=_fmt_currency(fin.get("annual_noi")),
        payback_str=payback_str,
        roi_str=roi_str,
        stress_callout_class=stress_class,
        stress_heading=stress_heading,
        stress_message=stress_message,
        insight=insight,
        dist_miles_str=format_distance(dist_miles),
        nearest_charger=nearest_charger,
        load_display=load_display,
        trans_dist_str=format_distance(trans_dist_miles),
        stress_display=format_stress_index(stress_score),
        j40_status=j40_status,
        section_30c_status=section_30c_status,
        make_ready_mult_str=f"{_safe_float(fin.get('make_ready_multiplier'), 1.0):.2f}",
        ports=int(fin.get("ports", 4)),
        power_kw=int(fin.get("power_kw", 150)),
        total_mw_str=f"{_safe_float(fin.get('total_mw'), 0.6):.2f}",
        architecture=_clean_text(fin.get("architecture"), "Modular"),
        civil_cost_str=_fmt_currency(fin.get("civil_cost")),
        make_ready_cost_str=_fmt_currency(fin.get("make_ready_cost")),
        hardware_cost_str=_fmt_currency(fin.get("hardware_cost")),
        gross_capex_str=_fmt_currency(fin.get("gross_capex")),
        credit_note=credit_note,
        util_pct_str=f"{_safe_float(fin.get('utilization_pct'), 15.0):.1f}",
        retail_price_str=f"{_safe_float(fin.get('retail_price_kwh'), 0.45):.2f}",
        utility_cost_str=f"{_safe_float(fin.get('utility_cost_kwh'), 0.15):.2f}",
        monthly_om_str=_fmt_currency(fin.get("monthly_om_per_port", 250.0)),
        annual_kwh_str=f"{round(_safe_float(fin.get('annual_kwh'), 0.0)):,}",
        annual_revenue_str=_fmt_currency(fin.get("annual_revenue")),
        annual_opex_str=_fmt_currency(fin.get("annual_operating_cost")),
        is_viable=bool(fin.get("is_viable", True)),
    )


def render_comparison_brief_html(
    sites: Sequence[Mapping[str, Any]],
    *,
    financials_list: Sequence[Mapping[str, Any]] | None = None,
    assumptions: FinancialAssumptions | Mapping[str, Any] | None = None,
    primary_iso_code: str = "",
    best_flags: Mapping[str, set[str]] | None = None,
    site_key_fn: Any = None,
    generated_at: str | None = None,
) -> str:
    """Render a standalone, print-ready Multi-Site Comparison Financial Brief HTML document."""
    cfg = FinancialAssumptions.from_mapping(assumptions)
    resolved_fin: list[dict[str, Any]] = []
    if financials_list is not None and len(financials_list) == len(sites):
        resolved_fin = [dict(item) for item in financials_list]
    else:
        resolved_fin = [compute_site_financial_summary(site, assumptions=cfg) for site in sites]

    # Identify best-in-column financial metrics when comparing 2+ sites
    best_net_capex_val: float | None = None
    best_noi_val: float | None = None
    best_payback_val: float | None = None
    best_roi_val: float | None = None
    if len(resolved_fin) >= 2:
        net_vals = [_safe_float(f.get("net_capex"), math.nan) for f in resolved_fin]
        net_vals = [v for v in net_vals if math.isfinite(v)]
        if net_vals:
            best_net_capex_val = min(net_vals)

        noi_vals = [_safe_float(f.get("annual_noi"), math.nan) for f in resolved_fin]
        noi_vals = [v for v in noi_vals if math.isfinite(v)]
        if noi_vals:
            best_noi_val = max(noi_vals)

        pb_vals = [
            float(f["simple_payback_years"])
            for f in resolved_fin
            if f.get("is_viable", True)
            and f.get("simple_payback_years") is not None
            and math.isfinite(float(f["simple_payback_years"]))
        ]
        if pb_vals:
            best_payback_val = min(pb_vals)

        roi_vals = [
            float(f["five_year_roi_pct"])
            for f in resolved_fin
            if f.get("five_year_roi_pct") is not None
            and math.isfinite(float(f["five_year_roi_pct"]))
        ]
        if roi_vals:
            best_roi_val = max(roi_vals)

    flags = best_flags or {}
    rows: list[dict[str, Any]] = []
    stress_warnings: list[dict[str, str]] = []

    for idx, (site, fin) in enumerate(zip(sites, resolved_fin, strict=True), start=1):
        site_title = _clean_text(site.get("site_title") or site.get("site_name"), f"Site #{idx}")
        site_key = site_key_fn(site) if callable(site_key_fn) else str(site.get("site_key", ""))
        raw_rank = site.get("rank", site.get("shortlist_rank"))
        try:
            rank_label = f"#{int(raw_rank)}" if raw_rank is not None else f"#{idx}"
        except (TypeError, ValueError):
            rank_label = f"#{idx}"

        suitability_num = _safe_float(site.get("suitability_score"), math.nan)
        dist_num = _safe_float(site.get("dist_miles"), math.nan)
        trans_num = _safe_float(site.get("trans_dist_miles"), math.nan)
        stress_num = _safe_float(site.get("real_grid_stress"), math.nan)

        if math.isfinite(stress_num) and stress_num >= STRESS_MODERATE_THRESHOLD:
            _, stress_heading, stress_msg = _stress_guidance(stress_num)
            stress_warnings.append(
                {
                    "site_title": site_title,
                    "stress_display": format_stress_index(stress_num),
                    "message": f"{stress_heading} — {stress_msg}",
                }
            )

        net_capex = _safe_float(fin.get("net_capex"), math.nan)
        annual_noi = _safe_float(fin.get("annual_noi"), math.nan)
        raw_pb = fin.get("simple_payback_years")
        pb_val = float(raw_pb) if (fin.get("is_viable", True) and raw_pb is not None) else None
        raw_roi = fin.get("five_year_roi_pct")
        roi_val = float(raw_roi) if raw_roi is not None else None

        rows.append(
            {
                "rank_label": rank_label,
                "site_title": site_title,
                "suitability_str": f"{suitability_num:.1f}"
                if math.isfinite(suitability_num)
                else "N/A",
                "status_label": _clean_text(site.get("status"), "N/A"),
                "dist_str": f"{dist_num:.2f}" if math.isfinite(dist_num) else "N/A",
                "trans_str": f"{trans_num:.2f}" if math.isfinite(trans_num) else "N/A",
                "stress_str": f"{stress_num:.1f}" if math.isfinite(stress_num) else "N/A",
                "j40_status": _clean_text(site.get("j40_status"), "No"),
                "coords_label": _fmt_coords(
                    site.get("source_lat", site.get("lat")),
                    site.get("source_lon", site.get("lon")),
                ),
                "gross_capex_str": _fmt_currency(fin.get("gross_capex")),
                "credit_str": _fmt_currency(fin.get("section_30c_credit")),
                "net_capex_str": _fmt_currency(net_capex),
                "annual_noi_str": _fmt_currency(annual_noi),
                "payback_str": f"{pb_val:.2f} yrs" if pb_val is not None else "Not viable",
                "roi_str": f"{roi_val:+.1f}%" if roi_val is not None else "N/A",
                "util_tariff_str": (
                    f"{_safe_float(fin.get('utilization_pct'), 15.0):.1f}% · "
                    f"${_safe_float(fin.get('retail_price_kwh'), 0.45):.2f}/"
                    f"${_safe_float(fin.get('utility_cost_kwh'), 0.15):.2f}"
                ),
                "best_suitability": bool(
                    site_key and site_key in flags.get("suitability_score", set())
                ),
                "best_dist": bool(site_key and site_key in flags.get("dist_miles", set())),
                "best_trans": bool(site_key and site_key in flags.get("trans_dist_miles", set())),
                "best_stress": bool(site_key and site_key in flags.get("real_grid_stress", set())),
                "best_j40": bool(site_key and site_key in flags.get("is_j40_dac", set())),
                "best_net_capex": bool(
                    best_net_capex_val is not None
                    and math.isfinite(net_capex)
                    and math.isclose(net_capex, best_net_capex_val, rel_tol=1e-9, abs_tol=1e-2)
                ),
                "best_noi": bool(
                    best_noi_val is not None
                    and math.isfinite(annual_noi)
                    and math.isclose(annual_noi, best_noi_val, rel_tol=1e-9, abs_tol=1e-2)
                ),
                "best_payback": bool(
                    best_payback_val is not None
                    and pb_val is not None
                    and math.isclose(pb_val, best_payback_val, rel_tol=1e-9, abs_tol=1e-2)
                ),
                "best_roi": bool(
                    best_roi_val is not None
                    and roi_val is not None
                    and math.isclose(roi_val, best_roi_val, rel_tol=1e-9, abs_tol=1e-2)
                ),
            }
        )

    config_summary = (
        f"{cfg.ports} x {cfg.power_kw} kW ({cfg.architecture}) · "
        f"30C {'On' if cfg.apply_30c else 'Off'} ({'PWA 30%' if cfg.pwa_met else 'Base 6%'}) · "
        f"O&M ${_safe_float(cfg.monthly_om_per_port, 250.0):.0f}/port/mo"
    )
    region_label = _clean_text(primary_iso_code, "National Portfolio").upper()

    return _COMPARISON_BRIEF_TEMPLATE.render(
        common_css=_COMMON_CSS,
        region_label=region_label,
        site_count=len(rows),
        config_summary=config_summary,
        generated_at=_default_timestamp(generated_at),
        stress_warnings=stress_warnings,
        rows=rows,
    )
