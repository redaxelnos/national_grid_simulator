"""Self-contained, print-ready executive HTML financial brief generators using Jinja2 autoescaping.

Produces offline-renderable Site Due Diligence Briefs and Executive Multi-Site Comparison
Briefs with institutional boardroom styling, inline vector SVG charts, print pagination rules,
spatial telemetry, grid stress warnings, full CAPEX/5-year pro-forma financial matrices,
portfolio rollups, and explicit heuristic disclaimers.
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
from grid_domain.payback import (
    DEFAULT_ANALYSIS_HORIZON_YEARS,
    DEFAULT_DISCOUNT_RATE_PCT,
    DEFAULT_PEAK_COINCIDENCE_PCT,
    DEFAULT_YEAR1_RAMP_PCT,
    FinancialAssumptions,
    calculate_dcf_metrics,
    calculate_npv_sensitivity_matrix,
    compute_site_financial_summary,
)

_JINJA_ENV = Environment(
    loader=BaseLoader(),
    autoescape=select_autoescape(enabled_extensions=("html", "xml"), default_for_string=True),
    trim_blocks=True,
    lstrip_blocks=True,
)

_COMMON_CSS = """
@page {
  size: letter portrait;
  margin: 0.48in;
}
* {
  box-sizing: border-box;
}
body {
  margin: 0;
  padding: 28px 20px;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  color: #0f172a;
  background: #eef2f6;
  line-height: 1.45;
  font-size: 12.5px;
  -webkit-font-smoothing: antialiased;
}
.report-shell {
  max-width: 1120px;
  margin: 0 auto;
  background: #ffffff;
  border: 1px solid #cbd5e1;
  border-radius: 10px;
  overflow: hidden;
  box-shadow: 0 10px 30px rgba(15, 23, 42, 0.08);
}
.exec-banner {
  background: linear-gradient(135deg, #0b132b 0%, #162447 58%, #1b3a57 100%);
  color: #f8fafc;
  padding: 26px 32px 22px 32px;
  border-bottom: 4px solid #0d9488;
}
.exec-banner-top {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 20px;
}
.eyebrow {
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: #5eead4;
  margin: 0 0 6px 0;
}
.exec-banner h1 {
  margin: 0;
  font-size: 24px;
  font-weight: 700;
  letter-spacing: -0.015em;
  line-height: 1.2;
  color: #ffffff;
}
.exec-subtitle {
  margin: 6px 0 0 0;
  font-size: 12.5px;
  color: #cbd5e1;
}
.meta-right {
  text-align: right;
  font-size: 11.5px;
  color: #cbd5e1;
  white-space: nowrap;
  line-height: 1.65;
  background: rgba(255, 255, 255, 0.07);
  border: 1px solid rgba(255, 255, 255, 0.15);
  border-radius: 8px;
  padding: 9px 13px;
}
.meta-right strong {
  color: #ffffff;
}
.badge-row {
  display: flex;
  flex-wrap: wrap;
  gap: 7px;
  margin-top: 12px;
}
.badge {
  display: inline-block;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  border: 1px solid rgba(255, 255, 255, 0.24);
  background: rgba(255, 255, 255, 0.12);
  color: #f8fafc;
}
.badge-emerald {
  background: rgba(16, 185, 129, 0.22);
  border-color: rgba(110, 231, 183, 0.55);
  color: #a7f3d0;
}
.badge-amber {
  background: rgba(245, 158, 11, 0.22);
  border-color: rgba(252, 211, 77, 0.55);
  color: #fde68a;
}
.badge-rose {
  background: rgba(244, 63, 94, 0.22);
  border-color: rgba(253, 164, 175, 0.55);
  color: #fecdd3;
}
.badge-light {
  background: #f1f5f9;
  border-color: #cbd5e1;
  color: #1e293b;
}
.badge-light-emerald {
  background: #ecfdf5;
  border-color: #6ee7b7;
  color: #065f46;
}
.badge-light-amber {
  background: #fffbeb;
  border-color: #fcd34d;
  color: #92400e;
}
.badge-light-rose {
  background: #fff1f2;
  border-color: #fda4af;
  color: #9f1239;
}
.report-body {
  padding: 24px 32px 28px 32px;
}
h2 {
  margin: 22px 0 10px 0;
  font-size: 14.5px;
  font-weight: 700;
  letter-spacing: 0.01em;
  color: #0f172a;
  border-bottom: 2px solid #e2e8f0;
  padding-bottom: 5px;
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  break-after: avoid;
  page-break-after: avoid;
}
.section-tag {
  font-size: 10.5px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: #64748b;
}
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 11px;
  margin: 0 0 18px 0;
  break-inside: avoid;
  page-break-inside: avoid;
}
.kpi-grid-5 {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 10px;
  margin: 0 0 18px 0;
  break-inside: avoid;
  page-break-inside: avoid;
}
.kpi-card {
  border: 1px solid #dbe2ea;
  border-top: 3px solid #0f172a;
  border-radius: 7px;
  padding: 11px 13px;
  background: #f8fafc;
}
.kpi-card-accent {
  border-top-color: #0d9488;
  background: #f0fdfa;
}
.kpi-label {
  font-size: 10px;
  font-weight: 700;
  color: #475569;
  text-transform: uppercase;
  letter-spacing: 0.06em;
}
.kpi-value {
  font-size: 18px;
  font-weight: 700;
  color: #0f172a;
  margin-top: 4px;
  font-variant-numeric: tabular-nums;
}
.kpi-sub {
  font-size: 10.5px;
  color: #64748b;
  margin-top: 3px;
  font-variant-numeric: tabular-nums;
}
.exec-summary-box {
  border: 1px solid #99f6e4;
  border-left: 5px solid #0d9488;
  background: linear-gradient(90deg, #f0fdfa 0%, #ffffff 100%);
  border-radius: 8px;
  padding: 14px 16px;
  margin: 0 0 16px 0;
  break-inside: avoid;
  page-break-inside: avoid;
}
.exec-summary-title {
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: #0f766e;
  margin: 0 0 5px 0;
}
.exec-summary-headline {
  font-size: 15px;
  font-weight: 700;
  color: #0f172a;
  margin: 0 0 6px 0;
}
.exec-summary-copy {
  margin: 0;
  color: #334155;
  font-size: 12.5px;
}
.callout {
  border-radius: 7px;
  padding: 10px 14px;
  margin: 10px 0 14px 0;
  border: 1px solid #bae6fd;
  border-left: 4px solid #0284c7;
  background: #f0f9ff;
  color: #0c4a6e;
  break-inside: avoid;
  page-break-inside: avoid;
}
.callout-critical {
  border-color: #fecdd3;
  border-left-color: #be123c;
  background: #fff1f2;
  color: #881337;
}
.callout-moderate {
  border-color: #fde68a;
  border-left-color: #d97706;
  background: #fffbeb;
  color: #78350f;
}
.callout-prime {
  border-color: #a7f3d0;
  border-left-color: #059669;
  background: #ecfdf5;
  color: #064e3b;
}
.section-card {
  margin-bottom: 16px;
  min-width: 0;
}
.avoid-break {
  break-inside: avoid;
  page-break-inside: avoid;
}
.sr-only {
  position: absolute;
  width: 1px;
  height: 1px;
  padding: 0;
  margin: -1px;
  overflow: hidden;
  clip: rect(0, 0, 0, 0);
  white-space: nowrap;
  border: 0;
}
.alert-list {
  margin: 6px 0 0 0;
  padding-left: 18px;
  list-style-type: disc;
}
.alert-list li {
  margin: 3px 0;
}
.chart-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 14px;
  margin: 10px 0 16px 0;
  break-inside: avoid;
  page-break-inside: avoid;
}
.chart-card {
  border: 1px solid #dbe2ea;
  border-radius: 8px;
  padding: 13px 15px;
  background: #ffffff;
  min-width: 0;
}
.chart-title {
  font-size: 12px;
  font-weight: 700;
  color: #0f172a;
  margin: 0 0 2px 0;
}
.chart-subtitle {
  font-size: 10.5px;
  color: #64748b;
  margin: 0 0 10px 0;
}
.chart-legend {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  font-size: 10.5px;
  color: #475569;
  margin-bottom: 8px;
}
.chart-swatch {
  display: inline-block;
  width: 9px;
  height: 9px;
  border-radius: 2px;
  margin-right: 4px;
  vertical-align: middle;
}
.table-wrap,
.table-scroll {
  position: relative;
  width: 100%;
  max-width: 100%;
  overflow-x: auto;
  -webkit-overflow-scrolling: touch;
}
.table-scroll:focus-visible {
  outline: 2px solid #0284c7;
  outline-offset: 2px;
  border-radius: 4px;
}
table {
  width: 100%;
  border-collapse: collapse;
  margin: 6px 0 10px 0;
  font-size: 11.6px;
}
thead {
  display: table-header-group;
}
tr {
  break-inside: avoid;
  page-break-inside: avoid;
}
th, td {
  border: 1px solid #dbe2ea;
  padding: 6.5px 8px;
  text-align: left;
  vertical-align: middle;
}
th {
  background: #0f172a;
  color: #f8fafc;
  font-weight: 600;
  font-size: 10.4px;
  letter-spacing: 0.03em;
  text-transform: uppercase;
}
tbody tr:nth-child(even) td {
  background: #f8fafc;
}
td.num, th.num {
  text-align: right;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.delta-pill {
  display: block;
  font-size: 9.6px;
  color: #64748b;
  font-weight: 500;
  margin-top: 1px;
}
.row-highlight td {
  background: #eef2f6 !important;
  font-weight: 700;
  color: #0f172a;
  border-top: 2px solid #94a3b8;
}
.best-cell {
  background: #ecfdf5 !important;
  color: #065f46 !important;
  font-weight: 700;
}
.best-badge {
  display: inline-block;
  margin-left: 4px;
  padding: 1px 6px;
  border-radius: 999px;
  background: #ecfdf5;
  color: #065f46;
  border: 1px solid #065f46;
  font-size: 9.5px;
  font-weight: 700;
  line-height: 1.3;
  letter-spacing: 0.02em;
  vertical-align: middle;
}
.neg-cell {
  color: #be123c !important;
  font-weight: 700;
}
.two-col {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 16px;
}
.tear-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
  margin-top: 8px;
}
.tear-card {
  border: 1px solid #dbe2ea;
  border-radius: 8px;
  padding: 12px 14px;
  background: #ffffff;
  break-inside: avoid;
  page-break-inside: avoid;
  min-width: 0;
}
.tear-card-header {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 8px;
  border-bottom: 1px solid #e2e8f0;
  padding-bottom: 7px;
  margin-bottom: 8px;
}
.tear-title {
  font-size: 13px;
  font-weight: 700;
  color: #0f172a;
  margin: 0;
}
.tear-meta {
  font-size: 10.5px;
  color: #64748b;
  margin-top: 2px;
}
.tear-metrics {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 6px;
  margin-bottom: 8px;
}
.tear-stat {
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  border-radius: 5px;
  padding: 5px 7px;
}
.tear-stat-label {
  font-size: 9.5px;
  text-transform: uppercase;
  color: #64748b;
  letter-spacing: 0.04em;
}
.tear-stat-val {
  font-size: 12px;
  font-weight: 700;
  color: #0f172a;
  font-variant-numeric: tabular-nums;
}
.tear-note {
  font-size: 11px;
  color: #334155;
  margin: 0;
}
.disclaimer {
  margin-top: 18px;
  padding: 12px 15px;
  border-radius: 8px;
  border: 1px solid #cbd5e1;
  background: #f8fafc;
  font-size: 11px;
  color: #334155;
  break-inside: avoid;
  page-break-inside: avoid;
}
.sens-pos {
  background: #ecfdf5;
  color: #065f46;
  font-weight: 600;
  text-align: center;
}
.sens-neg {
  background: #fef2f2;
  color: #991b1b;
  font-weight: 600;
  text-align: center;
}
.sens-base {
  background: #e0f2fe;
  color: #0c4a6e;
  border: 2px solid #0284c7;
  font-weight: 700;
  text-align: center;
}
.sens-row-hdr {
  background: #f8fafc;
  color: #0f172a;
  font-weight: 600;
  text-align: left;
}
.disclaimer strong {
  color: #0f172a;
}
.report-footer-bar {
  display: flex;
  justify-content: space-between;
  font-size: 10.5px;
  color: #64748b;
  border-top: 1px solid #e2e8f0;
  margin-top: 14px;
  padding-top: 8px;
}
@media (max-width: 720px) {
  .exec-banner-top,
  .report-header {
    flex-direction: column;
    align-items: stretch;
    gap: 12px;
  }
  .meta-right {
    text-align: left;
    white-space: normal;
  }
  .kpi-grid,
  .kpi-grid-5 {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .two-col,
  .chart-grid,
  .tear-grid {
    grid-template-columns: minmax(0, 1fr);
  }
  h2,
  .tear-card-header,
  .report-footer-bar {
    flex-wrap: wrap;
    gap: 6px;
  }
}
@media (max-width: 480px) {
  body {
    padding: 8px;
  }
  .exec-banner,
  .report-body {
    padding: 14px 12px;
  }
  .exec-banner h1 {
    font-size: 20px;
  }
  .kpi-grid,
  .kpi-grid-5,
  .tear-metrics {
    grid-template-columns: minmax(0, 1fr);
  }
  h1,
  h2,
  h3,
  .exec-subtitle,
  .meta-right,
  .kpi-value,
  .tear-meta,
  .tear-note,
  .disclaimer,
  .report-footer-bar {
    overflow-wrap: anywhere;
  }
}
@media print {
  body {
    background: #ffffff;
    padding: 0;
    font-size: 10.6px;
  }
  .report-shell {
    max-width: 100%;
    border: none;
    border-radius: 0;
    box-shadow: none;
  }
  .report-body {
    padding: 14px 4px 6px 4px;
  }
  .exec-banner {
    padding: 16px 20px 14px 20px;
  }
  .exec-banner, .kpi-card, .kpi-card-accent, .badge, .callout, .disclaimer,
  th, .best-cell, .exec-summary-box, .row-highlight td, .tear-stat {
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
    <header class="exec-banner">
      <div class="exec-banner-top">
        <div>
          <p class="eyebrow">National EV Grid Simulator · Executive Site Due Diligence Brief</p>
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
      </div>
    </header>

    <div class="report-body">
      <section class="kpi-grid" aria-label="Headline Financial Summary">
        <div class="kpi-card kpi-card-accent">
          <div class="kpi-label">Net Project CAPEX</div>
          <div class="kpi-value">{{ net_capex_str }}</div>
          <div class="kpi-sub">Gross: {{ gross_capex_str }} · 30C: {{ credit_str }}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Net Present Value ({{ dcf_horizon }}Y NPV)</div>
          <div class="kpi-value">{{ npv_str }}</div>
          <div class="kpi-sub">WACC: {{ discount_rate_str }}% · Y1 Ramp: {{ year1_ramp_str }}%</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">IRR / Discounted Payback</div>
          <div class="kpi-value">{{ irr_str }} · {{ disc_payback_str }}</div>
          <div class="kpi-sub">Breakeven Util: {{ breakeven_util_str }}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Annual NOI / Simple Payback</div>
          <div class="kpi-value">{{ annual_noi_str }} · {{ payback_str }}</div>
          <div class="kpi-sub">5-Yr ROI: {{ roi_str }} ({{ ports }} &times; {{ power_kw }} kW)</div>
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

      <section class="section-card avoid-break">
        <h2>
          <span>1. Spatial Telemetry &amp; Federal Eligibility</span>
          <span class="section-tag">Corridor &amp; Grid Profile</span>
        </h2>
        <div class="table-scroll" tabindex="0" role="region" aria-label="1. Spatial Telemetry &amp; Federal Eligibility">
          <table>
            <caption class="sr-only">Spatial Telemetry &amp; Federal Eligibility</caption>
            <thead>
              <tr>
                <th scope="col">Telemetry Metric</th>
                <th scope="col">Observed Value</th>
                <th scope="col">Grid &amp; Policy Context</th>
                <th scope="col">Status</th>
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
        </div>
      </section>

      <div class="two-col avoid-break">
        <section class="section-card">
          <h2><span>2. CAPEX &amp; Section 30C Breakdown</span></h2>
          <div class="table-scroll" tabindex="0" role="region" aria-label="2. CAPEX &amp; Section 30C Breakdown">
            <table>
              <caption class="sr-only">CAPEX &amp; Section 30C Breakdown</caption>
              <thead>
                <tr>
                  <th scope="col">Line Item</th>
                  <th scope="col" class="num">Estimate</th>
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
          </div>
        </section>

        <section class="section-card">
          <h2><span>3. Multi-Year DCF &amp; Operating Pro Forma</span></h2>
          <div class="table-scroll" tabindex="0" role="region" aria-label="3. Multi-Year DCF &amp; Operating Pro Forma">
            <table>
              <caption class="sr-only">Multi-Year DCF and Operating Pro Forma</caption>
              <thead>
                <tr>
                  <th scope="col">Operating / DCF Metric</th>
                  <th scope="col" class="num">Modeled Value</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Steady-State Utilization / Year-1 Ramp</td>
                  <td class="num">{{ util_pct_str }}% · {{ year1_ramp_str }}% Y1 (to Y3)</td>
                </tr>
                <tr>
                  <td>DCF Horizon / Discount Rate (WACC)</td>
                  <td class="num">{{ dcf_horizon }} yrs · {{ discount_rate_str }}%</td>
                </tr>
                <tr>
                  <td>Retail Charging Price / Utility Cost</td>
                  <td class="num">${{ retail_price_str }} / ${{ utility_cost_str }} per kWh</td>
                </tr>
                <tr>
                  <td>Demand Charge / Peak Coincidence</td>
                  <td class="num">${{ demand_charge_str }}/kW-mo · {{ peak_coincidence_str }}%</td>
                </tr>
                <tr>
                  <td>Annual Demand Cost</td>
                  <td class="num">{{ annual_demand_cost_str }}/yr</td>
                </tr>
                <tr>
                  <td>Monthly O&amp;M per Port</td>
                  <td class="num">{{ monthly_om_str }}/mo</td>
                </tr>
                <tr>
                  <td>Steady-State Annual Revenue</td>
                  <td class="num">{{ annual_revenue_str }}/yr</td>
                </tr>
                <tr>
                  <td>Annual Operating Cost (Energy + Demand + O&amp;M)</td>
                  <td class="num">{{ annual_opex_str }}/yr</td>
                </tr>
                <tr class="row-highlight">
                  <td>Annual Net Operating Income (NOI)</td>
                  <td class="num">{{ annual_noi_str }}/yr</td>
                </tr>
                <tr class="row-highlight">
                  <td>Net Present Value (NPV) / IRR</td>
                  <td class="num">{{ npv_str }} · {{ irr_str }}</td>
                </tr>
                <tr>
                  <td>Discounted Payback / Breakeven Util</td>
                  <td class="num">{{ disc_payback_str }} · {{ breakeven_util_str }}</td>
                </tr>
                <tr>
                  <td>Simple Payback / 5-Year Cumulative ROI</td>
                  <td class="num">{{ payback_str }} · {{ roi_str }}</td>
                </tr>
              </tbody>
            </table>
          </div>
          {% if not is_viable %}
          <div class="callout callout-critical" role="alert">
            <strong>Viability Warning:</strong> Modeled annual NOI ({{ annual_noi_str }}/yr) is zero or negative under current tariff and O&amp;M assumptions.
          </div>
          {% endif %}
        </section>
      </div>

      <section class="section-card avoid-break">
        <h2>
          <span>{{ dcf_horizon }}-Year DCF Cash-Flow Schedule</span>
          <span class="section-tag">WACC {{ discount_rate_str }}% · Y1 Ramp {{ year1_ramp_str }}%</span>
        </h2>
        <div class="table-scroll" tabindex="0" role="region" aria-label="{{ dcf_horizon }}-Year DCF Cash-Flow Schedule">
          <table>
            <caption class="sr-only">{{ dcf_horizon }}-Year Discounted Cash-Flow Schedule</caption>
            <thead>
              <tr>
                <th scope="col">Year</th>
                <th scope="col" class="num">Utilization %</th>
                <th scope="col" class="num">Revenue</th>
                <th scope="col" class="num">Operating Cost</th>
                <th scope="col" class="num">Net Cash Flow</th>
                <th scope="col" class="num">Discounted CF</th>
              </tr>
            </thead>
            <tbody>
              {% for row in dcf_schedule_rows %}
              <tr {% if row.is_y0 %}class="row-highlight"{% endif %}>
                <td>{{ row.label }}</td>
                <td class="num">{{ row.util_str }}</td>
                <td class="num">{{ row.revenue_str }}</td>
                <td class="num">{{ row.opex_str }}</td>
                <td class="num {% if row.ncf_neg %}neg-cell{% endif %}">{{ row.ncf_str }}</td>
                <td class="num {% if row.dcf_neg %}neg-cell{% endif %}">{{ row.dcf_str }}</td>
              </tr>
              {% endfor %}
            </tbody>
          </table>
        </div>
      </section>

      <section class="section-card avoid-break">
        <h2>
          <span>NPV Sensitivity Matrix (Utilization vs. Retail Price)</span>
          <span class="section-tag">{{ sens_summary.viable_count }}/{{ sens_summary.total_count }} Scenarios Viable · Range {{ sens_summary.min_npv_str }} to {{ sens_summary.max_npv_str }}</span>
        </h2>
        <div class="table-scroll" tabindex="0" role="region" aria-label="NPV Sensitivity Matrix">
          <table>
            <caption class="sr-only">5x5 NPV Sensitivity Matrix across Steady-State Utilization and Retail Charging Price</caption>
            <thead>
              <tr>
                <th scope="col">Util &#92; Price</th>
                {% for price_lbl in sens_price_headers %}
                <th scope="col" class="num">{{ price_lbl }}</th>
                {% endfor %}
              </tr>
            </thead>
            <tbody>
              {% for srow in sens_rows %}
              <tr>
                <td class="sens-row-hdr">{{ srow.util_label }}</td>
                {% for cell in srow.cells %}
                <td class="{{ cell.css_class }}">{{ cell.marker }} {{ cell.npv_compact }}<span class="sr-only"> ({{ cell.sr_label }})</span></td>
                {% endfor %}
              </tr>
              {% endfor %}
            </tbody>
          </table>
        </div>
      </section>

      <section class="chart-card avoid-break">
        <div class="chart-title">Capital Stack Allocation (Gross CAPEX Components &amp; 30C Offset)</div>
        <div class="chart-subtitle">Proportional capital exposure across hardware, make-ready interconnection, civil works, and federal tax credit offset</div>
        <svg viewBox="0 0 720 74" width="100%" height="74" role="img" aria-label="{{ capex_chart_a11y.aria_label }}" aria-describedby="site-capex-chart-summary">
          <title>{{ capex_chart_a11y.title }}</title>
          <desc>{{ capex_chart_a11y.summary }}</desc>
          <rect x="0" y="10" width="{{ capex_bars.hw_w }}" height="24" rx="3" fill="#0f172a" />
          <rect x="{{ capex_bars.mr_x }}" y="10" width="{{ capex_bars.mr_w }}" height="24" fill="#0284c7" />
          <rect x="{{ capex_bars.civ_x }}" y="10" width="{{ capex_bars.civ_w }}" height="24" rx="3" fill="#64748b" />
          {% if capex_bars.cred_w > 0 %}
          <rect x="0" y="42" width="{{ capex_bars.net_w }}" height="16" rx="3" fill="#1e3a5f" />
          <rect x="{{ capex_bars.net_w }}" y="42" width="{{ capex_bars.cred_w }}" height="16" rx="3" fill="#059669" />
          {% else %}
          <rect x="0" y="42" width="720" height="16" rx="3" fill="#1e3a5f" />
          {% endif %}
          <text x="4" y="70" font-size="10.5" fill="#475569">Hardware {{ hardware_cost_str }} ({{ capex_bars.hw_pct }}%) · Make-Ready {{ make_ready_cost_str }} ({{ capex_bars.mr_pct }}%) · Civil {{ civil_cost_str }} ({{ capex_bars.civ_pct }}%) | Net CAPEX {{ net_capex_str }} vs. 30C Credit {{ credit_str }}</text>
        </svg>
        <p id="site-capex-chart-summary" class="sr-only">{{ capex_chart_a11y.summary }}</p>
      </section>

      {% if site_rfp %}
      <section class="section-card avoid-break">
        <h2>
          <span>4. Federal County Cost Index, Tariff &amp; Competitive Landscape</span>
          <span class="section-tag">Source-Traceable RFP Intelligence</span>
        </h2>
        <div class="table-scroll" tabindex="0" role="region" aria-label="4. Federal County Cost Index, Tariff &amp; Competitive Landscape">
          <table>
            <caption class="sr-only">Federal County Cost Index, Tariff &amp; Competitive Landscape</caption>
            <thead>
              <tr>
                <th scope="col">Benchmark Category</th>
                <th scope="col">Verified Value</th>
                <th scope="col">Provenance / Vintage</th>
                <th scope="col">Status</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>County Electrical Labor (BLS QCEW)</td>
                <td>{{ site_rfp.wage_ratio_str }} ({{ site_rfp.county_label }})</td>
                <td>{{ site_rfp.resolution_level }} · {{ site_rfp.qcew_period }}</td>
                <td>{{ site_rfp.cost_status }}</td>
              </tr>
              <tr>
                <td>County &amp; PPI-Adjusted CAPEX</td>
                <td>Gross {{ site_rfp.adj_gross_str }} ({{ site_rfp.capex_delta_str }}) · Net {{ site_rfp.adj_net_str }}</td>
                <td>{{ site_rfp.formula_note }}</td>
                <td>{{ site_rfp.cost_status }}</td>
              </tr>
              <tr>
                <td>Commercial Utility Tariff</td>
                <td>{{ site_rfp.tariff_rate_str }}</td>
                <td>{{ site_rfp.tariff_source_detail }}</td>
                <td>{{ site_rfp.tariff_status }}</td>
              </tr>
              <tr>
                <td>Competitive DCFC &amp; Planned Pipeline</td>
                <td>Active 5/15/25 mi: {{ site_rfp.active_ports_ring_str }} · Planned 15/25 mi: {{ site_rfp.planned_ring_str }}</td>
                <td>HHI / Open-Net: {{ site_rfp.hhi_open_str }}</td>
                <td>{{ site_rfp.comp_status }}</td>
              </tr>
              <tr>
                <td>County Demand Profile (Census ACS)</td>
                <td>{{ site_rfp.acs_summary_str }}</td>
                <td>U.S. Census Bureau ACS 5-Year</td>
                <td>{{ site_rfp.acs_status }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        {% if site_rfp.bullets %}
        <div class="callout" role="note">
          <strong>RFP Justification Summary:</strong>
          <ul class="alert-list">
            {% for b in site_rfp.bullets %}
            <li>{{ b }}</li>
            {% endfor %}
          </ul>
        </div>
        {% endif %}
      </section>
      {% endif %}

      <footer class="disclaimer">
        <strong>Heuristic Planning Disclaimer:</strong>
        Financial figures in this brief are editable heuristic planning estimates generated from
        {{ ports }} &times; {{ power_kw }} kW ports ({{ architecture }}), {{ util_pct_str }}%
        steady-state utilization ({{ year1_ramp_str }}% Year-1 ramp to Year 3), a {{ dcf_horizon }}-year
        discounted cash-flow (DCF) schedule at {{ discount_rate_str }}% WACC, ${{ retail_price_str }}/kWh
        retail price, ${{ utility_cost_str }}/kWh commercial utility energy rate ({{ iso_code }} baseline),
        and {{ monthly_om_str }}/port/month O&amp;M.
        {% if demand_charge_active %}
        Utility peak demand charges are included in the pro-forma totals at ${{ demand_charge_str }}/kW-mo
        ({{ peak_coincidence_str }}% peak coincidence; {{ annual_demand_cost_str }}/yr).
        {% else %}
        Utility peak demand charges are set to $0.00/kW-mo (energy-only tariff assumption).
        {% endif %}
        Estimates are not empirically calibrated forecasts
        and exclude time-of-use interval simulation, mid-life hardware replacement CAPEX, land lease
        costs, and site-specific civil engineering quotes. IRS Section 30C tax credit eligibility is a
        planning estimate subject to formal census-tract and Prevailing Wage &amp; Apprenticeship (PWA)
        verification.
      </footer>
      <div class="report-footer-bar">
        <span>National EV Grid Command &amp; Corridor Reach Simulator</span>
        <span>Decision-Support Brief · {{ generated_at }}</span>
      </div>
    </div>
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
  <title>Executive Investment Comparison Brief — {{ region_label }}</title>
  <style>{{ common_css }}</style>
</head>
<body>
  <main class="report-shell">
    <header class="exec-banner">
      <div class="exec-banner-top">
        <div>
          <p class="eyebrow">National EV Grid Simulator · Executive Investment Committee Packet</p>
          <h1>Finalist Portfolio Review ({{ site_count }} Sites)</h1>
          <p class="exec-subtitle">Multi-site spatial, grid interconnection, federal equity, and 5-year capital economics evaluation</p>
          <div class="badge-row">
            <span class="badge">Region: {{ region_label }}</span>
            <span class="badge">{{ config_summary }}</span>
            <span class="badge badge-emerald">{{ viable_count }}/{{ site_count }} Economically Viable</span>
            {% if j40_eligible_count > 0 %}
            <span class="badge badge-emerald">{{ j40_eligible_count }} Justice40 / 30C Qualified</span>
            {% endif %}
          </div>
        </div>
        <div class="meta-right">
          <div><strong>Generated:</strong> {{ generated_at }}</div>
          <div><strong>Finalists Compared:</strong> {{ site_count }}</div>
          <div><strong>Total Capacity:</strong> {{ portfolio.total_mw_str }} MW</div>
        </div>
      </div>
    </header>

    <div class="report-body">
      {% macro metric_cell(value, is_best=False, is_num=True, is_neg=False, delta="") -%}
      <td class="{% if is_num %}num {% endif %}{% if is_best %}best-cell{% elif is_neg %}neg-cell{% endif %}">{{ value }}{% if is_best %} <span class="best-badge" aria-hidden="true">Best</span><span class="sr-only"> (Best in column)</span>{% endif %}{% if delta %}<span class="delta-pill">{{ delta }}</span>{% endif %}</td>
      {%- endmacro %}
      {% if recommendation %}
      <section class="exec-summary-box" role="region" aria-label="Executive Recommendation">
        <div class="exec-summary-title">Executive Recommendation · Lead Candidate</div>
        <div class="exec-summary-headline">{{ recommendation.headline }}</div>
        <p class="exec-summary-copy">{{ recommendation.rationale }}</p>
      </section>
      {% endif %}

      <section class="kpi-grid-5" aria-label="Portfolio Rollup KPIs">
        <div class="kpi-card">
          <div class="kpi-label">Portfolio Gross CAPEX</div>
          <div class="kpi-value">{{ portfolio.gross_capex_str }}</div>
          <div class="kpi-sub">Avg {{ portfolio.avg_gross_capex_str }} / site</div>
        </div>
        <div class="kpi-card kpi-card-accent">
          <div class="kpi-label">Total 30C Tax Credits</div>
          <div class="kpi-value">{{ portfolio.credit_str }}</div>
          <div class="kpi-sub">{{ portfolio.credit_share_str }} of Gross CAPEX</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Portfolio Net CAPEX</div>
          <div class="kpi-value">{{ portfolio.net_capex_str }}</div>
          <div class="kpi-sub">Avg {{ portfolio.avg_net_capex_str }} / site</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Combined Annual NOI</div>
          <div class="kpi-value">{{ portfolio.annual_noi_str }}</div>
          <div class="kpi-sub">Rev {{ portfolio.annual_revenue_str }} / yr</div>
        </div>
        <div class="kpi-card kpi-card-accent">
          <div class="kpi-label">Blended Payback / 5-Yr ROI</div>
          <div class="kpi-value">{{ portfolio.payback_str }} · {{ portfolio.roi_str }}</div>
          <div class="kpi-sub">5-Yr Profit: {{ portfolio.five_year_profit_str }}</div>
        </div>
      </section>

      {% if stress_warnings %}
      <div class="callout callout-moderate" role="note">
        <strong>Grid Stress Alerts:</strong>
        <ul class="alert-list">
          {% for item in stress_warnings %}
          <li><strong>{{ item.site_title }}</strong> ({{ item.stress_display }}): {{ item.message }}</li>
          {% endfor %}
        </ul>
      </div>
      {% endif %}

      {% if rows %}
      <section class="chart-grid" aria-label="Comparative Executive Charts">
        <div class="chart-card">
          <div class="chart-title">Capital Stack by Finalist (Net CAPEX + 30C Credit)</div>
          <div class="chart-subtitle">Full bar width reflects Gross CAPEX; emerald segment shows IRS Section 30C offset</div>
          <div class="chart-legend">
            <span><i class="chart-swatch" aria-hidden="true" style="background:#0f172a;"></i>Net CAPEX</span>
            <span><i class="chart-swatch" aria-hidden="true" style="background:#059669;"></i>Section 30C Credit</span>
          </div>
          <svg viewBox="0 0 470 {{ chart_height }}" width="100%" height="{{ chart_height }}" role="img" aria-label="{{ capex_chart_a11y.aria_label }}" aria-describedby="comparison-capex-chart-summary">
            <title>{{ capex_chart_a11y.title }}</title>
            <desc>{{ capex_chart_a11y.desc }}</desc>
            {% for row in rows %}
            <text x="0" y="{{ row.svg_y + 13 }}" font-size="10.5" font-weight="600" fill="#0f172a">{{ row.short_title }}</text>
            <rect x="135" y="{{ row.svg_y + 2 }}" width="{{ row.svg_net_w }}" height="16" rx="2" fill="#0f172a" />
            {% if row.svg_credit_w > 0 %}
            <rect x="{{ 135 + row.svg_net_w }}" y="{{ row.svg_y + 2 }}" width="{{ row.svg_credit_w }}" height="16" rx="2" fill="#059669" />
            {% endif %}
            <text x="{{ 141 + row.svg_net_w + row.svg_credit_w }}" y="{{ row.svg_y + 13 }}" font-size="10" fill="#334155">{{ row.net_capex_str }} net</text>
            {% endfor %}
          </svg>
          <ul id="comparison-capex-chart-summary" class="sr-only">
            {% for item in capex_chart_a11y.summary_items %}
            <li>{{ item }}</li>
            {% endfor %}
          </ul>
        </div>

        <div class="chart-card">
          <div class="chart-title">5-Year Cumulative ROI &amp; Simple Payback</div>
          <div class="chart-subtitle">Relative return profile across modeled finalists under active tariff &amp; utilization settings</div>
          <div class="chart-legend">
            <span><i class="chart-swatch" aria-hidden="true" style="background:#0d9488;"></i>Positive 5-Yr ROI</span>
            <span><i class="chart-swatch" aria-hidden="true" style="background:#be123c;"></i>Negative / Non-Viable</span>
          </div>
          <svg viewBox="0 0 470 {{ chart_height }}" width="100%" height="{{ chart_height }}" role="img" aria-label="{{ roi_chart_a11y.aria_label }}" aria-describedby="comparison-roi-chart-summary">
            <title>{{ roi_chart_a11y.title }}</title>
            <desc>{{ roi_chart_a11y.desc }}</desc>
            {% for row in rows %}
            <text x="0" y="{{ row.svg_y + 13 }}" font-size="10.5" font-weight="600" fill="#0f172a">{{ row.short_title }}</text>
            <rect x="135" y="{{ row.svg_y + 2 }}" width="{{ row.svg_roi_w }}" height="16" rx="2" fill="{{ row.svg_roi_color }}" />
            <text x="{{ 141 + row.svg_roi_w }}" y="{{ row.svg_y + 13 }}" font-size="10" fill="#334155">{{ row.roi_str }} ({{ row.payback_str }})</text>
            {% endfor %}
          </svg>
          <ul id="comparison-roi-chart-summary" class="sr-only">
            {% for item in roi_chart_a11y.summary_items %}
            <li>{{ item }}</li>
            {% endfor %}
          </ul>
        </div>
      </section>
      {% endif %}

      <section class="section-card">
        <h2>
          <span>1. Side-by-Side Spatial, Grid &amp; Policy Telemetry</span>
          <span class="section-tag">Corridor Access &amp; Federal Eligibility</span>
        </h2>
        <div class="table-scroll" tabindex="0" role="region" aria-label="1. Side-by-Side Spatial, Grid &amp; Policy Telemetry">
          <table>
            <caption class="sr-only">Side-by-Side Spatial, Grid &amp; Policy Telemetry</caption>
            <thead>
              <tr>
                <th scope="col">Rank</th>
                <th scope="col">Site Name</th>
                <th scope="col" class="num">Suitability</th>
                <th scope="col">Classification</th>
                <th scope="col">ISO / Load</th>
                <th scope="col" class="num">EV Desert (mi)</th>
                <th scope="col">Nearest Active Hub</th>
                <th scope="col" class="num">Trans. Gap (mi)</th>
                <th scope="col" class="num">Grid Stress</th>
                <th scope="col" class="num">MR Mult.</th>
                <th scope="col">Justice40 DAC</th>
                <th scope="col">30C / Tract</th>
              </tr>
            </thead>
            <tbody>
              {% for row in rows %}
              <tr>
                <td><strong>{{ row.rank_label }}</strong></td>
                <td>
                  <strong>{{ row.site_title }}</strong>
                  <span class="delta-pill">{{ row.coords_label }}</span>
                </td>
                {{ metric_cell(row.suitability_str, is_best=row.best_suitability, is_num=True, delta=row.suitability_delta_str) }}
                <td>{{ row.status_label }}</td>
                <td>
                  {{ row.iso_code }}
                  <span class="delta-pill">{{ row.load_display }}</span>
                </td>
                {{ metric_cell(row.dist_str, is_best=row.best_dist, is_num=True) }}
                <td>{{ row.nearest_charger }}</td>
                {{ metric_cell(row.trans_str, is_best=row.best_trans, is_num=True) }}
                {{ metric_cell(row.stress_str, is_best=row.best_stress, is_num=True) }}
                <td class="num">{{ row.mr_mult_str }}x</td>
                {{ metric_cell(row.j40_status, is_best=row.best_j40, is_num=False) }}
                <td>
                  {{ row.section_30c_status }}
                  <span class="delta-pill">{{ row.tract_geoid }}</span>
                </td>
              </tr>
              {% endfor %}
              <tr class="row-highlight">
                <td colspan="2">Portfolio Average / Summary ({{ site_count }} sites)</td>
                <td class="num">{{ portfolio.avg_suitability_str }}</td>
                <td>—</td>
                <td>{{ region_label }}</td>
                <td class="num">{{ portfolio.avg_dist_str }}</td>
                <td>—</td>
                <td class="num">{{ portfolio.avg_trans_str }}</td>
                <td class="num">{{ portfolio.avg_stress_str }}</td>
                <td class="num">{{ portfolio.avg_mr_mult_str }}x</td>
                <td>{{ j40_eligible_count }}/{{ site_count }} DAC</td>
                <td>{{ portfolio.credit_count }}/{{ site_count }} Credited</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <section class="section-card">
        <h2>
          <span>2. Side-by-Side CAPEX &amp; 5-Year Pro-Forma Financial Matrix</span>
          <span class="section-tag">Capital Stack &amp; Operating Economics</span>
        </h2>
        <div class="table-scroll" tabindex="0" role="region" aria-label="2. Side-by-Side CAPEX &amp; 5-Year Pro-Forma Financial Matrix">
          <table>
            <caption class="sr-only">Side-by-Side CAPEX &amp; 5-Year Pro-Forma Financial Matrix</caption>
            <thead>
              <tr>
                <th scope="col">Site Name</th>
                <th scope="col" class="num">Hardware</th>
                <th scope="col" class="num">Civil</th>
                <th scope="col" class="num">Make-Ready</th>
                <th scope="col" class="num">Gross CAPEX</th>
                <th scope="col" class="num">Section 30C Credit</th>
                <th scope="col" class="num">Net CAPEX</th>
                <th scope="col" class="num">Annual kWh</th>
                <th scope="col" class="num">Annual Rev.</th>
                <th scope="col" class="num">Annual OpEx</th>
                <th scope="col" class="num">Annual NOI</th>
                <th scope="col" class="num">Simple Payback</th>
                <th scope="col" class="num">5-Year Net Profit</th>
                <th scope="col" class="num">5-Year ROI</th>
                <th scope="col" class="num">Util. / Tariff &amp; Demand</th>
              </tr>
            </thead>
            <tbody>
              {% for row in rows %}
              <tr>
                <td><strong>{{ row.site_title }}</strong></td>
                <td class="num">{{ row.hardware_cost_str }}</td>
                <td class="num">{{ row.civil_cost_str }}</td>
                <td class="num">{{ row.make_ready_cost_str }}</td>
                <td class="num">{{ row.gross_capex_str }}</td>
                <td class="num">{{ row.credit_str }}</td>
                {{ metric_cell(row.net_capex_str, is_best=row.best_net_capex, is_num=True, delta=row.net_capex_delta_str) }}
                <td class="num">{{ row.annual_kwh_str }}</td>
                <td class="num">{{ row.annual_revenue_str }}</td>
                <td class="num">{{ row.annual_opex_str }}</td>
                {{ metric_cell(row.annual_noi_str, is_best=row.best_noi, is_num=True, is_neg=not row.is_viable) }}
                {{ metric_cell(row.payback_str, is_best=row.best_payback, is_num=True, is_neg=not row.is_viable) }}
                <td class="num {% if row.five_year_profit_neg %}neg-cell{% endif %}">{{ row.five_year_profit_str }}</td>
                {{ metric_cell(row.roi_str, is_best=row.best_roi, is_num=True, is_neg=row.five_year_profit_neg) }}
                <td class="num">{{ row.util_tariff_str }}<span class="delta-pill">{{ row.demand_tariff_str }}</span></td>
              </tr>
              {% endfor %}
              <tr class="row-highlight">
                <td>Portfolio Total / Blended</td>
                <td class="num">{{ portfolio.hardware_cost_str }}</td>
                <td class="num">{{ portfolio.civil_cost_str }}</td>
                <td class="num">{{ portfolio.make_ready_cost_str }}</td>
                <td class="num">{{ portfolio.gross_capex_str }}</td>
                <td class="num">{{ portfolio.credit_str }}</td>
                <td class="num">{{ portfolio.net_capex_str }}</td>
                <td class="num">{{ portfolio.annual_kwh_str }}</td>
                <td class="num">{{ portfolio.annual_revenue_str }}</td>
                <td class="num">{{ portfolio.annual_opex_str }}</td>
                <td class="num">{{ portfolio.annual_noi_str }}</td>
                <td class="num">{{ portfolio.payback_str }}</td>
                <td class="num">{{ portfolio.five_year_profit_str }}</td>
                <td class="num">{{ portfolio.roi_str }}</td>
                <td class="num">{{ portfolio.avg_util_str }}% avg<span class="delta-pill">{{ portfolio.avg_demand_str }}/kW-mo avg</span></td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <section class="section-card">
        <h2>
          <span>3. Finalist Due-Diligence Tear-Sheets</span>
          <span class="section-tag">Site-Level Decision Context</span>
        </h2>
        <div class="tear-grid">
          {% for row in rows %}
          <article class="tear-card">
            <div class="tear-card-header">
              <div>
                <h3 class="tear-title">{{ row.rank_label }} · {{ row.site_title }}</h3>
                <div class="tear-meta">{{ row.iso_name }} ({{ row.iso_code }}) · {{ row.coords_label }} · Tract {{ row.tract_geoid }}</div>
              </div>
              <span class="badge {{ row.stress_badge_class }}">{{ row.stress_tier_label }}</span>
            </div>
            <div class="tear-metrics">
              <div class="tear-stat">
                <div class="tear-stat-label">Net CAPEX</div>
                <div class="tear-stat-val">{{ row.net_capex_str }}</div>
              </div>
              <div class="tear-stat">
                <div class="tear-stat-label">Annual NOI</div>
                <div class="tear-stat-val">{{ row.annual_noi_str }}</div>
              </div>
              <div class="tear-stat">
                <div class="tear-stat-label">Payback / ROI</div>
                <div class="tear-stat-val">{{ row.payback_str }} · {{ row.roi_str }}</div>
              </div>
            </div>
            <p class="tear-note">
              <strong>Corridor Anchor:</strong> {{ row.dist_str }} mi to {{ row.nearest_charger }} ·
              <strong>Transmission:</strong> {{ row.trans_str }} mi ({{ row.mr_mult_str }}x make-ready) ·
              <strong>Insight:</strong> {{ row.insight }}
            </p>
          </article>
          {% endfor %}
        </div>
      </section>

      {% if rfp_rows %}
      <section class="section-card">
        <h2>
          <span>4. County Cost Index, Live Tariff &amp; Competitive Market Analysis</span>
          <span class="section-tag">Federal / State RFP Justification</span>
        </h2>
        <div class="table-scroll" tabindex="0" role="region" aria-label="4. County Cost Index, Live Tariff &amp; Competitive Market Analysis">
          <table>
            <caption class="sr-only">County Cost Index, Live Tariff &amp; Competitive Market Analysis</caption>
            <thead>
              <tr>
                <th scope="col">Site Name</th>
                <th scope="col">County / FIPS</th>
                <th scope="col" class="num">QCEW 238210 Ratio</th>
                <th scope="col" class="num">PPI-Adj. Gross CAPEX</th>
                <th scope="col" class="num">PPI-Adj. Net CAPEX</th>
                <th scope="col">Verified Tariff (Source)</th>
                <th scope="col" class="num">Active DCFC (5/15/25 mi)</th>
                <th scope="col" class="num">Planned (15/25 mi)</th>
                <th scope="col" class="num">HHI / Open-Net %</th>
                <th scope="col">Census ACS Demand</th>
              </tr>
            </thead>
            <tbody>
              {% for r in rfp_rows %}
              <tr>
                <td><strong>{{ r.site_title }}</strong></td>
                <td>{{ r.county_label }}<span class="delta-pill">{{ r.resolution_level }}</span></td>
                <td class="num">{{ r.wage_ratio_str }}<span class="delta-pill">{{ r.qcew_period }}</span></td>
                <td class="num">{{ r.adj_gross_str }}<span class="delta-pill">{{ r.capex_delta_str }}</span></td>
                <td class="num">{{ r.adj_net_str }}</td>
                <td>{{ r.tariff_rate_str }}<span class="delta-pill">{{ r.tariff_source_detail }}</span></td>
                <td class="num">{{ r.active_ports_ring_str }}</td>
                <td class="num">{{ r.planned_ring_str }}</td>
                <td class="num">{{ r.hhi_open_str }}</td>
                <td>{{ r.acs_summary_str }}</td>
              </tr>
              {% endfor %}
            </tbody>
          </table>
        </div>
        {% if rfp_justifications %}
        <div class="callout" role="note">
          <strong>Traceable RFP Justification Highlights:</strong>
          <ul class="alert-list">
            {% for item in rfp_justifications %}
            <li><strong>{{ item.site_title }}:</strong> {{ item.bullet }}</li>
            {% endfor %}
          </ul>
        </div>
        {% endif %}
      </section>
      {% endif %}

      {% if provenance_rows %}
      <section class="section-card avoid-break">
        <h2>
          <span>5. Federal &amp; State Data Provenance Audit Trail</span>
          <span class="section-tag">Source Verification Registry</span>
        </h2>
        <div class="table-scroll" tabindex="0" role="region" aria-label="5. Federal &amp; State Data Provenance Audit Trail">
          <table>
            <caption class="sr-only">Federal &amp; State Data Provenance Audit Trail</caption>
            <thead>
              <tr>
                <th scope="col">Analytical Domain</th>
                <th scope="col">Source Agency</th>
                <th scope="col">Dataset / API Series</th>
                <th scope="col">Identifier</th>
                <th scope="col">Vintage / Period</th>
                <th scope="col">Status</th>
              </tr>
            </thead>
            <tbody>
              {% for p in provenance_rows %}
              <tr>
                <td><strong>{{ p.domain }}</strong></td>
                <td>{{ p.agency }}</td>
                <td>{{ p.dataset }}</td>
                <td>{{ p.identifier }}</td>
                <td>{{ p.vintage }}</td>
                <td>{{ p.status }}</td>
              </tr>
              {% endfor %}
            </tbody>
          </table>
        </div>
      </section>
      {% endif %}

      <footer class="disclaimer">
        <strong>Heuristic Planning Disclaimer:</strong>
        All CAPEX, IRS Section 30C, annual NOI, simple payback, and 5-year ROI figures are editable
        heuristic planning estimates modeled using {{ config_summary }} and active regional commercial
        electricity rate presets. {{ demand_disclaimer_note }} They are not empirically calibrated
        forecasts and exclude DCF discounting, land acquisition/lease costs, and formal utility
        interconnection engineering studies. IRS Section 30C tax credit eligibility is subject to
        formal census-tract and Prevailing Wage &amp; Apprenticeship (PWA) verification.
      </footer>
      <div class="report-footer-bar">
        <span>National EV Grid Command &amp; Corridor Reach Simulator · Executive Investment Brief</span>
        <span>Region: {{ region_label }} · Generated {{ generated_at }}</span>
      </div>
    </div>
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


def _truncate_label(text: str, max_len: int = 21) -> str:
    cleaned = text.strip()
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1].rstrip() + "…"


def _fmt_currency(value: Any) -> str:
    num = _safe_float(value, 0.0)
    return f"-${abs(round(num)):,}" if num < 0 else f"${round(num):,}"


def _fmt_signed_currency_delta(value: float) -> str:
    if abs(value) < 0.5:
        return "Lowest"
    sign = "+" if value > 0 else "-"
    return f"{sign}${abs(round(value)):,}"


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


def _stress_badge(stress_score: float) -> tuple[str, str]:
    if stress_score >= STRESS_CRITICAL_THRESHOLD:
        return "badge-light-rose", f"Critical Stress ({stress_score:.1f})"
    if stress_score >= STRESS_MODERATE_THRESHOLD:
        return "badge-light-amber", f"Moderate Stress ({stress_score:.1f})"
    return "badge-light-emerald", f"Prime Grid ({stress_score:.1f})"


def _default_timestamp(generated_at: str | None) -> str:
    if generated_at:
        return str(generated_at)
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")


def _rfp_to_dict(intel: Any) -> dict[str, Any]:
    if intel is None:
        return {}
    if isinstance(intel, Mapping):
        return dict(intel)
    to_dict_fn = getattr(intel, "to_dict", None)
    if callable(to_dict_fn):
        return dict(to_dict_fn())
    return {}


def _format_rfp_intel_row(
    site_title: str, intel: Any
) -> tuple[dict[str, Any] | None, list[dict[str, str]]]:
    data = _rfp_to_dict(intel)
    if not data:
        return None, []
    cost = data.get("cost_index") or {}
    tariff = data.get("tariff") or {}
    comp = data.get("competition") or {}
    demo = data.get("demographics") or {}
    adj = data.get("adjusted_capex") or {}

    fips = _clean_text(data.get("county_fips") or cost.get("county_fips"), "N/A")
    c_name = _clean_text(cost.get("county_name"), f"FIPS {fips}" if fips != "N/A" else "Unresolved")
    wage_r = _safe_float(cost.get("electrical_wage_ratio"), math.nan)
    wage_ratio_str = f"{wage_r:.2f}x" if math.isfinite(wage_r) else "Unverified"

    adj_applied = bool(adj.get("applied"))
    adj_gross_str = _fmt_currency(adj.get("adjusted_gross_capex")) if adj_applied else "Unadjusted"
    adj_net_str = _fmt_currency(adj.get("adjusted_net_capex")) if adj_applied else "Unadjusted"
    delta_pct = _safe_float(adj.get("capex_delta_pct"), math.nan)
    capex_delta_str = (
        f"{delta_pct:+.1f}% vs base" if (adj_applied and math.isfinite(delta_pct)) else "Baseline"
    )

    e_rate = _safe_float(tariff.get("energy_rate_kwh"), math.nan)
    d_rate = _safe_float(tariff.get("demand_charge_kw"), math.nan)
    if math.isfinite(e_rate):
        tariff_rate_str = (
            f"${e_rate:.4f}/kWh + ${d_rate:.2f}/kW"
            if math.isfinite(d_rate)
            else f"${e_rate:.4f}/kWh"
        )
    else:
        tariff_rate_str = "ISO Preset"
    t_src = _clean_text(tariff.get("source"), "Unverified")
    t_vint = _clean_text(tariff.get("vintage"), "")
    t_util = _clean_text(tariff.get("utility_name"), "")
    tariff_source_detail = " · ".join(p for p in (t_src, t_util, t_vint) if p)

    if comp.get("status") == "VERIFIED":
        active_ports_ring_str = (
            f"{int(comp.get('active_dcfc_ports_5mi', 0))} / "
            f"{int(comp.get('active_dcfc_ports_15mi', 0))} / "
            f"{int(comp.get('active_dcfc_ports_25mi', 0))} ports"
        )
        planned_ring_str = (
            f"{int(comp.get('planned_stations_15mi', 0))} stn / "
            f"{int(comp.get('planned_stations_25mi', 0))} stn"
        )
        hhi_val = _safe_float(comp.get("network_hhi"), math.nan)
        open_val = _safe_float(comp.get("open_network_port_share_pct"), math.nan)
        hhi_str = f"HHI {hhi_val:.0f}" if math.isfinite(hhi_val) else "No active"
        open_str = f"{open_val:.0f}% open" if math.isfinite(open_val) else "N/A"
        hhi_open_str = f"{hhi_str} · {open_str}"
    else:
        active_ports_ring_str = "Unverified"
        planned_ring_str = "Unverified"
        hhi_open_str = "Unverified"

    if demo.get("status") == "VERIFIED":
        pop_val = demo.get("population")
        mhi_val = _safe_float(demo.get("median_household_income"), math.nan)
        mu_val = _safe_float(demo.get("multi_unit_10plus_share_pct"), math.nan)
        acs_parts = []
        if pop_val:
            acs_parts.append(f"Pop {int(pop_val):,}")
        if math.isfinite(mhi_val):
            acs_parts.append(f"MHI ${round(mhi_val):,}")
        if math.isfinite(mu_val):
            acs_parts.append(f"{mu_val:.1f}% 10+ unit")
        acs_summary_str = " · ".join(acs_parts) or "Verified"
    else:
        acs_summary_str = "Unverified"

    row = {
        "site_title": site_title,
        "county_label": f"{c_name} ({fips})" if fips != "N/A" else c_name,
        "resolution_level": _clean_text(cost.get("resolution_level"), "unverified"),
        "qcew_period": _clean_text(cost.get("qcew_period"), "N/A"),
        "wage_ratio_str": wage_ratio_str,
        "adj_gross_str": adj_gross_str,
        "adj_net_str": adj_net_str,
        "capex_delta_str": capex_delta_str,
        "formula_note": _clean_text(adj.get("formula_note"), "Baseline CAPEX"),
        "tariff_rate_str": tariff_rate_str,
        "tariff_source_detail": tariff_source_detail,
        "active_ports_ring_str": active_ports_ring_str,
        "planned_ring_str": planned_ring_str,
        "hhi_open_str": hhi_open_str,
        "acs_summary_str": acs_summary_str,
        "cost_status": _clean_text(cost.get("status"), "UNAVAILABLE"),
        "tariff_status": _clean_text(tariff.get("status"), "UNAVAILABLE"),
        "comp_status": _clean_text(comp.get("status"), "UNAVAILABLE"),
        "acs_status": _clean_text(demo.get("status"), "UNAVAILABLE"),
        "bullets": list(data.get("justification_bullets") or []),
    }

    prov_list: list[dict[str, str]] = [
        {
            "domain": _clean_text(p.get("domain"), ""),
            "agency": _clean_text(p.get("agency"), ""),
            "dataset": _clean_text(p.get("dataset"), ""),
            "identifier": _clean_text(p.get("identifier"), ""),
            "vintage": _clean_text(p.get("vintage"), ""),
            "status": _clean_text(p.get("status"), ""),
        }
        for p in data.get("provenance") or []
        if isinstance(p, Mapping)
    ]
    return row, prov_list


def render_site_brief_html(
    site: Mapping[str, Any],
    financials: Mapping[str, Any] | None = None,
    *,
    assumptions: FinancialAssumptions | Mapping[str, Any] | None = None,
    rfp_intel: Any = None,
    generated_at: str | None = None,
) -> str:
    """Render a standalone, print-ready Site Due Diligence & Financial Brief HTML document."""
    fin = (
        dict(financials)
        if financials is not None
        else compute_site_financial_summary(
            site,
            assumptions=assumptions,
            federal_intel=rfp_intel,
        )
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

    gross_val = max(0.0, _safe_float(fin.get("gross_capex"), 0.0))
    net_val = max(0.0, _safe_float(fin.get("net_capex"), 0.0))
    credit_val = max(0.0, _safe_float(fin.get("section_30c_credit"), 0.0))
    hw_val = max(0.0, _safe_float(fin.get("hardware_cost"), 0.0))
    mr_val = max(0.0, _safe_float(fin.get("make_ready_cost"), 0.0))
    civ_val = max(0.0, _safe_float(fin.get("civil_cost"), 0.0))
    annual_noi_val = _safe_float(fin.get("annual_noi"), 0.0)
    five_year_profit_val = _safe_float(
        fin.get("five_year_net_profit"), (5.0 * annual_noi_val) - net_val
    )

    ports_val = int(fin.get("ports", 4))
    power_kw_val = int(fin.get("power_kw", 150))
    util_val = _safe_float(fin.get("utilization_pct"), 15.0)
    retail_val = _safe_float(fin.get("retail_price_kwh"), 0.45)
    utility_val = _safe_float(fin.get("utility_cost_kwh"), 0.15)
    monthly_om_val = _safe_float(fin.get("monthly_om_per_port"), 250.0)
    demand_val = _safe_float(fin.get("demand_charge_kw_mo"), 0.0)
    coincidence_val = _safe_float(fin.get("peak_coincidence_pct"), DEFAULT_PEAK_COINCIDENCE_PCT)
    raw_annual_demand = fin.get("annual_demand_cost")
    if raw_annual_demand is not None:
        annual_demand_val = _safe_float(raw_annual_demand, 0.0)
    else:
        billed_peak_kw = (
            ports_val * float(power_kw_val) * (coincidence_val / 100.0) if util_val > 0.0 else 0.0
        )
        annual_demand_val = billed_peak_kw * demand_val * 12.0
    fixed_util_val = _safe_float(fin.get("monthly_fixed_utility_charge"), 0.0)
    discount_rate_val = _safe_float(fin.get("discount_rate_pct"), DEFAULT_DISCOUNT_RATE_PCT)
    horizon_val = round(
        _safe_float(fin.get("analysis_horizon_years"), DEFAULT_ANALYSIS_HORIZON_YEARS)
    )
    ramp_val = _safe_float(fin.get("year1_ramp_pct"), DEFAULT_YEAR1_RAMP_PCT)

    dcf_schedule_raw = fin.get("dcf_schedule")
    if not isinstance(dcf_schedule_raw, Sequence) or not dcf_schedule_raw:
        dcf_computed = calculate_dcf_metrics(
            ports=ports_val,
            power_kw=float(power_kw_val),
            net_capex=net_val,
            utilization_pct=util_val,
            retail_price_kwh=retail_val,
            utility_cost_kwh=utility_val,
            monthly_om_per_port=monthly_om_val,
            demand_charge_kw_mo=demand_val,
            peak_coincidence_pct=coincidence_val,
            monthly_fixed_utility_charge=fixed_util_val,
            discount_rate_pct=discount_rate_val,
            analysis_horizon_years=horizon_val,
            year1_ramp_pct=ramp_val,
        )
        dcf_schedule_raw = dcf_computed["schedule"]
        npv_val = float(dcf_computed["npv"])
        irr_raw = dcf_computed["irr_pct"]
        disc_pb_raw = dcf_computed["discounted_payback_years"]
        be_util_raw = dcf_computed["breakeven_utilization_pct"]
        horizon_val = int(dcf_computed["horizon_years"])
        discount_rate_val = float(dcf_computed["discount_rate_pct"])
        ramp_val = float(dcf_computed["year1_ramp_pct"])
    else:
        npv_val = _safe_float(fin.get("npv"), 0.0)
        irr_raw = fin.get("irr_pct")
        disc_pb_raw = fin.get("discounted_payback_years")
        be_util_raw = fin.get("breakeven_utilization_pct")

    sens_raw = fin.get("sensitivity_matrix")
    if not isinstance(sens_raw, Mapping) or not sens_raw.get("cells"):
        sens_raw = calculate_npv_sensitivity_matrix(
            ports=ports_val,
            power_kw=float(power_kw_val),
            net_capex=net_val,
            base_utilization_pct=util_val,
            base_retail_price_kwh=retail_val,
            utility_cost_kwh=utility_val,
            monthly_om_per_port=monthly_om_val,
            demand_charge_kw_mo=demand_val,
            peak_coincidence_pct=coincidence_val,
            monthly_fixed_utility_charge=fixed_util_val,
            discount_rate_pct=discount_rate_val,
            analysis_horizon_years=horizon_val,
            year1_ramp_pct=ramp_val,
        )

    def _fmt_signed_usd(val: float) -> str:
        rounded = round(float(val))
        if rounded > 0:
            return f"+${rounded:,}"
        if rounded < 0:
            return f"-${abs(rounded):,}"
        return "$0"

    def _fmt_compact_usd(val: float) -> str:
        num = float(val)
        sign = "+" if num > 0 else ("-" if num < 0 else "")
        av = abs(num)
        if av >= 1_000_000.0:
            return f"{sign}${av / 1_000_000.0:.2f}M"
        if av >= 1_000.0:
            return f"{sign}${round(av / 1_000.0):,}k"
        return f"{sign}${round(av):,}"

    npv_str = _fmt_signed_usd(npv_val)
    irr_str = (
        f"{float(irr_raw):.1f}%"
        if irr_raw is not None and math.isfinite(float(irr_raw))
        else "Not viable"
    )
    disc_payback_str = (
        f"{float(disc_pb_raw):.2f} yrs"
        if disc_pb_raw is not None and math.isfinite(float(disc_pb_raw))
        else "Not recovered"
    )
    breakeven_util_str = (
        f"{float(be_util_raw):.1f}%"
        if be_util_raw is not None and math.isfinite(float(be_util_raw))
        else "N/A (>100%)"
    )

    dcf_schedule_rows = []
    for row in dcf_schedule_raw:
        yr = int(row.get("year", 0))
        ncf = _safe_float(row.get("net_cash_flow"), 0.0)
        dcf_cf = _safe_float(row.get("discounted_cf"), 0.0)
        dcf_schedule_rows.append(
            {
                "is_y0": yr == 0,
                "label": str(row.get("label") or f"Y{yr}"),
                "util_str": "-"
                if yr == 0
                else f"{_safe_float(row.get('utilization_pct'), 0.0):.1f}%",
                "revenue_str": _fmt_currency(row.get("revenue", 0.0)),
                "opex_str": _fmt_currency(row.get("operating_cost", 0.0)),
                "ncf_str": _fmt_signed_usd(ncf),
                "ncf_neg": ncf < 0.0,
                "dcf_str": _fmt_signed_usd(dcf_cf),
                "dcf_neg": dcf_cf < 0.0,
            }
        )

    sens_price_headers = [f"${float(p):.2f}" for p in sens_raw.get("retail_price_values", [])]
    sens_rows = []
    for u_val, r_cells in zip(
        sens_raw.get("utilization_values", []), sens_raw.get("cells", []), strict=True
    ):
        formatted_cells = []
        for cell in r_cells:
            c_npv = _safe_float(cell.get("npv"), 0.0)
            is_base = bool(cell.get("is_base_case", False))
            is_v = bool(cell.get("is_viable", c_npv > 0.0))
            if is_base:
                css_cls = "sens-base"
                marker = "★"
                sr_lbl = f"Base Case, {'Viable' if is_v else 'Negative NPV'}"
            elif is_v:
                css_cls = "sens-pos"
                marker = "✓"
                sr_lbl = "Viable"
            else:
                css_cls = "sens-neg"
                marker = "✗"
                sr_lbl = "Negative NPV"
            formatted_cells.append(
                {
                    "css_class": css_cls,
                    "marker": marker,
                    "npv_compact": _fmt_compact_usd(c_npv),
                    "sr_label": sr_lbl,
                }
            )
        sens_rows.append({"util_label": f"{float(u_val):.1f}%", "cells": formatted_cells})

    sens_summary = {
        "viable_count": int(sens_raw.get("viable_cell_count", 0)),
        "total_count": int(sens_raw.get("total_cell_count", 25)),
        "min_npv_str": _fmt_compact_usd(_safe_float(sens_raw.get("min_npv"), 0.0)),
        "max_npv_str": _fmt_compact_usd(_safe_float(sens_raw.get("max_npv"), 0.0)),
    }

    denom = gross_val if gross_val > 0 else max(hw_val + mr_val + civ_val, 1.0)
    hw_w = round((hw_val / denom) * 720.0, 1)
    mr_w = round((mr_val / denom) * 720.0, 1)
    civ_w = max(0.0, round(720.0 - hw_w - mr_w, 1))
    net_w = round(min(1.0, net_val / denom) * 720.0, 1)
    cred_w = max(0.0, round(720.0 - net_w, 1)) if credit_val > 0 else 0.0
    capex_bars = {
        "hw_w": hw_w,
        "mr_x": hw_w,
        "mr_w": mr_w,
        "civ_x": round(hw_w + mr_w, 1),
        "civ_w": civ_w,
        "net_w": net_w,
        "cred_w": cred_w,
        "hw_pct": round((hw_val / denom) * 100.0),
        "mr_pct": round((mr_val / denom) * 100.0),
        "civ_pct": round((civ_val / denom) * 100.0),
    }

    hardware_cost_str = _fmt_currency(hw_val)
    make_ready_cost_str = _fmt_currency(mr_val)
    civil_cost_str = _fmt_currency(civ_val)
    gross_capex_str = _fmt_currency(gross_val)
    net_capex_str = _fmt_currency(net_val)
    credit_str = _fmt_currency(credit_val)

    if credit_val > 0:
        credit_note = "30% PWA" if fin.get("pwa_met", True) else "6% Base"
    elif not fin.get("apply_30c", True):
        credit_note = "Not Applied"
    else:
        credit_note = "Ineligible / Unverified"

    credit_summary = (
        f"Section 30C credit {credit_str} ({credit_note})"
        if cred_w > 0
        else f"Section 30C credit {credit_str} (no credit offset applied)"
    )
    capex_chart_summary = (
        f"Capital stack allocation for {site_title}: Gross CAPEX {gross_capex_str}, "
        f"comprising Hardware {hardware_cost_str} ({capex_bars['hw_pct']}%), "
        f"Make-Ready {make_ready_cost_str} ({capex_bars['mr_pct']}%), and "
        f"Civil {civil_cost_str} ({capex_bars['civ_pct']}%). "
        f"Net CAPEX is {net_capex_str} with {credit_summary}."
    )
    capex_chart_a11y = {
        "title": f"Capital Stack Allocation for {site_title}",
        "aria_label": (
            f"Capital stack allocation for {site_title}: "
            f"Hardware {hardware_cost_str} ({capex_bars['hw_pct']}%), "
            f"Make-Ready {make_ready_cost_str} ({capex_bars['mr_pct']}%), "
            f"Civil {civil_cost_str} ({capex_bars['civ_pct']}%), "
            f"Net CAPEX {net_capex_str}, Section 30C credit {credit_str}."
        ),
        "summary": capex_chart_summary,
    }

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
        net_capex_str=net_capex_str,
        credit_str=credit_str,
        annual_noi_str=_fmt_currency(annual_noi_val),
        five_year_profit_str=_fmt_currency(five_year_profit_val),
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
        civil_cost_str=civil_cost_str,
        make_ready_cost_str=make_ready_cost_str,
        hardware_cost_str=hardware_cost_str,
        gross_capex_str=gross_capex_str,
        credit_note=credit_note,
        util_pct_str=f"{_safe_float(fin.get('utilization_pct'), 15.0):.1f}",
        retail_price_str=f"{_safe_float(fin.get('retail_price_kwh'), 0.45):.2f}",
        utility_cost_str=f"{_safe_float(fin.get('utility_cost_kwh'), 0.15):.2f}",
        demand_charge_str=f"{demand_val:.2f}",
        peak_coincidence_str=f"{coincidence_val:.1f}",
        annual_demand_cost_str=_fmt_currency(annual_demand_val),
        demand_charge_active=demand_val > 0.0,
        monthly_om_str=_fmt_currency(fin.get("monthly_om_per_port", 250.0)),
        annual_kwh_str=f"{round(_safe_float(fin.get('annual_kwh'), 0.0)):,}",
        annual_revenue_str=_fmt_currency(fin.get("annual_revenue")),
        annual_opex_str=_fmt_currency(fin.get("annual_operating_cost")),
        is_viable=bool(fin.get("is_viable", True)),
        dcf_horizon=horizon_val,
        discount_rate_str=f"{discount_rate_val:.1f}",
        year1_ramp_str=f"{ramp_val:.0f}",
        npv_str=npv_str,
        irr_str=irr_str,
        disc_payback_str=disc_payback_str,
        breakeven_util_str=breakeven_util_str,
        dcf_schedule_rows=dcf_schedule_rows,
        sens_price_headers=sens_price_headers,
        sens_rows=sens_rows,
        sens_summary=sens_summary,
        capex_bars=capex_bars,
        capex_chart_a11y=capex_chart_a11y,
        site_rfp=_format_rfp_intel_row(site_title, rfp_intel)[0] if rfp_intel is not None else None,
    )


def render_comparison_brief_html(
    sites: Sequence[Mapping[str, Any]],
    *,
    financials_list: Sequence[Mapping[str, Any]] | None = None,
    assumptions: FinancialAssumptions | Mapping[str, Any] | None = None,
    primary_iso_code: str = "",
    best_flags: Mapping[str, set[str]] | None = None,
    site_key_fn: Any = None,
    rfp_intel_by_key: Mapping[str, Any] | None = None,
    generated_at: str | None = None,
) -> str:
    """Render a standalone, print-ready Executive Multi-Site Comparison Brief HTML document."""
    cfg = FinancialAssumptions.from_mapping(assumptions)
    resolved_fin: list[dict[str, Any]] = []
    if financials_list is not None and len(financials_list) == len(sites):
        resolved_fin = [dict(item) for item in financials_list]
    else:
        resolved_fin = []
        for site in sites:
            site_key = site_key_fn(site) if callable(site_key_fn) else str(site.get("site_key", ""))
            site_intel = (
                rfp_intel_by_key.get(site_key) if isinstance(rfp_intel_by_key, Mapping) else None
            )
            resolved_fin.append(
                compute_site_financial_summary(site, assumptions=cfg, federal_intel=site_intel)
            )

    best_net_capex_val: float | None = None
    best_noi_val: float | None = None
    best_payback_val: float | None = None
    best_roi_val: float | None = None
    top_suitability_val: float | None = None

    suit_vals_all = [_safe_float(site.get("suitability_score"), math.nan) for site in sites]
    finite_suit = [v for v in suit_vals_all if math.isfinite(v)]
    if finite_suit:
        top_suitability_val = max(finite_suit)

    gross_vals = [max(0.0, _safe_float(f.get("gross_capex"), 0.0)) for f in resolved_fin]
    max_gross_capex = max(gross_vals) if gross_vals else 1.0
    if max_gross_capex <= 0:
        max_gross_capex = 1.0

    roi_abs_vals = [
        abs(_safe_float(f.get("five_year_roi_pct"), 0.0))
        for f in resolved_fin
        if f.get("five_year_roi_pct") is not None
    ]
    max_abs_roi = max(roi_abs_vals) if roi_abs_vals else 100.0
    if max_abs_roi <= 0:
        max_abs_roi = 100.0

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

    tot_hw = 0.0
    tot_civ = 0.0
    tot_mr = 0.0
    tot_gross = 0.0
    tot_credit = 0.0
    tot_net = 0.0
    tot_kwh = 0.0
    tot_rev = 0.0
    tot_opex = 0.0
    tot_noi = 0.0
    tot_mw = 0.0
    dist_acc: list[float] = []
    trans_acc: list[float] = []
    stress_acc: list[float] = []
    mr_mult_acc: list[float] = []
    util_acc: list[float] = []
    demand_acc: list[float] = []
    viable_count = 0
    j40_eligible_count = 0
    credit_count = 0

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

        if math.isfinite(dist_num):
            dist_acc.append(dist_num)
        if math.isfinite(trans_num):
            trans_acc.append(trans_num)
        if math.isfinite(stress_num):
            stress_acc.append(stress_num)

        if math.isfinite(stress_num) and stress_num >= STRESS_MODERATE_THRESHOLD:
            _, stress_heading, stress_msg = _stress_guidance(stress_num)
            stress_warnings.append(
                {
                    "site_title": site_title,
                    "stress_display": format_stress_index(stress_num),
                    "message": f"{stress_heading} — {stress_msg}",
                }
            )

        hw_val = _safe_float(fin.get("hardware_cost"), 0.0)
        civ_val = _safe_float(fin.get("civil_cost"), 0.0)
        mr_val = _safe_float(fin.get("make_ready_cost"), 0.0)
        mr_mult = _safe_float(fin.get("make_ready_multiplier"), 1.0)
        gross_capex = _safe_float(fin.get("gross_capex"), 0.0)
        credit_val = _safe_float(fin.get("section_30c_credit"), 0.0)
        net_capex = _safe_float(fin.get("net_capex"), 0.0)
        annual_kwh = _safe_float(fin.get("annual_kwh"), 0.0)
        annual_rev = _safe_float(fin.get("annual_revenue"), 0.0)
        annual_opex = _safe_float(fin.get("annual_operating_cost"), 0.0)
        annual_noi = _safe_float(fin.get("annual_noi"), 0.0)
        util_pct = _safe_float(fin.get("utilization_pct"), 15.0)
        demand_rate = max(0.0, _safe_float(fin.get("demand_charge_kw_mo"), 0.0))
        coincidence_pct = _safe_float(fin.get("peak_coincidence_pct"), DEFAULT_PEAK_COINCIDENCE_PCT)
        total_mw = _safe_float(fin.get("total_mw"), (cfg.ports * cfg.power_kw) / 1000.0)

        tot_hw += hw_val
        tot_civ += civ_val
        tot_mr += mr_val
        tot_gross += gross_capex
        tot_credit += credit_val
        tot_net += net_capex
        tot_kwh += annual_kwh
        tot_rev += annual_rev
        tot_opex += annual_opex
        tot_noi += annual_noi
        tot_mw += total_mw
        mr_mult_acc.append(mr_mult)
        util_acc.append(util_pct)
        demand_acc.append(demand_rate)

        is_viable = bool(fin.get("is_viable", True))
        if is_viable:
            viable_count += 1
        if bool(site.get("is_j40_dac")) or bool(site.get("is_30c_eligible")):
            j40_eligible_count += 1
        if credit_val > 0:
            credit_count += 1

        raw_pb = fin.get("simple_payback_years")
        pb_val = (
            float(raw_pb)
            if (is_viable and raw_pb is not None and math.isfinite(float(raw_pb)))
            else None
        )
        raw_roi = fin.get("five_year_roi_pct")
        roi_val = (
            float(raw_roi) if (raw_roi is not None and math.isfinite(float(raw_roi))) else None
        )
        five_year_profit = _safe_float(
            fin.get("five_year_net_profit"), (5.0 * annual_noi) - net_capex
        )

        bar_max_px = 210.0
        svg_net_w = max(2.0, round((max(0.0, net_capex) / max_gross_capex) * bar_max_px, 1))
        svg_credit_w = (
            max(2.0, round((max(0.0, credit_val) / max_gross_capex) * bar_max_px, 1))
            if credit_val > 0
            else 0.0
        )
        if svg_net_w + svg_credit_w > bar_max_px:
            scale = bar_max_px / (svg_net_w + svg_credit_w)
            svg_net_w = round(svg_net_w * scale, 1)
            svg_credit_w = round(svg_credit_w * scale, 1)

        roi_bar_max = 185.0
        svg_roi_w = (
            max(6.0, round((abs(roi_val) / max_abs_roi) * roi_bar_max, 1))
            if roi_val is not None
            else 6.0
        )
        svg_roi_color = (
            "#0d9488" if (roi_val is not None and roi_val >= 0 and is_viable) else "#be123c"
        )

        suitability_delta_str = ""
        if len(sites) >= 2 and top_suitability_val is not None and math.isfinite(suitability_num):
            s_diff = suitability_num - top_suitability_val
            suitability_delta_str = "Leader" if abs(s_diff) < 0.05 else f"{s_diff:+.1f} vs top"

        net_capex_delta_str = ""
        if len(sites) >= 2 and best_net_capex_val is not None and math.isfinite(net_capex):
            net_capex_delta_str = _fmt_signed_currency_delta(net_capex - best_net_capex_val)

        iso_code = _clean_text(
            site.get("site_iso_code") or fin.get("iso_code"), primary_iso_code or "N/A"
        )
        iso_name = _clean_text(site.get("site_iso_name"), iso_code)
        stress_badge_cls, stress_tier_lbl = _stress_badge(
            stress_num if math.isfinite(stress_num) else 50.0
        )

        rows.append(
            {
                "rank_label": rank_label,
                "site_title": site_title,
                "short_title": _truncate_label(site_title, 20),
                "suitability_num": suitability_num,
                "suitability_str": f"{suitability_num:.1f}"
                if math.isfinite(suitability_num)
                else "N/A",
                "suitability_delta_str": suitability_delta_str,
                "status_label": _clean_text(site.get("status"), "N/A"),
                "iso_code": iso_code,
                "iso_name": iso_name,
                "load_display": _clean_text(site.get("site_load_display"), "Baseline"),
                "dist_str": f"{dist_num:.2f}" if math.isfinite(dist_num) else "N/A",
                "nearest_charger": _clean_text(site.get("nearest_charger"), "Nearest Active Hub"),
                "trans_str": f"{trans_num:.2f}" if math.isfinite(trans_num) else "N/A",
                "stress_str": f"{stress_num:.1f}" if math.isfinite(stress_num) else "N/A",
                "mr_mult_str": f"{mr_mult:.2f}",
                "j40_status": _clean_text(site.get("j40_status"), "No"),
                "section_30c_status": _clean_text(site.get("section_30c_status"), "Unverified"),
                "tract_geoid": _clean_text(site.get("tract_geoid"), "Unverified"),
                "coords_label": _fmt_coords(
                    site.get("source_lat", site.get("lat")),
                    site.get("source_lon", site.get("lon")),
                ),
                "insight": _clean_text(
                    site.get("insight"), "Candidate site evaluated under active weighting."
                ),
                "stress_badge_class": stress_badge_cls,
                "stress_tier_label": stress_tier_lbl,
                "hardware_cost_str": _fmt_currency(hw_val),
                "civil_cost_str": _fmt_currency(civ_val),
                "make_ready_cost_str": _fmt_currency(mr_val),
                "gross_capex_str": _fmt_currency(gross_capex),
                "credit_str": _fmt_currency(credit_val),
                "net_capex_val": net_capex,
                "net_capex_str": _fmt_currency(net_capex),
                "net_capex_delta_str": net_capex_delta_str,
                "annual_kwh_str": f"{round(annual_kwh):,}",
                "annual_revenue_str": _fmt_currency(annual_rev),
                "annual_opex_str": _fmt_currency(annual_opex),
                "annual_noi_val": annual_noi,
                "annual_noi_str": _fmt_currency(annual_noi),
                "is_viable": is_viable,
                "payback_val": pb_val,
                "payback_str": f"{pb_val:.2f} yrs" if pb_val is not None else "Not viable",
                "five_year_profit_str": _fmt_currency(five_year_profit),
                "five_year_profit_neg": five_year_profit < 0,
                "roi_val": roi_val,
                "roi_str": f"{roi_val:+.1f}%" if roi_val is not None else "N/A",
                "util_tariff_str": (
                    f"{util_pct:.1f}% · "
                    f"${_safe_float(fin.get('retail_price_kwh'), 0.45):.2f}/"
                    f"${_safe_float(fin.get('utility_cost_kwh'), 0.15):.2f}"
                ),
                "demand_tariff_str": f"${demand_rate:.2f}/kW-mo · {coincidence_pct:.0f}% pk",
                "svg_y": (idx - 1) * 28 + 4,
                "svg_net_w": svg_net_w,
                "svg_credit_w": svg_credit_w,
                "svg_roi_w": svg_roi_w,
                "svg_roi_color": svg_roi_color,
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

    site_count = len(rows)
    n_div = max(site_count, 1)
    portfolio_5yr_profit = (5.0 * tot_noi) - tot_net
    portfolio_payback_str = (
        f"{(tot_net / tot_noi):.2f} yrs" if tot_noi > 0 and tot_net >= 0 else "Not viable"
    )
    portfolio_roi_str = (
        f"{((portfolio_5yr_profit / tot_net) * 100.0):+.1f}%" if tot_net > 0 else "N/A"
    )
    credit_share_str = f"{((tot_credit / tot_gross) * 100.0):.1f}%" if tot_gross > 0 else "0.0%"

    portfolio = {
        "total_mw_str": f"{tot_mw:.2f}",
        "hardware_cost_str": _fmt_currency(tot_hw),
        "civil_cost_str": _fmt_currency(tot_civ),
        "make_ready_cost_str": _fmt_currency(tot_mr),
        "gross_capex_str": _fmt_currency(tot_gross),
        "avg_gross_capex_str": _fmt_currency(tot_gross / n_div),
        "credit_str": _fmt_currency(tot_credit),
        "credit_share_str": credit_share_str,
        "net_capex_str": _fmt_currency(tot_net),
        "avg_net_capex_str": _fmt_currency(tot_net / n_div),
        "annual_kwh_str": f"{round(tot_kwh):,}",
        "annual_revenue_str": _fmt_currency(tot_rev),
        "annual_opex_str": _fmt_currency(tot_opex),
        "annual_noi_str": _fmt_currency(tot_noi),
        "payback_str": portfolio_payback_str,
        "five_year_profit_str": _fmt_currency(portfolio_5yr_profit),
        "roi_str": portfolio_roi_str,
        "avg_suitability_str": f"{(sum(finite_suit) / len(finite_suit)):.1f}"
        if finite_suit
        else "N/A",
        "avg_dist_str": f"{(sum(dist_acc) / len(dist_acc)):.2f}" if dist_acc else "N/A",
        "avg_trans_str": f"{(sum(trans_acc) / len(trans_acc)):.2f}" if trans_acc else "N/A",
        "avg_stress_str": f"{(sum(stress_acc) / len(stress_acc)):.1f}" if stress_acc else "N/A",
        "avg_mr_mult_str": f"{(sum(mr_mult_acc) / len(mr_mult_acc)):.2f}"
        if mr_mult_acc
        else "1.00",
        "avg_util_str": f"{(sum(util_acc) / len(util_acc)):.1f}" if util_acc else "15.0",
        "avg_demand_str": (
            f"${(sum(demand_acc) / len(demand_acc)):.2f}" if demand_acc else "$0.00"
        ),
        "credit_count": credit_count,
    }

    if demand_acc and all(rate > 0.0 for rate in demand_acc):
        demand_disclaimer_note = (
            "Utility peak demand charges are included in modeled operating costs and pro-forma "
            f"totals using each site's regional ISO preset or active override (avg {portfolio['avg_demand_str']}/kW-mo)."
        )
    elif demand_acc and any(rate > 0.0 for rate in demand_acc):
        demand_disclaimer_note = (
            "Utility peak demand charges are included in modeled operating costs for sites with "
            f"non-zero demand rates (avg {portfolio['avg_demand_str']}/kW-mo) and set to $0.00/kW-mo where zeroed."
        )
    else:
        demand_disclaimer_note = (
            "Utility peak demand charges are set to $0.00/kW-mo across all compared sites "
            "(energy-only tariff assumption)."
        )

    recommendation: dict[str, str] | None = None
    if rows:
        leader = max(
            rows,
            key=lambda r: (
                r["suitability_num"] if math.isfinite(r["suitability_num"]) else -1.0,
                r["roi_val"] if r["roi_val"] is not None else -1e9,
            ),
        )
        recommendation = {
            "headline": (
                f"Prioritize {leader['site_title']} ({leader['rank_label']} · Suitability {leader['suitability_str']})"
            ),
            "rationale": (
                f"{leader['site_title']} leads the {site_count}-site finalist set with a {leader['dist_str']}-mile "
                f"EV charging gap, {leader['trans_str']}-mile transmission setback ({leader['mr_mult_str']}x make-ready), "
                f"and {leader['net_capex_str']} Net CAPEX generating {leader['annual_noi_str']}/yr in modeled NOI "
                f"({leader['payback_str']} simple payback; {leader['roi_str']} 5-year ROI). "
                f"Across all {site_count} finalists, total deployment requires {portfolio['net_capex_str']} net capital "
                f"after {portfolio['credit_str']} in modeled Section 30C credits."
            ),
        }

    config_summary = (
        f"{cfg.ports} x {cfg.power_kw} kW ({cfg.architecture}) · "
        f"30C {'On' if cfg.apply_30c else 'Off'} ({'PWA 30%' if cfg.pwa_met else 'Base 6%'}) · "
        f"O&M ${_safe_float(cfg.monthly_om_per_port, 250.0):.0f}/port/mo"
    )
    region_label = _clean_text(primary_iso_code, "National Portfolio").upper()
    chart_height = max(54, site_count * 28 + 12)
    site_noun = "site" if site_count == 1 else "sites"
    finalist_noun = "finalist" if site_count == 1 else "finalists"

    capex_summary_items: list[str] = []
    roi_summary_items: list[str] = []
    for row in rows:
        credit_detail = (
            f"Section 30C credit {row['credit_str']}"
            if row["svg_credit_w"] > 0
            else f"Section 30C credit {row['credit_str']} (none applied)"
        )
        capex_summary_items.append(
            f"{row['site_title']}: Net CAPEX {row['net_capex_str']}, "
            f"{credit_detail}, Gross CAPEX {row['gross_capex_str']}."
        )
        if not row["is_viable"]:
            viability_status = "Non-viable"
        elif row["roi_val"] is None:
            viability_status = "Viable (ROI unavailable)"
        elif row["roi_val"] < 0:
            viability_status = "Viable, negative 5-year ROI"
        else:
            viability_status = "Viable, positive 5-year ROI"
        roi_summary_items.append(
            f"{row['site_title']}: 5-year ROI {row['roi_str']}, "
            f"simple payback {row['payback_str']}, status: {viability_status}."
        )

    capex_chart_a11y = {
        "title": f"Capital Stack by Finalist ({site_count} {site_noun.title()})",
        "aria_label": (
            f"Capital stack comparison across {site_count} {finalist_noun}: "
            f"portfolio Net CAPEX {portfolio['net_capex_str']} and "
            f"Section 30C credits {portfolio['credit_str']}."
        ),
        "desc": " ".join(capex_summary_items),
        "summary_items": capex_summary_items,
    }
    roi_chart_a11y = {
        "title": f"5-Year Cumulative ROI and Simple Payback ({site_count} {site_noun.title()})",
        "aria_label": (
            f"Five-year ROI and simple payback comparison across {site_count} {finalist_noun}: "
            f"{viable_count} of {site_count} viable, blended 5-year ROI {portfolio['roi_str']}, "
            f"blended payback {portfolio['payback_str']}."
        ),
        "desc": " ".join(roi_summary_items),
        "summary_items": roi_summary_items,
    }

    rfp_rows: list[dict[str, Any]] = []
    rfp_justifications: list[dict[str, str]] = []
    provenance_rows: list[dict[str, str]] = []
    seen_prov: set[tuple[str, str, str]] = set()
    if rfp_intel_by_key:
        for idx, site in enumerate(sites, start=1):
            s_key = site_key_fn(site) if callable(site_key_fn) else str(site.get("site_key", ""))
            intel = rfp_intel_by_key.get(s_key)
            if intel is None:
                continue
            s_title = _clean_text(site.get("site_title") or site.get("site_name"), f"Site #{idx}")
            rfp_row, prov_items = _format_rfp_intel_row(s_title, intel)
            if rfp_row is not None:
                rfp_rows.append(rfp_row)
                rfp_justifications.extend(
                    {"site_title": s_title, "bullet": b} for b in rfp_row["bullets"][:3]
                )
            for p_item in prov_items:
                sig = (p_item["domain"], p_item["identifier"], p_item["vintage"])
                if sig not in seen_prov:
                    seen_prov.add(sig)
                    provenance_rows.append(p_item)

    return _COMPARISON_BRIEF_TEMPLATE.render(
        common_css=_COMMON_CSS,
        region_label=region_label,
        site_count=site_count,
        viable_count=viable_count,
        j40_eligible_count=j40_eligible_count,
        config_summary=config_summary,
        demand_disclaimer_note=demand_disclaimer_note,
        generated_at=_default_timestamp(generated_at),
        stress_warnings=stress_warnings,
        recommendation=recommendation,
        portfolio=portfolio,
        chart_height=chart_height,
        capex_chart_a11y=capex_chart_a11y,
        roi_chart_a11y=roi_chart_a11y,
        rows=rows,
        rfp_rows=rfp_rows,
        rfp_justifications=rfp_justifications,
        provenance_rows=provenance_rows,
    )
