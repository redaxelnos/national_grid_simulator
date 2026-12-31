"""Pure-Python payback, commercial utility rate preset, and Section 30C planning helpers.

This module is intentionally free of Streamlit UI imports so financial math
remains fast, deterministic, and independently testable.
"""

from __future__ import annotations

import math
from typing import Any

# Regional Commercial Electricity Rate Presets ($/kWh, blended heuristic defaults)
ISO_COMMERCIAL_RATE_PRESETS: dict[str, float] = {
    "CISO": 0.26,
    "ISNE": 0.24,
    "NYIS": 0.22,
    "PJM": 0.15,
    "FPL": 0.14,
    "AZPS": 0.14,
    "MISO": 0.13,
    "SOCO": 0.13,
    "DUK": 0.12,
    "ERCO": 0.12,
    "TVA": 0.12,
    "NWMT": 0.12,
    "SWPP": 0.11,
    "BPAT": 0.10,
}

# Regional Commercial Demand-Charge Presets ($/kW-month, heuristic defaults)
ISO_DEMAND_CHARGE_PRESETS: dict[str, float] = {
    "CISO": 22.0,
    "ISNE": 20.0,
    "NYIS": 24.0,
    "PJM": 15.0,
    "FPL": 14.0,
    "AZPS": 16.0,
    "MISO": 14.0,
    "SOCO": 13.0,
    "DUK": 13.0,
    "ERCO": 12.0,
    "TVA": 12.0,
    "NWMT": 11.0,
    "SWPP": 12.0,
    "BPAT": 10.0,
}

DEFAULT_NATIONAL_UTILITY_RATE_KWH = 0.15
DEFAULT_NATIONAL_DEMAND_CHARGE_KW = 15.0
DEFAULT_PEAK_COINCIDENCE_PCT = 65.0
MIN_PEAK_COINCIDENCE_PCT = 10.0
MAX_PEAK_COINCIDENCE_PCT = 100.0
DEFAULT_MONTHLY_FIXED_UTILITY_CHARGE = 0.0
DEFAULT_RETAIL_PRICE_KWH = 0.45
DEFAULT_MONTHLY_OM_PER_PORT = 250.0
MIN_UTILIZATION_PCT = 5.0
MAX_UTILIZATION_PCT = 35.0
HOURS_PER_YEAR = 8760.0


def _safe_float(value: Any, default: float) -> float:
    """Convert value to a finite float, returning default for None/NaN/unparseable values."""
    if value is None or isinstance(value, bool):
        return float(default)
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(parsed):
        return float(default)
    return parsed


def estimate_national_site_defaults(dist_miles: Any, iso_code: str | None) -> dict[str, Any]:
    """Return editable utilization and commercial electricity tariff planning defaults.

    Maps nearest-charger gap (``dist_miles``) and governing ISO code to a
    deterministic utilization percentage, commercial volumetric and demand-charge
    utility presets, retail price heuristic, and bounded peak coincidence factor.
    """
    gap = max(0.0, _safe_float(dist_miles, 2.0))
    raw_util = 9.0 + min(gap / 5.0, 1.0) * 14.0
    utilization_pct = round(max(MIN_UTILIZATION_PCT, min(MAX_UTILIZATION_PCT, raw_util)), 1)

    normalized_iso = str(iso_code or "").strip().upper()
    utility_rate_kwh = float(
        ISO_COMMERCIAL_RATE_PRESETS.get(normalized_iso, DEFAULT_NATIONAL_UTILITY_RATE_KWH)
    )
    demand_charge_kw_mo = float(
        ISO_DEMAND_CHARGE_PRESETS.get(normalized_iso, DEFAULT_NATIONAL_DEMAND_CHARGE_KW)
    )
    retail_price_kwh = round(max(DEFAULT_RETAIL_PRICE_KWH, utility_rate_kwh + 0.25), 2)
    raw_coincidence = max(utilization_pct, 50.0 + utilization_pct)
    peak_coincidence_pct = round(
        max(MIN_PEAK_COINCIDENCE_PCT, min(MAX_PEAK_COINCIDENCE_PCT, raw_coincidence)),
        1,
    )

    return {
        "iso_code": normalized_iso or "MISO",
        "utilization_pct": utilization_pct,
        "utility_rate_kwh": utility_rate_kwh,
        "retail_price_kwh": retail_price_kwh,
        "demand_charge_kw_mo": demand_charge_kw_mo,
        "peak_coincidence_pct": peak_coincidence_pct,
    }


def calculate_national_section_30c_credit(
    gross_capex: float,
    ports: int,
    pwa_met: bool,
    is_j40_dac: bool,
    apply_credit: bool = True,
) -> float:
    """Compute optional IRS Section 30C planning credit estimate.

    Applies 30% with Prevailing Wage & Apprenticeship (PWA) or 6% base rate,
    capped at $100,000 per port, when enabled and the site qualifies.
    """
    if not apply_credit or not is_j40_dac:
        return 0.0
    credit_rate = 0.30 if pwa_met else 0.06
    potential_credit = max(0.0, _safe_float(gross_capex, 0.0)) * credit_rate
    max_allowable_credit = max(0, int(ports)) * 100000.0
    return float(min(potential_credit, max_allowable_credit))


def calculate_payback_metrics(
    ports: int,
    power_kw: float,
    net_capex: float,
    utilization_pct: float,
    retail_price_kwh: float,
    utility_cost_kwh: float,
    monthly_om_per_port: float,
    demand_charge_kw_mo: float = 0.0,
    peak_coincidence_pct: float = DEFAULT_PEAK_COINCIDENCE_PCT,
    monthly_fixed_utility_charge: float = DEFAULT_MONTHLY_FIXED_UTILITY_CHARGE,
) -> dict[str, Any]:
    """Calculate annual energy dispensed, revenue, utility/O&M costs, NOI, payback, and 5-year ROI.

    Models volumetric energy cost, monthly peak demand charges (via billed monthly
    peak kW derived from nameplate capacity and peak coincidence factor), optional
    fixed monthly utility charges, and monthly per-port O&M.

    Guards against negative, NaN, or infinite inputs and division by zero when
    annual NOI is zero or negative (returning ``is_viable=False`` and
    ``simple_payback_years=None``), when net CAPEX is zero or negative (returning
    ``five_year_roi_pct=None``), or when annual energy dispensed is zero (returning
    ``effective_utility_cost_kwh=None`` and ``load_factor_pct=0.0``).
    """
    ports_val = max(0, int(ports))
    power_val = max(0.0, _safe_float(power_kw, 0.0))
    net_capex_val = max(0.0, _safe_float(net_capex, 0.0))
    util_val = max(0.0, _safe_float(utilization_pct, 0.0))
    retail_val = max(0.0, _safe_float(retail_price_kwh, 0.0))
    utility_val = max(0.0, _safe_float(utility_cost_kwh, 0.0))
    om_val = max(0.0, _safe_float(monthly_om_per_port, 0.0))
    demand_rate_val = max(0.0, _safe_float(demand_charge_kw_mo, 0.0))
    coincidence_val = max(
        0.0, min(100.0, _safe_float(peak_coincidence_pct, DEFAULT_PEAK_COINCIDENCE_PCT))
    )
    fixed_utility_val = max(0.0, _safe_float(monthly_fixed_utility_charge, 0.0))

    site_nameplate_kw = ports_val * power_val
    annual_kwh = site_nameplate_kw * HOURS_PER_YEAR * (util_val / 100.0)
    annual_revenue = annual_kwh * retail_val
    annual_energy_cost = annual_kwh * utility_val

    billed_peak_kw = (
        site_nameplate_kw * (coincidence_val / 100.0)
        if site_nameplate_kw > 0.0 and util_val > 0.0
        else 0.0
    )
    annual_demand_cost = billed_peak_kw * demand_rate_val * 12.0
    annual_fixed_utility_cost = fixed_utility_val * 12.0
    annual_utility_cost = annual_energy_cost + annual_demand_cost + annual_fixed_utility_cost
    annual_om_cost = ports_val * om_val * 12.0
    annual_operating_cost = annual_utility_cost + annual_om_cost
    annual_noi = annual_revenue - annual_operating_cost

    if billed_peak_kw > 0.0:
        load_factor_pct = min(100.0, (annual_kwh / (billed_peak_kw * HOURS_PER_YEAR)) * 100.0)
    else:
        load_factor_pct = 0.0

    effective_utility_cost_kwh: float | None = (
        annual_utility_cost / annual_kwh if annual_kwh > 0.0 else None
    )

    if annual_noi <= 0.0:
        is_viable = False
        simple_payback_years: float | None = None
    else:
        is_viable = True
        simple_payback_years = 0.0 if net_capex_val <= 0.0 else (net_capex_val / annual_noi)

    five_year_net_profit = (5.0 * annual_noi) - net_capex_val
    five_year_roi_pct: float | None = (
        (five_year_net_profit / net_capex_val) * 100.0 if net_capex_val > 0.0 else None
    )

    return {
        "annual_kwh": annual_kwh,
        "annual_revenue": annual_revenue,
        "annual_energy_cost": annual_energy_cost,
        "billed_peak_kw": billed_peak_kw,
        "annual_demand_cost": annual_demand_cost,
        "annual_fixed_utility_cost": annual_fixed_utility_cost,
        "annual_utility_cost": annual_utility_cost,
        "annual_om_cost": annual_om_cost,
        "annual_operating_cost": annual_operating_cost,
        "load_factor_pct": load_factor_pct,
        "effective_utility_cost_kwh": effective_utility_cost_kwh,
        "annual_noi": annual_noi,
        "is_viable": is_viable,
        "simple_payback_years": simple_payback_years,
        "five_year_net_profit": five_year_net_profit,
        "five_year_roi_pct": five_year_roi_pct,
    }
