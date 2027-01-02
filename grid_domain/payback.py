"""Pure-Python payback, commercial utility rate preset, and Section 30C planning helpers.

This module is intentionally free of Streamlit UI imports so financial math
remains fast, deterministic, and independently testable.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from grid_domain.capex import ARCHITECTURE_MODULAR, calculate_capex

try:
    from grid_domain import federal_benchmarks as _federal_benchmarks
except ImportError:
    _federal_benchmarks = None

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
DEFAULT_DOSSIER_PORTS = 4
DEFAULT_DOSSIER_POWER_KW = 150
DEFAULT_DISCOUNT_RATE_PCT = 8.0
MIN_DISCOUNT_RATE_PCT = 0.0
MAX_DISCOUNT_RATE_PCT = 25.0
DEFAULT_ANALYSIS_HORIZON_YEARS = 5
MIN_ANALYSIS_HORIZON_YEARS = 5
MAX_ANALYSIS_HORIZON_YEARS = 10
DEFAULT_YEAR1_RAMP_PCT = 50.0
MIN_YEAR1_RAMP_PCT = 20.0
MAX_YEAR1_RAMP_PCT = 100.0
DEFAULT_SENSITIVITY_UTIL_DELTAS: tuple[float, ...] = (-6.0, -3.0, 0.0, 3.0, 6.0)
DEFAULT_SENSITIVITY_PRICE_DELTAS: tuple[float, ...] = (-0.10, -0.05, 0.0, 0.05, 0.10)
ACTIVE_DOSSIER_ASSUMPTIONS_STATE_KEY = "active_dossier_assumptions"


@dataclass(frozen=True)
class FinancialAssumptions:
    """Active dossier CAPEX and payback modeling assumptions for site summaries and exports."""

    ports: int = DEFAULT_DOSSIER_PORTS
    power_kw: int = DEFAULT_DOSSIER_POWER_KW
    architecture: str = ARCHITECTURE_MODULAR
    apply_30c: bool = True
    pwa_met: bool = True
    monthly_om_per_port: float = DEFAULT_MONTHLY_OM_PER_PORT
    utilization_pct: float | None = None
    retail_price_kwh: float | None = None
    utility_cost_kwh: float | None = None
    demand_charge_kw_mo: float | None = None
    peak_coincidence_pct: float | None = None
    monthly_fixed_utility_charge: float = DEFAULT_MONTHLY_FIXED_UTILITY_CHARGE
    apply_county_cost_index: bool = False
    discount_rate_pct: float = DEFAULT_DISCOUNT_RATE_PCT
    analysis_horizon_years: int = DEFAULT_ANALYSIS_HORIZON_YEARS
    year1_ramp_pct: float = DEFAULT_YEAR1_RAMP_PCT

    @classmethod
    def from_mapping(
        cls, raw: Mapping[str, Any] | FinancialAssumptions | None
    ) -> FinancialAssumptions:
        """Build a validated FinancialAssumptions instance from a dict or existing instance."""
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, Mapping):
            return cls()

        raw_power = raw.get("power_kw", DEFAULT_DOSSIER_POWER_KW)
        if isinstance(raw_power, str):
            raw_power = raw_power.replace("kW", "").strip()
        try:
            power_kw = round(float(raw_power))
        except (TypeError, ValueError):
            power_kw = DEFAULT_DOSSIER_POWER_KW
        if power_kw <= 0:
            power_kw = DEFAULT_DOSSIER_POWER_KW

        try:
            ports = max(1, int(raw.get("ports", DEFAULT_DOSSIER_PORTS)))
        except (TypeError, ValueError):
            ports = DEFAULT_DOSSIER_PORTS

        arch = str(raw.get("architecture") or ARCHITECTURE_MODULAR)
        apply_30c = bool(raw.get("apply_30c", True))
        pwa_met = bool(raw.get("pwa_met", True))
        monthly_om = max(
            0.0, _safe_float(raw.get("monthly_om_per_port"), DEFAULT_MONTHLY_OM_PER_PORT)
        )
        fixed_charge = max(
            0.0,
            _safe_float(
                raw.get("monthly_fixed_utility_charge"), DEFAULT_MONTHLY_FIXED_UTILITY_CHARGE
            ),
        )
        apply_county_cost = bool(raw.get("apply_county_cost_index", False))
        discount_rate = max(
            MIN_DISCOUNT_RATE_PCT,
            min(
                MAX_DISCOUNT_RATE_PCT,
                _safe_float(raw.get("discount_rate_pct"), DEFAULT_DISCOUNT_RATE_PCT),
            ),
        )
        raw_horizon = raw.get("analysis_horizon_years", DEFAULT_ANALYSIS_HORIZON_YEARS)
        try:
            horizon_years = (
                round(float(raw_horizon))
                if not isinstance(raw_horizon, bool)
                else DEFAULT_ANALYSIS_HORIZON_YEARS
            )
        except (TypeError, ValueError):
            horizon_years = DEFAULT_ANALYSIS_HORIZON_YEARS
        horizon_years = max(
            MIN_ANALYSIS_HORIZON_YEARS, min(MAX_ANALYSIS_HORIZON_YEARS, horizon_years)
        )
        year1_ramp = max(
            MIN_YEAR1_RAMP_PCT,
            min(
                MAX_YEAR1_RAMP_PCT,
                _safe_float(raw.get("year1_ramp_pct"), DEFAULT_YEAR1_RAMP_PCT),
            ),
        )

        def _opt_float(key: str) -> float | None:
            val = raw.get(key)
            if val is None or isinstance(val, bool):
                return None
            try:
                parsed = float(val)
            except (TypeError, ValueError):
                return None
            return parsed if math.isfinite(parsed) else None

        return cls(
            ports=ports,
            power_kw=power_kw,
            architecture=arch,
            apply_30c=apply_30c,
            pwa_met=pwa_met,
            monthly_om_per_port=monthly_om,
            utilization_pct=_opt_float("utilization_pct"),
            retail_price_kwh=_opt_float("retail_price_kwh"),
            utility_cost_kwh=_opt_float("utility_cost_kwh"),
            demand_charge_kw_mo=_opt_float("demand_charge_kw_mo"),
            peak_coincidence_pct=_opt_float("peak_coincidence_pct"),
            monthly_fixed_utility_charge=fixed_charge,
            apply_county_cost_index=apply_county_cost,
            discount_rate_pct=discount_rate,
            analysis_horizon_years=horizon_years,
            year1_ramp_pct=year1_ramp,
        )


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


@dataclass(frozen=True)
class ResolvedCommercialRate:
    """Resolved commercial volumetric electricity rate, provenance, and default retail price."""

    utility_cost_kwh: float
    retail_price_kwh: float
    rate_source: str
    rate_vintage: str = ""


def derive_default_retail_price_kwh(utility_cost_kwh: float) -> float:
    """Derive default public DCFC retail price ($/kWh) from the resolved utility rate."""
    return round(max(DEFAULT_RETAIL_PRICE_KWH, max(0.0, float(utility_cost_kwh)) + 0.25), 2)


def _resolve_state_abbr(state_abbr: Any = None, tract_geoid: Any = None) -> str:
    """Resolve a 2-letter USPS state abbreviation from explicit state_abbr or tract_geoid."""
    if state_abbr is not None and not (isinstance(state_abbr, float) and math.isnan(state_abbr)):
        raw_state = str(state_abbr).strip().upper()
        if raw_state:
            return raw_state
    if (
        tract_geoid is not None
        and not (isinstance(tract_geoid, float) and math.isnan(tract_geoid))
        and _federal_benchmarks is not None
    ):
        digits = "".join(ch for ch in str(tract_geoid) if ch.isdigit())
        if len(digits) >= 2:
            return str(_federal_benchmarks.STATE_FIPS_TO_ABBR.get(digits[:2], ""))
    return ""


def build_eia_state_rate_lookup(
    state_rates: Mapping[str, Any] | None = None,
) -> dict[str, tuple[float, str]]:
    """Build ``{STATE_ABBR: (price_usd_kwh, period)}`` from bundled EIA commercial rates."""
    if state_rates is None:
        if _federal_benchmarks is None:
            return {}
        _, loaded_rates, _ = _federal_benchmarks.load_local_federal_artifacts()
        state_rates = loaded_rates

    lookup: dict[str, tuple[float, str]] = {}
    for st_key, rec in (state_rates or {}).items():
        if not isinstance(rec, Mapping):
            continue
        try:
            p_usd = float(rec.get("price_usd_kwh"))
            if math.isfinite(p_usd) and p_usd > 0:
                period = str(rec.get("period") or "").strip()
                lookup[str(st_key).strip().upper()] = (round(p_usd, 4), period)
        except (TypeError, ValueError):
            continue
    return lookup


def resolve_commercial_electricity_rate(
    *,
    iso_code: str | None = None,
    state_abbr: Any = None,
    tract_geoid: Any = None,
    utility_cost_kwh: float | None = None,
    retail_price_kwh: float | None = None,
    eia_rate_lookup: Mapping[str, tuple[float, str]] | None = None,
) -> ResolvedCommercialRate:
    """Resolve commercial electricity rate ($/kWh), provenance, and default retail price.

    Precedence for ``utility_cost_kwh``:
      1. Explicit user override (``"User Override"``).
      2. Bundled EIA state commercial rate from ``data/state_commercial_rates.json``
         when ``state_abbr`` or ``tract_geoid`` maps to a state rate
         (``"EIA API v2 Retail Sales"``).
      3. Regional ``ISO_COMMERCIAL_RATE_PRESETS`` (``"ISO Commercial Preset"``).
      4. ``DEFAULT_NATIONAL_UTILITY_RATE_KWH`` (``"National Default"``).

    When ``retail_price_kwh`` is unset, derives it from the resolved utility rate via
    ``derive_default_retail_price_kwh``.
    """
    if utility_cost_kwh is not None:
        resolved_utility = max(0.0, float(utility_cost_kwh))
        rate_source = "User Override"
        rate_vintage = ""
    else:
        resolved_state = _resolve_state_abbr(state_abbr=state_abbr, tract_geoid=tract_geoid)
        eia_hit: tuple[float, str] | None = None
        if resolved_state:
            lookup = (
                eia_rate_lookup if eia_rate_lookup is not None else build_eia_state_rate_lookup()
            )
            eia_hit = lookup.get(resolved_state)

        if eia_hit is not None:
            resolved_utility, rate_vintage = eia_hit
            rate_source = "EIA API v2 Retail Sales"
        else:
            normalized_iso = str(iso_code or "").strip().upper()
            if normalized_iso in ISO_COMMERCIAL_RATE_PRESETS:
                resolved_utility = float(ISO_COMMERCIAL_RATE_PRESETS[normalized_iso])
                rate_source = "ISO Commercial Preset"
                rate_vintage = ""
            else:
                resolved_utility = float(DEFAULT_NATIONAL_UTILITY_RATE_KWH)
                rate_source = "National Default"
                rate_vintage = ""

    resolved_retail = (
        max(0.0, float(retail_price_kwh))
        if retail_price_kwh is not None
        else derive_default_retail_price_kwh(resolved_utility)
    )
    return ResolvedCommercialRate(
        utility_cost_kwh=resolved_utility,
        retail_price_kwh=resolved_retail,
        rate_source=rate_source,
        rate_vintage=rate_vintage,
    )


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
        "rate_provenance": "degraded_preset_fallback",
        "provenance_status": "degraded",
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
    """Calculate annual energy dispensed, revenue, utility/O&M costs, NOI, payback, and 5-year ROI."""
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


def _year_ramp_factor(year: int, year1_ramp_pct: float) -> float:
    """Return the utilization ramp multiplier for a given operating year (linear ramp to Y3)."""
    if year <= 0:
        return 0.0
    r1 = max(0.0, min(1.0, _safe_float(year1_ramp_pct, DEFAULT_YEAR1_RAMP_PCT) / 100.0))
    if year == 1:
        return r1
    if year == 2:
        return r1 + 0.5 * (1.0 - r1)
    return 1.0


def _npv_at_rate(cash_flows: Sequence[float], rate: float) -> float:
    """Evaluate Net Present Value of cash flows ``[cf_0, cf_1, ...]`` at decimal ``rate``."""
    base = 1.0 + rate
    return sum(cf / (base**t) for t, cf in enumerate(cash_flows))


def _solve_irr_pct(cash_flows: Sequence[float]) -> float | None:
    """Compute non-negative Internal Rate of Return (%) via bracketed bisection.

    Returns ``None`` cleanly when there is no initial investment outlay or when
    cumulative undiscounted cash flows never recover initial net CAPEX.
    """
    if len(cash_flows) < 2 or cash_flows[0] >= 0.0:
        return None

    # Guardrail: return None when cumulative undiscounted cash flows never recover net CAPEX
    cumulative = 0.0
    recovered = False
    for cf in cash_flows:
        cumulative += cf
        if cumulative >= 0.0:
            recovered = True
    if not recovered or _npv_at_rate(cash_flows, 0.0) < 0.0:
        return None

    npv_zero = _npv_at_rate(cash_flows, 0.0)
    if abs(npv_zero) <= 1e-9:
        return 0.0

    lo = 0.0
    hi = 1.0
    while _npv_at_rate(cash_flows, hi) > 0.0 and hi < 1024.0:
        hi *= 2.0

    if _npv_at_rate(cash_flows, hi) > 0.0:
        return None

    for _ in range(80):
        mid = 0.5 * (lo + hi)
        val = _npv_at_rate(cash_flows, mid)
        if abs(val) <= 1e-9:
            return mid * 100.0
        if val > 0.0:
            lo = mid
        else:
            hi = mid

    return 0.5 * (lo + hi) * 100.0


def calculate_dcf_metrics(
    ports: int,
    power_kw: float,
    net_capex: float,
    utilization_pct: float,
    retail_price_kwh: float,
    utility_cost_kwh: float,
    monthly_om_per_port: float,
    *,
    demand_charge_kw_mo: float = 0.0,
    peak_coincidence_pct: float = DEFAULT_PEAK_COINCIDENCE_PCT,
    monthly_fixed_utility_charge: float = DEFAULT_MONTHLY_FIXED_UTILITY_CHARGE,
    discount_rate_pct: float = DEFAULT_DISCOUNT_RATE_PCT,
    analysis_horizon_years: int = DEFAULT_ANALYSIS_HORIZON_YEARS,
    year1_ramp_pct: float = DEFAULT_YEAR1_RAMP_PCT,
) -> dict[str, Any]:
    """Compute multi-year DCF cash-flow schedule, NPV, IRR, discounted payback, and breakeven utilization."""
    ports_val = max(0, int(ports))
    power_val = max(0.0, _safe_float(power_kw, 0.0))
    net_capex_val = max(0.0, _safe_float(net_capex, 0.0))
    steady_util_val = max(0.0, min(100.0, _safe_float(utilization_pct, 0.0)))
    retail_val = max(0.0, _safe_float(retail_price_kwh, 0.0))
    utility_val = max(0.0, _safe_float(utility_cost_kwh, 0.0))
    om_val = max(0.0, _safe_float(monthly_om_per_port, 0.0))
    demand_rate_val = max(0.0, _safe_float(demand_charge_kw_mo, 0.0))
    coincidence_val = max(
        0.0, min(100.0, _safe_float(peak_coincidence_pct, DEFAULT_PEAK_COINCIDENCE_PCT))
    )
    fixed_utility_val = max(0.0, _safe_float(monthly_fixed_utility_charge, 0.0))

    wacc_pct = max(
        MIN_DISCOUNT_RATE_PCT,
        min(MAX_DISCOUNT_RATE_PCT, _safe_float(discount_rate_pct, DEFAULT_DISCOUNT_RATE_PCT)),
    )
    wacc = wacc_pct / 100.0

    try:
        horizon_val = (
            round(float(analysis_horizon_years))
            if not isinstance(analysis_horizon_years, bool)
            else DEFAULT_ANALYSIS_HORIZON_YEARS
        )
    except (TypeError, ValueError):
        horizon_val = DEFAULT_ANALYSIS_HORIZON_YEARS
    horizon_val = max(MIN_ANALYSIS_HORIZON_YEARS, min(MAX_ANALYSIS_HORIZON_YEARS, horizon_val))

    ramp_pct = max(
        MIN_YEAR1_RAMP_PCT,
        min(MAX_YEAR1_RAMP_PCT, _safe_float(year1_ramp_pct, DEFAULT_YEAR1_RAMP_PCT)),
    )

    schedule: list[dict[str, Any]] = [
        {
            "year": 0,
            "label": "Y0",
            "ramp_factor": 0.0,
            "utilization_pct": 0.0,
            "revenue": 0.0,
            "operating_cost": 0.0,
            "net_cash_flow": -net_capex_val,
            "discounted_cf": -net_capex_val,
            "cumulative_cf": -net_capex_val,
            "cumulative_discounted_cf": -net_capex_val,
        }
    ]
    raw_cash_flows: list[float] = [-net_capex_val]
    cum_cf = -net_capex_val
    cum_dcf = -net_capex_val
    discounted_payback_years: float | None = None
    has_positive_operating_cf = False

    for year in range(1, horizon_val + 1):
        ramp_factor = _year_ramp_factor(year, ramp_pct)
        year_util_pct = steady_util_val * ramp_factor
        yr_metrics = calculate_payback_metrics(
            ports=ports_val,
            power_kw=power_val,
            net_capex=net_capex_val,
            utilization_pct=year_util_pct,
            retail_price_kwh=retail_val,
            utility_cost_kwh=utility_val,
            monthly_om_per_port=om_val,
            demand_charge_kw_mo=demand_rate_val,
            peak_coincidence_pct=coincidence_val,
            monthly_fixed_utility_charge=fixed_utility_val,
        )
        net_cf = float(yr_metrics["annual_noi"])
        if net_cf > 0.0:
            has_positive_operating_cf = True
        discount_factor = (1.0 + wacc) ** year
        disc_cf = net_cf / discount_factor

        prev_cum_dcf = cum_dcf
        cum_cf += net_cf
        cum_dcf += disc_cf
        raw_cash_flows.append(net_cf)

        if (
            discounted_payback_years is None
            and net_capex_val > 0.0
            and prev_cum_dcf < 0.0
            and cum_dcf >= 0.0
            and disc_cf > 0.0
        ):
            fraction = (-prev_cum_dcf) / disc_cf
            discounted_payback_years = (year - 1) + fraction

        schedule.append(
            {
                "year": year,
                "label": f"Y{year}",
                "ramp_factor": ramp_factor,
                "utilization_pct": year_util_pct,
                "revenue": float(yr_metrics["annual_revenue"]),
                "operating_cost": float(yr_metrics["annual_operating_cost"]),
                "net_cash_flow": net_cf,
                "discounted_cf": disc_cf,
                "cumulative_cf": cum_cf,
                "cumulative_discounted_cf": cum_dcf,
            }
        )

    if net_capex_val <= 0.0 and has_positive_operating_cf:
        discounted_payback_years = 0.0

    npv = cum_dcf
    irr_pct = _solve_irr_pct(raw_cash_flows)

    # Closed-form breakeven steady-state utilization (%) where NPV(u) == 0
    site_nameplate_kw = ports_val * power_val
    unit_margin = retail_val - utility_val
    pv_ramp_factor = sum(
        _year_ramp_factor(year, ramp_pct) / ((1.0 + wacc) ** year)
        for year in range(1, horizon_val + 1)
    )
    pv_annuity_factor = sum(1.0 / ((1.0 + wacc) ** year) for year in range(1, horizon_val + 1))

    breakeven_utilization_pct: float | None = None
    if site_nameplate_kw > 0.0 and unit_margin > 0.0 and pv_ramp_factor > 0.0:
        billed_peak_active = site_nameplate_kw * (coincidence_val / 100.0)
        fixed_annual_opex = (
            (billed_peak_active * demand_rate_val * 12.0)
            + (fixed_utility_val * 12.0)
            + (ports_val * om_val * 12.0)
        )
        required_pv = net_capex_val + (fixed_annual_opex * pv_annuity_factor)
        pv_margin_per_util_pct = (
            site_nameplate_kw * (HOURS_PER_YEAR / 100.0) * unit_margin * pv_ramp_factor
        )
        if pv_margin_per_util_pct > 0.0:
            candidate_util = required_pv / pv_margin_per_util_pct
            if 0.0 <= candidate_util <= 100.0:
                breakeven_utilization_pct = candidate_util

    return {
        "horizon_years": horizon_val,
        "discount_rate_pct": wacc_pct,
        "year1_ramp_pct": ramp_pct,
        "schedule": schedule,
        "npv": npv,
        "irr_pct": irr_pct,
        "discounted_payback_years": discounted_payback_years,
        "breakeven_utilization_pct": breakeven_utilization_pct,
        "total_undiscounted_cf": cum_cf,
        "is_dcf_viable": bool(npv > 0.0),
    }


def calculate_npv_sensitivity_matrix(
    ports: int,
    power_kw: float,
    net_capex: float,
    base_utilization_pct: float,
    base_retail_price_kwh: float,
    utility_cost_kwh: float,
    monthly_om_per_port: float,
    *,
    demand_charge_kw_mo: float = 0.0,
    peak_coincidence_pct: float = DEFAULT_PEAK_COINCIDENCE_PCT,
    monthly_fixed_utility_charge: float = DEFAULT_MONTHLY_FIXED_UTILITY_CHARGE,
    discount_rate_pct: float = DEFAULT_DISCOUNT_RATE_PCT,
    analysis_horizon_years: int = DEFAULT_ANALYSIS_HORIZON_YEARS,
    year1_ramp_pct: float = DEFAULT_YEAR1_RAMP_PCT,
    util_deltas: Sequence[float] = DEFAULT_SENSITIVITY_UTIL_DELTAS,
    price_deltas: Sequence[float] = DEFAULT_SENSITIVITY_PRICE_DELTAS,
) -> dict[str, Any]:
    """Compute a 2D (default 5x5) NPV sensitivity matrix across utilization and retail price deltas."""
    base_u = max(0.0, min(100.0, _safe_float(base_utilization_pct, 15.0)))
    base_p = max(0.01, _safe_float(base_retail_price_kwh, DEFAULT_RETAIL_PRICE_KWH))

    u_deltas = [float(d) for d in util_deltas]
    p_deltas = [float(d) for d in price_deltas]
    utilization_values = [round(max(1.0, min(100.0, base_u + du)), 1) for du in u_deltas]
    retail_price_values = [round(max(0.05, base_p + dp), 2) for dp in p_deltas]

    base_row_index = min(range(len(u_deltas)), key=lambda i: abs(u_deltas[i]))
    base_col_index = min(range(len(p_deltas)), key=lambda j: abs(p_deltas[j]))

    cells: list[list[dict[str, Any]]] = []
    viable_count = 0
    all_npvs: list[float] = []

    for r_idx, (du, cell_u) in enumerate(zip(u_deltas, utilization_values, strict=True)):
        row_cells: list[dict[str, Any]] = []
        for c_idx, (dp, cell_p) in enumerate(zip(p_deltas, retail_price_values, strict=True)):
            dcf = calculate_dcf_metrics(
                ports=ports,
                power_kw=power_kw,
                net_capex=net_capex,
                utilization_pct=cell_u,
                retail_price_kwh=cell_p,
                utility_cost_kwh=utility_cost_kwh,
                monthly_om_per_port=monthly_om_per_port,
                demand_charge_kw_mo=demand_charge_kw_mo,
                peak_coincidence_pct=peak_coincidence_pct,
                monthly_fixed_utility_charge=monthly_fixed_utility_charge,
                discount_rate_pct=discount_rate_pct,
                analysis_horizon_years=analysis_horizon_years,
                year1_ramp_pct=year1_ramp_pct,
            )
            npv_val = float(dcf["npv"])
            is_viable = bool(dcf["is_dcf_viable"])
            is_base = r_idx == base_row_index and c_idx == base_col_index
            if is_viable:
                viable_count += 1
            all_npvs.append(npv_val)
            row_cells.append(
                {
                    "utilization_pct": cell_u,
                    "retail_price_kwh": cell_p,
                    "util_delta_pct": du,
                    "price_delta_kwh": dp,
                    "npv": npv_val,
                    "irr_pct": dcf["irr_pct"],
                    "discounted_payback_years": dcf["discounted_payback_years"],
                    "is_viable": is_viable,
                    "is_base_case": is_base,
                    "status_label": "Viable" if is_viable else "Negative NPV",
                }
            )
        cells.append(row_cells)

    total_cells = len(utilization_values) * len(retail_price_values)
    return {
        "utilization_values": utilization_values,
        "retail_price_values": retail_price_values,
        "util_deltas": u_deltas,
        "price_deltas": p_deltas,
        "base_row_index": base_row_index,
        "base_col_index": base_col_index,
        "cells": cells,
        "viable_cell_count": viable_count,
        "total_cell_count": total_cells,
        "min_npv": min(all_npvs) if all_npvs else 0.0,
        "max_npv": max(all_npvs) if all_npvs else 0.0,
    }


def _extract_county_cost_multipliers(
    site: Mapping[str, Any],
    federal_intel: Any = None,
) -> tuple[float, float, float, bool, str, str]:
    """Return (hw_mult, civ_mult, mr_mult, applied, county_fips, formula_note) from cached federal indices."""
    cost_obj = None
    if federal_intel is not None:
        if isinstance(federal_intel, Mapping):
            cost_obj = federal_intel.get("cost_index")
        else:
            cost_obj = getattr(federal_intel, "cost_index", None)
    elif _federal_benchmarks is not None:
        tract = str(site.get("tract_geoid") or "").strip()
        county_fips = "".join(ch for ch in tract if ch.isdigit())[:5]
        if len(county_fips) == 5:
            cost_obj = _federal_benchmarks.resolve_county_cost_index(
                county_fips, allow_live_api=False
            )

    if cost_obj is None:
        return 1.0, 1.0, 1.0, False, "", "Unadjusted national baseline"

    def _get(field: str) -> Any:
        return (
            cost_obj.get(field) if isinstance(cost_obj, Mapping) else getattr(cost_obj, field, None)
        )

    hw_m = _get("hardware_multiplier")
    civ_m = _get("civil_multiplier")
    mr_m = _get("make_ready_multiplier")
    fips = str(_get("county_fips") or "")
    q_period = str(_get("qcew_period") or "")
    res_lvl = str(_get("resolution_level") or "")

    if hw_m is None and civ_m is None and mr_m is None:
        return 1.0, 1.0, 1.0, False, fips, "No verified county/PPI multipliers available"

    eff_hw = _safe_float(hw_m, 1.0)
    eff_civ = _safe_float(civ_m, 1.0)
    eff_mr = _safe_float(mr_m, 1.0)
    note = (
        f"BLS QCEW ({res_lvl or 'county'}, {q_period or 'cached'}) + BLS PPI "
        f"[HW x{eff_hw:.3f}, Civil x{eff_civ:.3f}, MR x{eff_mr:.3f}]"
    )
    return eff_hw, eff_civ, eff_mr, True, fips, note


def compute_site_financial_summary(
    site: Mapping[str, Any],
    assumptions: FinancialAssumptions | Mapping[str, Any] | None = None,
    *,
    federal_intel: Any = None,
) -> dict[str, Any]:
    """Compute unified CAPEX, Section 30C credit, NOI, payback, and 5-year ROI for a site.

    Matches the exact math rendered in ``grid_domain.dossier._render_candidate_dossier``
    so exported CSVs, GeoJSON properties, and HTML briefs stay consistent with the UI.
    Applies regional ISO demand-charge and peak-coincidence defaults whenever
    ``demand_charge_kw_mo`` or ``peak_coincidence_pct`` are unset, while preserving
    explicit overrides (including ``demand_charge_kw_mo=0.0``).
    """
    cfg = FinancialAssumptions.from_mapping(assumptions)

    dist_miles = _safe_float(site.get("dist_miles"), 2.0)
    stress_score = _safe_float(site.get("real_grid_stress"), 50.0)
    iso_code = str(site.get("site_iso_code") or "").strip().upper() or "MISO"

    raw_30c = site.get("is_30c_eligible", False)
    is_30c_eligible = (
        False
        if raw_30c is None or (isinstance(raw_30c, float) and math.isnan(raw_30c))
        else bool(raw_30c)
    )
    eligible_for_30c = bool(is_30c_eligible)

    capex = calculate_capex(
        ports=cfg.ports,
        power_kw=cfg.power_kw,
        stress_score=stress_score,
        architecture=cfg.architecture,
        pwa_met=cfg.pwa_met,
        is_30c_eligible=bool(cfg.apply_30c and eligible_for_30c),
        tract_verified=True,
    )

    hardware_cost = float(capex.hardware_cost)
    civil_cost = float(capex.civil_cost)
    make_ready_cost = float(capex.make_ready_cost)
    gross_capex = float(capex.gross_capex)
    county_cost_applied = False
    county_fips = ""
    county_cost_formula = "Unadjusted national baseline"

    if cfg.apply_county_cost_index:
        hw_m, civ_m, mr_m, applied, fips, formula_note = _extract_county_cost_multipliers(
            site, federal_intel=federal_intel
        )
        county_fips = fips
        county_cost_formula = formula_note
        if applied:
            hardware_cost = round(hardware_cost * hw_m, 2)
            civil_cost = round(civil_cost * civ_m, 2)
            make_ready_cost = round(make_ready_cost * mr_m, 2)
            gross_capex = round(hardware_cost + civil_cost + make_ready_cost, 2)
            county_cost_applied = True

    tax_credit = calculate_national_section_30c_credit(
        gross_capex=gross_capex,
        ports=cfg.ports,
        pwa_met=cfg.pwa_met,
        is_j40_dac=eligible_for_30c,
        apply_credit=cfg.apply_30c,
    )
    net_capex = max(0.0, gross_capex - tax_credit)

    site_defaults = estimate_national_site_defaults(dist_miles=dist_miles, iso_code=iso_code)
    utilization_pct = (
        cfg.utilization_pct
        if cfg.utilization_pct is not None
        else float(site_defaults["utilization_pct"])
    )
    resolved_rate = resolve_commercial_electricity_rate(
        iso_code=iso_code,
        state_abbr=site.get("state_abbr"),
        tract_geoid=site.get("tract_geoid"),
        utility_cost_kwh=cfg.utility_cost_kwh,
        retail_price_kwh=cfg.retail_price_kwh,
    )
    utility_cost_kwh = resolved_rate.utility_cost_kwh
    demand_charge_kw_mo = (
        float(cfg.demand_charge_kw_mo)
        if cfg.demand_charge_kw_mo is not None
        else float(site_defaults["demand_charge_kw_mo"])
    )
    peak_coincidence_pct = (
        float(cfg.peak_coincidence_pct)
        if cfg.peak_coincidence_pct is not None
        else float(site_defaults["peak_coincidence_pct"])
    )
    monthly_fixed_utility = float(cfg.monthly_fixed_utility_charge)

    tariff_source = resolved_rate.rate_source
    tariff_vintage = resolved_rate.rate_vintage
    if federal_intel is not None:
        t_obj = (
            federal_intel.get("tariff")
            if isinstance(federal_intel, Mapping)
            else getattr(federal_intel, "tariff", None)
        )
        if t_obj is not None:
            t_status = (
                t_obj.get("status") if isinstance(t_obj, Mapping) else getattr(t_obj, "status", "")
            )
            t_rate = (
                t_obj.get("energy_rate_kwh")
                if isinstance(t_obj, Mapping)
                else getattr(t_obj, "energy_rate_kwh", None)
            )
            t_dem = (
                t_obj.get("demand_charge_kw")
                if isinstance(t_obj, Mapping)
                else getattr(t_obj, "demand_charge_kw", None)
            )
            t_fix = (
                t_obj.get("fixed_monthly_charge")
                if isinstance(t_obj, Mapping)
                else getattr(t_obj, "fixed_monthly_charge", None)
            )
            if t_status == "VERIFIED":
                tariff_source = str(
                    t_obj.get("source")
                    if isinstance(t_obj, Mapping)
                    else getattr(t_obj, "source", "")
                )
                tariff_vintage = str(
                    t_obj.get("vintage")
                    if isinstance(t_obj, Mapping)
                    else getattr(t_obj, "vintage", "")
                )
                if (
                    cfg.utility_cost_kwh is None
                    and t_rate is not None
                    and math.isfinite(float(t_rate))
                ):
                    utility_cost_kwh = float(t_rate)
                if (
                    cfg.demand_charge_kw_mo is None
                    and t_dem is not None
                    and math.isfinite(float(t_dem))
                ):
                    demand_charge_kw_mo = float(t_dem)
                if (
                    monthly_fixed_utility == 0.0
                    and t_fix is not None
                    and math.isfinite(float(t_fix))
                ):
                    monthly_fixed_utility = max(0.0, float(t_fix))

    retail_price_kwh = (
        max(0.0, float(cfg.retail_price_kwh))
        if cfg.retail_price_kwh is not None
        else derive_default_retail_price_kwh(utility_cost_kwh)
    )

    payback = calculate_payback_metrics(
        ports=cfg.ports,
        power_kw=float(cfg.power_kw),
        net_capex=float(net_capex),
        utilization_pct=utilization_pct,
        retail_price_kwh=retail_price_kwh,
        utility_cost_kwh=utility_cost_kwh,
        monthly_om_per_port=cfg.monthly_om_per_port,
        demand_charge_kw_mo=demand_charge_kw_mo,
        peak_coincidence_pct=peak_coincidence_pct,
        monthly_fixed_utility_charge=monthly_fixed_utility,
    )
    dcf = calculate_dcf_metrics(
        ports=cfg.ports,
        power_kw=float(cfg.power_kw),
        net_capex=float(net_capex),
        utilization_pct=utilization_pct,
        retail_price_kwh=retail_price_kwh,
        utility_cost_kwh=utility_cost_kwh,
        monthly_om_per_port=cfg.monthly_om_per_port,
        demand_charge_kw_mo=demand_charge_kw_mo,
        peak_coincidence_pct=peak_coincidence_pct,
        monthly_fixed_utility_charge=monthly_fixed_utility,
        discount_rate_pct=cfg.discount_rate_pct,
        analysis_horizon_years=cfg.analysis_horizon_years,
        year1_ramp_pct=cfg.year1_ramp_pct,
    )

    simple_payback = (
        round(float(payback["simple_payback_years"]), 2)
        if payback["is_viable"] and payback["simple_payback_years"] is not None
        else None
    )
    five_year_roi = (
        round(float(payback["five_year_roi_pct"]), 1)
        if payback["five_year_roi_pct"] is not None
        else None
    )
    npv_rounded = round(float(dcf["npv"]), 2)
    irr_rounded = round(float(dcf["irr_pct"]), 1) if dcf["irr_pct"] is not None else None
    disc_payback_rounded = (
        round(float(dcf["discounted_payback_years"]), 2)
        if dcf["discounted_payback_years"] is not None
        else None
    )
    breakeven_util_rounded = (
        round(float(dcf["breakeven_utilization_pct"]), 1)
        if dcf["breakeven_utilization_pct"] is not None
        else None
    )

    return {
        "gross_capex": round(gross_capex, 2),
        "section_30c_credit": round(float(tax_credit), 2),
        "net_capex": round(float(net_capex), 2),
        "annual_noi": round(float(payback["annual_noi"]), 2),
        "simple_payback_years": simple_payback,
        "five_year_roi_pct": five_year_roi,
        "npv": npv_rounded,
        "irr_pct": irr_rounded,
        "discounted_payback_years": disc_payback_rounded,
        "breakeven_utilization_pct": breakeven_util_rounded,
        "is_dcf_viable": bool(dcf["is_dcf_viable"]),
        "discount_rate_pct": round(float(dcf["discount_rate_pct"]), 2),
        "analysis_horizon_years": int(dcf["horizon_years"]),
        "year1_ramp_pct": round(float(dcf["year1_ramp_pct"]), 1),
        "dcf_schedule": dcf["schedule"],
        "total_mw": capex.total_mw,
        "civil_cost": round(civil_cost, 2),
        "make_ready_cost": round(make_ready_cost, 2),
        "make_ready_multiplier": capex.make_ready_multiplier,
        "hardware_cost": round(hardware_cost, 2),
        "annual_kwh": round(float(payback["annual_kwh"]), 2),
        "annual_revenue": round(float(payback["annual_revenue"]), 2),
        "annual_energy_cost": round(float(payback["annual_energy_cost"]), 2),
        "annual_demand_cost": round(float(payback["annual_demand_cost"]), 2),
        "annual_fixed_utility_cost": round(float(payback["annual_fixed_utility_cost"]), 2),
        "billed_peak_kw": round(float(payback["billed_peak_kw"]), 2),
        "load_factor_pct": round(float(payback["load_factor_pct"]), 1),
        "effective_utility_cost_kwh": (
            round(float(payback["effective_utility_cost_kwh"]), 4)
            if payback["effective_utility_cost_kwh"] is not None
            else None
        ),
        "annual_om_cost": round(float(payback["annual_om_cost"]), 2),
        "annual_operating_cost": round(float(payback["annual_operating_cost"]), 2),
        "five_year_net_profit": round(float(payback["five_year_net_profit"]), 2),
        "is_viable": bool(payback["is_viable"]),
        "ports": cfg.ports,
        "power_kw": cfg.power_kw,
        "architecture": cfg.architecture,
        "utilization_pct": round(utilization_pct, 1),
        "default_utilization_pct": float(site_defaults["utilization_pct"]),
        "retail_price_kwh": round(retail_price_kwh, 2),
        "utility_cost_kwh": round(utility_cost_kwh, 4),
        "default_utility_rate_kwh": float(site_defaults["utility_rate_kwh"]),
        "demand_charge_kw_mo": round(demand_charge_kw_mo, 2),
        "peak_coincidence_pct": round(peak_coincidence_pct, 1),
        "monthly_fixed_utility_charge": round(monthly_fixed_utility, 2),
        "monthly_om_per_port": round(cfg.monthly_om_per_port, 2),
        "pwa_met": cfg.pwa_met,
        "apply_30c": cfg.apply_30c,
        "eligible_for_30c": eligible_for_30c,
        "iso_code": site_defaults["iso_code"],
        "county_cost_applied": county_cost_applied,
        "county_fips": county_fips,
        "county_cost_formula": county_cost_formula,
        "tariff_source": tariff_source,
        "tariff_vintage": tariff_vintage,
    }
