"""Pure-Python payback, commercial utility rate preset, and Section 30C planning helpers.

This module is intentionally free of Streamlit UI imports so financial math
remains fast, deterministic, and independently testable.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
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
    Preserves exact baseline behavior unless ``apply_county_cost_index=True``,
    ``demand_charge_kw_mo``, or ``federal_intel`` is explicitly provided.
    """
    cfg = FinancialAssumptions.from_mapping(assumptions)

    dist_miles = _safe_float(site.get("dist_miles"), 2.0)
    stress_score = _safe_float(site.get("real_grid_stress"), 50.0)
    iso_code = str(site.get("site_iso_code") or "").strip().upper() or "MISO"

    is_j40_dac = bool(site.get("is_j40_dac", False))
    is_30c_eligible = bool(site.get("is_30c_eligible", is_j40_dac))
    eligible_for_30c = bool(is_30c_eligible or is_j40_dac)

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
    retail_price_kwh = (
        cfg.retail_price_kwh
        if cfg.retail_price_kwh is not None
        else float(site_defaults["retail_price_kwh"])
    )
    utility_cost_kwh = (
        cfg.utility_cost_kwh
        if cfg.utility_cost_kwh is not None
        else float(site_defaults["utility_rate_kwh"])
    )
    demand_charge_kw_mo = (
        float(cfg.demand_charge_kw_mo) if cfg.demand_charge_kw_mo is not None else 0.0
    )
    peak_coincidence_pct = (
        float(cfg.peak_coincidence_pct)
        if cfg.peak_coincidence_pct is not None
        else float(site_defaults["peak_coincidence_pct"])
    )
    monthly_fixed_utility = float(cfg.monthly_fixed_utility_charge)

    tariff_source = "ISO Commercial Preset"
    tariff_vintage = ""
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

    return {
        "gross_capex": round(gross_capex, 2),
        "section_30c_credit": round(float(tax_credit), 2),
        "net_capex": round(float(net_capex), 2),
        "annual_noi": round(float(payback["annual_noi"]), 2),
        "simple_payback_years": simple_payback,
        "five_year_roi_pct": five_year_roi,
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
