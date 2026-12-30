"""Thin compatibility shim delegating ``tract_lookup`` to ``ev_grid_shared.tract_lookup``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ev_grid_shared import tract_lookup as _impl

DEFAULT_LOOKUP_PATH = Path(__file__).resolve().parent / "data" / "tract_eligibility.csv.gz"


def load_eligibility_table(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    return _impl.load_eligibility_table(DEFAULT_LOOKUP_PATH if path is None else path)


def lookup_tract_eligibility(lat: float, lon: float, **kwargs: Any) -> _impl.TractLookupResult:
    if (
        kwargs.get("eligibility_table") is None
        and kwargs.get("table_path") is None
        and kwargs.get("path") is None
    ):
        kwargs["path"] = DEFAULT_LOOKUP_PATH
    return _impl.lookup_tract_eligibility(lat, lon, **kwargs)
        raise TractLookupError(f"Invalid coordinates: lat={lat!r}, lon={lon!r}")

    errors: list[str] = []
    try:
        geoid, tract_name = fetch_tract_geoid_census(lat, lon, timeout=timeout, session=session)
        return geoid, tract_name, "U.S. Census Geocoder"
    except TractLookupError as exc:
        errors.append(str(exc))

    try:
        geoid, tract_name = fetch_tract_geoid_tigerweb(lat, lon, timeout=timeout, session=session)
        return geoid, tract_name, "Federal TIGERweb ArcGIS REST"
    except TractLookupError as exc:
        errors.append(str(exc))

    raise TractLookupError("; ".join(errors))


def resolve_tract_from_geoid(
    geoid: str,
    tract_name: str | None,
    source: str,
    eligibility_table: dict[str, dict[str, Any]],
) -> TractLookupResult:
    """Look up a verified 11-digit Census tract GEOID against the bundled federal table."""
    normalized = _normalize_geoid(geoid)
    record = eligibility_table.get(normalized)
    if record is not None:
        return TractLookupResult(
            verified=True,
            unverified_mode=False,
            geoid=normalized,
            tract_name=tract_name,
            is_j40_dac=bool(record["is_j40_dac"]),
            is_30c_eligible=bool(record["is_30c_eligible"]),
            dataset_vintage=str(record.get("dataset_vintage", DEFAULT_DATASET_VINTAGE)),
            source=source,
            error=None,
        )

    return TractLookupResult(
        verified=True,
        unverified_mode=False,
        geoid=normalized,
        tract_name=tract_name,
        is_j40_dac=False,
        is_30c_eligible=False,
        dataset_vintage=DEFAULT_DATASET_VINTAGE,
        source=source,
        error=None,
    )


def make_unverified_result(reason: str, source: str = "Unverified Mode") -> TractLookupResult:
    """Create an explicit Unverified Mode result when tract lookup is unavailable or disabled."""
    return TractLookupResult(
        verified=False,
        unverified_mode=True,
        geoid=None,
        tract_name=None,
        is_j40_dac=None,
        is_30c_eligible=None,
        dataset_vintage=DEFAULT_DATASET_VINTAGE,
        source=source,
        error=reason,
    )


def calculate_section_30c_credit(
    gross_capex: float,
    ports: int,
    pwa_met: bool,
    lookup_result: TractLookupResult | None,
) -> tuple[float, str, bool]:
    """Compute statutory IRS Section 30C tax credit, blocking deductions in Unverified Mode.

    Returns (credit_dollars, formatted_display, blocked_by_unverified_mode).
    """
    if lookup_result is None or not lookup_result.verified or lookup_result.unverified_mode:
        return 0.0, "$0 (Unverified)", True

    if lookup_result.is_30c_eligible:
        credit_rate = 0.30 if pwa_met else 0.06
        potential_credit = gross_capex * credit_rate
        max_allowable_credit = ports * 100000.0
        tax_credit = min(potential_credit, max_allowable_credit)
        return tax_credit, f"- ${int(tax_credit):,}", False

    return 0.0, "$0 (Ineligible Tract)", False


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_impl)))
