"""
Verified PostGIS census-tract spatial join query builder and result normalizer
for National Grid Simulator.

Uses only Python stdlib + pandas so runtime dependencies in requirements.txt
remain unchanged (no GeoPandas required at runtime).
Never falls back to synthetic coordinate hashes when tract data is missing or
a site falls outside tract polygon coverage.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_METADATA_PATH = Path("data/census_tracts_metadata.json")
DEFAULT_VINTAGE = "CEJST v1.0 (Nov 2022) | IRS Notice 2024-20 / ANL 30C Portal (2020 Tracts)"


def load_tract_metadata(metadata_path: str | Path = DEFAULT_METADATA_PATH) -> dict[str, Any]:
    """Load recorded vintage metadata JSON if present."""
    path = Path(metadata_path)
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            return {}
    return {"dataset_vintage": DEFAULT_VINTAGE}


def build_candidates_query(include_tracts: bool = True) -> str:
    """
    Build the PostGIS candidates_query SQL.

    When `include_tracts=True`, performs a LEFT JOIN LATERAL point-in-polygon
    join against the spatially indexed `census_tracts_eligibility` table using
    `ST_Intersects(c.geom, tr.geom)` (LIMIT 1 prevents duplicate candidate rows
    if a coordinate lies on a shared tract boundary).
    """
    if include_tracts:
        tract_select = """,
    tr.tract_geoid,
    tr.is_j40_dac,
    tr.j40_basis,
    tr.is_30c_eligible,
    tr.section_30c_basis,
    tr.dataset_vintage"""
        tract_join = """
LEFT JOIN LATERAL (
    SELECT
        t_elig.tract_geoid,
        t_elig.is_j40_dac,
        t_elig.j40_basis,
        t_elig.is_30c_eligible,
        t_elig.section_30c_basis,
        t_elig.dataset_vintage
    FROM census_tracts_eligibility t_elig
    WHERE ST_Intersects(c.geom, t_elig.geom)
    LIMIT 1
) tr ON TRUE"""
    else:
        tract_select = """,
    NULL::text AS tract_geoid,
    NULL::boolean AS is_j40_dac,
    NULL::text AS j40_basis,
    NULL::boolean AS is_30c_eligible,
    NULL::text AS section_30c_basis,
    NULL::text AS dataset_vintage"""
        tract_join = ""

    return f"""
WITH input_poly AS (
    SELECT ST_SetSRID(ST_GeomFromGeoJSON(%s), 4326) AS geom
),
regional_candidates AS (
    SELECT fuel_stations.site_name, fuel_stations.geom AS geom
    FROM fuel_stations, input_poly
    WHERE ST_Intersects(fuel_stations.geom, input_poly.geom)
)
SELECT
    c.site_name,
    ST_X(c.geom) AS source_lon,
    ST_Y(c.geom) AS source_lat,
    e.station_name AS nearest_charger,
    ST_X(e.geom) AS target_lon,
    ST_Y(e.geom) AS target_lat,
    ST_Distance(c.geom::geography, e.geom::geography) / 1609.34 AS dist_miles,
    ST_Distance(c.geom::geography, t.geom::geography) / 1609.34 AS trans_dist_miles{tract_select}
FROM regional_candidates c
CROSS JOIN LATERAL (
    SELECT e_sub.station_name, e_sub.geom AS geom
    FROM ev_chargers e_sub
    ORDER BY c.geom <-> e_sub.geom
    LIMIT 1
) e
CROSS JOIN LATERAL (
    SELECT t_sub.geometry AS geom
    FROM transmission_lines t_sub
    ORDER BY c.geom <-> t_sub.geometry
    LIMIT 1
) t{tract_join};
"""


def build_custom_sites_query(
    include_tracts: bool = True,
    charger_columns: set[str] | None = None,
) -> str:
    """
    Build a read-only parameterized PostGIS CTE query for uploaded custom points.

    Uploaded coordinates are bound safely via `jsonb_to_recordset(%s::jsonb)` and
    capped via `LIMIT %s` to prevent SQL injection and respect the statement timeout.
    Reuses lateral spatial joins against `ev_chargers`, `transmission_lines`, and
    optionally `census_tracts_eligibility` without touching `fuel_stations`.
    """
    has_ports = (not charger_columns) or ("ports" in charger_columns)
    has_network = bool(charger_columns and "ev_network" in charger_columns)
    sub_ports_expr = (
        "e_sub.ports AS nearest_charger_ports"
        if has_ports
        else "NULL::integer AS nearest_charger_ports"
    )
    sub_network_expr = (
        "e_sub.ev_network AS nearest_charger_network"
        if has_network
        else "NULL::text AS nearest_charger_network"
    )

    if include_tracts:
        tract_select = """,
    tr.tract_geoid,
    tr.is_j40_dac,
    tr.j40_basis,
    tr.is_30c_eligible,
    tr.section_30c_basis,
    tr.dataset_vintage"""
        tract_join = """
LEFT JOIN LATERAL (
    SELECT
        t_elig.tract_geoid,
        t_elig.is_j40_dac,
        t_elig.j40_basis,
        t_elig.is_30c_eligible,
        t_elig.section_30c_basis,
        t_elig.dataset_vintage
    FROM census_tracts_eligibility t_elig
    WHERE ST_Intersects(c.geom, t_elig.geom)
    LIMIT 1
) tr ON TRUE"""
    else:
        tract_select = """,
    NULL::text AS tract_geoid,
    NULL::boolean AS is_j40_dac,
    NULL::text AS j40_basis,
    NULL::boolean AS is_30c_eligible,
    NULL::text AS section_30c_basis,
    NULL::text AS dataset_vintage"""
        tract_join = ""

    return f"""
WITH uploaded_points AS (
    SELECT
        p.site_name,
        ST_SetSRID(ST_MakePoint(p.lon, p.lat), 4326) AS geom
    FROM jsonb_to_recordset(%s::jsonb) AS p(
        site_name text,
        lat double precision,
        lon double precision
    )
    LIMIT %s
)
SELECT
    c.site_name,
    ST_X(c.geom) AS source_lon,
    ST_Y(c.geom) AS source_lat,
    e.station_name AS nearest_charger,
    e.nearest_charger_ports,
    e.nearest_charger_network,
    ST_X(e.geom) AS target_lon,
    ST_Y(e.geom) AS target_lat,
    ROUND((ST_Distance(c.geom::geography, e.geom::geography) / 1609.34)::numeric, 2)::double precision AS dist_miles,
    ROUND((ST_Distance(c.geom::geography, t.geom::geography) / 1609.34)::numeric, 2)::double precision AS trans_dist_miles{tract_select}
FROM uploaded_points c
CROSS JOIN LATERAL (
    SELECT e_sub.station_name, {sub_ports_expr}, {sub_network_expr}, e_sub.geom AS geom
    FROM ev_chargers e_sub
    ORDER BY c.geom <-> e_sub.geom
    LIMIT 1
) e
CROSS JOIN LATERAL (
    SELECT t_sub.geometry AS geom
    FROM transmission_lines t_sub
    ORDER BY c.geom <-> t_sub.geometry
    LIMIT 1
) t{tract_join};
"""


def normalize_tract_eligibility(
    df: pd.DataFrame,
    table_available: bool = True,
    metadata: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Normalize PostGIS tract-join columns into verified Justice40 DAC and IRS
    Section 30C eligibility attributes.

    Never falls back to any coordinate hash. If `table_available=False` or a
    row has NULL `tract_geoid` (empty PostGIS table or point outside tract
    boundaries), marks `tract_verified=False`, `is_j40_dac=False`, and
    `is_30c_eligible=False`, returning an explicit warning message.
    """
    result = df.copy()
    warnings_list: list[str] = []
    vintage_fallback = (metadata or {}).get("dataset_vintage", DEFAULT_VINTAGE)

    if result.empty:
        for col in (
            "tract_verified",
            "tract_geoid",
            "is_j40_dac",
            "j40_status",
            "j40_basis",
            "is_30c_eligible",
            "section_30c_status",
            "section_30c_basis",
            "qualification_basis",
            "dataset_vintage",
        ):
            if col not in result.columns:
                result[col] = pd.Series(dtype=object)
        return result, warnings_list

    if not table_available or "tract_geoid" not in result.columns:
        result["tract_verified"] = False
        result["tract_geoid"] = "Unverified"
        result["is_j40_dac"] = False
        result["j40_status"] = "Unverified (Tract Table Unavailable)"
        result["j40_basis"] = "Unverified — PostGIS census_tracts_eligibility table unavailable"
        result["is_30c_eligible"] = False
        result["section_30c_status"] = "Unverified (Credits Disabled)"
        result["section_30c_basis"] = (
            "Unverified — PostGIS census_tracts_eligibility table unavailable"
        )
        result["qualification_basis"] = (
            "Unverified — PostGIS census_tracts_eligibility table unavailable"
        )
        result["dataset_vintage"] = "Unavailable"
        warnings_list.append(
            "PostGIS table `census_tracts_eligibility` is unavailable. "
            "Justice40 DAC and IRS Section 30C eligibility are marked Unverified (no synthetic fallback)."
        )
        return result, warnings_list

    geoid_series = result["tract_geoid"]
    matched = geoid_series.notna() & (geoid_series.astype(str).str.strip() != "")
    unmatched_count = int((~matched).sum())

    result["tract_verified"] = matched.astype(bool)
    result["tract_geoid"] = geoid_series.where(matched, "Unverified").astype(str)

    raw_j40 = (
        result["is_j40_dac"]
        if "is_j40_dac" in result.columns
        else pd.Series(False, index=result.index)
    )
    raw_30c = (
        result["is_30c_eligible"]
        if "is_30c_eligible" in result.columns
        else pd.Series(False, index=result.index)
    )

    result["is_j40_dac"] = (matched & raw_j40.fillna(False).astype(bool)).astype(bool)
    result["is_30c_eligible"] = (matched & raw_30c.fillna(False).astype(bool)).astype(bool)

    raw_j40_basis = (
        result["j40_basis"]
        if "j40_basis" in result.columns
        else pd.Series("Not Designated (CEJST v1.0)", index=result.index)
    )
    raw_30c_basis = (
        result["section_30c_basis"]
        if "section_30c_basis" in result.columns
        else pd.Series("Ineligible (Urban, Non-LIC)", index=result.index)
    )
    raw_vintage = (
        result["dataset_vintage"]
        if "dataset_vintage" in result.columns
        else pd.Series(vintage_fallback, index=result.index)
    )

    result["j40_basis"] = raw_j40_basis.where(
        matched, "Unverified — outside PostGIS census-tract coverage"
    ).fillna("Not Designated (CEJST v1.0)")
    result["section_30c_basis"] = raw_30c_basis.where(
        matched, "Unverified — outside PostGIS census-tract coverage"
    ).fillna("Ineligible (Urban, Non-LIC)")
    result["dataset_vintage"] = raw_vintage.where(matched, vintage_fallback).fillna(
        vintage_fallback
    )

    verified_j40_status = pd.Series("Yes (Verified CEJST v1.0 DAC)", index=result.index).where(
        result["is_j40_dac"], "No (Not CEJST DAC)"
    )
    result["j40_status"] = verified_j40_status.where(
        result["tract_verified"], "Unverified (Outside Tract Coverage)"
    )

    verified_30c_status = pd.Series("Eligible (Verified IRS 30C Tract)", index=result.index).where(
        result["is_30c_eligible"], "Ineligible (Non-30C Tract)"
    )
    result["section_30c_status"] = verified_30c_status.where(
        result["tract_verified"], "Unverified (Credits Disabled)"
    )

    combined_basis = (
        "J40: "
        + result["j40_basis"].astype(str)
        + " | 30C: "
        + result["section_30c_basis"].astype(str)
    )
    result["qualification_basis"] = combined_basis.where(
        result["tract_verified"], "Unverified — outside PostGIS census-tract coverage"
    )

    if unmatched_count == len(result):
        warnings_list.append(
            "No candidate sites matched PostGIS `census_tracts_eligibility` polygons "
            "(table may be empty or missing coverage for this region). "
            "All sites are marked Unverified with no synthetic fallback."
        )
    elif unmatched_count > 0:
        warnings_list.append(
            f"{unmatched_count} candidate site(s) fall outside verified PostGIS census-tract coverage "
            "and are marked Unverified."
        )

    return result, warnings_list
