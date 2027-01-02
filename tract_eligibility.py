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
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_METADATA_PATH = Path("data/census_tracts_metadata.json")
DEFAULT_VINTAGE = "CEJST v1.0 (Nov 2022) | IRS Notice 2024-20 / ANL 30C Portal (2020 Tracts)"
CATCHMENT_RADIUS_5MI_METERS = 8046.72
CATCHMENT_RADIUS_10MI_METERS = 16093.44


def load_tract_metadata(metadata_path: str | Path = DEFAULT_METADATA_PATH) -> dict[str, Any]:
    """Load recorded vintage metadata JSON if present."""
    path = Path(metadata_path)
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            return {}
    return {"dataset_vintage": DEFAULT_VINTAGE}


def _build_tract_sql_clauses(include_tracts: bool) -> tuple[str, str]:
    """Build the SELECT and LEFT JOIN LATERAL clauses for census_tracts_eligibility."""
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
        return tract_select, tract_join

    tract_select = """,
    NULL::text AS tract_geoid,
    NULL::boolean AS is_j40_dac,
    NULL::text AS j40_basis,
    NULL::boolean AS is_30c_eligible,
    NULL::text AS section_30c_basis,
    NULL::text AS dataset_vintage"""
    return tract_select, ""


def _charger_column_flags(charger_columns: set[str] | None) -> tuple[bool, bool]:
    """Return ``(has_ports, has_network)`` flags for optional ``ev_chargers`` columns."""
    has_ports = (not charger_columns) or ("ports" in charger_columns)
    has_network = bool(charger_columns and "ev_network" in charger_columns)
    return has_ports, has_network


def _build_optional_charger_expressions(
    charger_columns: set[str] | None,
) -> tuple[str, str]:
    """Build SQL SELECT expressions for optional nearest-charger ports and network columns."""
    has_ports, has_network = _charger_column_flags(charger_columns)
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
    return sub_ports_expr, sub_network_expr


def normalize_selected_networks(selected_networks: Sequence[str] | None) -> tuple[str, ...]:
    """Normalize selected EV network names into a deduplicated tuple of stripped strings."""
    if not selected_networks:
        return ()
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in selected_networks:
        text = str(item or "").strip()
        if not text:
            continue
        key = text.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(text)
    return tuple(cleaned)


def build_charger_filter_clauses(
    charger_columns: set[str] | None,
    *,
    selected_networks: Sequence[str] | None = None,
    min_ports: int = 0,
    alias: str = "e_sub",
) -> tuple[str, tuple[Any, ...]]:
    """Build parameterized SQL predicates and bound values for competing charger filters.

    Safely skips predicates whose backing column is absent from ``ev_chargers``
    so missing ``ev_network`` or ``ports`` columns never raise SQL errors.
    """
    has_ports, has_network = _charger_column_flags(charger_columns)
    networks = normalize_selected_networks(selected_networks)
    safe_min_ports = max(0, int(min_ports or 0))

    clauses: list[str] = []
    params: list[Any] = []
    if networks and has_network:
        clauses.append(
            f"LOWER(COALESCE(NULLIF(BTRIM({alias}.ev_network), ''), 'Unspecified Network')) = ANY(%s)"
        )
        params.append([n.lower() for n in networks])
    if safe_min_ports > 0 and has_ports:
        clauses.append(f"COALESCE({alias}.ports, 0) >= %s")
        params.append(safe_min_ports)

    return " AND ".join(clauses), tuple(params)


def build_catchment_lateral_join(
    charger_columns: set[str] | None = None,
    *,
    selected_networks: Sequence[str] | None = None,
    min_ports: int = 0,
) -> str:
    """Build a single-pass LEFT JOIN LATERAL computing 5-mile and 10-mile catchment KPIs."""
    has_ports, has_network = _charger_column_flags(charger_columns)
    filter_sql, _ = build_charger_filter_clauses(
        charger_columns,
        selected_networks=selected_networks,
        min_ports=min_ports,
        alias="e_sub",
    )
    filter_and = f"\n        AND {filter_sql}" if filter_sql else ""

    ports_5mi_expr = (
        f"COALESCE(SUM(CASE WHEN ST_DWithin(c.geom::geography, e_sub.geom::geography, "
        f"{CATCHMENT_RADIUS_5MI_METERS}) THEN COALESCE(e_sub.ports, 0) ELSE 0 END), 0)::integer"
        if has_ports
        else "NULL::integer"
    )
    ports_10mi_expr = (
        "COALESCE(SUM(COALESCE(e_sub.ports, 0)), 0)::integer" if has_ports else "NULL::integer"
    )
    top_net_5mi_expr = (
        "MODE() WITHIN GROUP (ORDER BY COALESCE(NULLIF(BTRIM(e_sub.ev_network), ''), "
        f"'Unspecified Network')) FILTER (WHERE ST_DWithin(c.geom::geography, "
        f"e_sub.geom::geography, {CATCHMENT_RADIUS_5MI_METERS}))"
        if has_network
        else "NULL::text"
    )
    top_net_10mi_expr = (
        "MODE() WITHIN GROUP (ORDER BY COALESCE(NULLIF(BTRIM(e_sub.ev_network), ''), "
        "'Unspecified Network'))"
        if has_network
        else "NULL::text"
    )

    return f"""LEFT JOIN LATERAL (
    SELECT
        COUNT(*) FILTER (
            WHERE ST_DWithin(c.geom::geography, e_sub.geom::geography, {CATCHMENT_RADIUS_5MI_METERS})
        )::integer AS hubs_5mi,
        {ports_5mi_expr} AS ports_5mi,
        {top_net_5mi_expr} AS top_network_5mi,
        COUNT(*)::integer AS hubs_10mi,
        {ports_10mi_expr} AS ports_10mi,
        {top_net_10mi_expr} AS top_network_10mi
    FROM ev_chargers e_sub
    WHERE ST_DWithin(c.geom::geography, e_sub.geom::geography, {CATCHMENT_RADIUS_10MI_METERS}){filter_and}
) catch ON TRUE"""


def _build_nearest_lateral_joins(
    charger_select_exprs: tuple[str, ...] = (),
    *,
    charger_columns: set[str] | None = None,
    selected_networks: Sequence[str] | None = None,
    min_ports: int = 0,
    include_catchment: bool = True,
) -> str:
    """Build shared LATERAL clauses for nearest charger, catchment KPIs, and transmission line."""
    charger_cols = ", ".join(("e_sub.station_name", *charger_select_exprs, "e_sub.geom AS geom"))
    filter_sql, _ = build_charger_filter_clauses(
        charger_columns,
        selected_networks=selected_networks,
        min_ports=min_ports,
        alias="e_sub",
    )
    where_clause = f"\n    WHERE {filter_sql}" if filter_sql else ""
    catchment_join = (
        "\n"
        + build_catchment_lateral_join(
            charger_columns=charger_columns,
            selected_networks=selected_networks,
            min_ports=min_ports,
        )
        if include_catchment
        else ""
    )
    return f"""LEFT JOIN LATERAL (
    SELECT {charger_cols}
    FROM ev_chargers e_sub{where_clause}
    ORDER BY c.geom <-> e_sub.geom
    LIMIT 1
) e ON TRUE{catchment_join}
CROSS JOIN LATERAL (
    SELECT t_sub.geometry AS geom
    FROM transmission_lines t_sub
    ORDER BY c.geom <-> t_sub.geometry
    LIMIT 1
) t"""


def build_candidates_query(
    include_tracts: bool = True,
    charger_columns: set[str] | None = None,
    selected_networks: Sequence[str] | None = None,
    min_ports: int = 0,
) -> str:
    """
    Build the PostGIS candidates_query SQL.

    When `include_tracts=True`, performs a LEFT JOIN LATERAL point-in-polygon
    join against the spatially indexed `census_tracts_eligibility` table using
    `ST_Intersects(c.geom, tr.geom)` (LIMIT 1 prevents duplicate candidate rows
    if a coordinate lies on a shared tract boundary).
    """
    sub_ports_expr, sub_network_expr = _build_optional_charger_expressions(charger_columns)
    tract_select, tract_join = _build_tract_sql_clauses(include_tracts)
    lateral_joins = _build_nearest_lateral_joins(
        (sub_ports_expr, sub_network_expr),
        charger_columns=charger_columns,
        selected_networks=selected_networks,
        min_ports=min_ports,
        include_catchment=True,
    )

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
    e.nearest_charger_ports,
    e.nearest_charger_network,
    ST_X(e.geom) AS target_lon,
    ST_Y(e.geom) AS target_lat,
    ST_Distance(c.geom::geography, e.geom::geography) / 1609.34 AS dist_miles,
    ST_Distance(c.geom::geography, t.geom::geography) / 1609.34 AS trans_dist_miles,
    COALESCE(catch.hubs_5mi, 0) AS hubs_5mi,
    catch.ports_5mi,
    catch.top_network_5mi,
    COALESCE(catch.hubs_10mi, 0) AS hubs_10mi,
    catch.ports_10mi,
    catch.top_network_10mi{tract_select}
FROM regional_candidates c
{lateral_joins}{tract_join};
"""


def build_candidates_query_params(
    polygon_geojson: str,
    *,
    candidate_limit: int | None = None,
    charger_columns: set[str] | None = None,
    selected_networks: Sequence[str] | None = None,
    min_ports: int = 0,
) -> tuple[Any, ...]:
    """Return ordered psycopg2 parameters matching ``build_candidates_query``."""
    _, filter_params = build_charger_filter_clauses(
        charger_columns,
        selected_networks=selected_networks,
        min_ports=min_ports,
    )
    params: list[Any] = [polygon_geojson, *filter_params, *filter_params]
    if candidate_limit is not None:
        params.append(candidate_limit)
    return tuple(params)


def build_custom_sites_query(
    include_tracts: bool = True,
    charger_columns: set[str] | None = None,
    selected_networks: Sequence[str] | None = None,
    min_ports: int = 0,
) -> str:
    """
    Build a read-only parameterized PostGIS CTE query for uploaded custom points.

    Uploaded coordinates are bound safely via `jsonb_to_recordset(%s::jsonb)` and
    capped via `LIMIT %s` to prevent SQL injection and respect the statement timeout.
    Reuses lateral spatial joins against `ev_chargers`, `transmission_lines`, and
    optionally `census_tracts_eligibility` without touching `fuel_stations`.
    """
    sub_ports_expr, sub_network_expr = _build_optional_charger_expressions(charger_columns)
    tract_select, tract_join = _build_tract_sql_clauses(include_tracts)
    lateral_joins = _build_nearest_lateral_joins(
        (sub_ports_expr, sub_network_expr),
        charger_columns=charger_columns,
        selected_networks=selected_networks,
        min_ports=min_ports,
        include_catchment=True,
    )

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
    ROUND((ST_Distance(c.geom::geography, t.geom::geography) / 1609.34)::numeric, 2)::double precision AS trans_dist_miles,
    COALESCE(catch.hubs_5mi, 0) AS hubs_5mi,
    catch.ports_5mi,
    catch.top_network_5mi,
    COALESCE(catch.hubs_10mi, 0) AS hubs_10mi,
    catch.ports_10mi,
    catch.top_network_10mi{tract_select}
FROM uploaded_points c
{lateral_joins}{tract_join};
"""


def build_custom_sites_query_params(
    points_json: str,
    candidate_limit: int,
    *,
    charger_columns: set[str] | None = None,
    selected_networks: Sequence[str] | None = None,
    min_ports: int = 0,
) -> tuple[Any, ...]:
    """Return ordered psycopg2 parameters matching ``build_custom_sites_query``."""
    _, filter_params = build_charger_filter_clauses(
        charger_columns,
        selected_networks=selected_networks,
        min_ports=min_ports,
    )
    return (points_json, candidate_limit, *filter_params, *filter_params)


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
