"""Automated tests for verified PostGIS census-tract joins in National Grid Simulator."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from tract_eligibility import (
    DEFAULT_VINTAGE,
    build_candidates_query,
    load_tract_metadata,
    normalize_tract_eligibility,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_no_synthetic_latitude_hash_in_national_simulator() -> None:
    """Ensure the fabricated latitude-modulo hash has been removed."""
    source = (REPO_ROOT / "national_grid_simulator.py").read_text(encoding="utf-8")
    assert "7654321" not in source
    assert "% 100) < 40" not in source
    assert "Priority Funding Eligible" not in source


def test_runtime_requirements_do_not_add_geopandas() -> None:
    """Preserve existing runtime dependencies by keeping spatial joins in PostGIS."""
    reqs = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "geopandas" not in reqs
    assert "psycopg2-binary" in reqs


def test_postgis_ddl_has_gist_spatial_index_and_required_columns() -> None:
    """Verify PostGIS DDL defines census_tracts_eligibility with GIST index."""
    ddl = (REPO_ROOT / "sql" / "census_tracts_eligibility.sql").read_text(encoding="utf-8")
    assert "CREATE TABLE IF NOT EXISTS census_tracts_eligibility" in ddl
    assert "USING GIST (geom)" in ddl
    for col in (
        "tract_geoid",
        "is_j40_dac",
        "j40_basis",
        "is_30c_eligible",
        "section_30c_basis",
        "dataset_vintage",
    ):
        assert col in ddl


def test_candidates_query_joins_postgis_tracts_table() -> None:
    """candidates_query performs a LEFT JOIN LATERAL ST_Intersects against census_tracts_eligibility."""
    query = build_candidates_query(include_tracts=True)
    assert "LEFT JOIN LATERAL" in query
    assert "FROM census_tracts_eligibility" in query
    assert "ST_Intersects(c.geom, t_elig.geom)" in query
    assert "tr.tract_geoid" in query
    assert "tr.is_j40_dac" in query
    assert "tr.is_30c_eligible" in query
    assert "tr.dataset_vintage" in query

    fallback_query = build_candidates_query(include_tracts=False)
    assert "FROM census_tracts_eligibility" not in fallback_query
    assert "NULL::text AS tract_geoid" in fallback_query


def test_multi_iso_verified_tract_results_and_j40_filter() -> None:
    """
    Verify known eligible and ineligible tracts across multiple ISO regions
    (PJM, CAISO, ERCOT, MISO) preserve exact CEJST v1.0 and IRS 30C separation.
    """
    metadata = load_tract_metadata(REPO_ROOT / "data" / "census_tracts_metadata.json")
    assert "CEJST v1.0" in metadata["dataset_vintage"]

    # Ground-truth rows matching official CEJST v1.0 & ANL IRS 30C tracts across 4 ISOs
    postgis_rows = pd.DataFrame(
        [
            # PJM (Pittsburgh, PA) — both J40 & 30C
            {
                "site_name": "PJM Pittsburgh DAC+30C",
                "source_lon": -79.983571,
                "source_lat": 40.436848,
                "tract_geoid": "42003010302",
                "is_j40_dac": True,
                "j40_basis": "CEJST v1.0 DAC (Workforce Development)",
                "is_30c_eligible": True,
                "section_30c_basis": "Low-Income Community (NMTC)",
                "dataset_vintage": DEFAULT_VINTAGE,
            },
            # CAISO (Los Angeles, CA) — both J40 & 30C
            {
                "site_name": "CAISO Los Angeles DAC+30C",
                "source_lon": -118.081,
                "source_lat": 33.998,
                "tract_geoid": "06037500500",
                "is_j40_dac": True,
                "j40_basis": "CEJST v1.0 DAC (Legacy Pollution, Housing)",
                "is_30c_eligible": True,
                "section_30c_basis": "Low-Income Community (NMTC)",
                "dataset_vintage": DEFAULT_VINTAGE,
            },
            # CAISO (Los Angeles, CA) — neither
            {
                "site_name": "CAISO Los Angeles Non-Eligible",
                "source_lon": -118.145,
                "source_lat": 34.032,
                "tract_geoid": "06037482702",
                "is_j40_dac": False,
                "j40_basis": "Not Designated (CEJST v1.0)",
                "is_30c_eligible": False,
                "section_30c_basis": "Ineligible (Urban, Non-LIC)",
                "dataset_vintage": DEFAULT_VINTAGE,
            },
            # ERCOT (Houston, TX) — J40-only (not 30C)
            {
                "site_name": "ERCOT Houston J40-Only",
                "source_lon": -95.512,
                "source_lat": 29.961,
                "tract_geoid": "48201550700",
                "is_j40_dac": True,
                "j40_basis": "CEJST v1.0 DAC (Climate Change)",
                "is_30c_eligible": False,
                "section_30c_basis": "Ineligible (Urban, Non-LIC)",
                "dataset_vintage": DEFAULT_VINTAGE,
            },
            # MISO (Chicago, IL) — 30C-only (not J40)
            {
                "site_name": "MISO Chicago 30C-Only",
                "source_lon": -87.665,
                "source_lat": 41.832,
                "tract_geoid": "17031590600",
                "is_j40_dac": False,
                "j40_basis": "Not Designated (CEJST v1.0)",
                "is_30c_eligible": True,
                "section_30c_basis": "Low-Income Community (NMTC)",
                "dataset_vintage": DEFAULT_VINTAGE,
            },
        ]
    )

    normalized, warnings = normalize_tract_eligibility(
        postgis_rows, table_available=True, metadata=metadata
    )
    assert warnings == []
    assert normalized["tract_verified"].all()

    # J40 filter isolates exactly the 3 verified CEJST DAC sites
    j40_filtered = normalized[normalized["is_j40_dac"] == True]  # noqa: E712
    assert list(j40_filtered["tract_geoid"]) == ["42003010302", "06037500500", "48201550700"]

    # IRS 30C eligibility is independent of Justice40 DAC status
    c30_filtered = normalized[normalized["is_30c_eligible"] == True]  # noqa: E712
    assert list(c30_filtered["tract_geoid"]) == ["42003010302", "06037500500", "17031590600"]

    # Derived status and qualification basis labels match all 4 J40/30C combinations
    assert list(normalized["j40_status"]) == [
        "Yes (Verified CEJST v1.0 DAC)",
        "Yes (Verified CEJST v1.0 DAC)",
        "No (Not CEJST DAC)",
        "Yes (Verified CEJST v1.0 DAC)",
        "No (Not CEJST DAC)",
    ]
    assert list(normalized["section_30c_status"]) == [
        "Eligible (Verified IRS 30C Tract)",
        "Eligible (Verified IRS 30C Tract)",
        "Ineligible (Non-30C Tract)",
        "Ineligible (Non-30C Tract)",
        "Eligible (Verified IRS 30C Tract)",
    ]
    assert list(normalized["qualification_basis"]) == [
        "J40: CEJST v1.0 DAC (Workforce Development) | 30C: Low-Income Community (NMTC)",
        "J40: CEJST v1.0 DAC (Legacy Pollution, Housing) | 30C: Low-Income Community (NMTC)",
        "J40: Not Designated (CEJST v1.0) | 30C: Ineligible (Urban, Non-LIC)",
        "J40: CEJST v1.0 DAC (Climate Change) | 30C: Ineligible (Urban, Non-LIC)",
        "J40: Not Designated (CEJST v1.0) | 30C: Low-Income Community (NMTC)",
    ]


def test_empty_postgis_tract_table_surfaces_unverified_warning() -> None:
    """Querying an empty PostGIS tract table (all NULL joins) emits a warning and forces flags False."""
    empty_join_rows = pd.DataFrame(
        [
            {
                "site_name": "PJM Candidate A",
                "source_lon": -79.983571,
                "source_lat": 40.436848,
                "tract_geoid": None,
                "is_j40_dac": None,
                "j40_basis": None,
                "is_30c_eligible": None,
                "section_30c_basis": None,
                "dataset_vintage": None,
            },
            {
                "site_name": "ERCOT Candidate B",
                "source_lon": -95.512,
                "source_lat": 29.961,
                "tract_geoid": None,
                "is_j40_dac": None,
                "j40_basis": None,
                "is_30c_eligible": None,
                "section_30c_basis": None,
                "dataset_vintage": None,
            },
        ]
    )

    normalized, warnings = normalize_tract_eligibility(empty_join_rows, table_available=True)
    assert len(warnings) == 1
    assert "Unverified" in warnings[0]
    assert (~normalized["tract_verified"]).all()
    assert (~normalized["is_j40_dac"]).all()
    assert (~normalized["is_30c_eligible"]).all()
    assert (normalized["tract_geoid"] == "Unverified").all()
    assert (normalized["j40_status"] == "Unverified (Outside Tract Coverage)").all()
    assert (normalized["section_30c_status"] == "Unverified (Credits Disabled)").all()
    assert (
        normalized["qualification_basis"] == "Unverified — outside PostGIS census-tract coverage"
    ).all()


def test_missing_postgis_tract_table_surfaces_unverified_warning() -> None:
    """Missing census_tracts_eligibility table never falls back to a coordinate hash."""
    fallback_rows = pd.DataFrame(
        [
            {
                "site_name": "Site Without Tract Table",
                "source_lon": -79.983571,
                "source_lat": 40.436848,
            }
        ]
    )

    normalized, warnings = normalize_tract_eligibility(fallback_rows, table_available=False)
    assert len(warnings) == 1
    assert "census_tracts_eligibility" in warnings[0]
    assert bool(normalized.iloc[0]["tract_verified"]) is False
    assert bool(normalized.iloc[0]["is_j40_dac"]) is False
    assert bool(normalized.iloc[0]["is_30c_eligible"]) is False
    assert normalized.iloc[0]["tract_geoid"] == "Unverified"
    assert normalized.iloc[0]["j40_status"] == "Unverified (Tract Table Unavailable)"
    assert normalized.iloc[0]["section_30c_status"] == "Unverified (Credits Disabled)"
    assert (
        normalized.iloc[0]["qualification_basis"]
        == "Unverified — PostGIS census_tracts_eligibility table unavailable"
    )


def test_partial_coverage_label_columns_and_warning() -> None:
    """Partial PostGIS tract coverage preserves verified labels and marks unmatched rows Unverified."""
    mixed_rows = pd.DataFrame(
        [
            {
                "site_name": "Verified DAC+30C",
                "tract_geoid": "42003010302",
                "is_j40_dac": True,
                "j40_basis": "CEJST v1.0 DAC (Workforce Development)",
                "is_30c_eligible": True,
                "section_30c_basis": "Low-Income Community (NMTC)",
                "dataset_vintage": DEFAULT_VINTAGE,
            },
            {
                "site_name": "Unmatched Null Tract",
                "tract_geoid": None,
                "is_j40_dac": True,
                "j40_basis": "Should Be Masked",
                "is_30c_eligible": True,
                "section_30c_basis": "Should Be Masked",
                "dataset_vintage": None,
            },
            {
                "site_name": "Verified Neither",
                "tract_geoid": "06037482702",
                "is_j40_dac": False,
                "j40_basis": "Not Designated (CEJST v1.0)",
                "is_30c_eligible": False,
                "section_30c_basis": "Ineligible (Urban, Non-LIC)",
                "dataset_vintage": DEFAULT_VINTAGE,
            },
            {
                "site_name": "Unmatched Whitespace Tract",
                "tract_geoid": "   ",
                "is_j40_dac": False,
                "j40_basis": None,
                "is_30c_eligible": False,
                "section_30c_basis": None,
                "dataset_vintage": None,
            },
        ]
    )

    normalized, warnings = normalize_tract_eligibility(mixed_rows, table_available=True)
    assert len(warnings) == 1
    assert "2 candidate site(s)" in warnings[0]
    assert list(normalized["tract_verified"]) == [True, False, True, False]
    assert list(normalized["j40_status"]) == [
        "Yes (Verified CEJST v1.0 DAC)",
        "Unverified (Outside Tract Coverage)",
        "No (Not CEJST DAC)",
        "Unverified (Outside Tract Coverage)",
    ]
    assert list(normalized["section_30c_status"]) == [
        "Eligible (Verified IRS 30C Tract)",
        "Unverified (Credits Disabled)",
        "Ineligible (Non-30C Tract)",
        "Unverified (Credits Disabled)",
    ]
    assert list(normalized["qualification_basis"]) == [
        "J40: CEJST v1.0 DAC (Workforce Development) | 30C: Low-Income Community (NMTC)",
        "Unverified — outside PostGIS census-tract coverage",
        "J40: Not Designated (CEJST v1.0) | 30C: Ineligible (Urban, Non-LIC)",
        "Unverified — outside PostGIS census-tract coverage",
    ]


def test_non_contiguous_index_and_non_string_basis_alignment() -> None:
    """Filtered DataFrames with non-contiguous indexes and non-string basis values align cleanly."""
    base_df = pd.DataFrame(
        [
            {
                "site_name": "Dropped Row 0",
                "tract_geoid": "00000000000",
                "is_j40_dac": False,
                "j40_basis": "Unused",
                "is_30c_eligible": False,
                "section_30c_basis": "Unused",
            },
            {
                "site_name": "Row 10 Verified Numeric Basis",
                "tract_geoid": "42003010302",
                "is_j40_dac": True,
                "j40_basis": 101,
                "is_30c_eligible": False,
                "section_30c_basis": 202,
            },
            {
                "site_name": "Row 42 Unverified",
                "tract_geoid": None,
                "is_j40_dac": None,
                "j40_basis": None,
                "is_30c_eligible": None,
                "section_30c_basis": None,
            },
            {
                "site_name": "Row 99 Verified 30C Only",
                "tract_geoid": "17031590600",
                "is_j40_dac": False,
                "j40_basis": "Not Designated (CEJST v1.0)",
                "is_30c_eligible": True,
                "section_30c_basis": "Low-Income Community (NMTC)",
            },
        ],
        index=[0, 10, 42, 99],
    )
    filtered = base_df.loc[[10, 42, 99]]

    normalized, warnings = normalize_tract_eligibility(filtered, table_available=True)
    assert list(normalized.index) == [10, 42, 99]
    assert len(warnings) == 1
    assert "1 candidate site(s)" in warnings[0]
    assert normalized.loc[10, "j40_status"] == "Yes (Verified CEJST v1.0 DAC)"
    assert normalized.loc[10, "section_30c_status"] == "Ineligible (Non-30C Tract)"
    assert normalized.loc[10, "qualification_basis"] == "J40: 101 | 30C: 202"
    assert normalized.loc[42, "j40_status"] == "Unverified (Outside Tract Coverage)"
    assert normalized.loc[42, "section_30c_status"] == "Unverified (Credits Disabled)"
    assert (
        normalized.loc[42, "qualification_basis"]
        == "Unverified — outside PostGIS census-tract coverage"
    )
    assert normalized.loc[99, "j40_status"] == "No (Not CEJST DAC)"
    assert normalized.loc[99, "section_30c_status"] == "Eligible (Verified IRS 30C Tract)"
    assert (
        normalized.loc[99, "qualification_basis"]
        == "J40: Not Designated (CEJST v1.0) | 30C: Low-Income Community (NMTC)"
    )
