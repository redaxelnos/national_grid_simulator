#!/usr/bin/env python3
"""
Refresh national CEJST v1.0 (Justice40 DAC) and IRS Section 30C census-tract
boundaries in PostGIS (`census_tracts_eligibility`).

Note: This ETL script is run in GitHub Actions / batch refresh jobs (where
geopandas is installed in CI) and loads verified geometries directly into
PostGIS so the Streamlit runtime (`requirements.txt`) does not need GeoPandas.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

try:
    import geopandas as gpd
except ImportError:  # pragma: no cover - geopandas is only installed in ETL jobs
    gpd = None  # type: ignore[assignment]
import pandas as pd
import psycopg2
import requests
from psycopg2.extras import execute_values
from shapely.geometry import MultiPolygon, Polygon

CENSUS_2020_US_TRACTS_URL = (
    "https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_us_tract_500k.zip"
)
CENSUS_2020_STATE_TRACTS_URL_TMPL = (
    "https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_{state}_tract_500k.zip"
)
CENSUS_2020_2010_REL_NATL_URL = (
    "https://www2.census.gov/geo/docs/maps-data/data/rel2020/tract/tab20_tract20_tract10_natl.txt"
)
CENSUS_2020_2010_REL_STATE_URL_TMPL = "https://www2.census.gov/geo/docs/maps-data/data/rel2020/tract/tab20_tract20_tract10_st{state}.txt"
CEJST_V1_FEATURE_URL = (
    "https://services.arcgis.com/P3ePLMYs2RVChkJx/arcgis/rest/services/"
    "usa_november_2022/FeatureServer/0/query"
)
ANL_30C_BASE_URL = (
    "https://services3.arcgis.com/iG55tqjCD4FDcr5N/arcgis/rest/services/"
    "30C_Portal_April_Update/FeatureServer"
)

CEJST_VINTAGE = "CEJST v1.0 (Nov 2022)"
IRS_30C_VINTAGE = "IRS Notice 2024-20 / ANL 30C Portal (2020 Tracts)"
CENSUS_VINTAGE = "US Census TIGER/Line 2020 Cartographic Boundaries (500k)"
DATASET_VINTAGE = f"{CEJST_VINTAGE} | {IRS_30C_VINTAGE}"

CEJST_BURDEN_FIELDS = {
    "N_CLT": "Climate Change",
    "N_ENY": "Energy",
    "N_TRN": "Transportation",
    "N_HSG": "Housing",
    "N_PLN": "Legacy Pollution",
    "N_WTR": "Water & Wastewater",
    "N_HLTH": "Health",
    "N_WKFC": "Workforce Development",
}

REQUIRED_COLUMNS = [
    "tract_geoid",
    "cejst_geoid10",
    "state_fips",
    "county_fips",
    "tract_name",
    "is_j40_dac",
    "j40_basis",
    "is_30c_eligible",
    "section_30c_basis",
    "cejst_vintage",
    "irs_30c_vintage",
    "dataset_vintage",
    "geometry",
]


STATE_FIPS_PATTERN = re.compile(r"[0-9]{2}", re.ASCII)
COUNTY_FIPS_PATTERN = re.compile(r"[0-9]{5}", re.ASCII)
FIPS_PREFIX_PATTERN = re.compile(r"[0-9]{2}|[0-9]{5}", re.ASCII)


def validate_state_fips(states: list[str] | None) -> list[str] | None:
    """Validate that every state FIPS code is strictly 2 ASCII digits."""
    if states is None:
        return None
    validated: list[str] = []
    for code in states:
        if not isinstance(code, str) or not STATE_FIPS_PATTERN.fullmatch(code):
            raise ValueError(
                f"Invalid state FIPS code {code!r}: expected exactly 2 ASCII digits (e.g. '42')."
            )
        validated.append(code)
    return validated


def validate_county_fips(counties: list[str] | None) -> list[str] | None:
    """Validate that every county FIPS code is strictly 5 ASCII digits."""
    if counties is None:
        return None
    validated: list[str] = []
    for code in counties:
        if not isinstance(code, str) or not COUNTY_FIPS_PATTERN.fullmatch(code):
            raise ValueError(
                f"Invalid county FIPS code {code!r}: expected exactly 5 ASCII digits (e.g. '42003')."
            )
        validated.append(code)
    return validated


def validate_fips_prefixes(prefixes: list[str] | None) -> list[str] | None:
    """Validate that every ArcGIS LIKE prefix is a 2-digit state or 5-digit county FIPS code."""
    if prefixes is None:
        return None
    validated: list[str] = []
    for prefix in prefixes:
        if not isinstance(prefix, str) or not FIPS_PREFIX_PATTERN.fullmatch(prefix):
            raise ValueError(
                f"Invalid FIPS prefix {prefix!r}: expected a 2-digit state or 5-digit county FIPS code."
            )
        validated.append(prefix)
    return validated


def query_arcgis_all(url: str, where: str, out_fields: str, timeout: int = 45) -> list[dict]:
    """Fetch all rows from an ArcGIS FeatureServer query endpoint using pagination."""
    all_rows: list[dict] = []
    offset = 0
    page_size = 2000
    session = requests.Session()
    while True:
        params = {
            "where": where,
            "outFields": out_fields,
            "returnGeometry": "false",
            "f": "json",
            "resultOffset": offset,
            "resultRecordCount": page_size,
        }
        resp = session.get(url, params=params, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        if "error" in payload:
            raise RuntimeError(f"ArcGIS query error from {url}: {payload['error']}")
        features = payload.get("features", [])
        if not features:
            break
        all_rows.extend(f["attributes"] for f in features)
        if len(features) < page_size and not payload.get("exceededTransferLimit"):
            break
        offset += len(features)
    return all_rows


def _to_multipolygon(geom):
    if isinstance(geom, Polygon):
        return MultiPolygon([geom])
    return geom


def fetch_census_tracts(
    states: list[str] | None = None, counties: list[str] | None = None
) -> gpd.GeoDataFrame:
    """Download 2020 Census Tract polygons (state-scoped if states provided, else national)."""
    states = validate_state_fips(states)
    counties = validate_county_fips(counties)
    if gpd is None:
        raise ImportError("geopandas is required to run fetch_census_tracts")
    urls = (
        [CENSUS_2020_STATE_TRACTS_URL_TMPL.format(state=s) for s in states]
        if states
        else [CENSUS_2020_US_TRACTS_URL]
    )
    frames = []
    for url in urls:
        resp = requests.get(url, timeout=120)
        resp.raise_for_status()
        with tempfile.TemporaryDirectory() as tmpdir:
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                zf.extractall(tmpdir)
            shp = next(Path(tmpdir).glob("*.shp"))
            frames.append(gpd.read_file(shp))

    gdf = pd.concat(frames, ignore_index=True)
    gdf = gpd.GeoDataFrame(gdf, geometry="geometry", crs=frames[0].crs)
    gdf = gdf.set_crs("EPSG:4326") if gdf.crs is None else gdf.to_crs("EPSG:4326")

    gdf["tract_geoid"] = gdf["GEOID"].astype(str).str.zfill(11)
    gdf["state_fips"] = gdf["tract_geoid"].str.slice(0, 2)
    gdf["county_fips"] = gdf["tract_geoid"].str.slice(0, 5)
    gdf["tract_name"] = gdf["NAMELSAD"].astype(str)

    if counties:
        county_set = set(counties)
        gdf = gdf[gdf["county_fips"].isin(county_set)].copy()

    gdf["geometry"] = gdf.geometry.make_valid().apply(_to_multipolygon)
    return gdf[["tract_geoid", "state_fips", "county_fips", "tract_name", "geometry"]].reset_index(
        drop=True
    )


def fetch_crosswalk(
    states: list[str] | None = None, counties: list[str] | None = None
) -> pd.DataFrame:
    """Fetch official 2020-to-2010 Census Tract relationship file and pick primary 2010 tract."""
    states = validate_state_fips(states)
    counties = validate_county_fips(counties)
    urls = (
        [CENSUS_2020_2010_REL_STATE_URL_TMPL.format(state=s) for s in states]
        if states
        else [CENSUS_2020_2010_REL_NATL_URL]
    )
    frames = []
    for url in urls:
        resp = requests.get(url, timeout=120)
        resp.raise_for_status()
        frames.append(
            pd.read_csv(
                io.StringIO(resp.text),
                sep="|",
                dtype={"GEOID_TRACT_20": str, "GEOID_TRACT_10": str},
                usecols=["GEOID_TRACT_20", "GEOID_TRACT_10", "AREALAND_PART"],
            )
        )
    df = pd.concat(frames, ignore_index=True)
    df["GEOID_TRACT_20"] = df["GEOID_TRACT_20"].str.zfill(11)
    df["GEOID_TRACT_10"] = df["GEOID_TRACT_10"].str.zfill(11)
    if counties:
        county_set = set(counties)
        df = df[df["GEOID_TRACT_20"].str.slice(0, 5).isin(county_set)].copy()
    df["AREALAND_PART"] = pd.to_numeric(df["AREALAND_PART"], errors="coerce").fillna(0)
    primary = (
        df.sort_values(["GEOID_TRACT_20", "AREALAND_PART"], ascending=[True, False])
        .drop_duplicates(subset=["GEOID_TRACT_20"], keep="first")
        .rename(columns={"GEOID_TRACT_20": "tract_geoid", "GEOID_TRACT_10": "cejst_geoid10"})
    )
    return primary[["tract_geoid", "cejst_geoid10"]].reset_index(drop=True)


def _format_cejst_basis(row: dict) -> str:
    if int(row.get("SN_C") or 0) != 1:
        return "Not Designated (CEJST v1.0)"
    categories = [
        label for field, label in CEJST_BURDEN_FIELDS.items() if int(row.get(field) or 0) == 1
    ]
    tribal = str(row.get("SN_T") or "").strip() in ("1", "True", "true")
    adjacent = int(row.get("ADJ_ET") or 0) == 1
    parts = list(categories)
    if tribal:
        parts.append("Tribal Overlap")
    if adjacent and not parts:
        parts.append("Adjacent Tract Criterion")
    return f"CEJST v1.0 DAC ({', '.join(parts)})" if parts else "CEJST v1.0 DAC"


def _build_prefix_where(field: str, prefixes: list[str] | None) -> str:
    if not prefixes:
        return "1=1"
    validated = validate_fips_prefixes(prefixes)
    return " OR ".join(f"{field} LIKE '{p}%'" for p in validated)


def fetch_cejst_attributes(prefixes: list[str] | None = None) -> pd.DataFrame:
    where = _build_prefix_where("GEOID10", prefixes)
    out_fields = ",".join(["GEOID10", "SN_C", "SN_T", "ADJ_ET", *CEJST_BURDEN_FIELDS.keys()])
    rows = query_arcgis_all(CEJST_V1_FEATURE_URL, where=where, out_fields=out_fields)
    records = [
        {
            "cejst_geoid10": str(r.get("GEOID10", "")).zfill(11),
            "is_j40_dac": int(r.get("SN_C") or 0) == 1,
            "j40_basis": _format_cejst_basis(r),
        }
        for r in rows
    ]
    return pd.DataFrame(records).drop_duplicates(subset=["cejst_geoid10"])


def fetch_irs_30c_attributes(prefixes: list[str] | None = None) -> pd.DataFrame:
    where = _build_prefix_where("tract", prefixes)
    nmtc_rows = query_arcgis_all(
        f"{ANL_30C_BASE_URL}/1/query", where=where, out_fields="tract,nmtc,nonurb"
    )
    nonurb_rows = query_arcgis_all(
        f"{ANL_30C_BASE_URL}/2/query", where=where, out_fields="tract,nmtc,nonurb"
    )
    by_tract: dict[str, dict[str, bool]] = {}
    for row in nmtc_rows + nonurb_rows:
        geoid = str(row.get("tract", "")).zfill(11)
        entry = by_tract.setdefault(geoid, {"nmtc": False, "nonurb": False})
        if int(row.get("nmtc") or 0) == 1:
            entry["nmtc"] = True
        if int(row.get("nonurb") or 0) == 1:
            entry["nonurb"] = True

    records = []
    for geoid, flags in by_tract.items():
        nmtc, nonurb = flags["nmtc"], flags["nonurb"]
        if nmtc and nonurb:
            basis = "Low-Income Community (NMTC) & Non-Urban Area"
        elif nmtc:
            basis = "Low-Income Community (NMTC)"
        elif nonurb:
            basis = "Non-Urban Area"
        else:
            basis = "Ineligible (Urban, Non-LIC)"
        records.append(
            {
                "tract_geoid": geoid,
                "is_30c_eligible": bool(nmtc or nonurb),
                "section_30c_basis": basis,
            }
        )
    return pd.DataFrame(records)


def validate_tracts(gdf: gpd.GeoDataFrame, min_rows: int = 1) -> dict:
    missing = [c for c in REQUIRED_COLUMNS if c not in gdf.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if len(gdf) < min_rows:
        raise ValueError(f"Expected at least {min_rows} tracts, got {len(gdf)}")
    if gdf.crs is None or gdf.crs.to_epsg() != 4326:
        raise ValueError(f"Expected EPSG:4326 CRS, got {gdf.crs}")
    if gdf["tract_geoid"].isna().any() or gdf["tract_geoid"].duplicated().any():
        raise ValueError("tract_geoid contains nulls or duplicates")
    if gdf.geometry.isna().any() or gdf.geometry.is_empty.any():
        raise ValueError("Dataset contains null or empty geometries")
    invalid = int((~gdf.geometry.is_valid).sum())
    if invalid > 0:
        raise ValueError(f"Dataset contains {invalid} invalid geometries")

    j40_count = int(gdf["is_j40_dac"].sum())
    c30_count = int(gdf["is_30c_eligible"].sum())
    if j40_count == 0 or c30_count == 0:
        raise ValueError(f"Unexpected zero counts: j40={j40_count}, 30c={c30_count}")

    return {
        "total_tracts": len(gdf),
        "j40_dac_tracts": j40_count,
        "section_30c_eligible_tracts": c30_count,
        "both_j40_and_30c_tracts": int((gdf["is_j40_dac"] & gdf["is_30c_eligible"]).sum()),
    }


def build_tracts_dataframe(
    states: list[str] | None = None,
    counties: list[str] | None = None,
    min_rows: int = 1,
) -> tuple[gpd.GeoDataFrame, dict]:
    states = validate_state_fips(states)
    counties = validate_county_fips(counties)
    prefixes = counties if counties else states
    tracts_gdf = fetch_census_tracts(states=states, counties=counties)
    crosswalk_df = fetch_crosswalk(states=states, counties=counties)
    cejst_df = fetch_cejst_attributes(prefixes=prefixes)
    irs_30c_df = fetch_irs_30c_attributes(prefixes=prefixes)

    merged = tracts_gdf.merge(crosswalk_df, on="tract_geoid", how="left")
    merged = merged.merge(cejst_df, on="cejst_geoid10", how="left")
    merged = merged.merge(irs_30c_df, on="tract_geoid", how="left")

    merged["cejst_geoid10"] = merged["cejst_geoid10"].fillna(merged["tract_geoid"])
    merged["is_j40_dac"] = merged["is_j40_dac"].fillna(False).astype(bool)
    merged["j40_basis"] = merged["j40_basis"].fillna("Not Designated (CEJST v1.0)")
    merged["is_30c_eligible"] = merged["is_30c_eligible"].fillna(False).astype(bool)
    merged["section_30c_basis"] = merged["section_30c_basis"].fillna("Ineligible (Urban, Non-LIC)")
    merged["cejst_vintage"] = CEJST_VINTAGE
    merged["irs_30c_vintage"] = IRS_30C_VINTAGE
    merged["dataset_vintage"] = DATASET_VINTAGE
    merged = merged[REQUIRED_COLUMNS].sort_values("tract_geoid").reset_index(drop=True)

    counts = validate_tracts(merged, min_rows=min_rows)
    metadata = {
        "dataset_vintage": DATASET_VINTAGE,
        "cejst_vintage": CEJST_VINTAGE,
        "irs_30c_vintage": IRS_30C_VINTAGE,
        "census_vintage": CENSUS_VINTAGE,
        "scope": {"states": states or "ALL", "counties": counties or "ALL"},
        "refreshed_at_utc": datetime.now(timezone.utc).isoformat(),
        "sources": {
            "census_tracts": CENSUS_2020_US_TRACTS_URL,
            "census_crosswalk": CENSUS_2020_2010_REL_NATL_URL,
            "cejst": CEJST_V1_FEATURE_URL,
            "irs_30c": ANL_30C_BASE_URL,
        },
        "counts": counts,
    }
    return merged, metadata


def upsert_to_postgis(gdf: gpd.GeoDataFrame, database_url: str, ddl_path: Path) -> int:
    """Create/ensure PostGIS table and upsert verified census-tract rows in batches."""
    ddl_sql = ddl_path.read_text(encoding="utf-8")
    upsert_sql = """
    INSERT INTO census_tracts_eligibility (
        tract_geoid, cejst_geoid10, state_fips, county_fips, tract_name,
        is_j40_dac, j40_basis, is_30c_eligible, section_30c_basis,
        cejst_vintage, irs_30c_vintage, dataset_vintage, updated_at, geom
    )
    VALUES %s
    ON CONFLICT (tract_geoid) DO UPDATE SET
        cejst_geoid10 = EXCLUDED.cejst_geoid10,
        state_fips = EXCLUDED.state_fips,
        county_fips = EXCLUDED.county_fips,
        tract_name = EXCLUDED.tract_name,
        is_j40_dac = EXCLUDED.is_j40_dac,
        j40_basis = EXCLUDED.j40_basis,
        is_30c_eligible = EXCLUDED.is_30c_eligible,
        section_30c_basis = EXCLUDED.section_30c_basis,
        cejst_vintage = EXCLUDED.cejst_vintage,
        irs_30c_vintage = EXCLUDED.irs_30c_vintage,
        dataset_vintage = EXCLUDED.dataset_vintage,
        updated_at = NOW(),
        geom = EXCLUDED.geom;
    """
    template = (
        "(%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW(), "
        "ST_Multi(ST_SetSRID(ST_GeomFromText(%s), 4326)))"
    )
    rows = [
        (
            r.tract_geoid,
            r.cejst_geoid10,
            r.state_fips,
            r.county_fips,
            r.tract_name,
            bool(r.is_j40_dac),
            r.j40_basis,
            bool(r.is_30c_eligible),
            r.section_30c_basis,
            r.cejst_vintage,
            r.irs_30c_vintage,
            r.dataset_vintage,
            r.geometry.wkt,
        )
        for r in gdf.itertuples(index=False)
    ]

    conn = psycopg2.connect(database_url)
    try:
        with conn.cursor() as cur:
            cur.execute(ddl_sql)
            execute_values(cur, upsert_sql, rows, template=template, page_size=500)
        conn.commit()
    finally:
        conn.close()
    return len(rows)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Refresh national PostGIS census-tract eligibility table."
    )
    parser.add_argument(
        "--states", nargs="*", default=None, help="Optional 2-digit state FIPS filter (e.g. 42 06)."
    )
    parser.add_argument(
        "--counties",
        nargs="*",
        default=None,
        help="Optional 5-digit county FIPS filter (e.g. 42003).",
    )
    parser.add_argument(
        "--min-rows", type=int, default=1, help="Minimum expected validated tract rows."
    )
    parser.add_argument(
        "--metadata-out",
        type=Path,
        default=repo_root / "data" / "census_tracts_metadata.json",
        help="Path to write vintage metadata JSON.",
    )
    parser.add_argument(
        "--ddl-path",
        type=Path,
        default=repo_root / "sql" / "census_tracts_eligibility.sql",
        help="Path to PostGIS table DDL SQL.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch and validate tracts and write metadata to a temp file without touching PostGIS.",
    )
    args = parser.parse_args()

    try:
        validated_states = validate_state_fips(args.states)
        validated_counties = validate_county_fips(args.counties)
    except ValueError as exc:
        parser.error(str(exc))

    gdf, metadata = build_tracts_dataframe(
        states=validated_states, counties=validated_counties, min_rows=args.min_rows
    )

    if args.dry_run:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_meta = Path(tmpdir) / "census_tracts_metadata.json"
            tmp_meta.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            print(f"[DRY RUN] Validated {len(gdf)} tracts for PostGIS load.")
            print(json.dumps(metadata, indent=2))
        return

    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL environment variable is required when not using --dry-run")

    upserted = upsert_to_postgis(gdf, database_url=database_url, ddl_path=args.ddl_path)
    args.metadata_out.parent.mkdir(parents=True, exist_ok=True)
    args.metadata_out.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(
        f"Upserted {upserted} verified census tracts into PostGIS and updated {args.metadata_out}."
    )


if __name__ == "__main__":
    main()
