-- Spatially indexed national census-tract eligibility table for PostGIS
-- Combines official CEJST v1.0 (Justice40 DAC) and IRS Section 30C (Notice 2024-20)
-- 2020 Census Tract boundaries in EPSG:4326.

CREATE EXTENSION IF NOT EXISTS postgis;

CREATE TABLE IF NOT EXISTS census_tracts_eligibility (
    tract_geoid VARCHAR(11) PRIMARY KEY,
    cejst_geoid10 VARCHAR(11) NOT NULL,
    state_fips VARCHAR(2) NOT NULL,
    county_fips VARCHAR(5) NOT NULL,
    tract_name TEXT,
    is_j40_dac BOOLEAN NOT NULL DEFAULT FALSE,
    j40_basis TEXT NOT NULL,
    is_30c_eligible BOOLEAN NOT NULL DEFAULT FALSE,
    section_30c_basis TEXT NOT NULL,
    cejst_vintage TEXT NOT NULL,
    irs_30c_vintage TEXT NOT NULL,
    dataset_vintage TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    geom GEOMETRY(MultiPolygon, 4326) NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_census_tracts_eligibility_geom
    ON census_tracts_eligibility USING GIST (geom);

CREATE INDEX IF NOT EXISTS idx_census_tracts_eligibility_state_fips
    ON census_tracts_eligibility (state_fips);

CREATE INDEX IF NOT EXISTS idx_census_tracts_eligibility_j40
    ON census_tracts_eligibility (is_j40_dac)
    WHERE is_j40_dac = TRUE;

CREATE INDEX IF NOT EXISTS idx_census_tracts_eligibility_30c
    ON census_tracts_eligibility (is_30c_eligible)
    WHERE is_30c_eligible = TRUE;
