-- Supabase / PostGIS schema for traceable federal county cost indices & state commercial rates
-- Populated by scripts/refresh_federal_benchmarks.py --push-postgis

CREATE TABLE IF NOT EXISTS public.county_cost_indices (
    county_fips CHAR(5) PRIMARY KEY,
    state_abbr CHAR(2) NOT NULL,
    county_name TEXT NOT NULL,
    resolution_level TEXT NOT NULL,
    qcew_period TEXT NOT NULL,
    electrical_avg_weekly_wage DOUBLE PRECISION,
    national_avg_weekly_wage DOUBLE PRECISION,
    electrical_wage_ratio DOUBLE PRECISION,
    electrical_establishments INTEGER,
    electrical_employment INTEGER,
    dod_acf DOUBLE PRECISION,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_county_cost_indices_state
    ON public.county_cost_indices (state_abbr);

CREATE TABLE IF NOT EXISTS public.state_commercial_rates (
    state_abbr CHAR(2) PRIMARY KEY,
    state_name TEXT NOT NULL,
    period TEXT NOT NULL,
    price_cents_kwh DOUBLE PRECISION NOT NULL,
    price_usd_kwh DOUBLE PRECISION NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS public.federal_index_metadata (
    metadata_key TEXT PRIMARY KEY,
    payload JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Enable Row Level Security (read-only public access matching existing Supabase RLS pattern)
ALTER TABLE public.county_cost_indices ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.state_commercial_rates ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.federal_index_metadata ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_policies
        WHERE schemaname = 'public' AND tablename = 'county_cost_indices' AND policyname = 'Public read county_cost_indices'
    ) THEN
        CREATE POLICY "Public read county_cost_indices"
            ON public.county_cost_indices FOR SELECT USING (true);
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM pg_policies
        WHERE schemaname = 'public' AND tablename = 'state_commercial_rates' AND policyname = 'Public read state_commercial_rates'
    ) THEN
        CREATE POLICY "Public read state_commercial_rates"
            ON public.state_commercial_rates FOR SELECT USING (true);
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM pg_policies
        WHERE schemaname = 'public' AND tablename = 'federal_index_metadata' AND policyname = 'Public read federal_index_metadata'
    ) THEN
        CREATE POLICY "Public read federal_index_metadata"
            ON public.federal_index_metadata FOR SELECT USING (true);
    END IF;
END $$;
