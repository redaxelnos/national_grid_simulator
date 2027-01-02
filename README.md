# Nationwide EV Grid Command & Kinetic Reach Simulator

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)

**Author:** Alexander Morrison, MPP

## Overview

An interactive **Streamlit + PyDeck + Folium + PostGIS** 3D geospatial simulator evaluating EV DC Fast-Charging (DCFC) infrastructure deficits, candidate brownfield gas-station retrofits, and high-voltage transmission corridor stress across all **14 Lower-48 U.S. EIA-930 Balancing Authorities / ISOs** (PJM, MISO, CAISO, ERCOT, SPP, NYISO, ISO-NE, BPA, NWMT / NorthWestern Energy, APS, Southern Company, Duke Energy, FPL, and TVA).

### Key Capabilities
- **Dual Spatial Scoping:** Lock instantly onto any of the 14 regional ISO/Balancing Authority footprints or draw a custom polygon/rectangle seam anywhere in the contiguous United States using Folium Draw.
- **Live EIA-930 Grid Load Integration:** Queries hourly regional electricity demand vs. forecast from the U.S. Energy Information Administration (EIA) v2 API, with a visible fallback status badge whenever `EIA_API_KEY` is absent or the API falls back to the `85.0%` default estimate.
- **Dynamic PostGIS Spatial Queries:** Executes dynamic spatial queries against `fuel_stations`, `ev_chargers`, and high-voltage `transmission_lines` to compute nearest DCFC hub distances, transmission corridor proximity, and Justice40 Disadvantaged Community (DAC) overlays.
- **3D Kinetic Reach, Telemetry & CAPEX Dossier:** Switches between **Spatial Distance (Grid Deficit)** and **Live Transmission Corridor Stress (EIA-930 + PostGIS)** with selectable CARTO basemap styles (Voyager, Positron, Dark Matter), extruded PyDeck 3D pillars, kinetic deficit arcs, and an interactive site due diligence and CAPEX calculator.

## Live Demo

> **Status:** `pending_deployment` (see [`portfolio-metadata.json`](portfolio-metadata.json)). A verified public deployment URL has not yet been linked. Deploy directly via [Streamlit Community Cloud](https://streamlit.io/cloud) using `national_grid_simulator.py` as the entrypoint and configuring the required secrets below. Once a public deployment URL is confirmed live, update `homepage_url` and `live_demo_status` in `portfolio-metadata.json`, link it here, and merge to `main` (which automatically runs [`.github/workflows/sync-metadata.yml`](.github/workflows/sync-metadata.yml) using a short-lived GitHub App token via `vars.METADATA_SYNC_APP_ID` / `secrets.METADATA_SYNC_APP_PRIVATE_KEY` or `vars.DATA_REFRESH_APP_ID` / `secrets.DATA_REFRESH_APP_PRIVATE_KEY` with `Administration: write`, optional fallback `secrets.METADATA_SYNC_TOKEN`, or `--dry-run` with a warning annotation on `push` if credentials are not configured); you can also trigger a live sync manually via `workflow_dispatch` or verify locally with `python scripts/sync_github_metadata.py --dry-run` (or `--check-homepage`).

## Repository Contents

| Path | Description |
| --- | --- |
| `national_grid_simulator.py` | Main Streamlit application, ISO footprint resolver, EIA-930 API client, PostGIS spatial queries, Folium boundary drawer, PyDeck 3D engine, and CAPEX dossier. |
| `requirements.txt` | Pinned Python 3.11 package dependencies (including `numpy`). |
| `.streamlit/config.toml` | Streamlit server limits (`maxMessageSize = 25` MB) and shared dark theme tokens. |
| `.streamlit/secrets.toml.example` | Template documenting required and optional secrets (`DATABASE_URL`, `EIA_API_KEY`, `NREL_API_KEY`, `TILE_PROXY_URL`). |
| `scripts/refresh_data.py` | Automated upstream endpoint verification script updating `data_manifest.json`. |
| `data_manifest.json` | Freshness manifest recording verified upstream API/source status and timestamps. |
| `portfolio-metadata.json` | Standardized GitHub repository metadata manifest (`description`, `topics`, `homepage_url`, `entrypoint`, `live_demo_status`). |
| `scripts/validate_readme_and_metadata.py` | Zero-dependency CI validator checking README structure and `portfolio-metadata.json`. |
| `scripts/sync_github_metadata.py` | Script syncing `portfolio-metadata.json` to GitHub repository settings (automated via `sync-metadata.yml` or invoked manually). |
| `.github/workflows/` | CI linting/import verification (`ci.yml`), docs/metadata validation (`docs-check.yml`), automated metadata sync on `main` pushes touching metadata or sync files (falling back to `--dry-run` if App credentials are absent) and manual `workflow_dispatch` via a short-lived GitHub App token (`sync-metadata.yml`), and weekly/manual data refresh (`data-refresh.yml`). |
| `tests/` | Automated unit tests (`pytest`). |
| `LICENSE` | MIT License. |

## Local Setup & Running

### Prerequisites
- Python 3.11+
- PostgreSQL / Supabase PostGIS database hosting `fuel_stations`, `ev_chargers`, and `transmission_lines` spatial tables.
- Optional: U.S. EIA Open Data v2 API key (`EIA_API_KEY`) for live regional grid load telemetry and optional tile proxy URL (`TILE_PROXY_URL`) for custom Folium basemaps.

### Installation
```bash
git clone https://github.com/redaxelnos/national_grid_simulator.git
cd national_grid_simulator
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Environment Variables & Secrets
Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and fill in your credentials (never commit `.streamlit/secrets.toml` with real keys):

```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```

Supported keys in `.streamlit/secrets.toml` (or matching environment variables):

| Secret Key | Required | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | Required for PostGIS queries | PostgreSQL / Supabase PostGIS connection URI hosting `fuel_stations`, `ev_chargers`, and `transmission_lines`. If missing or unreachable, the app renders a plain-language setup banner with a Retry action. |
| `EIA_API_KEY` | Recommended | Queries live hourly regional demand/forecast from the EIA-930 v2 API. If missing or unreachable, the app displays a visible fallback badge and uses the `85.0%` baseline estimate. |
| `NREL_API_KEY` | Optional | Reserved for live NREL Alternative Fuel Stations API lookups when extending offline/live charger feeds. |
| `TILE_PROXY_URL` | Optional | Custom `http(s)` tile proxy URL template (supporting `{style}` for `voyager`, `light_all`, `dark_all`) or built-in Folium tile provider name (e.g., `OpenStreetMap`). When unset, keyless public CARTO raster tiles are used. |

### Run the Application
```bash
streamlit run national_grid_simulator.py
```

### Run Automated Tests
```bash
pytest
```

## Data Sources & Freshness

| Dataset | Source | Type / Endpoint | Refresh Cadence |
| --- | --- | --- | --- |
| Hourly Regional Grid Demand & Forecast (`EIA-930`) | U.S. EIA Open Data v2 | Live REST API (`https://api.eia.gov/v2/electricity/rto/region-data/data/`) | Hourly (`ttl=3600` seconds via `@st.cache_data`) |
| Nationwide Fuel Stations, EV Chargers & Transmission Lines | PostgreSQL / PostGIS | Live PostGIS database (`DATABASE_URL`) | Queried live per selected ISO or drawn polygon |
| Interactive Raster Basemaps | CARTO Basemaps | Live Raster Tiles (`https://basemaps.cartocdn.com/rastertiles/`) | Live tile streaming |

### Automated & Manual Refresh

- **Automated Endpoint Verification:** Runs weekly (and manually via `workflow_dispatch`) in `.github/workflows/data-refresh.yml`, recording source status, timestamps, and verified counts in [`data_manifest.json`](data_manifest.json).
- **EIA-930 Telemetry:** Refreshes automatically every 60 minutes (`ttl=3600`); press **C** in Streamlit or restart the server to force an immediate refresh.
- **PostGIS Spatial Tables:** Reload or upsert updated NREL EV charger, HIFLD transmission line, or fuel station geometries into the backing PostGIS database (`DATABASE_URL`), then run `ANALYZE` on spatial indexes (`GIST`).

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
