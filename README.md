# Nationwide EV Grid Command & Kinetic Reach Simulator

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)

**Author:** Alexander Morrison, MPP

## Overview

An interactive **Streamlit + PyDeck + Folium + PostGIS** 3D geospatial simulator evaluating EV DC Fast-Charging (DCFC) infrastructure deficits, candidate brownfield gas-station retrofits, and high-voltage transmission corridor stress across all 14 Lower-48 EIA-930 balancing authority regions (PJM, MISO, CAISO, ERCOT, SPP, NYISO, ISO-NE, BPA, NWMT, APS, Southern Company, Duke Energy, FPL, and TVA).

### Key Capabilities
- **National ISO & Custom Boundary Selection:** Instant regional scope across 14 U.S. balancing authorities or custom polygon/rectangle drawing on an interactive Folium basemap.
- **Live EIA-930 Grid Load Integration:** Queries hourly regional electricity demand vs. forecast from the U.S. Energy Information Administration (EIA) v2 API, with a visible fallback status badge whenever `EIA_API_KEY` is absent or the API falls back to the `85.0%` default estimate.
- **Dynamic PostGIS Spatial Queries:** Computes nearest DCFC hub distances, nearest high-voltage transmission line proximity, and Justice40 Disadvantaged Community overlays.
- **3D Kinetic Reach & CAPEX Dossier:** Extruded PyDeck 3D pillars, kinetic deficit arcs, and an interactive site due diligence and CAPEX calculator.

## Live Demo

Deploy directly via [Streamlit Community Cloud](https://streamlit.io/cloud) using `national_grid_simulator.py` as the entrypoint and configuring the required secrets below. Once a production deployment URL is verified, set it as the repository's GitHub `homepageUrl`.

## Repository Contents

| Path | Description |
| --- | --- |
| `national_grid_simulator.py` | Main Streamlit application, EIA-930 loader, PostGIS spatial queries, Folium boundary drawer, PyDeck 3D engine, and CAPEX dossier. |
| `requirements.txt` | Pinned Python package dependencies (including `numpy`). |
| `.streamlit/config.toml` | Streamlit server limits and shared dark theme tokens. |
| `.streamlit/secrets.toml.example` | Template documenting required and optional secrets (`DATABASE_URL`, `EIA_API_KEY`, `NREL_API_KEY`, `CARTO_API_KEY`). |
| `scripts/refresh_data.py` | Automated upstream endpoint verification script updating `data_manifest.json`. |
| `data_manifest.json` | Freshness manifest recording verified upstream API/source status and timestamps. |
| `.github/workflows/` | CI linting/import verification (`ci.yml`) and weekly/manual data refresh (`data-refresh.yml`). |
| `tests/` | Automated unit tests (`pytest`). |

## Local Setup & Running

### Prerequisites
- Python 3.11+
- PostgreSQL / Supabase PostGIS database hosting `fuel_stations`, `ev_chargers`, and `transmission_lines` spatial tables.
- Optional: U.S. EIA Open Data v2 API key (`EIA_API_KEY`) for live regional grid load telemetry.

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
| `CARTO_API_KEY` | Optional | Custom CARTO basemap tile key (`voyager`, `positron`, `darkmatter`) for the Folium boundary selector. |

### Run the Application
```bash
streamlit run national_grid_simulator.py
```

### Run Automated Tests
```bash
pytest
```

## Data Sources & Freshness

| Source | Type | Upstream Endpoint / Store |
| --- | --- | --- |
| U.S. EIA-930 Hourly Grid Monitor | Live REST API | `https://api.eia.gov/v2/electricity/rto/region-data/data/` |
| CARTO Basemaps | Live Raster Tiles | `https://basemaps.cartocdn.com/rastertiles/` |
| Nationwide Infrastructure & Transmission Lines | Live PostGIS Database | Configured via `DATABASE_URL` |

Automated endpoint verification runs weekly (and manually via `workflow_dispatch`) in `.github/workflows/data-refresh.yml`, recording source status, timestamps, and verified counts in [`data_manifest.json`](data_manifest.json).

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
