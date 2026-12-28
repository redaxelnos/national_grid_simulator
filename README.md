# Nationwide EV Grid Command & Kinetic Reach Simulator

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python](https://img.shields.io/badge/Python-3.11-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)

## Overview

A nationwide 3D geospatial Streamlit, Folium, and PyDeck command terminal for evaluating EV DC Fast-Charging (DCFC) coverage gaps, candidate brownfield gas station retrofits, and live regional transmission corridor stress across all 14 Lower-48 U.S. EIA-930 Balancing Authorities (PJM, MISO, CAISO, ERCOT, SPP, NYISO, ISO-NE, BPA, NWMT, APS, SOCO, DUK, FPL, and TVA).

Key capabilities include:
- **Regional ISO Scope & Custom Boundary Drawing:** Instantly focus on any of 14 balancing authority footprints or draw custom polygons/rectangles on an interactive Folium map.
- **Live EIA-930 Grid Load Integration:** Fetches hourly actual vs. forecast demand ratios from the U.S. Energy Information Administration (EIA) API v2.
- **PostGIS Spatial Engine:** Queries high-voltage transmission corridors, gas stations, and active EV charging hubs dynamically from Supabase PostGIS.
- **Justice40 & Equity Filtering:** Isolates candidate sites in Disadvantaged Communities (DACs) to prioritize federal clean energy funding.

## Live Demo

Deploy directly via [Streamlit Community Cloud](https://streamlit.io/cloud) using `national_grid_simulator.py` as the entrypoint and configuring the required secrets below. Once a production deployment URL is verified, set it as the repository's GitHub `homepageUrl`.

## Local Setup

```bash
git clone https://github.com/redaxelnos/national_grid_simulator.git
cd national_grid_simulator
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# Edit .streamlit/secrets.toml with your own credentials
streamlit run national_grid_simulator.py
```

## Environment Variables & Secrets

Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` (never commit `.streamlit/secrets.toml`):

| Secret Key | Required | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | Required | PostgreSQL / Supabase PostGIS connection URI hosting nationwide transmission and station tables. |
| `CARTO_API_KEY` | Recommended | Authenticates CARTO raster basemap tiles (`voyager`, `positron`, `darkmatter`). |
| `EIA_API_KEY` | Required for live grid load | Authenticates U.S. EIA API v2 (`electricity/rto/region-data/data/`) hourly balancing-authority load telemetry. |

## Data Sources & Freshness

| Source | Type | Upstream Endpoint / Store |
| --- | --- | --- |
| U.S. EIA-930 Hourly Grid Monitor | Live REST API | `https://api.eia.gov/v2/electricity/rto/region-data/data/` |
| CARTO Basemaps | Live Raster Tiles | `https://basemaps.cartocdn.com/rastertiles/` |
| Nationwide Infrastructure & Transmission Lines | Live PostGIS Database | Configured via `DATABASE_URL` |

Automated endpoint verification runs weekly (and manually via `workflow_dispatch`) in `.github/workflows/data-refresh.yml`, recording source status, timestamps, and verified counts in [`data_manifest.json`](data_manifest.json).

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
