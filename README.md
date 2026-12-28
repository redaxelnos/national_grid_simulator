# Nationwide EV Grid Command & Kinetic Reach Simulator

**Author:** Alexander Morrison, MPP

## Overview

An interactive **Streamlit + Folium + PyDeck + PostGIS** national EV infrastructure and grid-stress simulator covering all **14 Lower-48 U.S. EIA-930 Balancing Authorities / ISOs** (PJM, MISO, CAISO, ERCOT, SPP, NYISO, ISO-NE, BPA, NorthWestern Energy, APS, Southern Company, Duke Energy, FPL, and TVA).

### Key Capabilities
- **Dual Spatial Scoping:** Lock instantly onto any of the 14 regional ISO/Balancing Authority footprints or draw a custom polygon/rectangle seam anywhere in the contiguous United States using Folium Draw.
- **Live PostGIS Spatial Engine:** Executes dynamic, uncapped spatial queries against `fuel_stations`, active EV DCFC hubs, and high-voltage `transmission_lines` to compute exact nearest-charger distances and transmission proximity.
- **Real-Time EIA-930 Grid Load Integration:** Queries the U.S. Energy Information Administration (EIA) v2 hourly region-data API to calculate live actual-vs-forecast demand load ratios for the governing balancing authority.
- **3D PyDeck Telemetry & Basemap Controls:** Switches between **Spatial Distance (Grid Deficit)** and **Live Transmission Corridor Stress (EIA-930 + PostGIS)** with selectable CARTO basemap styles (Voyager, Positron, Dark Matter) and Justice40 Disadvantaged Community (DAC) filtering.

## Live Demo

> A verified public deployment URL has not yet been linked. Once deployed (e.g., on Streamlit Community Cloud), add the active URL to both this section and the GitHub repository's `Website` (`homepageUrl`) field.

## Repository Contents

| Path | Description |
| --- | --- |
| `national_grid_simulator.py` | Main Streamlit application, ISO footprint resolver, Folium drawing map, EIA-930 API client, PostGIS spatial queries, and PyDeck 3D renderer. |
| `requirements.txt` | Pinned Python 3.11 dependencies (including `numpy`). |
| `.streamlit/config.toml` | Streamlit server configuration (`maxMessageSize = 500` MB for large spatial payloads). |
| `.streamlit/secrets.toml.example` | Template listing required Streamlit secrets (`DATABASE_URL`, `CARTO_API_KEY`, `EIA_API_KEY`). |
| `LICENSE` | MIT License. |

## Local Setup & Running

### Prerequisites
- Python 3.11+
- PostgreSQL/PostGIS database (`DATABASE_URL`) populated with `fuel_stations`, EV charger, and `transmission_lines` spatial tables.
- EIA Open Data v2 API key (`EIA_API_KEY`) and CARTO Basemaps key (`CARTO_API_KEY`).

### Installation
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Configure Secrets
Copy the template and populate your credentials (never commit `.streamlit/secrets.toml`):
```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```

Required keys in `.streamlit/secrets.toml`:

| Key | Purpose |
| --- | --- |
| `DATABASE_URL` | PostgreSQL/PostGIS connection URI for spatial queries across `fuel_stations`, EV chargers, and `transmission_lines`. |
| `CARTO_API_KEY` | CARTO Basemaps API key for Voyager, Positron, and Dark Matter raster tile layers. |
| `EIA_API_KEY` | U.S. EIA Open Data v2 API key for live hourly EIA-930 regional electricity demand (`D`) and forecast (`DF`) telemetry. |

### Run the Application
```bash
streamlit run national_grid_simulator.py
```

## Data Sources & Manual Refresh

| Dataset | Source | Refresh Cadence / Last-Known Update |
| --- | --- | --- |
| Hourly Regional Grid Demand & Forecast (`EIA-930`) | U.S. EIA API v2 (`api.eia.gov/v2/electricity/rto/region-data/data/`) | Live hourly API query (`ttl=3600` seconds via `@st.cache_data`) |
| National Fuel Stations, EV Chargers & Transmission Lines | PostgreSQL / PostGIS (`DATABASE_URL`) | Queried live per selected ISO or drawn polygon (app last updated **2026-10-09**) |
| Interactive Raster Basemaps | CARTO Basemaps API (`basemaps.cartocdn.com`) | Live tile streaming |

### Manual Refresh Steps
1. **EIA-930 Telemetry:** Refreshes automatically every 60 minutes (`ttl=3600`); press **C** in Streamlit or restart the server to force an immediate refresh.
2. **PostGIS Spatial Tables:** Reload or upsert updated NREL EV charger, HIFLD transmission line, or fuel station geometries into the backing PostGIS database (`DATABASE_URL`), then run `ANALYZE` on spatial indexes (`GIST`).
3. **Automated Refresh:** Scheduled GitHub Actions ETL workflows for backing PostGIS tables are tracked as a separate follow-up task.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
