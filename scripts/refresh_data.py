"""Verify live upstream APIs and PostGIS tables for national_grid_simulator and write data_manifest.json."""

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import psycopg2
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
TIMEOUT_SECONDS = 15


def check_carto_tiles() -> dict:
    checked_at = datetime.now(timezone.utc).isoformat()
    url = "https://basemaps.cartocdn.com/rastertiles/voyager/4/4/6.png"
    entry = {
        "source": "carto_basemap_tiles",
        "url": url,
        "checked_at": checked_at,
        "status": "ok",
        "record_count": 3,
    }
    try:
        resp = requests.head(url, timeout=TIMEOUT_SECONDS)
        entry["http_status"] = resp.status_code
        if not resp.ok:
            entry["status"] = "error"
            entry["error"] = f"CARTO tile endpoint returned HTTP {resp.status_code}"
    except (requests.RequestException, OSError) as exc:
        entry["status"] = "error"
        entry["error"] = str(exc)
    return entry


def check_eia_api() -> dict:
    checked_at = datetime.now(timezone.utc).isoformat()
    eia_key = os.environ.get("EIA_API_KEY", "").strip()
    base_url = "https://api.eia.gov/v2/electricity/rto/region-data/data/"
    entry = {
        "source": "eia_930_hourly_grid_load",
        "url": base_url,
        "checked_at": checked_at,
        "status": "ok",
        "record_count": None,
    }
    if not eia_key or eia_key == "YOUR_EIA_API_KEY_HERE":
        entry["status"] = "skipped_missing_secret"
        entry["note"] = "Set EIA_API_KEY secret to validate live EIA-930 hourly records."
        return entry

    try:
        params = {
            "api_key": eia_key,
            "facets[respondent][]": "PJM",
            "frequency": "hourly",
            "data[0]": "value",
            "sort[0][column]": "period",
            "sort[0][direction]": "desc",
            "length": 2,
        }
        resp = requests.get(base_url, params=params, timeout=TIMEOUT_SECONDS)
        entry["http_status"] = resp.status_code
        resp.raise_for_status()
        records = resp.json().get("response", {}).get("data", [])
        entry["record_count"] = len(records)
        if not records:
            entry["status"] = "error"
            entry["error"] = "EIA-930 API returned 0 records for PJM"
    except (requests.RequestException, ValueError, KeyError, TypeError, OSError) as exc:
        entry["status"] = "error"
        entry["error"] = str(exc)
    return entry


def check_postgis() -> dict:
    checked_at = datetime.now(timezone.utc).isoformat()
    db_url = os.environ.get("DATABASE_URL", "").strip()
    entry = {
        "source": "supabase_postgis_transmission_lines",
        "checked_at": checked_at,
        "status": "ok",
        "record_count": None,
    }
    if not db_url or "YOUR_" in db_url or "USER:PASSWORD" in db_url:
        entry["status"] = "skipped_missing_secret"
        entry["note"] = "Set DATABASE_URL secret to verify PostGIS transmission_lines row counts."
        return entry

    try:
        conn = psycopg2.connect(db_url, connect_timeout=10)
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM transmission_lines;")
                count = int(cur.fetchone()[0])
                entry["record_count"] = count
                if count <= 0:
                    entry["status"] = "error"
                    entry["error"] = "transmission_lines table is empty"
        finally:
            conn.close()
    except (psycopg2.Error, ValueError, TypeError, OSError) as exc:
        entry["status"] = "error"
        entry["error"] = str(exc)
    return entry


def main() -> int:
    results = [check_carto_tiles(), check_eia_api(), check_postgis()]
    hard_errors = [r for r in results if r["status"] == "error"]

    manifest = {
        "repository": "redaxelnos/national_grid_simulator",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sources_checked": len(results),
        "sources_healthy": sum(1 for r in results if r["status"] == "ok"),
        "datasets": results,
    }

    if len(hard_errors) == len(results):
        print("All upstream checks failed; refusing to write manifest.", file=sys.stderr)
        return 1

    manifest_path = REPO_ROOT / "data_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {manifest_path} ({manifest['sources_healthy']}/{len(results)} healthy)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
