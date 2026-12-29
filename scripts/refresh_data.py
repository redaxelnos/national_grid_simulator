"""Verify live upstream APIs and PostGIS tables for national_grid_simulator and write data_manifest.json."""

import json
import os
import re
import sys
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote, quote_plus, urlsplit, urlunsplit

import psycopg2
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
TIMEOUT_SECONDS = 15
REDACTED_PLACEHOLDER = "[REDACTED]"
_URL_PATTERN = re.compile(r"(?:https?|postgres(?:ql)?)://[^\s\"'<>]+", re.IGNORECASE)


def _collect_secrets() -> list[str]:
    """Collect non-empty secret environment values (and encoded forms) to scrub."""
    raw_secrets: set[str] = set()
    for env_name in ("EIA_API_KEY", "DATABASE_URL"):
        val = os.environ.get(env_name, "").strip()
        if not val:
            continue
        raw_secrets.add(val)
        if env_name == "DATABASE_URL":
            try:
                parsed = urlsplit(val)
            except ValueError:
                parsed = None
            if parsed is not None and parsed.password and len(parsed.password) >= 4:
                raw_secrets.add(parsed.password)

    expanded: set[str] = set()
    for secret in raw_secrets:
        expanded.add(secret)
        encoded = quote(secret, safe="")
        encoded_plus = quote_plus(secret)
        if encoded:
            expanded.add(encoded)
        if encoded_plus:
            expanded.add(encoded_plus)

    return sorted(expanded, key=len, reverse=True)


def _strip_url_query_and_userinfo(match: re.Match[str]) -> str:
    raw_url = match.group(0)
    try:
        parsed = urlsplit(raw_url)
    except ValueError:
        return raw_url.split("?", 1)[0]

    netloc = parsed.netloc
    if "@" in netloc:
        netloc = netloc.rsplit("@", 1)[1]

    if netloc == parsed.netloc and not parsed.query and not parsed.fragment:
        return raw_url

    return urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))


def redact_string(text: str, secrets: Iterable[str] | None = None) -> str:
    """Scrub secret values and strip URL query strings/credentials from text."""
    secret_values = (
        _collect_secrets()
        if secrets is None
        else sorted({s for s in secrets if s}, key=len, reverse=True)
    )
    sanitized = text
    for secret in secret_values:
        if secret in sanitized:
            sanitized = sanitized.replace(secret, REDACTED_PLACEHOLDER)
    return _URL_PATTERN.sub(_strip_url_query_and_userinfo, sanitized)


def sanitize_manifest(value: Any, secrets: Iterable[str] | None = None) -> Any:
    """Recursively redact secrets and URL query parameters from a manifest structure."""
    secret_values = (
        _collect_secrets()
        if secrets is None
        else sorted({s for s in secrets if s}, key=len, reverse=True)
    )
    if isinstance(value, str):
        return redact_string(value, secret_values)
    if isinstance(value, dict):
        return {k: sanitize_manifest(v, secret_values) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize_manifest(item, secret_values) for item in value]
    if isinstance(value, tuple):
        return tuple(sanitize_manifest(item, secret_values) for item in value)
    return value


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
        if isinstance(exc, requests.HTTPError) and exc.response is not None:
            entry["http_status"] = exc.response.status_code
            entry["error"] = f"CARTO tile endpoint returned HTTP {exc.response.status_code}"
        else:
            entry["error"] = f"CARTO tile request failed ({type(exc).__name__})"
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
        if isinstance(exc, requests.HTTPError) and exc.response is not None:
            entry["http_status"] = exc.response.status_code
            entry["error"] = f"EIA-930 API returned HTTP {exc.response.status_code}"
        else:
            entry["error"] = f"EIA-930 request failed ({type(exc).__name__})"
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
        entry["error"] = f"PostGIS check failed ({type(exc).__name__})"
    return entry


def main() -> int:
    results = [check_carto_tiles(), check_eia_api(), check_postgis()]
    hard_errors = [r for r in results if r["status"] == "error"]

    manifest = sanitize_manifest(
        {
            "repository": "redaxelnos/national_grid_simulator",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "sources_checked": len(results),
            "sources_healthy": sum(1 for r in results if r["status"] == "ok"),
            "datasets": results,
        }
    )

    if len(hard_errors) == len(results):
        print("All upstream checks failed; refusing to write manifest.", file=sys.stderr)
        return 1

    manifest_path = REPO_ROOT / "data_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {manifest_path} ({manifest['sources_healthy']}/{len(results)} healthy)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
