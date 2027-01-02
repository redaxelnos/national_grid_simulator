"""Verify live upstream APIs, federal benchmarks, and PostGIS tables for national_grid_simulator and write data_manifest.json."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import re
import sys
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, quote_plus, urlsplit, urlunsplit

import psycopg2
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
TIMEOUT_SECONDS = 15
REDACTED_PLACEHOLDER = "[REDACTED]"
_URL_PATTERN = re.compile(r"(?:https?|postgres(?:ql)?)://[^\s\"'<>]+", re.IGNORECASE)

_SECRET_ENV_NAMES: tuple[str, ...] = (
    "EIA_API_KEY",
    "DATABASE_URL",
    "BLS_API_KEY",
    "NREL_API_KEY",
    "AFDC_API_KEY",
    "OPENEI_API_KEY",
    "CENSUS_API_KEY",
    "DATA_GOV_API_KEY",
)

_PLACEHOLDER_MARKERS: tuple[str, ...] = (
    "YOUR_",
    "PLACEHOLDER",
    "REPLACE_ME",
    "CHANGEME",
    "EXAMPLE_",
)


def _is_missing_or_placeholder(value: str, *, extra_markers: tuple[str, ...] = ()) -> bool:
    """Return True when a secret value is empty or looks like a placeholder."""
    stripped = value.strip()
    if not stripped:
        return True
    upper = stripped.upper()
    return any(marker in upper for marker in (*_PLACEHOLDER_MARKERS, *extra_markers))


def _first_configured_secret(*env_names: str) -> str:
    """Return the first non-empty, non-placeholder secret value from env_names."""
    for env_name in env_names:
        val = os.environ.get(env_name, "").strip()
        if not _is_missing_or_placeholder(val):
            return val
    return ""


def _collect_secrets() -> list[str]:
    """Collect non-empty secret environment values (and encoded forms) to scrub."""
    raw_secrets: set[str] = set()
    for env_name in _SECRET_ENV_NAMES:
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


def _get_carto_style_slugs() -> tuple[str, ...]:
    """Return deduplicated CARTO raster tile slugs configured in STYLE_MAP."""
    repo_root_str = str(REPO_ROOT)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)
    from simulator.map_rendering import STYLE_MAP

    return tuple(dict.fromkeys(STYLE_MAP.values()))


def check_carto_tiles() -> dict[str, Any]:
    checked_at = datetime.now(UTC).isoformat()
    style_slugs = _get_carto_style_slugs()
    url_template = "https://basemaps.cartocdn.com/rastertiles/{style}/4/4/6.png"
    styles_checked: dict[str, dict[str, Any]] = {}
    failures: list[tuple[str, int | None, str]] = []

    for slug in style_slugs:
        url = url_template.format(style=slug)
        try:
            resp = requests.head(url, timeout=TIMEOUT_SECONDS)
            if resp.ok:
                styles_checked[slug] = {"status": "ok", "http_status": resp.status_code}
            else:
                err_msg = f"CARTO tile endpoint returned HTTP {resp.status_code}"
                styles_checked[slug] = {
                    "status": "error",
                    "http_status": resp.status_code,
                    "error": err_msg,
                }
                failures.append((slug, resp.status_code, err_msg))
        except (requests.RequestException, OSError) as exc:
            if isinstance(exc, requests.HTTPError) and exc.response is not None:
                status_code = exc.response.status_code
                err_msg = f"CARTO tile endpoint returned HTTP {status_code}"
                styles_checked[slug] = {
                    "status": "error",
                    "http_status": status_code,
                    "error": err_msg,
                }
                failures.append((slug, status_code, err_msg))
            else:
                err_msg = f"CARTO tile request failed ({type(exc).__name__})"
                styles_checked[slug] = {"status": "error", "error": err_msg}
                failures.append((slug, None, err_msg))

    healthy_count = sum(1 for item in styles_checked.values() if item["status"] == "ok")
    entry: dict[str, Any] = {
        "source": "carto_basemap_tiles",
        "url": url_template,
        "checked_at": checked_at,
        "status": "ok" if not failures else "error",
        "record_count": healthy_count,
        "styles": styles_checked,
    }
    if not failures:
        first_status = next(
            (item["http_status"] for item in styles_checked.values() if "http_status" in item),
            200,
        )
        entry["http_status"] = first_status
    else:
        first_http_status = next((status for _, status, _ in failures if status is not None), None)
        if first_http_status is not None:
            entry["http_status"] = first_http_status
        unique_errors = list(dict.fromkeys(err for _, _, err in failures))
        if len(unique_errors) == 1 and len(failures) == len(style_slugs):
            entry["error"] = unique_errors[0]
        elif len(unique_errors) == 1:
            failed_slugs = ", ".join(slug for slug, _, _ in failures)
            entry["error"] = f"{unique_errors[0]} ({failed_slugs})"
        else:
            entry["error"] = "; ".join(f"{slug}: {err}" for slug, _, err in failures)
    return entry


def check_eia_api() -> dict[str, Any]:
    checked_at = datetime.now(UTC).isoformat()
    eia_key = os.environ.get("EIA_API_KEY", "").strip()
    base_url = "https://api.eia.gov/v2/electricity/rto/region-data/data/"
    entry: dict[str, Any] = {
        "source": "eia_930_hourly_grid_load",
        "url": base_url,
        "checked_at": checked_at,
        "status": "ok",
        "record_count": None,
    }
    if _is_missing_or_placeholder(eia_key):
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
        if resp.status_code == 403:
            entry["status"] = "waf_blocked"
            entry["note"] = "EIA-930 API returned HTTP 403 (Akamai WAF blocked from CI runner)."
            return entry
        resp.raise_for_status()
        records = resp.json().get("response", {}).get("data", [])
        entry["record_count"] = len(records)
        if not records:
            entry["status"] = "error"
            entry["error"] = "EIA-930 API returned 0 records for PJM"
    except (requests.RequestException, ValueError, KeyError, TypeError, OSError) as exc:
        if isinstance(exc, requests.HTTPError) and exc.response is not None:
            entry["http_status"] = exc.response.status_code
            if exc.response.status_code == 403:
                entry["status"] = "waf_blocked"
                entry["note"] = "EIA-930 API returned HTTP 403 (Akamai WAF blocked from CI runner)."
                return entry
            entry["status"] = "error"
            entry["error"] = f"EIA-930 API returned HTTP {exc.response.status_code}"
        else:
            entry["status"] = "error"
            entry["error"] = f"EIA-930 request failed ({type(exc).__name__})"
    return entry


def check_eia_retail_sales_api() -> dict[str, Any]:
    checked_at = datetime.now(UTC).isoformat()
    eia_key = os.environ.get("EIA_API_KEY", "").strip()
    base_url = "https://api.eia.gov/v2/electricity/retail-sales/data/"
    entry: dict[str, Any] = {
        "source": "eia_commercial_retail_electricity_rates",
        "url": base_url,
        "checked_at": checked_at,
        "status": "ok",
        "record_count": None,
    }
    if _is_missing_or_placeholder(eia_key):
        entry["status"] = "skipped_missing_secret"
        entry["note"] = (
            "Set EIA_API_KEY secret to validate live EIA monthly commercial electricity prices."
        )
        return entry

    try:
        resp = requests.get(
            base_url,
            params=[
                ("api_key", eia_key),
                ("frequency", "monthly"),
                ("data[0]", "price"),
                ("facets[sectorid][]", "COM"),
                ("facets[stateid][]", "PA"),
                ("sort[0][column]", "period"),
                ("sort[0][direction]", "desc"),
                ("length", "2"),
            ],
            timeout=TIMEOUT_SECONDS,
        )
        entry["http_status"] = resp.status_code
        if resp.status_code == 403:
            entry["status"] = "waf_blocked"
            entry["note"] = (
                "EIA retail-sales API returned HTTP 403 (Akamai WAF blocked from CI runner)."
            )
            return entry
        resp.raise_for_status()
        records = resp.json().get("response", {}).get("data", [])
        entry["record_count"] = len(records)
        if not records:
            entry["status"] = "error"
            entry["error"] = "EIA retail-sales API returned 0 commercial records for PA"
        else:
            entry["latest_period"] = str(records[0].get("period") or "")
    except (requests.RequestException, ValueError, KeyError, TypeError, OSError) as exc:
        if isinstance(exc, requests.HTTPError) and exc.response is not None:
            entry["http_status"] = exc.response.status_code
            if exc.response.status_code == 403:
                entry["status"] = "waf_blocked"
                entry["note"] = (
                    "EIA retail-sales API returned HTTP 403 (Akamai WAF blocked from CI runner)."
                )
                return entry
            entry["status"] = "error"
            entry["error"] = f"EIA retail-sales API returned HTTP {exc.response.status_code}"
        else:
            entry["status"] = "error"
            entry["error"] = f"EIA retail-sales request failed ({type(exc).__name__})"
    return entry


def check_afdc_api() -> dict[str, Any]:
    checked_at = datetime.now(UTC).isoformat()
    api_key = _first_configured_secret("NREL_API_KEY", "AFDC_API_KEY", "DATA_GOV_API_KEY")
    urls = (
        "https://developer.nlr.gov/api/alt-fuel-stations/v1/last-updated.json",
        "https://developer.nrel.gov/api/alt-fuel-stations/v1/last-updated.json",
    )
    entry: dict[str, Any] = {
        "source": "nlr_afdc_alt_fuel_stations_v1",
        "url": urls[0],
        "checked_at": checked_at,
        "status": "ok",
        "record_count": None,
    }
    if not api_key:
        entry["status"] = "skipped_missing_secret"
        entry["note"] = (
            "Set NREL_API_KEY or AFDC_API_KEY to validate live AFDC competitive DCFC endpoints."
        )
        return entry

    last_err = ""
    for url in urls:
        try:
            resp = requests.get(url, params={"api_key": api_key}, timeout=TIMEOUT_SECONDS)
            entry["url"] = url
            entry["http_status"] = resp.status_code
            resp.raise_for_status()
            body = resp.json()
            entry["last_updated"] = str(body.get("timestamp") or body.get("last_updated") or "")
            entry["record_count"] = 1
            return entry
        except (requests.RequestException, ValueError, KeyError, TypeError, OSError) as exc:
            last_err = f"{type(exc).__name__}"
    entry["status"] = "error"
    entry["error"] = f"NLR/NREL AFDC check failed ({last_err})"
    return entry


def check_local_federal_artifacts() -> dict[str, Any]:
    checked_at = datetime.now(UTC).isoformat()
    data_dir = REPO_ROOT / "data"
    cost_path = data_dir / "county_cost_indices.csv.gz"
    meta_path = data_dir / "federal_cost_metadata.json"
    entry: dict[str, Any] = {
        "source": "federal_county_cost_benchmarks_artifact",
        "url": "https://data.bls.gov/cew/data/api/",
        "checked_at": checked_at,
        "status": "ok",
        "record_count": None,
    }
    if not cost_path.is_file():
        entry["status"] = "skipped_missing_artifact"
        entry["note"] = (
            "Run scripts/refresh_federal_benchmarks.py to generate data/county_cost_indices.csv.gz."
        )
        return entry
    try:
        with gzip.open(cost_path, "rt", encoding="utf-8", newline="") as gz:
            count = sum(1 for _ in csv.DictReader(gz))
        entry["record_count"] = count
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(meta, dict):
                entry["qcew_period"] = str(meta.get("qcew_period") or "")
                entry["eia_state_count"] = int(meta.get("eia_state_count") or 0)
        if count < 2500:
            entry["status"] = "error"
            entry["error"] = (
                f"Expected >= 2,500 counties in county_cost_indices.csv.gz, found {count}"
            )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        entry["status"] = "error"
        entry["error"] = f"Failed verifying federal cost artifact ({type(exc).__name__})"
    return entry


def check_postgis() -> dict[str, Any]:
    checked_at = datetime.now(UTC).isoformat()
    db_url = os.environ.get("DATABASE_URL", "").strip()
    entry: dict[str, Any] = {
        "source": "supabase_postgis_transmission_lines",
        "checked_at": checked_at,
        "status": "ok",
        "record_count": None,
    }
    if _is_missing_or_placeholder(db_url, extra_markers=("USER:PASSWORD",)):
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


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify upstream APIs, federal benchmarks, and PostGIS tables and update "
            "data_manifest.json."
        )
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--strict",
        action="store_true",
        help=(
            "Fail with exit code 1 and refuse to overwrite data_manifest.json if any source is "
            "skipped or returns an error (default behavior)."
        ),
    )
    mode_group.add_argument(
        "--allow-partial",
        action="store_true",
        help=(
            "Explicitly allow skipped or partially failing checks to write data_manifest.json "
            "and exit 0 (for local development or manual opt-in runs)."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Run verification checks and emit status summary without overwriting "
            "data_manifest.json (implies allowing skipped secrets unless --strict is also passed)."
        ),
    )
    parser.add_argument(
        "--summary-file",
        default="",
        help=(
            "Optional path to append a sanitized Markdown verification summary "
            "(defaults to GITHUB_STEP_SUMMARY when set)."
        ),
    )
    return parser.parse_args(list(argv) if argv is not None else [])


def format_step_summary(
    manifest: dict[str, Any],
    *,
    mode: str,
    failed: bool,
) -> str:
    """Build a sanitized Markdown status summary for CI job summaries and logs."""
    safe_manifest = sanitize_manifest(manifest)
    checked = safe_manifest.get("sources_checked", 0)
    healthy = safe_manifest.get("sources_healthy", 0)
    outcome = "FAILED" if failed else "PASSED"

    lines = [
        "## Data Refresh Verification Summary",
        "",
        f"- **Result**: {outcome}",
        f"- **Mode**: `{mode}`",
        f"- **Sources healthy**: {healthy}/{checked}",
        "",
        "| Source | Status | Records | Details |",
        "| --- | --- | ---: | --- |",
    ]
    for dataset in safe_manifest.get("datasets", []):
        source = str(dataset.get("source", "unknown")).replace("|", "\\|")
        status = str(dataset.get("status", "unknown")).replace("|", "\\|")
        record_count = dataset.get("record_count")
        records_cell = "-" if record_count is None else str(record_count)
        details = str(dataset.get("error") or dataset.get("note") or "ok").replace("|", "\\|")
        lines.append(f"| `{source}` | `{status}` | {records_cell} | {details} |")

    return redact_string("\n".join(lines) + "\n")


def _write_step_summary(summary_path: str, content: str) -> None:
    target = summary_path.strip()
    if not target:
        return
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(redact_string(content))


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    strict = not args.allow_partial and (args.strict or not args.dry_run)
    if args.dry_run and strict:
        mode = "strict-dry-run"
    elif args.dry_run:
        mode = "dry-run"
    elif args.allow_partial:
        mode = "allow-partial"
    else:
        mode = "strict"

    results = [
        check_carto_tiles(),
        check_eia_api(),
        check_eia_retail_sales_api(),
        check_afdc_api(),
        check_local_federal_artifacts(),
        check_postgis(),
    ]
    hard_errors = [r for r in results if r["status"] == "error"]

    manifest = sanitize_manifest(
        {
            "repository": "redaxelnos/national_grid_simulator",
            "generated_at": datetime.now(UTC).isoformat(),
            "sources_checked": len(results),
            "sources_healthy": sum(1 for r in results if r["status"] == "ok"),
            "sources_waf_blocked": sum(1 for r in results if r["status"] == "waf_blocked"),
            "datasets": results,
        }
    )

    unhealthy = [r for r in manifest["datasets"] if r["status"] not in ("ok", "waf_blocked")]
    all_errored = len(hard_errors) == len(results)
    strict_failed = strict and bool(unhealthy)
    failed = all_errored or strict_failed

    summary_target = args.summary_file or os.environ.get("GITHUB_STEP_SUMMARY", "")
    if summary_target.strip():
        _write_step_summary(
            summary_target,
            format_step_summary(manifest, mode=mode, failed=failed),
        )

    if all_errored:
        print("All upstream checks failed; refusing to write manifest.", file=sys.stderr)
        return 1

    if strict_failed:
        details = "; ".join(
            f"{item['source']} ({item['status']}: {item.get('error') or item.get('note') or 'unhealthy'})"
            for item in unhealthy
        )
        print(
            redact_string(
                "Strict verification failed; refusing to overwrite data_manifest.json. "
                f"Unhealthy sources ({len(unhealthy)}/{len(results)}): {details}"
            ),
            file=sys.stderr,
        )
        return 1

    manifest_path = REPO_ROOT / "data_manifest.json"
    if args.dry_run:
        print(
            f"Dry-run complete ({manifest['sources_healthy']}/{len(results)} healthy); "
            f"{manifest_path} left unchanged."
        )
        return 0

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {manifest_path} ({manifest['sources_healthy']}/{len(results)} healthy)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
