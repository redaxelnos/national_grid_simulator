"""CSV and GeoJSON custom candidate-site upload parsing, geocoding, validation, and spatial framing helpers.

Uses only Python stdlib, pandas, requests, and shapely so runtime dependencies in
requirements.txt remain unchanged. Uploaded data is processed strictly in memory
and never persisted across sessions or written to PostGIS tables.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import requests
from shapely.geometry import Polygon, box

from shortlist_utils import sanitize_dataframe_for_csv

MAX_CUSTOM_UPLOAD_SITES = 5000
MAX_CUSTOM_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
AUTO_GENERATE_SITE_NAME = "(Auto-generate)"
NO_COLUMN_SELECTED = "(None)"
CONUS_BOUNDS: tuple[float, float, float, float] = (-125.5, 24.0, -66.5, 49.5)

LOCATION_INPUT_COORDINATES = "Coordinates (Lat / Lon)"
LOCATION_INPUT_ADDRESSES = "Street Addresses"
ADDRESS_FORMAT_MULTI_COLUMN = "Multi-Column"
ADDRESS_FORMAT_FULL_ADDRESS = "Full Address"

CENSUS_BATCH_GEOCODER_URL = "https://geocoding.geo.census.gov/geocoder/locations/addressbatch"
CENSUS_BATCH_BENCHMARK = "Public_AR_Current"
CENSUS_BATCH_CHUNK_SIZE = 1000
CENSUS_BATCH_TIMEOUT_SECONDS = 60.0
CENSUS_BATCH_HEADERS = {"User-Agent": "NationalGridSimulator/1.0"}
MAX_NOMINATIM_FALLBACK_ROWS = 25
NOMINATIM_FALLBACK_DELAY_SECONDS = 1.05

SAMPLE_CUSTOM_SITES_CSV = """site_name,lat,lon
Columbus Retail Plaza,39.9612,-82.9988
Akron West Crossing,41.0814,-81.5190
Toledo Industrial Park,41.6528,-83.5379
Cleveland Eastside Hub,41.4993,-81.6944
Pittsburgh Strip District,40.4515,-79.9840
Erie Corridor Travel Center,42.1292,-80.0851
Dayton Logistics Commons,39.7589,-84.1916
Youngstown Interchange Plaza,41.0998,-80.6495
"""

_SITE_NAME_CANDIDATES: tuple[str, ...] = (
    "site_name",
    "sitename",
    "name",
    "site",
    "store_name",
    "storename",
    "store",
    "location_name",
    "locationname",
    "location",
    "station_name",
    "stationname",
    "station",
    "title",
    "label",
    "parcel_label",
    "property_name",
    "branch_name",
    "facility_name",
    "site_id",
    "siteid",
    "location_id",
    "locationid",
    "id",
)

_LAT_CANDIDATES: tuple[str, ...] = (
    "lat",
    "latitude",
    "source_lat",
    "site_lat",
    "y",
    "y_coord",
    "lat_dd",
    "lat_deg",
    "geojson_lat",
)

_LON_CANDIDATES: tuple[str, ...] = (
    "lon",
    "lng",
    "long",
    "longitude",
    "source_lon",
    "site_lon",
    "site_lng",
    "x",
    "x_coord",
    "lon_dd",
    "lng_dd",
    "lon_deg",
    "geojson_lon",
)

_FULL_ADDRESS_CANDIDATES: tuple[str, ...] = (
    "full_address",
    "fulladdress",
    "complete_address",
    "single_line_address",
    "one_line_address",
    "formatted_address",
    "address_full",
    "location_address",
)

_STREET_CANDIDATES: tuple[str, ...] = (
    "street_address",
    "street_addr",
    "street",
    "address",
    "address_1",
    "address1",
    "address_line_1",
    "address_line1",
    "addr",
    "addr1",
    "addr_1",
    "street_line_1",
    "street1",
    "mailing_address",
    "site_address",
    "property_address",
)

_CITY_CANDIDATES: tuple[str, ...] = (
    "city",
    "municipality",
    "town",
    "locality",
    "city_name",
)

_STATE_CANDIDATES: tuple[str, ...] = (
    "state",
    "state_code",
    "state_abbr",
    "st",
    "province",
    "state_name",
)

_ZIP_CANDIDATES: tuple[str, ...] = (
    "zip",
    "zip_code",
    "zipcode",
    "postal_code",
    "postalcode",
    "postal",
    "postcode",
    "zip5",
    "zip_5",
)

_US_STATE_ZIP_TAIL_RE = re.compile(r"^(?P<state>[A-Za-z]{2})\s+(?P<zip>\d{5}(?:-\d{4})?)$")
_US_ZIP_ONLY_RE = re.compile(r"^(?P<zip>\d{5}(?:-\d{4})?)$")
_US_STATE_ONLY_RE = re.compile(r"^(?P<state>[A-Za-z]{2})$")


@dataclass
class GeocodeBatchResult:
    """In-memory results of batch address geocoding (Census + optional Nominatim fallback)."""

    df: pd.DataFrame
    total_rows: int
    matched_count: int
    census_matched_count: int
    nominatim_matched_count: int
    unmatched_count: int
    chunk_errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class ParsedUpload:
    """Intermediate tabular representation of an uploaded CSV or GeoJSON file."""

    df: pd.DataFrame
    file_format: str
    total_rows: int
    row_numbers: list[int] = field(default_factory=list)
    pre_parse_issues: list[dict[str, Any]] = field(default_factory=list)
    preferred_lat_col: str | None = None
    preferred_lon_col: str | None = None
    error: str | None = None


@dataclass
class ValidationResult:
    """Validated custom candidate sites ready for PostGIS enrichment plus row issues."""

    valid_df: pd.DataFrame
    issues_df: pd.DataFrame
    total_rows: int
    valid_count: int
    skipped_count: int
    capped_count: int = 0
    warnings: list[str] = field(default_factory=list)


def compute_upload_fingerprint(file_bytes: bytes, filename: str) -> str:
    """Return a short deterministic hash to reset column mappings when a new file is uploaded."""
    digest = hashlib.sha256()
    digest.update((filename or "").encode("utf-8", errors="ignore"))
    digest.update(b"\0")
    digest.update(file_bytes)
    return digest.hexdigest()[:16]


def _normalize_col_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def _clean_column_names(raw_columns: Sequence[Any]) -> list[str]:
    seen: dict[str, int] = {}
    cleaned: list[str] = []
    for idx, col in enumerate(raw_columns):
        base = str(col).strip() if col is not None and str(col).strip() else f"column_{idx + 1}"
        if base in seen:
            seen[base] += 1
            cleaned.append(f"{base}_{seen[base]}")
        else:
            seen[base] = 1
            cleaned.append(base)
    return cleaned


def _parse_csv_bytes(file_bytes: bytes) -> ParsedUpload:
    if not file_bytes or not file_bytes.strip():
        return ParsedUpload(
            df=pd.DataFrame(),
            file_format="csv",
            total_rows=0,
            error="Uploaded CSV file is empty.",
        )

    decoded: str | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            decoded = file_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if decoded is None:
        return ParsedUpload(
            df=pd.DataFrame(),
            file_format="csv",
            total_rows=0,
            error="Unable to decode CSV file as UTF-8 or Latin-1 text.",
        )

    try:
        raw_df = pd.read_csv(io.StringIO(decoded), dtype=object, keep_default_na=False)
    except Exception as exc:  # noqa: BLE001
        return ParsedUpload(
            df=pd.DataFrame(),
            file_format="csv",
            total_rows=0,
            error=f"Malformed CSV file: {exc}",
        )

    if raw_df.empty and len(raw_df.columns) == 0:
        return ParsedUpload(
            df=pd.DataFrame(),
            file_format="csv",
            total_rows=0,
            error="Uploaded CSV file contains no columns or rows.",
        )

    raw_df.columns = _clean_column_names(raw_df.columns)
    total_rows = len(raw_df)
    if total_rows == 0:
        return ParsedUpload(
            df=raw_df,
            file_format="csv",
            total_rows=0,
            error="Uploaded CSV file contains a header row but no candidate site rows.",
        )

    # CSV row 1 is the header row; first data row is row 2 (matches spreadsheet numbering)
    row_numbers = list(range(2, total_rows + 2))
    return ParsedUpload(
        df=raw_df,
        file_format="csv",
        total_rows=total_rows,
        row_numbers=row_numbers,
    )


def _extract_geojson_feature(
    feature: Any,
    row_number: int,
    lat_col: str,
    lon_col: str,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if not isinstance(feature, dict):
        return None, {
            "row_number": row_number,
            "site_name": "",
            "latitude": "",
            "longitude": "",
            "reason": "Malformed GeoJSON feature (expected JSON object).",
        }

    if feature.get("type") == "Point":
        geom = feature
        props: dict[str, Any] = {}
    elif feature.get("type") == "Feature":
        geom = feature.get("geometry")
        raw_props = feature.get("properties")
        props = dict(raw_props) if isinstance(raw_props, dict) else {}
    else:
        return None, {
            "row_number": row_number,
            "site_name": "",
            "latitude": "",
            "longitude": "",
            "reason": f"Unsupported GeoJSON object type '{feature.get('type')}' (expected Feature or Point).",
        }

    inferred_name = ""
    for key in ("site_name", "name", "title", "id"):
        if key in props and props[key] is not None and str(props[key]).strip():
            inferred_name = str(props[key]).strip()
            break

    if not isinstance(geom, dict):
        return None, {
            "row_number": row_number,
            "site_name": inferred_name,
            "latitude": "",
            "longitude": "",
            "reason": "Missing or null geometry (expected Point).",
        }

    geom_type = geom.get("type")
    if geom_type != "Point":
        return None, {
            "row_number": row_number,
            "site_name": inferred_name,
            "latitude": "",
            "longitude": "",
            "reason": f"Unsupported geometry type '{geom_type}' (expected Point).",
        }

    coords = geom.get("coordinates")
    if not isinstance(coords, (list, tuple)) or len(coords) < 2:
        return None, {
            "row_number": row_number,
            "site_name": inferred_name,
            "latitude": "",
            "longitude": "",
            "reason": "Malformed Point coordinates (expected [longitude, latitude]).",
        }

    row_record = {str(k).strip(): v for k, v in props.items() if str(k).strip()}
    row_record[lon_col] = coords[0]
    row_record[lat_col] = coords[1]
    return row_record, None


def _parse_geojson_bytes(file_bytes: bytes) -> ParsedUpload:
    if not file_bytes or not file_bytes.strip():
        return ParsedUpload(
            df=pd.DataFrame(),
            file_format="geojson",
            total_rows=0,
            error="Uploaded GeoJSON file is empty.",
        )

    try:
        payload = json.loads(file_bytes.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return ParsedUpload(
            df=pd.DataFrame(),
            file_format="geojson",
            total_rows=0,
            error=f"Malformed GeoJSON file: {exc}",
        )

    if not isinstance(payload, dict):
        return ParsedUpload(
            df=pd.DataFrame(),
            file_format="geojson",
            total_rows=0,
            error="GeoJSON root must be a JSON object (Point, Feature, or FeatureCollection).",
        )

    root_type = payload.get("type")
    if root_type == "FeatureCollection":
        features = payload.get("features")
        if not isinstance(features, list):
            return ParsedUpload(
                df=pd.DataFrame(),
                file_format="geojson",
                total_rows=0,
                error="GeoJSON FeatureCollection is missing a valid 'features' array.",
            )
    elif root_type in ("Feature", "Point"):
        features = [payload]
    else:
        return ParsedUpload(
            df=pd.DataFrame(),
            file_format="geojson",
            total_rows=0,
            error=(
                f"Unsupported GeoJSON type '{root_type}'. "
                "Upload a Point, Feature, or FeatureCollection of Point features."
            ),
        )

    if not features:
        return ParsedUpload(
            df=pd.DataFrame(),
            file_format="geojson",
            total_rows=0,
            error="GeoJSON FeatureCollection contains no features.",
        )

    # Choose non-colliding column names for extracted Point geometry coordinates
    prop_keys: set[str] = set()
    for feat in features:
        if isinstance(feat, dict) and isinstance(feat.get("properties"), dict):
            prop_keys.update(str(k).strip() for k in feat["properties"])

    lat_col = "geojson_lat" if "lat" in prop_keys else "lat"
    lon_col = "geojson_lon" if "lon" in prop_keys else "lon"

    rows: list[dict[str, Any]] = []
    row_numbers: list[int] = []
    issues: list[dict[str, Any]] = []

    for idx, feat in enumerate(features, start=1):
        rec, err = _extract_geojson_feature(feat, idx, lat_col=lat_col, lon_col=lon_col)
        if err is not None:
            issues.append(err)
        elif rec is not None:
            rows.append(rec)
            row_numbers.append(idx)

    if not rows:
        return ParsedUpload(
            df=pd.DataFrame(columns=[lat_col, lon_col]),
            file_format="geojson",
            total_rows=len(features),
            row_numbers=[],
            pre_parse_issues=issues,
            preferred_lat_col=lat_col,
            preferred_lon_col=lon_col,
        )

    df = pd.DataFrame(rows)
    df.columns = _clean_column_names(df.columns)
    return ParsedUpload(
        df=df,
        file_format="geojson",
        total_rows=len(features),
        row_numbers=row_numbers,
        pre_parse_issues=issues,
        preferred_lat_col=lat_col,
        preferred_lon_col=lon_col,
    )


def format_upload_size_limit_error(
    actual_bytes: int | float,
    max_bytes: int = MAX_CUSTOM_UPLOAD_BYTES,
) -> str:
    """Format the user-facing error message when an uploaded file exceeds the size limit."""
    max_mb = max_bytes / (1024 * 1024)
    actual_mb = actual_bytes / (1024 * 1024)
    return (
        f"File size ({actual_mb:.1f} MB) exceeds the {max_mb:.0f} MB upload limit. "
        "Please trim or split the file and re-upload."
    )


def parse_uploaded_file(
    file_bytes: bytes,
    filename: str,
    max_bytes: int = MAX_CUSTOM_UPLOAD_BYTES,
) -> ParsedUpload:
    """Parse an uploaded CSV or GeoJSON file in memory while enforcing the file size cap."""
    if len(file_bytes) > max_bytes:
        return ParsedUpload(
            df=pd.DataFrame(),
            file_format="unknown",
            total_rows=0,
            error=format_upload_size_limit_error(len(file_bytes), max_bytes),
        )

    lower_name = (filename or "").strip().lower()
    if lower_name.endswith((".geojson", ".json")):
        return _parse_geojson_bytes(file_bytes)
    if lower_name.endswith(".csv"):
        return _parse_csv_bytes(file_bytes)

    # Fallback sniff if extension is missing/unusual
    stripped = file_bytes.lstrip()
    if stripped.startswith(b"{"):
        return _parse_geojson_bytes(file_bytes)
    return _parse_csv_bytes(file_bytes)


def detect_column_mapping(
    columns: Sequence[str],
    preferred_lat: str | None = None,
    preferred_lon: str | None = None,
    *,
    include_address: bool = False,
) -> dict[str, str]:
    """Auto-detect site name, coordinate, and address columns from available headers."""
    col_list = [str(c) for c in columns]
    norm_to_orig: dict[str, str] = {}
    for col in col_list:
        key = _normalize_col_key(col)
        if key not in norm_to_orig:
            norm_to_orig[key] = col

    def _match(
        candidates: tuple[str, ...],
        exclude: set[str] | None = None,
    ) -> str | None:
        excluded = exclude or set()
        for cand in candidates:
            if cand in norm_to_orig and norm_to_orig[cand] not in excluded:
                return norm_to_orig[cand]
        for col in col_list:
            if col in excluded:
                continue
            key = _normalize_col_key(col)
            for cand in candidates:
                if len(cand) >= 3 and (key.endswith(f"_{cand}") or key.startswith(f"{cand}_")):
                    return col
        return None

    matched_lat = preferred_lat if preferred_lat in col_list else _match(_LAT_CANDIDATES)
    matched_lon = preferred_lon if preferred_lon in col_list else _match(_LON_CANDIDATES)
    has_explicit_coords = matched_lat is not None and matched_lon is not None

    lat_col = matched_lat
    lon_col = matched_lon
    if lat_col is None and col_list:
        lat_col = col_list[0]
    if lon_col is None and col_list:
        non_lat = [c for c in col_list if c != lat_col]
        lon_col = non_lat[0] if non_lat else col_list[0]

    coord_excluded = {c for c in (matched_lat, matched_lon) if c is not None}
    full_addr_col = _match(_FULL_ADDRESS_CANDIDATES, exclude=coord_excluded)
    used_addr = set(coord_excluded)
    if full_addr_col is not None:
        used_addr.add(full_addr_col)

    street_col = _match(_STREET_CANDIDATES, exclude=used_addr)
    if street_col is not None:
        used_addr.add(street_col)
    city_col = _match(_CITY_CANDIDATES, exclude=used_addr)
    if city_col is not None:
        used_addr.add(city_col)
    state_col = _match(_STATE_CANDIDATES, exclude=used_addr)
    if state_col is not None:
        used_addr.add(state_col)
    zip_col = _match(_ZIP_CANDIDATES, exclude=used_addr)
    if zip_col is not None:
        used_addr.add(zip_col)

    has_multi_address = street_col is not None and any(
        col is not None for col in (city_col, state_col, zip_col)
    )
    has_single_address = full_addr_col is not None or (
        street_col is not None
        and not any(col is not None for col in (city_col, state_col, zip_col))
    )
    has_address = (
        has_multi_address
        or has_single_address
        or (city_col is not None and (state_col is not None or zip_col is not None))
    )

    if full_addr_col is None and has_single_address and street_col is not None:
        full_addr_col = street_col

    detected_input_mode = (
        LOCATION_INPUT_ADDRESSES
        if (has_address and not has_explicit_coords)
        else LOCATION_INPUT_COORDINATES
    )
    detected_address_format = (
        ADDRESS_FORMAT_FULL_ADDRESS
        if (full_addr_col is not None and not has_multi_address)
        else ADDRESS_FORMAT_MULTI_COLUMN
    )

    excluded_for_name = set(used_addr)
    if has_explicit_coords:
        excluded_for_name.update({c for c in (lat_col, lon_col) if c is not None})
    elif not has_address:
        excluded_for_name.update({c for c in (lat_col, lon_col) if c is not None})

    name_col = _match(_SITE_NAME_CANDIDATES, exclude=excluded_for_name)
    if name_col is None:
        other_cols = [c for c in col_list if c not in excluded_for_name]
        name_col = other_cols[0] if other_cols else AUTO_GENERATE_SITE_NAME

    mapping: dict[str, str] = {
        "site_name": name_col,
        "lat": lat_col or "",
        "lon": lon_col or "",
    }
    if include_address or has_address:
        mapping.update(
            {
                "street": street_col or "",
                "city": city_col or "",
                "state": state_col or "",
                "zip": zip_col or "",
                "full_address": full_addr_col or "",
                "input_mode": detected_input_mode,
                "address_format": detected_address_format,
            }
        )
    return mapping


def _clean_cell_text(raw_value: Any) -> str:
    if raw_value is None:
        return ""
    try:
        if pd.isna(raw_value):
            return ""
    except TypeError:
        pass
    return str(raw_value).strip()


def _split_full_address(full_address: str) -> tuple[str, str, str, str]:
    """Parse a single-line U.S. address into (street, city, state, zip) for Census batch input."""
    text = " ".join(full_address.strip().split())
    if not text:
        return "", "", "", ""

    parts = [part.strip() for part in text.split(",") if part.strip()]
    if len(parts) >= 4:
        # e.g. "123 Main St, Columbus, OH, 43215" (ignore trailing "USA" if present)
        if parts[-1].upper() in {"US", "USA", "UNITED STATES"} and len(parts) >= 4:
            parts = parts[:-1]
        if len(parts) >= 4:
            street = ", ".join(parts[:-3])
            return street, parts[-3], parts[-2], parts[-1]

    if len(parts) == 3:
        street, city, tail = parts
        state_zip = _US_STATE_ZIP_TAIL_RE.match(tail)
        if state_zip:
            return street, city, state_zip.group("state").upper(), state_zip.group("zip")
        zip_only = _US_ZIP_ONLY_RE.match(tail)
        if zip_only:
            return street, city, "", zip_only.group("zip")
        state_only = _US_STATE_ONLY_RE.match(tail)
        if state_only:
            return street, city, state_only.group("state").upper(), ""
        return street, city, tail, ""

    if len(parts) == 2:
        street, tail = parts
        state_zip = _US_STATE_ZIP_TAIL_RE.match(tail)
        if state_zip:
            return street, "", state_zip.group("state").upper(), state_zip.group("zip")
        zip_only = _US_ZIP_ONLY_RE.match(tail)
        if zip_only:
            return street, "", "", zip_only.group("zip")
        return street, tail, "", ""

    return text, "", "", ""


def _format_submitted_address(street: str, city: str, state: str, zip_code: str) -> str:
    parts = [p for p in (street.strip(), city.strip()) if p]
    state_zip = " ".join(p for p in (state.strip(), zip_code.strip()) if p)
    if state_zip:
        parts.append(state_zip)
    return ", ".join(parts)


def _encode_census_batch_csv(rows: Sequence[tuple[str, str, str, str, str]]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    for row in rows:
        writer.writerow(row)
    return buf.getvalue().encode("utf-8")


def _parse_census_batch_response(response_text: str) -> dict[str, dict[str, Any]]:
    """Parse U.S. Census Batch Geocoder CSV output keyed by Unique ID."""
    parsed: dict[str, dict[str, Any]] = {}
    reader = csv.reader(io.StringIO(response_text))
    for cols in reader:
        if not cols:
            continue
        rec_id = str(cols[0]).strip()
        if not rec_id:
            continue
        match_indicator = str(cols[2]).strip() if len(cols) > 2 else ""
        match_type = str(cols[3]).strip() if len(cols) > 3 else ""
        matched_address = str(cols[4]).strip() if len(cols) > 4 else ""
        coords_text = str(cols[5]).strip() if len(cols) > 5 else ""

        if match_indicator.lower() == "match" and coords_text:
            coord_parts = [p.strip() for p in coords_text.split(",")]
            if len(coord_parts) >= 2:
                lon_val, lon_err = _parse_finite_float(coord_parts[0])
                lat_val, lat_err = _parse_finite_float(coord_parts[1])
                if (
                    lon_err is None
                    and lat_err is None
                    and lat_val is not None
                    and lon_val is not None
                ):
                    parsed[rec_id] = {
                        "matched": True,
                        "lat": float(lat_val),
                        "lon": float(lon_val),
                        "matched_address": matched_address,
                        "match_type": match_type,
                        "reason": "",
                    }
                    continue
            parsed[rec_id] = {
                "matched": False,
                "reason": "Malformed coordinates returned by U.S. Census Geocoder",
            }
        elif match_indicator.lower() == "tie":
            parsed[rec_id] = {
                "matched": False,
                "reason": "Ambiguous address match (Census tie)",
            }
        elif match_indicator.lower() == "no_match":
            parsed[rec_id] = {
                "matched": False,
                "reason": "Unmatched street address (Census No_Match)",
            }
        else:
            parsed[rec_id] = {
                "matched": False,
                "reason": f"Unmatched address (Census status: {match_indicator or 'empty'})",
            }
    return parsed


def geocode_address_batch(
    parsed: ParsedUpload,
    *,
    address_format: str = ADDRESS_FORMAT_MULTI_COLUMN,
    street_col: str | None = None,
    city_col: str | None = None,
    state_col: str | None = None,
    zip_col: str | None = None,
    full_address_col: str | None = None,
    chunk_size: int = CENSUS_BATCH_CHUNK_SIZE,
    use_nominatim_fallback: bool = False,
    nominatim_limit: int = MAX_NOMINATIM_FALLBACK_ROWS,
    nominatim_delay_seconds: float = NOMINATIM_FALLBACK_DELAY_SECONDS,
    nominatim_geocoder: Callable[[str], dict[str, Any] | None] | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
    http_post: Callable[..., Any] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    timeout: float = CENSUS_BATCH_TIMEOUT_SECONDS,
) -> GeocodeBatchResult:
    """Batch-geocode parsed CSV rows via keyless U.S. Census API with optional Nominatim fallback."""
    total_rows = len(parsed.df)
    out_df = parsed.df.copy()
    if total_rows == 0:
        out_df["_geocoded_lat"] = pd.Series(dtype=object)
        out_df["_geocoded_lon"] = pd.Series(dtype=object)
        out_df["_submitted_address"] = pd.Series(dtype=object)
        out_df["_matched_address"] = pd.Series(dtype=object)
        out_df["_geocode_source"] = pd.Series(dtype=object)
        out_df["_geocode_issue"] = pd.Series(dtype=object)
        return GeocodeBatchResult(
            df=out_df,
            total_rows=0,
            matched_count=0,
            census_matched_count=0,
            nominatim_matched_count=0,
            unmatched_count=0,
        )

    safe_chunk_size = max(1, min(int(chunk_size), CENSUS_BATCH_CHUNK_SIZE))
    safe_nominatim_limit = max(0, min(int(nominatim_limit), MAX_NOMINATIM_FALLBACK_ROWS))
    post_fn = requests.post if http_post is None else http_post

    lats: list[Any] = [""] * total_rows
    lons: list[Any] = [""] * total_rows
    submitted_addrs: list[str] = [""] * total_rows
    matched_addrs: list[str] = [""] * total_rows
    sources: list[str] = [""] * total_rows
    issues: list[str] = [""] * total_rows

    batch_entries: list[tuple[int, str, str, str, str, str]] = []
    use_full = address_format == ADDRESS_FORMAT_FULL_ADDRESS

    for idx, row in enumerate(parsed.df.to_dict(orient="records")):
        row_num = parsed.row_numbers[idx] if idx < len(parsed.row_numbers) else idx + 1
        rec_id = str(row_num)

        if use_full:
            raw_full = (
                _clean_cell_text(row.get(full_address_col))
                if full_address_col and full_address_col in parsed.df.columns
                else ""
            )
            street, city, state, zip_code = _split_full_address(raw_full)
            submitted = raw_full
        else:
            street = (
                _clean_cell_text(row.get(street_col))
                if street_col
                and street_col != NO_COLUMN_SELECTED
                and street_col in parsed.df.columns
                else ""
            )
            city = (
                _clean_cell_text(row.get(city_col))
                if city_col and city_col != NO_COLUMN_SELECTED and city_col in parsed.df.columns
                else ""
            )
            state = (
                _clean_cell_text(row.get(state_col))
                if state_col and state_col != NO_COLUMN_SELECTED and state_col in parsed.df.columns
                else ""
            )
            zip_code = (
                _clean_cell_text(row.get(zip_col))
                if zip_col and zip_col != NO_COLUMN_SELECTED and zip_col in parsed.df.columns
                else ""
            )
            submitted = _format_submitted_address(street, city, state, zip_code)

        submitted_addrs[idx] = submitted
        if not submitted or (not street and not use_full):
            issues[idx] = "Missing street address"
            continue

        batch_entries.append((idx, rec_id, street, city, state, zip_code))

    chunk_errors: list[str] = []
    warnings_list: list[str] = []
    census_matched_count = 0

    total_chunks = math.ceil(len(batch_entries) / safe_chunk_size) if batch_entries else 0
    for chunk_idx in range(total_chunks):
        start = chunk_idx * safe_chunk_size
        chunk = batch_entries[start : start + safe_chunk_size]
        csv_payload = _encode_census_batch_csv(
            [
                (rec_id, street, city, state, zip_code)
                for _, rec_id, street, city, state, zip_code in chunk
            ]
        )

        if progress_callback is not None:
            progress_callback(
                chunk_idx,
                total_chunks,
                f"Geocoding chunk {chunk_idx + 1} of {total_chunks} via U.S. Census Batch Geocoder...",
            )

        try:
            response = post_fn(
                CENSUS_BATCH_GEOCODER_URL,
                data={"benchmark": CENSUS_BATCH_BENCHMARK},
                files={"addressFile": ("addresses.csv", csv_payload, "text/csv")},
                headers=CENSUS_BATCH_HEADERS,
                timeout=timeout,
            )
            response.raise_for_status()
            parsed_chunk = _parse_census_batch_response(response.text)
        except requests.RequestException as exc:
            first_row = chunk[0][1]
            last_row = chunk[-1][1]
            err_detail = f"{type(exc).__name__}: {exc}"
            chunk_msg = (
                f"U.S. Census Batch Geocoder failed on chunk {chunk_idx + 1}/{total_chunks} "
                f"(rows {first_row}-{last_row}): {err_detail}. "
                "Previously matched chunks were preserved."
            )
            chunk_errors.append(chunk_msg)
            for idx, _, _, _, _, _ in chunk:
                issues[idx] = f"Census batch geocoder error ({type(exc).__name__})"
            continue

        for idx, rec_id, _, _, _, _ in chunk:
            rec = parsed_chunk.get(rec_id)
            if rec is None:
                issues[idx] = "No geocoder result returned for address"
            elif rec.get("matched"):
                lats[idx] = rec["lat"]
                lons[idx] = rec["lon"]
                matched_addrs[idx] = str(rec.get("matched_address", ""))
                sources[idx] = "Census"
                issues[idx] = ""
                census_matched_count += 1
            else:
                issues[idx] = str(rec.get("reason") or "Unmatched street address")

    if progress_callback is not None and total_chunks > 0:
        progress_callback(
            total_chunks,
            total_chunks,
            f"Completed {total_chunks} Census batch chunk(s).",
        )

    nominatim_matched_count = 0
    if use_nominatim_fallback and safe_nominatim_limit > 0:
        unmatched_candidates = [
            idx
            for idx in range(total_rows)
            if not sources[idx] and submitted_addrs[idx] and issues[idx] != "Missing street address"
        ]
        if len(unmatched_candidates) > safe_nominatim_limit:
            omitted = len(unmatched_candidates) - safe_nominatim_limit
            warnings_list.append(
                f"Nominatim fallback is capped at {safe_nominatim_limit} rows per upload; "
                f"{omitted:,} additional unmatched row(s) were not retried."
            )
        retry_indices = unmatched_candidates[:safe_nominatim_limit]
        if retry_indices:
            if nominatim_geocoder is None:
                from simulator.data_access import geocode_location as default_nominatim

                geocoder_fn = default_nominatim
            else:
                geocoder_fn = nominatim_geocoder

            total_retries = len(retry_indices)
            for retry_pos, idx in enumerate(retry_indices):
                if progress_callback is not None:
                    progress_callback(
                        retry_pos,
                        total_retries,
                        f"Retrying unmatched address {retry_pos + 1} of {total_retries} via Nominatim...",
                    )
                if retry_pos > 0 and nominatim_delay_seconds > 0:
                    sleep_fn(nominatim_delay_seconds)
                result = geocoder_fn(submitted_addrs[idx])
                if isinstance(result, dict):
                    lat_val, lat_err = _parse_finite_float(result.get("lat"))
                    lon_val, lon_err = _parse_finite_float(result.get("lon"))
                    if (
                        lat_err is None
                        and lon_err is None
                        and lat_val is not None
                        and lon_val is not None
                    ):
                        lats[idx] = float(lat_val)
                        lons[idx] = float(lon_val)
                        matched_addrs[idx] = str(result.get("label") or submitted_addrs[idx])
                        sources[idx] = "Nominatim"
                        issues[idx] = ""
                        nominatim_matched_count += 1
                        continue
                prior_reason = issues[idx]
                if prior_reason and "Nominatim" not in prior_reason:
                    issues[idx] = f"{prior_reason}; Nominatim fallback unmatched"
                elif not prior_reason:
                    issues[idx] = "Unmatched by U.S. Census and Nominatim"

            if progress_callback is not None:
                progress_callback(
                    total_retries,
                    total_retries,
                    f"Completed Nominatim fallback ({nominatim_matched_count} matched).",
                )

    out_df["_geocoded_lat"] = lats
    out_df["_geocoded_lon"] = lons
    out_df["_submitted_address"] = submitted_addrs
    out_df["_matched_address"] = matched_addrs
    out_df["_geocode_source"] = sources
    out_df["_geocode_issue"] = issues

    matched_count = census_matched_count + nominatim_matched_count
    unmatched_count = total_rows - matched_count

    return GeocodeBatchResult(
        df=out_df,
        total_rows=total_rows,
        matched_count=matched_count,
        census_matched_count=census_matched_count,
        nominatim_matched_count=nominatim_matched_count,
        unmatched_count=unmatched_count,
        chunk_errors=chunk_errors,
        warnings=warnings_list,
    )


def build_geocoded_parsed_upload(
    parsed: ParsedUpload,
    geocode_result: GeocodeBatchResult,
    *,
    name_col: str,
) -> ParsedUpload:
    """Wrap geocoded rows into a ParsedUpload ready for validate_custom_sites."""
    gdf = geocode_result.df
    use_name_col = name_col != AUTO_GENERATE_SITE_NAME and name_col in gdf.columns

    matched_indices: list[int] = []
    matched_row_numbers: list[int] = []
    unmatched_issues: list[dict[str, Any]] = list(parsed.pre_parse_issues)

    for idx, row in enumerate(gdf.to_dict(orient="records")):
        row_num = parsed.row_numbers[idx] if idx < len(parsed.row_numbers) else idx + 1
        source = _clean_cell_text(row.get("_geocode_source"))
        if source:
            matched_indices.append(idx)
            matched_row_numbers.append(row_num)
        else:
            clean_name = _clean_cell_text(row.get(name_col)) if use_name_col else ""
            unmatched_issues.append(
                {
                    "row_number": row_num,
                    "site_name": clean_name,
                    "address": _clean_cell_text(row.get("_submitted_address")),
                    "latitude": "",
                    "longitude": "",
                    "reason": _clean_cell_text(row.get("_geocode_issue"))
                    or "Unmatched street address",
                }
            )

    matched_df = (
        gdf.iloc[matched_indices].reset_index(drop=True)
        if matched_indices
        else gdf.iloc[0:0].copy()
    )
    return ParsedUpload(
        df=matched_df,
        file_format=parsed.file_format,
        total_rows=parsed.total_rows,
        row_numbers=matched_row_numbers,
        pre_parse_issues=unmatched_issues,
        preferred_lat_col="_geocoded_lat",
        preferred_lon_col="_geocoded_lon",
    )


def _parse_finite_float(raw_value: Any) -> tuple[float | None, str | None]:
    if raw_value is None:
        return None, "missing"
    if isinstance(raw_value, bool):
        return None, "non_numeric"
    if isinstance(raw_value, (int, float)):
        fval = float(raw_value)
        return (fval, None) if math.isfinite(fval) else (None, "non_finite")
    try:
        if pd.isna(raw_value):
            return None, "missing"
    except TypeError:
        pass

    text = str(raw_value).strip()
    if not text:
        return None, "missing"
    try:
        fval = float(text)
    except ValueError:
        return None, "non_numeric"
    if not math.isfinite(fval):
        return None, "non_finite"
    return fval, None


def validate_custom_sites(
    parsed: ParsedUpload,
    name_col: str,
    lat_col: str,
    lon_col: str,
    max_sites: int = MAX_CUSTOM_UPLOAD_SITES,
    conus_bounds: tuple[float, float, float, float] = CONUS_BOUNDS,
    address_col: str | None = None,
) -> ValidationResult:
    """Validate uploaded candidate sites for finite WGS84 coordinates within continental U.S. bounds."""
    include_address_issue = bool(
        address_col or any("address" in item for item in parsed.pre_parse_issues)
    )
    issue_columns = (
        ["row_number", "site_name", "address", "latitude", "longitude", "reason"]
        if include_address_issue
        else ["row_number", "site_name", "latitude", "longitude", "reason"]
    )
    valid_columns = ["site_name", "lat", "lon"]

    issues: list[dict[str, Any]] = list(parsed.pre_parse_issues)
    warnings_list: list[str] = []

    if parsed.error:
        warnings_list.append(parsed.error)
        return ValidationResult(
            valid_df=pd.DataFrame(columns=valid_columns),
            issues_df=pd.DataFrame(issues, columns=issue_columns),
            total_rows=parsed.total_rows,
            valid_count=0,
            skipped_count=len(issues),
            warnings=warnings_list,
        )

    if (
        not lat_col
        or not lon_col
        or lat_col not in parsed.df.columns
        or lon_col not in parsed.df.columns
    ):
        warnings_list.append(
            "Select both a Latitude column and a Longitude column to validate sites."
        )
        return ValidationResult(
            valid_df=pd.DataFrame(columns=valid_columns),
            issues_df=pd.DataFrame(issues, columns=issue_columns),
            total_rows=parsed.total_rows,
            valid_count=0,
            skipped_count=len(issues),
            warnings=warnings_list,
        )

    if lat_col == lon_col:
        warnings_list.append(
            "Latitude and Longitude are mapped to the same column. Select distinct coordinate columns."
        )
        return ValidationResult(
            valid_df=pd.DataFrame(columns=valid_columns),
            issues_df=pd.DataFrame(issues, columns=issue_columns),
            total_rows=parsed.total_rows,
            valid_count=0,
            skipped_count=parsed.total_rows,
            warnings=warnings_list,
        )

    conus_min_lon, conus_min_lat, conus_max_lon, conus_max_lat = conus_bounds
    use_name_col = name_col != AUTO_GENERATE_SITE_NAME and name_col in parsed.df.columns

    valid_rows: list[dict[str, Any]] = []
    capped_count = 0

    for idx, row in enumerate(parsed.df.to_dict(orient="records")):
        row_num = parsed.row_numbers[idx] if idx < len(parsed.row_numbers) else idx + 1

        raw_name = row.get(name_col, "") if use_name_col else ""
        clean_name = ""
        if raw_name is not None:
            try:
                is_na = bool(pd.isna(raw_name))
            except TypeError:
                is_na = False
            if not is_na:
                clean_name = str(raw_name).strip()
        site_name = clean_name if clean_name else f"Custom Site {row_num}"

        raw_lat = row.get(lat_col)
        raw_lon = row.get(lon_col)
        lat_val, lat_err = _parse_finite_float(raw_lat)
        lon_val, lon_err = _parse_finite_float(raw_lon)

        reason: str | None = None
        if lat_err == "missing" and lon_err == "missing":
            reason = "Missing latitude and longitude"
        elif lat_err == "missing":
            reason = "Missing latitude"
        elif lon_err == "missing":
            reason = "Missing longitude"
        elif lat_err is not None or lon_err is not None:
            reason = "Non-numeric or non-finite coordinate value"
        else:
            assert lat_val is not None and lon_val is not None
            swapped_in_conus = (
                conus_min_lat <= lon_val <= conus_max_lat
                and conus_min_lon <= lat_val <= conus_max_lon
            )
            if not (-90.0 <= lat_val <= 90.0 and -180.0 <= lon_val <= 180.0):
                if swapped_in_conus:
                    reason = "Coordinates appear swapped (latitude and longitude reversed)"
                else:
                    reason = "Out-of-range WGS84 coordinates (lat must be -90..90, lon -180..180)"
            elif not (
                conus_min_lat <= lat_val <= conus_max_lat
                and conus_min_lon <= lon_val <= conus_max_lon
            ):
                if swapped_in_conus:
                    reason = "Coordinates appear swapped (latitude and longitude reversed)"
                else:
                    reason = (
                        "Outside continental U.S. bounds "
                        f"(lat {conus_min_lat}..{conus_max_lat}, lon {conus_min_lon}..{conus_max_lon})"
                    )

        if reason is not None:
            issue_record: dict[str, Any] = {
                "row_number": row_num,
                "site_name": clean_name,
                "latitude": "" if raw_lat is None else str(raw_lat),
                "longitude": "" if raw_lon is None else str(raw_lon),
                "reason": reason,
            }
            if include_address_issue:
                issue_record["address"] = (
                    _clean_cell_text(row.get(address_col))
                    if address_col and address_col in parsed.df.columns
                    else ""
                )
            issues.append(issue_record)
            continue

        assert lat_val is not None and lon_val is not None
        if len(valid_rows) >= max_sites:
            capped_count += 1
            continue

        valid_rows.append(
            {
                "site_name": site_name,
                "lat": float(lat_val),
                "lon": float(lon_val),
            }
        )

    if capped_count > 0:
        warnings_list.append(
            f"Upload exceeded the {max_sites:,}-site cap; scored the first {max_sites:,} valid sites "
            f"and omitted {capped_count:,} additional valid row(s)."
        )

    issues_sorted = sorted(issues, key=lambda item: int(item.get("row_number", 0)))
    return ValidationResult(
        valid_df=pd.DataFrame(valid_rows, columns=valid_columns),
        issues_df=pd.DataFrame(issues_sorted, columns=issue_columns),
        total_rows=parsed.total_rows,
        valid_count=len(valid_rows),
        skipped_count=len(issues_sorted),
        capped_count=capped_count,
        warnings=warnings_list,
    )


def export_validation_issues_csv(issues_df: pd.DataFrame | None) -> bytes:
    """Export skipped row validation issues as a UTF-8 CSV report."""
    if issues_df is None or issues_df.empty:
        return b""
    renamed = issues_df.rename(
        columns={
            "row_number": "Row Number",
            "site_name": "Site Name",
            "address": "Submitted Address",
            "latitude": "Latitude Value",
            "longitude": "Longitude Value",
            "reason": "Validation Issue",
        }
    )
    sanitized = sanitize_dataframe_for_csv(renamed)
    return sanitized.to_csv(index=False).encode("utf-8")


def export_geocoded_sites_csv(
    valid_df: pd.DataFrame | None,
    geocode_result: GeocodeBatchResult | None = None,
) -> bytes:
    """Export validated geocoded sites with lat/lon coordinates as a reusable UTF-8 CSV."""
    if valid_df is None or valid_df.empty:
        return b""

    export_df = valid_df[["site_name", "lat", "lon"]].copy()
    if geocode_result is not None and not geocode_result.df.empty:
        meta_lookup: dict[tuple[float, float], list[dict[str, str]]] = {}
        for rec in geocode_result.df.to_dict(orient="records"):
            lat_val, lat_err = _parse_finite_float(rec.get("_geocoded_lat"))
            lon_val, lon_err = _parse_finite_float(rec.get("_geocoded_lon"))
            if lat_err is None and lon_err is None and lat_val is not None and lon_val is not None:
                key = (round(lat_val, 6), round(lon_val, 6))
                meta_lookup.setdefault(key, []).append(
                    {
                        "submitted_address": _clean_cell_text(rec.get("_submitted_address")),
                        "matched_address": _clean_cell_text(rec.get("_matched_address")),
                        "geocode_source": _clean_cell_text(rec.get("_geocode_source")),
                    }
                )
        submitted_col: list[str] = []
        matched_col: list[str] = []
        source_col: list[str] = []
        for row in export_df.to_dict(orient="records"):
            key = (round(float(row["lat"]), 6), round(float(row["lon"]), 6))
            bucket = meta_lookup.get(key)
            meta = bucket.pop(0) if bucket else {}
            submitted_col.append(meta.get("submitted_address", ""))
            matched_col.append(meta.get("matched_address", ""))
            source_col.append(meta.get("geocode_source", ""))
        export_df["submitted_address"] = submitted_col
        export_df["matched_address"] = matched_col
        export_df["geocode_source"] = source_col

    sanitized = sanitize_dataframe_for_csv(export_df)
    return sanitized.to_csv(index=False).encode("utf-8")


def build_buffered_bounding_polygon(
    valid_df: pd.DataFrame | None,
    min_buffer_deg: float = 0.25,
    conus_bounds: tuple[float, float, float, float] = CONUS_BOUNDS,
) -> Polygon | None:
    """Build a buffered bounding polygon around validated points, clamped to CONUS bounds."""
    if valid_df is None or valid_df.empty:
        return None

    min_lon = float(valid_df["lon"].min())
    max_lon = float(valid_df["lon"].max())
    min_lat = float(valid_df["lat"].min())
    max_lat = float(valid_df["lat"].max())

    span = max(max_lon - min_lon, max_lat - min_lat)
    buffer_deg = max(float(min_buffer_deg), min(0.6, span * 0.12))

    conus_min_lon, conus_min_lat, conus_max_lon, conus_max_lat = conus_bounds
    poly_min_lon = max(conus_min_lon, min_lon - buffer_deg)
    poly_min_lat = max(conus_min_lat, min_lat - buffer_deg)
    poly_max_lon = min(conus_max_lon, max_lon + buffer_deg)
    poly_max_lat = min(conus_max_lat, max_lat + buffer_deg)

    if poly_max_lon <= poly_min_lon:
        poly_max_lon = min(conus_max_lon, poly_min_lon + 0.05)
    if poly_max_lat <= poly_min_lat:
        poly_max_lat = min(conus_max_lat, poly_min_lat + 0.05)

    return box(poly_min_lon, poly_min_lat, poly_max_lon, poly_max_lat)


def serialize_custom_points_payload(valid_df: pd.DataFrame | None) -> str:
    """Serialize validated custom points into a deterministic JSON string for PostGIS binding."""
    if valid_df is None or valid_df.empty:
        return "[]"
    records = [
        {
            "site_name": str(row["site_name"]),
            "lat": round(float(row["lat"]), 6),
            "lon": round(float(row["lon"]), 6),
        }
        for row in valid_df[["site_name", "lat", "lon"]].to_dict(orient="records")
    ]
    return json.dumps(records, ensure_ascii=False, separators=(",", ":"))
