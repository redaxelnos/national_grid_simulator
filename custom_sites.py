"""CSV and GeoJSON custom candidate-site upload parsing, validation, and spatial framing helpers.

Uses only Python stdlib, pandas, and shapely so runtime dependencies in
requirements.txt remain unchanged. Uploaded data is processed strictly in memory
and never persisted across sessions or written to PostGIS tables.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from shapely.geometry import Polygon, box

from shortlist_utils import sanitize_dataframe_for_csv

MAX_CUSTOM_UPLOAD_SITES = 5000
MAX_CUSTOM_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
AUTO_GENERATE_SITE_NAME = "(Auto-generate)"
CONUS_BOUNDS: tuple[float, float, float, float] = (-125.5, 24.0, -66.5, 49.5)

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
    "location_name",
    "locationname",
    "location",
    "station_name",
    "stationname",
    "station",
    "title",
    "label",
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
) -> dict[str, str]:
    """Auto-detect site name, latitude, and longitude columns from available headers."""
    col_list = [str(c) for c in columns]
    norm_to_orig: dict[str, str] = {}
    for col in col_list:
        key = _normalize_col_key(col)
        if key not in norm_to_orig:
            norm_to_orig[key] = col

    def _match(candidates: tuple[str, ...]) -> str | None:
        for cand in candidates:
            if cand in norm_to_orig:
                return norm_to_orig[cand]
        for col in col_list:
            key = _normalize_col_key(col)
            for cand in candidates:
                if len(cand) >= 3 and (key.endswith(f"_{cand}") or key.startswith(f"{cand}_")):
                    return col
        return None

    lat_col = preferred_lat if preferred_lat in col_list else _match(_LAT_CANDIDATES)
    lon_col = preferred_lon if preferred_lon in col_list else _match(_LON_CANDIDATES)

    if lat_col is None and col_list:
        lat_col = col_list[0]
    if lon_col is None and col_list:
        non_lat = [c for c in col_list if c != lat_col]
        lon_col = non_lat[0] if non_lat else col_list[0]

    name_col = _match(_SITE_NAME_CANDIDATES)
    if name_col in (lat_col, lon_col):
        name_col = None
    if name_col is None:
        other_cols = [c for c in col_list if c not in (lat_col, lon_col)]
        name_col = other_cols[0] if other_cols else AUTO_GENERATE_SITE_NAME

    return {
        "site_name": name_col,
        "lat": lat_col or "",
        "lon": lon_col or "",
    }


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
) -> ValidationResult:
    """Validate uploaded candidate sites for finite WGS84 coordinates within continental U.S. bounds."""
    issue_columns = ["row_number", "site_name", "latitude", "longitude", "reason"]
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
            issues.append(
                {
                    "row_number": row_num,
                    "site_name": clean_name,
                    "latitude": "" if raw_lat is None else str(raw_lat),
                    "longitude": "" if raw_lon is None else str(raw_lon),
                    "reason": reason,
                }
            )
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
            "latitude": "Latitude Value",
            "longitude": "Longitude Value",
            "reason": "Validation Issue",
        }
    )
    sanitized = sanitize_dataframe_for_csv(renamed)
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
