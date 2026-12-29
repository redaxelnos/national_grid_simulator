"""Compatibility shim binding National defaults to ``ev_grid_shared.shortlist``
with CSV formula-injection neutralization.
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd
from ev_grid_shared import shortlist as _impl

INTERNAL_RENDER_COLUMNS = _impl.INTERNAL_RENDER_COLUMNS
DEFAULT_WEIGHTS = _impl.NATIONAL_DEFAULT_WEIGHTS
SHORTLIST_DISPLAY_COLUMNS = _impl.NATIONAL_SHORTLIST_DISPLAY_COLUMNS
EXPORT_COLUMN_LABELS = _impl.NATIONAL_EXPORT_COLUMN_LABELS
min_max_normalize = _impl.min_max_normalize

CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_PLAIN_NEGATIVE_NUMBER_RE = re.compile(r"-\d+(?:\.\d+)?")
_EMBEDDED_NEWLINE_FORMULA_RE = re.compile(r"(\r\n|\r|\n)(?=[ ]*[=+\-@\t\r])")


def compute_suitability_scores(df: Any, weights: Any = None) -> Any:
    return _impl.compute_suitability_scores(df, DEFAULT_WEIGHTS if weights is None else weights)


def prepare_export_dataframe(ranked_df: Any, display_columns: Any = None) -> Any:
    cols = SHORTLIST_DISPLAY_COLUMNS if display_columns is None else display_columns
    return _impl.prepare_export_dataframe(ranked_df, display_columns=cols)


def sanitize_csv_cell(value: Any) -> Any:
    """Neutralize spreadsheet formula triggers in CSV string cells.

    Non-string values (such as ``int``, ``float``, ``None``, and ``NaN``) and
    plain negative numeric strings (such as ``"-79.9959"``) are preserved
    unchanged so numeric columns and coordinates remain numeric in exported CSV
    files.
    """
    if not isinstance(value, str) or not value:
        return value

    sanitized = _EMBEDDED_NEWLINE_FORMULA_RE.sub(r"\1'", value)

    if _PLAIN_NEGATIVE_NUMBER_RE.fullmatch(sanitized):
        return sanitized

    stripped_spaces = sanitized.lstrip(" ")
    stripped_ws = sanitized.lstrip()
    if (
        sanitized.startswith(CSV_FORMULA_PREFIXES)
        or (stripped_spaces and stripped_spaces.startswith(CSV_FORMULA_PREFIXES))
        or (stripped_ws and stripped_ws.startswith(CSV_FORMULA_PREFIXES))
    ):
        return f"'{sanitized}"

    return sanitized


def sanitize_dataframe_for_csv(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with string cells and headers neutralized for CSV export."""
    sanitized = df.copy()
    sanitized.columns = [sanitize_csv_cell(col) for col in sanitized.columns]
    for col in sanitized.columns:
        dtype = sanitized[col].dtype
        if pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype):
            sanitized[col] = sanitized[col].map(sanitize_csv_cell)
    return sanitized


def export_shortlist_csv(
    ranked_df: Any, display_columns: Any = None, export_labels: Any = None
) -> bytes:
    """Export ranked shortlist as UTF-8 CSV bytes with human-readable sanitized headers."""
    export_df = prepare_export_dataframe(ranked_df, display_columns=display_columns)
    if export_df.empty:
        return b""

    labels = EXPORT_COLUMN_LABELS if export_labels is None else export_labels
    renamed = export_df.rename(
        columns={col: labels.get(col, col.replace("_", " ").title()) for col in export_df.columns}
    )
    sanitized = sanitize_dataframe_for_csv(renamed)
    return sanitized.to_csv(index=False).encode("utf-8")


def export_shortlist_geojson(ranked_df: Any, display_columns: Any = None) -> bytes:
    cols = SHORTLIST_DISPLAY_COLUMNS if display_columns is None else display_columns
    return _impl.export_shortlist_geojson(ranked_df, display_columns=cols)
