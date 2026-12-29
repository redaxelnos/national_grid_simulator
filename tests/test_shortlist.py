"""Tests for ranked candidate shortlist scoring, CSV/GeoJSON export, and app integration."""

from __future__ import annotations

import ast
import csv
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shortlist_utils import (  # noqa: E402
    DEFAULT_WEIGHTS,
    INTERNAL_RENDER_COLUMNS,
    compute_suitability_scores,
    export_shortlist_csv,
    export_shortlist_geojson,
    min_max_normalize,
    sanitize_csv_cell,
    sanitize_dataframe_for_csv,
)


def _sample_national_candidates() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "site_name": "Corridor Hub A",
                "site_title": "Corridor Hub A",
                "status": "EV Desert (>2.0 mi)",
                "dist_miles": 6.5,
                "trans_dist_miles": 0.3,
                "real_grid_stress": 82.0,
                "stress_score_str": "82.0",
                "is_j40_dac": True,
                "j40_status": "Yes (Priority Funding Eligible)",
                "source_lat": 40.4406,
                "source_lon": -79.9959,
                "nearest_charger": "Downtown DCFC",
                "target_lat": 40.4500,
                "target_lon": -79.9900,
                "insight": "High impact EV desert",
                "pillar_color": [255, 45, 85, 230],
                "arc_color": [255, 45, 85, 180],
                "arc_target_color": [0, 255, 136, 250],
                "elevation": 1300.0,
            },
            {
                "site_name": "Metro Station B",
                "site_title": "Metro Station B",
                "status": "Well-Served",
                "dist_miles": 0.4,
                "trans_dist_miles": 3.5,
                "real_grid_stress": 114.8,
                "stress_score_str": "114.8",
                "is_j40_dac": False,
                "j40_status": "No",
                "source_lat": 40.5000,
                "source_lon": -80.0500,
                "nearest_charger": "North DCFC",
                "target_lat": 40.5020,
                "target_lon": -80.0510,
                "insight": "Low priority",
                "pillar_color": [0, 229, 255, 160],
                "arc_color": [0, 229, 255, 80],
                "arc_target_color": [0, 255, 136, 250],
                "elevation": 80.0,
            },
        ]
    )


def test_min_max_normalize_handles_edge_cases():
    assert list(min_max_normalize(pd.Series([3.14]))) == [0.5]
    assert list(min_max_normalize(pd.Series([7.0, 7.0]), invert=True)) == [0.5, 0.5]
    assert list(min_max_normalize(pd.Series([np.nan, np.nan]))) == [0.5, 0.5]
    assert pytest.approx(list(min_max_normalize(pd.Series([0.0, 5.0, 10.0])))) == [0.0, 0.5, 1.0]
    assert pytest.approx(list(min_max_normalize(pd.Series([0.0, 5.0, 10.0]), invert=True))) == [
        1.0,
        0.5,
        0.0,
    ]


def test_suitability_scores_deterministic_and_sensitive_to_weights():
    df = _sample_national_candidates()
    r1 = compute_suitability_scores(df, DEFAULT_WEIGHTS)
    r2 = compute_suitability_scores(df.iloc[::-1], DEFAULT_WEIGHTS)

    assert list(r1["site_title"]) == list(r2["site_title"])
    assert list(r1["suitability_score"]) == list(r2["suitability_score"])
    assert list(r1["rank"]) == [1, 2]
    assert r1["suitability_score"].between(0.0, 100.0).all()
    assert r1.iloc[0]["site_title"] == "Corridor Hub A"

    zero_ranked = compute_suitability_scores(
        df, {"ev_desert": 0.0, "grid_proximity": 0.0, "justice40": 0.0}
    )
    assert (zero_ranked["suitability_score"] == 0.0).all()


def test_csv_and_geojson_exports_exclude_rendering_columns():
    ranked = compute_suitability_scores(_sample_national_candidates(), DEFAULT_WEIGHTS)

    csv_text = export_shortlist_csv(ranked).decode("utf-8")
    reader = csv.DictReader(io.StringIO(csv_text))
    headers = reader.fieldnames or []
    rows = list(reader)

    assert len(rows) == 2
    assert "Rank" in headers
    assert "Site Name" in headers
    assert "Suitability Score (0-100)" in headers
    for forbidden in INTERNAL_RENDER_COLUMNS:
        assert forbidden not in headers
        assert forbidden.replace("_", " ").title() not in headers

    fc = json.loads(export_shortlist_geojson(ranked).decode("utf-8"))
    assert fc["type"] == "FeatureCollection"
    assert len(fc["features"]) == 2
    f0 = fc["features"][0]
    assert f0["geometry"] == {"type": "Point", "coordinates": [-79.9959, 40.4406]}
    for forbidden in INTERNAL_RENDER_COLUMNS:
        assert forbidden not in f0["properties"]


def test_empty_dataset_export_is_safe():
    empty = pd.DataFrame(columns=list(_sample_national_candidates().columns))
    ranked = compute_suitability_scores(empty, DEFAULT_WEIGHTS)
    assert ranked.empty
    assert export_shortlist_csv(ranked) == b""
    assert json.loads(export_shortlist_geojson(ranked).decode("utf-8")) == {
        "type": "FeatureCollection",
        "features": [],
    }


def test_performance_1000_rows_under_500ms():
    rng = np.random.default_rng(123)
    n = 1000
    large_df = pd.DataFrame(
        {
            "site_name": [f"Station {i:04d}" for i in range(n)],
            "site_title": [f"Station {i:04d}" for i in range(n)],
            "status": ["EV Desert (>2.0 mi)"] * n,
            "dist_miles": rng.uniform(0.1, 12.0, n),
            "trans_dist_miles": rng.uniform(0.1, 8.0, n),
            "real_grid_stress": rng.uniform(60.0, 140.0, n),
            "is_j40_dac": rng.choice([True, False], n),
            "j40_status": ["Yes (Priority Funding Eligible)"] * n,
            "source_lat": rng.uniform(30.0, 45.0, n),
            "source_lon": rng.uniform(-115.0, -75.0, n),
            "nearest_charger": ["Anchor Hub"] * n,
            "pillar_color": [[255, 45, 85, 230]] * n,
            "arc_color": [[255, 45, 85, 180]] * n,
            "arc_target_color": [[0, 255, 136, 250]] * n,
            "elevation": rng.uniform(40.0, 1500.0, n),
        }
    )

    start = time.perf_counter()
    ranked = compute_suitability_scores(large_df, DEFAULT_WEIGHTS)
    csv_bytes = export_shortlist_csv(ranked)
    geojson_bytes = export_shortlist_geojson(ranked)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    assert len(ranked) == n
    assert len(csv_bytes) > 0
    assert len(geojson_bytes) > 0
    assert elapsed_ms < 500.0, f"Scoring + export took {elapsed_ms:.1f} ms (>= 500 ms budget)"


def test_national_simulator_app_wires_draw_export_dataframe_and_downloads():
    source = (REPO_ROOT / "national_grid_simulator.py").read_text(encoding="utf-8")
    tree = ast.parse(source)

    draw_export_true = False
    dataframe_selectable = False
    download_buttons = 0

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "Draw":
                for kw in node.keywords:
                    if (
                        kw.arg == "export"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is True
                    ):
                        draw_export_true = True
            if isinstance(node.func, ast.Attribute) and node.func.attr == "dataframe":
                kw_map = {kw.arg: kw.value for kw in node.keywords}
                on_sel = kw_map.get("on_select")
                sel_mode = kw_map.get("selection_mode")
                if (
                    isinstance(on_sel, ast.Constant)
                    and on_sel.value == "rerun"
                    and isinstance(sel_mode, ast.Constant)
                    and sel_mode.value == "single-row"
                ):
                    dataframe_selectable = True
            if isinstance(node.func, ast.Attribute) and node.func.attr == "download_button":
                download_buttons += 1

    assert draw_export_true, "Folium Draw control must set export=True"
    assert dataframe_selectable, (
        "st.dataframe must configure on_select='rerun' and selection_mode='single-row'"
    )
    assert download_buttons >= 2, "Expected CSV and GeoJSON st.download_button widgets"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("=SUM(1,2)", "'=SUM(1,2)"),
        ("+1+1", "'+1+1"),
        ("-2+3", "'-2+3"),
        ("@SUM(1,1)", "'@SUM(1,1)"),
        ("\t=SUM(1,2)", "'\t=SUM(1,2)"),
        ("\r=SUM(1,2)", "'\r'=SUM(1,2)"),
        ("  =SUM(2,3) ", "'  =SUM(2,3) "),
        (" \tStation", "' \tStation"),
        ("Safe Hub\n=SUM(3,4)", "Safe Hub\n'=SUM(3,4)"),
        ("Safe Hub\r\n  +1+1", "Safe Hub\r\n'  +1+1"),
        ("-79.9959", "-79.9959"),
        ("-42", "-42"),
        ("Corridor Hub A", "Corridor Hub A"),
        ("", ""),
        (-79.9959, -79.9959),
        (-5, -5),
        (None, None),
    ],
)
def test_sanitize_csv_cell_neutralizes_formulas_and_preserves_numbers(raw, expected):
    assert sanitize_csv_cell(raw) == expected


def test_sanitize_csv_cell_preserves_nan():
    result = sanitize_csv_cell(np.nan)
    assert isinstance(result, float) and np.isnan(result)


def test_sanitize_dataframe_for_csv_preserves_input_dtypes_and_sanitizes_headers():
    original = pd.DataFrame(
        {
            "=Header": ["=SUM(1,2)", None, "Safe"],
            "source_lon": [-79.9959, -80.05, np.nan],
            "rank": [1, 2, 3],
        }
    )
    sanitized = sanitize_dataframe_for_csv(original)

    assert list(original.columns) == ["=Header", "source_lon", "rank"]
    assert original["=Header"].iloc[0] == "=SUM(1,2)"

    assert list(sanitized.columns) == ["'=Header", "source_lon", "rank"]
    assert sanitized["'=Header"].iloc[0] == "'=SUM(1,2)"
    assert pd.isna(sanitized["'=Header"].iloc[1])
    assert sanitized["'=Header"].iloc[2] == "Safe"
    assert pd.api.types.is_float_dtype(sanitized["source_lon"])
    assert pd.api.types.is_integer_dtype(sanitized["rank"])
    assert sanitized["source_lon"].iloc[0] == -79.9959
    assert pd.isna(sanitized["source_lon"].iloc[2])


def test_export_shortlist_csv_neutralizes_formula_injection_and_preserves_geojson():
    df = pd.DataFrame(
        [
            {
                "site_name": "=SUM(1,2)",
                "site_title": "  =SUM(2,3) ",
                "status": "@SUM(1,1)",
                "dist_miles": 6.5,
                "trans_dist_miles": 0.3,
                "real_grid_stress": 82.0,
                "is_j40_dac": True,
                "j40_status": "-2+3",
                "source_lat": 40.4406,
                "source_lon": -79.9959,
                "nearest_charger": "Safe Hub\n=SUM(3,4)",
                "insight": "+1+1",
                "notes": None,
            },
            {
                "site_name": "\t=HYPERLINK(1,2)",
                "site_title": "Corridor Hub B",
                "status": "Well-Served",
                "dist_miles": 0.5,
                "trans_dist_miles": 2.0,
                "real_grid_stress": 95.0,
                "is_j40_dac": False,
                "j40_status": "No",
                "source_lat": 40.5,
                "source_lon": -80.05,
                "nearest_charger": "North DCFC",
                "insight": np.nan,
                "notes": "-79.9959",
            },
        ]
    )

    ranked = compute_suitability_scores(df, DEFAULT_WEIGHTS)
    csv_text = export_shortlist_csv(ranked).decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(csv_text)))

    assert len(rows) == 2
    by_rank = {row["Rank"]: row for row in rows}
    row1 = by_rank["1"]
    row2 = by_rank["2"]

    assert row1["Raw Site Name"] == "'=SUM(1,2)"
    assert row1["Site Name"] == "'  =SUM(2,3) "
    assert row1["Classification"] == "'@SUM(1,1)"
    assert row1["Justice40 DAC Status"] == "'-2+3"
    assert row1["Nearest Active DCFC Hub"] == "Safe Hub\n'=SUM(3,4)"
    assert row1["Executive Insight"] == "'+1+1"
    assert row1["Longitude"] == "-79.9959"
    assert row1["Notes"] == ""

    assert row2["Raw Site Name"] == "'\t=HYPERLINK(1,2)"
    assert row2["Site Name"] == "Corridor Hub B"
    assert row2["Executive Insight"] == ""
    assert row2["Longitude"] == "-80.05"
    assert row2["Notes"] == "-79.9959"

    # GeoJSON must preserve raw unprefixed JSON string values.
    fc = json.loads(export_shortlist_geojson(ranked).decode("utf-8"))
    props1 = fc["features"][0]["properties"]
    assert props1["site_name"] == "=SUM(1,2)"
    assert props1["site_title"] == "  =SUM(2,3) "
    assert props1["nearest_charger"] == "Safe Hub\n=SUM(3,4)"
    assert props1["insight"] == "+1+1"
    assert props1["notes"] is None
