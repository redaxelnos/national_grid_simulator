"""Unit tests for PyDeck layer column projection and PostGIS transmission simplification."""

from __future__ import annotations

import json
import re
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

import national_grid_simulator as ngs
from grid_domain.legends import build_tooltip_html


def _make_full_candidates_df(count: int = 3) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "site_name": f"Station {i}",
                "source_lon": -97.5 + i * 0.02,
                "source_lat": 30.2 + i * 0.02,
                "nearest_charger": f"Hub {i}",
                "nearest_charger_ports": 8,
                "nearest_charger_network": "Tesla",
                "target_lon": -97.45 + i * 0.02,
                "target_lat": 30.25 + i * 0.02,
                "dist_miles": 2.45 + i * 0.1,
                "trans_dist_miles": 0.85,
                "tract_geoid": f"48453000{i:03d}",
                "is_j40_dac": True,
                "is_30c_eligible": True,
                "tract_low_income": True,
                "tract_non_urban": False,
                "j40_status": "Justice40 DAC",
                "section_30c_status": "Eligible (30C)",
                "section_30c_basis": "Low-income community",
                "qualification_basis": "CEJST v1.0",
                "dataset_vintage": "CEJST v1.0 / IRS 30C (2020 Tracts)",
                "site_iso_code": "ERCO",
                "site_iso_name": "ERCOT (Texas)",
                "site_region_load": 74.2,
                "site_load_is_live": True,
                "site_load_source": "EIA-930",
                "site_load_display": "74.2% (Live EIA-930)",
                "real_grid_stress": 82.5,
                "dist_miles_str": f"{2.45 + i * 0.1:.2f}",
                "trans_dist_miles_str": "0.85",
                "stress_display": "82.5 / 100",
                "elevation": 990.0,
                "status": "Critical Transmission Constraint",
                "insight": "Utility make-ready required.",
                "pillar_color": [255, 107, 158, 255],
                "arc_color": [255, 107, 158, 210],
                "arc_target_color": [86, 227, 159, 210],
                "site_title": f"Station {i}",
            }
            for i in range(count)
        ]
    )


def _make_full_chargers_df(count: int = 3) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "station_name": f"Active Hub {i}",
                "ports": 12,
                "ev_network": "Electrify America",
                "lon": -97.45 + i * 0.02,
                "lat": 30.25 + i * 0.02,
                "site_iso_code": "ERCO",
                "site_iso_name": "ERCOT (Texas)",
                "site_region_load": 74.2,
                "site_load_is_live": True,
                "site_load_source": "EIA-930",
                "site_load_display": "74.2% (Live EIA-930)",
                "ports_display": "12 ports",
                "site_title": f"Active Hub {i}",
                "status": "Active DC Fast-Charging Hub",
                "j40_status": "N/A (Existing Infrastructure)",
                "dist_miles": 0.0,
                "trans_dist_miles": 0.0,
                "dist_miles_str": "0.00",
                "trans_dist_miles_str": "0.00",
                "stress_display": "Active Hub",
                "insight": "Regional anchor station.",
                "color_core": [86, 227, 159, 255],
                "color_halo": [86, 227, 159, 180],
            }
            for i in range(count)
        ]
    )


def _make_transmission_df() -> pd.DataFrame:
    rows = [
        (
            500,
            json.dumps(
                {
                    "type": "LineString",
                    "coordinates": [[-97.61234567, 30.11234567], [-97.41234567, 30.31234567]],
                }
            ),
        ),
        (
            138,
            json.dumps(
                {
                    "type": "LineString",
                    "coordinates": [[-97.7, 30.0], [-97.5, 30.2]],
                }
            ),
        ),
    ]
    return ngs.extract_transmission_paths(rows)


def _layer_columns(layer: object) -> set[str]:
    data = layer.data
    if isinstance(data, pd.DataFrame):
        return set(data.columns)
    assert isinstance(data, list) and data
    return set(data[0].keys())


def test_build_viewport_deck_layers_projects_exact_allowlisted_columns() -> None:
    cand_df = _make_full_candidates_df(4)
    chg_df = _make_full_chargers_df(4)
    trans_df = _make_transmission_df()

    cand_cols_before = list(cand_df.columns)
    chg_cols_before = list(chg_df.columns)
    trans_cols_before = list(trans_df.columns)

    layers, lod_notes = ngs.build_viewport_deck_layers(
        trans_df=trans_df,
        candidates_df=cand_df,
        chargers_df=chg_df,
        show_transmission=True,
        show_arcs=True,
        show_candidates=True,
        show_chargers=True,
        zoom=6.0,
        render_mode="Bucketed LOD Columns (Fastest)",
        is_stress_mode=True,
    )

    by_id = {layer.id: layer for layer in layers}
    assert set(by_id.keys()) == {
        "transmission_lines_layer",
        "charger_distance_arcs",
        "candidate_sites",
        "charger_halo",
        "charger_core",
    }

    assert _layer_columns(by_id["candidate_sites"]) == set(ngs.CANDIDATE_LAYER_COLUMNS)
    assert len(_layer_columns(by_id["candidate_sites"])) == 16

    assert _layer_columns(by_id["charger_core"]) == set(ngs.CHARGER_CORE_LAYER_COLUMNS)
    assert len(_layer_columns(by_id["charger_core"])) == 12

    assert _layer_columns(by_id["charger_halo"]) == set(ngs.CHARGER_HALO_LAYER_COLUMNS)
    assert len(_layer_columns(by_id["charger_halo"])) == 3

    assert _layer_columns(by_id["charger_distance_arcs"]) == set(ngs.ARC_LAYER_COLUMNS)
    assert len(_layer_columns(by_id["charger_distance_arcs"])) == 8

    assert _layer_columns(by_id["transmission_lines_layer"]) == set(ngs.TRANSMISSION_LAYER_COLUMNS)
    assert len(_layer_columns(by_id["transmission_lines_layer"])) == 3
    # Voltage filter at zoom < 6.5 should still have filtered to >= 230 kV before projecting
    assert lod_notes["transmission_rendered"] == 1

    # Source DataFrames must remain intact for downstream KPIs and shortlist exports
    assert list(cand_df.columns) == cand_cols_before
    assert list(chg_df.columns) == chg_cols_before
    assert list(trans_df.columns) == trans_cols_before


def test_project_layer_df_guards_optional_and_required_columns() -> None:
    df = pd.DataFrame(
        {
            "source_lon": [-97.5],
            "source_lat": [30.2],
            "pillar_color": [[255, 107, 158, 255]],
            "unused_col": ["drop me"],
        }
    )
    projected = ngs._project_layer_df(
        df,
        ngs.CANDIDATE_LAYER_COLUMNS,
        required_visual_columns=ngs.CANDIDATE_SCATTER_REQUIRED_COLUMNS,
        layer_id="candidate_sites",
    )
    assert list(projected.columns) == ["source_lon", "source_lat", "pillar_color"]

    with pytest.raises(ValueError, match="Missing required visual columns"):
        ngs._project_layer_df(
            df.drop(columns=["pillar_color"]),
            ngs.CANDIDATE_LAYER_COLUMNS,
            required_visual_columns=ngs.CANDIDATE_SCATTER_REQUIRED_COLUMNS,
            layer_id="candidate_sites",
        )


def test_tooltip_placeholders_exist_in_pickable_layer_allowlists() -> None:
    tooltip_html = build_tooltip_html(include_iso_telemetry=True)
    placeholders = set(re.findall(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}", tooltip_html))
    assert placeholders, "Expected tooltip placeholders in build_tooltip_html"

    missing_candidate = placeholders - set(ngs.CANDIDATE_LAYER_COLUMNS)
    missing_charger = placeholders - set(ngs.CHARGER_CORE_LAYER_COLUMNS)
    assert not missing_candidate, f"Missing tooltip fields in candidate_sites: {missing_candidate}"
    assert not missing_charger, f"Missing tooltip fields in charger_core: {missing_charger}"


def test_parse_map_selection_and_dossier_fields_preserved_in_projected_layers() -> None:
    cand_df = _make_full_candidates_df(2)
    chg_df = _make_full_chargers_df(2)
    trans_df = _make_transmission_df()

    layers, _ = ngs.build_viewport_deck_layers(
        trans_df=trans_df,
        candidates_df=cand_df,
        chargers_df=chg_df,
        show_transmission=False,
        show_arcs=False,
        show_candidates=True,
        show_chargers=True,
        zoom=7.0,
        render_mode="Bucketed LOD Columns (Fastest)",
        is_stress_mode=True,
    )
    by_id = {layer.id: layer for layer in layers}
    cand_record = by_id["candidate_sites"].data[0]
    chg_record = by_id["charger_core"].data[0]

    cand_sel = SimpleNamespace(selection={"objects": {"candidate_sites": [cand_record]}})
    parsed_cand, cand_type = ngs.parse_map_selection(cand_sel)
    assert cand_type == "candidate"
    assert parsed_cand is not None
    for field in (
        "source_lat",
        "source_lon",
        "site_title",
        "dist_miles",
        "nearest_charger",
        "target_lat",
        "target_lon",
    ):
        assert field in parsed_cand
        assert parsed_cand[field] is not None

    chg_sel = SimpleNamespace(selection={"objects": {"charger_core": [chg_record]}})
    parsed_chg, chg_type = ngs.parse_map_selection(chg_sel)
    assert chg_type == "charger"
    assert parsed_chg is not None
    for field in ("lat", "lon", "site_title", "dist_miles"):
        assert field in parsed_chg
        assert parsed_chg[field] is not None


def test_transmission_query_uses_simplify_preserve_topology_and_precision_rounding() -> None:
    normalized_sql = " ".join(ngs.TRANSMISSION_QUERY.split())
    assert "ST_SimplifyPreserveTopology(transmission_lines.geometry, %s)" in normalized_sql
    assert re.search(
        r"ST_AsGeoJSON\(\s*ST_SimplifyPreserveTopology\(transmission_lines\.geometry,\s*%s\),\s*5\s*\)",
        normalized_sql,
    )

    executed: list[tuple[str, tuple[object, ...]]] = []

    class _FakeCursor:
        def __enter__(self) -> _FakeCursor:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def execute(self, sql: str, params: tuple[object, ...]) -> None:
            executed.append((sql, params))

        def fetchall(self) -> list[tuple[int, str]]:
            return [
                (
                    500,
                    json.dumps(
                        {
                            "type": "LineString",
                            "coordinates": [[-97.1234567, 30.9876543], [-97.2345678, 30.8765432]],
                        }
                    ),
                )
            ]

    class _FakeConn:
        def cursor(self) -> _FakeCursor:
            return _FakeCursor()

    @contextmanager
    def _fake_db_conn():
        yield _FakeConn()

    ngs.fetch_transmission_lines.clear()
    with patch.object(ngs, "get_db_connection", _fake_db_conn):
        trans_df, truncated = ngs.fetch_transmission_lines(
            '{"type":"Polygon","coordinates":[]}',
            transmission_cap=10,
            simplify_tolerance=0.0025,
        )

    assert not truncated
    assert len(executed) == 1
    assert executed[0][1] == ('{"type":"Polygon","coordinates":[]}', 0.0025, 11)
    assert trans_df.iloc[0]["path"] == [[-97.12346, 30.98765], [-97.23457, 30.87654]]


def test_extract_transmission_paths_rounds_coordinates_and_preserves_endpoints() -> None:
    short_segment = [[-97.123456789, 30.987654321], [-97.234567891, 30.876543219]]
    long_line = [[-98.0 + i * 0.01111111, 30.0 + i * 0.02222222] for i in range(10)]
    rows = [
        (500, json.dumps({"type": "LineString", "coordinates": short_segment})),
        (
            230,
            json.dumps(
                {
                    "type": "MultiLineString",
                    "coordinates": [long_line, [[-98.0, 30.0]]],  # 1-vertex degenerate skipped
                }
            ),
        ),
    ]

    trans_df = ngs.extract_transmission_paths(rows, simplify_step=3)
    assert len(trans_df) == 2

    # Short 2-vertex segment keeps both endpoints rounded to 5 decimals
    assert trans_df.iloc[0]["path"] == [[-97.12346, 30.98765], [-97.23457, 30.87654]]

    # Sampled long line preserves both start and end endpoints rounded to 5 decimals
    sampled_path = trans_df.iloc[1]["path"]
    assert sampled_path[0] == [round(long_line[0][0], 5), round(long_line[0][1], 5)]
    assert sampled_path[-1] == [round(long_line[-1][0], 5), round(long_line[-1][1], 5)]
    assert len(sampled_path) < len(long_line)


def test_uncapped_scatterplot_candidate_branch_projects_allowlist() -> None:
    cand_df = _make_full_candidates_df(4)
    chg_df = _make_full_chargers_df(2)
    trans_df = _make_transmission_df()

    with patch.object(ngs, "MAX_SAFE_ARCS", 2):
        layers, _ = ngs.build_viewport_deck_layers(
            trans_df=trans_df,
            candidates_df=cand_df,
            chargers_df=chg_df,
            show_transmission=False,
            show_arcs=False,
            show_candidates=True,
            show_chargers=False,
            zoom=7.0,
            render_mode="Uncapped Scatter / Columns (All Points)",
            is_stress_mode=True,
            uncapped_all_points=True,
        )

    assert len(layers) == 1
    assert layers[0].id == "candidate_sites"
    assert layers[0].type == "ScatterplotLayer"
    assert _layer_columns(layers[0]) == set(ngs.CANDIDATE_LAYER_COLUMNS)
    assert len(_layer_columns(layers[0])) == 16
