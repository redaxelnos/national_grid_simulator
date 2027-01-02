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
    MAX_COMPARISON_SITES,
    basket_to_dataframe,
    compute_comparison_best_flags,
    compute_suitability_scores,
    export_shortlist_csv,
    export_shortlist_geojson,
    format_coordinates,
    is_site_pinned,
    lookup_ranked_rows_by_keys,
    make_site_key,
    min_max_normalize,
    pin_site_to_basket,
    pin_sites_to_basket,
    sanitize_csv_cell,
    sanitize_dataframe_for_csv,
    sanitize_pinned_site,
    sync_basket_with_ranked_df,
    unpin_site_from_basket,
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
    files = [
        REPO_ROOT / "national_grid_simulator.py",
        *sorted((REPO_ROOT / "simulator").glob("*.py")),
    ]

    draw_export_true = False
    dataframe_selectable = False
    download_buttons = 0

    for py_file in files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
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
                        and sel_mode.value == "multi-row"
                    ):
                        dataframe_selectable = True
                if isinstance(node.func, ast.Attribute) and node.func.attr == "download_button":
                    download_buttons += 1

    assert draw_export_true, "Folium Draw control must set export=True"
    assert dataframe_selectable, (
        "st.dataframe must configure on_select='rerun' and selection_mode='multi-row'"
    )
    assert download_buttons >= 4, (
        "Expected full-ISO and curated comparison CSV/GeoJSON st.download_button widgets"
    )


def _make_site(
    idx: int,
    *,
    score: float = 80.0,
    dist: float = 3.0,
    trans: float = 1.0,
    stress: float = 75.0,
    j40: bool = False,
) -> dict:
    return {
        "rank": idx,
        "site_name": f"Site {idx}",
        "site_title": f"Site {idx}",
        "suitability_score": score,
        "status": "EV Desert (>2.0 mi)" if dist >= 2.0 else "Well-Served",
        "dist_miles": dist,
        "trans_dist_miles": trans,
        "real_grid_stress": stress,
        "is_j40_dac": j40,
        "j40_status": "Yes (Priority Funding Eligible)" if j40 else "No",
        "source_lat": 40.0 + idx * 0.01,
        "source_lon": -79.9 - idx * 0.01,
        "nearest_charger": f"Hub {idx}",
        "pillar_color": [255, 45, 85, 230],
        "arc_color": [255, 45, 85, 180],
        "arc_target_color": [0, 255, 136, 250],
        "elevation": 500.0,
    }


def test_make_site_key_survives_ranking_recalculations():
    df = _sample_national_candidates()
    r_default = compute_suitability_scores(df, DEFAULT_WEIGHTS)
    r_equity = compute_suitability_scores(
        df, {"ev_desert": 0.0, "grid_proximity": 0.0, "justice40": 100.0}
    )

    row_a1 = r_default[r_default["site_title"] == "Corridor Hub A"].iloc[0].to_dict()
    row_a2 = r_equity[r_equity["site_title"] == "Corridor Hub A"].iloc[0].to_dict()
    assert make_site_key(row_a1) == make_site_key(row_a2)
    assert make_site_key(row_a1) == "corridor hub a|40.44060|-79.99590"


def test_comparison_basket_enforces_five_site_cap_with_warning():
    basket: list[dict] = []
    for idx in range(1, MAX_COMPARISON_SITES + 1):
        basket, status, warning = pin_site_to_basket(basket, _make_site(idx))
        assert status == "pinned"
        assert warning is None

    assert len(basket) == 5

    # Re-pinning an existing site refreshes without duplicating or erroring
    basket, dup_status, dup_warning = pin_site_to_basket(basket, _make_site(1, score=95.0))
    assert dup_status == "already_pinned"
    assert dup_warning is None
    assert len(basket) == 5
    assert basket[0]["suitability_score"] == 95.0

    # Pinning a 6th site returns an inline warning and preserves all 5 existing finalists
    existing_keys = [make_site_key(s) for s in basket]
    basket, full_status, full_warning = pin_site_to_basket(basket, _make_site(6))
    assert full_status == "limit_reached"
    assert full_warning is not None
    assert "5/5" in full_warning
    assert [make_site_key(s) for s in basket] == existing_keys


def test_batch_pin_unpin_and_sync_across_filter_and_weight_changes():
    sites = [_make_site(i, score=90.0 - i) for i in range(1, 7)]
    basket, counts, warning = pin_sites_to_basket([], sites)
    assert len(basket) == 5
    assert counts == {"added": 5, "already_pinned": 0, "skipped_limit": 1}
    assert warning is not None
    assert "5-site limit" in warning

    # Unpin Site 2
    key_2 = make_site_key(sites[1])
    basket = unpin_site_from_basket(basket, key_2)
    assert len(basket) == 4
    assert not is_site_pinned(basket, sites[1])

    # Filter narrows ranked_df to only Site 1 (with updated weight/score); Sites 3-5 stay pinned
    filtered_ranked = pd.DataFrame([_make_site(1, score=99.5)])
    synced = sync_basket_with_ranked_df(basket, filtered_ranked)
    assert len(synced) == 4
    assert synced[0]["suitability_score"] == 99.5
    assert [s["site_title"] for s in synced] == ["Site 1", "Site 3", "Site 4", "Site 5"]


def test_compute_comparison_best_flags_highlights_best_per_metric():
    s1 = _make_site(1, score=92.4, dist=6.5, trans=0.3, stress=82.0, j40=True)
    s2 = _make_site(2, score=88.1, dist=4.2, trans=0.8, stress=71.2, j40=True)
    s3 = _make_site(3, score=84.6, dist=3.8, trans=1.1, stress=71.2, j40=False)

    flags = compute_comparison_best_flags([s1, s2, s3])
    k1, k2, k3 = make_site_key(s1), make_site_key(s2), make_site_key(s3)

    assert flags["suitability_score"] == {k1}
    assert flags["dist_miles"] == {k1}
    assert flags["trans_dist_miles"] == {k1}
    assert flags["real_grid_stress"] == {k2, k3}  # lowest grid stress wins (tie highlighted)
    assert flags["is_j40_dac"] == {k1, k2}
    assert format_coordinates(34.0522, -118.2437) == "34.0522° N, 118.2437° W"


def test_curated_comparison_exports_only_pinned_finalists():
    full_ranked = compute_suitability_scores(
        pd.DataFrame([_make_site(i, score=90.0 - i, dist=5.0 - i * 0.5) for i in range(1, 7)]),
        DEFAULT_WEIGHTS,
    )
    selected = [full_ranked.iloc[0].to_dict(), full_ranked.iloc[2].to_dict()]
    basket, _, _ = pin_sites_to_basket([], selected)
    basket_df = basket_to_dataframe(basket)

    csv_text = export_shortlist_csv(basket_df).decode("utf-8")
    reader = csv.DictReader(io.StringIO(csv_text))
    headers = reader.fieldnames or []
    rows = list(reader)

    assert len(rows) == 2
    assert {r["Site Name"] for r in rows} == {
        selected[0]["site_title"],
        selected[1]["site_title"],
    }
    assert "Suitability Score (0-100)" in headers
    assert "site_key" not in headers
    assert "Site Key" not in headers
    for forbidden in INTERNAL_RENDER_COLUMNS:
        assert forbidden not in headers

    fc = json.loads(export_shortlist_geojson(basket_df).decode("utf-8"))
    assert fc["type"] == "FeatureCollection"
    assert len(fc["features"]) == 2
    for feat in fc["features"]:
        assert "site_key" not in feat["properties"]
        for forbidden in INTERNAL_RENDER_COLUMNS:
            assert forbidden not in feat["properties"]


def test_pydeck_layers_include_pinned_comparison_highlight_overlay():
    import national_grid_simulator as ngs

    candidates = _sample_national_candidates()
    pinned = [candidates.iloc[0].to_dict()]

    layers, notes = ngs.build_viewport_deck_layers(
        trans_df=pd.DataFrame(),
        candidates_df=candidates,
        chargers_df=pd.DataFrame(),
        show_transmission=False,
        show_arcs=False,
        show_candidates=True,
        show_chargers=False,
        zoom=8.0,
        render_mode="Bucketed Columns / Scatter (Fast LOD)",
        is_stress_mode=False,
        pinned_sites=pinned,
    )
    layer_ids = [layer.id for layer in layers]
    assert "pinned_comparison_sites" in layer_ids
    assert notes["pinned_rendered"] == 1

    hex_layers, hex_notes = ngs.build_viewport_deck_layers(
        trans_df=pd.DataFrame(),
        candidates_df=candidates,
        chargers_df=pd.DataFrame(),
        show_transmission=False,
        show_arcs=False,
        show_candidates=True,
        show_chargers=False,
        zoom=8.0,
        render_mode="HexagonLayer (All Points)",
        is_stress_mode=False,
        pinned_sites=pinned,
    )
    assert "pinned_comparison_sites" in [layer.id for layer in hex_layers]
    assert hex_notes["pinned_rendered"] == 1


def test_download_buttons_use_deferred_callables_and_ignore_rerun():
    source = (REPO_ROOT / "national_grid_simulator.py").read_text(encoding="utf-8")
    tree = ast.parse(source)

    render_app_fn = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "render_app"
        ),
        None,
    )
    assert render_app_fn is not None, "Expected render_app() function in national_grid_simulator.py"

    nested_defs: dict[str, ast.FunctionDef] = {}
    eager_export_calls: list[str] = []

    def _visit_non_deferred(node: ast.AST) -> None:
        if isinstance(node, ast.FunctionDef) and node is not render_app_fn:
            nested_defs[node.name] = node
            return
        if isinstance(node, ast.Lambda):
            return
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in {
                "export_shortlist_csv",
                "export_shortlist_geojson",
            }:
                eager_export_calls.append(node.func.id)
        for child in ast.iter_child_nodes(node):
            _visit_non_deferred(child)

    _visit_non_deferred(render_app_fn)
    assert not eager_export_calls, (
        f"render_app() must not call shortlist exporters eagerly: {eager_export_calls}"
    )

    download_calls: dict[str, dict[str, ast.AST]] = {}
    for node in ast.walk(render_app_fn):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "download_button"
        ):
            kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
            key_node = kw_map.get("key")
            if isinstance(key_node, ast.Constant) and isinstance(key_node.value, str):
                download_calls[key_node.value] = kw_map

    for expected_key in ("national_download_csv", "national_download_geojson"):
        assert expected_key in download_calls, (
            f"Missing st.download_button with key={expected_key!r}"
        )
        kw_map = download_calls[expected_key]

        on_click_node = kw_map.get("on_click")
        assert isinstance(on_click_node, ast.Constant) and on_click_node.value == "ignore", (
            f"{expected_key} must set on_click='ignore'"
        )

        data_node = kw_map.get("data")
        assert data_node is not None, f"{expected_key} must pass data="
        if isinstance(data_node, ast.Lambda):
            assert len(data_node.args.args) == 0, f"{expected_key} lambda must take zero arguments"
        elif isinstance(data_node, ast.Name) and data_node.id in nested_defs:
            fn_def = nested_defs[data_node.id]
            assert len(fn_def.args.args) == 0, f"{expected_key} callable must take zero arguments"
            for sub in ast.walk(fn_def):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id == "st"
                ):
                    pytest.fail(
                        f"Deferred callable {fn_def.name} must not call Streamlit UI commands"
                    )
        else:
            pytest.fail(
                f"{expected_key} data= must be a zero-argument callable, got {ast.dump(data_node)}"
            )


class _DummyContext:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def metric(self, *args, **kwargs):
        return None

    def success(self, *args, **kwargs):
        return None

    def info(self, *args, **kwargs):
        return None


class _FakeSidebar:
    def header(self, *args, **kwargs):
        return None

    def markdown(self, *args, **kwargs):
        return None

    def caption(self, *args, **kwargs):
        return None

    def success(self, *args, **kwargs):
        return None

    def warning(self, *args, **kwargs):
        return None

    def radio(self, label, options, index=0, **kwargs):
        return options[index]

    def selectbox(self, label, options, index=0, **kwargs):
        return options[index]

    def checkbox(self, label, value=False, **kwargs):
        return value

    def slider(self, label, min_value=None, max_value=None, value=None, **kwargs):
        return value

    def button(self, *args, **kwargs):
        return False

    def expander(self, *args, **kwargs):
        return _DummyContext()

    def form(self, *args, **kwargs):
        return _DummyContext()


class _FakeStreamlit:
    def __init__(self):
        self.session_state: dict = {}
        self.sidebar = _FakeSidebar()
        self.download_buttons: dict[str, dict] = {}

    def set_page_config(self, *args, **kwargs):
        return None

    def markdown(self, *args, **kwargs):
        return None

    def title(self, *args, **kwargs):
        return None

    def subheader(self, *args, **kwargs):
        return None

    def caption(self, *args, **kwargs):
        return None

    def info(self, *args, **kwargs):
        return None

    def warning(self, *args, **kwargs):
        return None

    def error(self, *args, **kwargs):
        return None

    def metric(self, *args, **kwargs):
        return None

    def button(self, *args, **kwargs):
        return False

    def columns(self, spec, **kwargs):
        count = spec if isinstance(spec, int) else len(spec)
        return [_DummyContext() for _ in range(count)]

    def container(self, *args, **kwargs):
        return _DummyContext()

    def empty(self, *args, **kwargs):
        return _DummyContext()

    def expander(self, *args, **kwargs):
        return _DummyContext()

    def spinner(self, *args, **kwargs):
        return _DummyContext()

    def pydeck_chart(self, *args, **kwargs):
        return None

    def dataframe(self, *args, **kwargs):
        return None

    def download_button(self, label, data, **kwargs):
        record = {"label": label, "data": data, **kwargs}
        self.download_buttons[kwargs["key"]] = record
        return False

    def stop(self):
        raise RuntimeError("st.stop() called unexpectedly")


def _run_render_app_with_mocks(
    monkeypatch: pytest.MonkeyPatch,
    candidates_df: pd.DataFrame,
    chargers_df: pd.DataFrame | None = None,
) -> tuple[_FakeStreamlit, dict[str, int]]:
    import national_grid_simulator as ngs

    fake_st = _FakeStreamlit()
    call_counts = {"csv": 0, "geojson": 0}

    if chargers_df is None:
        chargers_df = pd.DataFrame(
            [
                {
                    "site_iso_code": "PJM",
                    "site_iso_name": "PJM Interconnection",
                    "source_lat": 40.44,
                    "source_lon": -79.99,
                }
            ]
        )

    enriched_candidates = candidates_df.copy()
    if not enriched_candidates.empty:
        if "site_iso_code" not in enriched_candidates.columns:
            enriched_candidates["site_iso_code"] = "PJM"
        if "site_iso_name" not in enriched_candidates.columns:
            enriched_candidates["site_iso_name"] = "PJM Interconnection"

    def _spy_csv(df: pd.DataFrame | None) -> bytes:
        call_counts["csv"] += 1
        return export_shortlist_csv(df)

    def _spy_geojson(df: pd.DataFrame | None) -> bytes:
        call_counts["geojson"] += 1
        return export_shortlist_geojson(df)

    monkeypatch.setattr(ngs, "st", fake_st)
    monkeypatch.setattr(ngs, "export_shortlist_csv", _spy_csv)
    monkeypatch.setattr(ngs, "export_shortlist_geojson", _spy_geojson)
    monkeypatch.setattr(
        ngs, "fetch_real_time_grid_load", lambda iso_code: (72.5, True, "Mock EIA-930")
    )
    monkeypatch.setattr(
        ngs,
        "fetch_iso_full_dataset",
        lambda polygon_str, candidate_cap, charger_cap: (
            enriched_candidates,
            chargers_df,
            True,
            [],
        ),
    )
    monkeypatch.setattr(
        ngs,
        "fetch_regional_dataset",
        lambda *args, **kwargs: (
            enriched_candidates,
            chargers_df,
            pd.DataFrame(),
            True,
            [],
            [],
        ),
    )
    monkeypatch.setattr(
        ngs,
        "fetch_transmission_lines",
        lambda polygon_str, transmission_cap: (pd.DataFrame(), []),
    )
    monkeypatch.setattr(
        ngs,
        "enrich_candidate_sites",
        lambda **kwargs: (
            kwargs["df"],
            {"PJM": (72.5, True, "Mock EIA-930")},
            "EV Desert Sites",
            len(kwargs["df"]),
            [],
        ),
    )
    monkeypatch.setattr(
        ngs,
        "enrich_active_chargers",
        lambda **kwargs: kwargs["chargers_df"],
    )
    monkeypatch.setattr(
        ngs,
        "build_viewport_deck_layers",
        lambda **kwargs: (
            [],
            {
                "arcs_guarded": False,
                "arcs_sampled": 0,
                "halos_guarded": False,
                "bucketed": False,
                "candidates_rendered": len(kwargs["candidates_df"]),
                "chargers_rendered": len(kwargs["chargers_df"]),
                "arcs_rendered": False,
            },
        ),
    )
    monkeypatch.setattr(ngs, "_safe_render_viz_summary", lambda *args, **kwargs: None)

    ngs.render_app()
    return fake_st, call_counts


def test_render_app_defers_shortlist_exports_until_clicked(monkeypatch: pytest.MonkeyPatch):
    fake_st, call_counts = _run_render_app_with_mocks(monkeypatch, _sample_national_candidates())

    assert call_counts == {"csv": 0, "geojson": 0}

    csv_btn = fake_st.download_buttons["national_download_csv"]
    geo_btn = fake_st.download_buttons["national_download_geojson"]

    assert csv_btn["label"] == "Export Ranked CSV"
    assert csv_btn["mime"] == "text/csv"
    assert csv_btn["on_click"] == "ignore"
    assert csv_btn["disabled"] is False
    assert csv_btn["width"] == "stretch"
    assert callable(csv_btn["data"])

    assert geo_btn["label"] == "Export GeoJSON"
    assert geo_btn["mime"] == "application/geo+json"
    assert geo_btn["on_click"] == "ignore"
    assert geo_btn["disabled"] is False
    assert geo_btn["width"] == "stretch"
    assert callable(geo_btn["data"])

    # Trigger deferred callables on demand
    csv_bytes = csv_btn["data"]()
    geo_bytes = geo_btn["data"]()
    assert call_counts == {"csv": 1, "geojson": 1}
    assert len(csv_bytes) > 0
    assert json.loads(geo_bytes.decode("utf-8"))["type"] == "FeatureCollection"

    # Empty shortlist state keeps buttons disabled and returns safe empty payloads if invoked
    empty_df = pd.DataFrame(columns=list(_sample_national_candidates().columns))
    empty_st, empty_counts = _run_render_app_with_mocks(monkeypatch, empty_df)
    assert empty_counts == {"csv": 0, "geojson": 0}

    empty_csv_btn = empty_st.download_buttons["national_download_csv"]
    empty_geo_btn = empty_st.download_buttons["national_download_geojson"]
    assert empty_csv_btn["disabled"] is True
    assert empty_geo_btn["disabled"] is True
    assert empty_csv_btn["on_click"] == "ignore"
    assert empty_geo_btn["on_click"] == "ignore"
    assert empty_csv_btn["data"]() == b""
    assert json.loads(empty_geo_btn["data"]().decode("utf-8")) == {
        "type": "FeatureCollection",
        "features": [],
    }
    assert empty_counts == {"csv": 0, "geojson": 0}


def test_deferred_download_callables_match_direct_exports_5000_rows(
    monkeypatch: pytest.MonkeyPatch,
):
    rng = np.random.default_rng(42)
    n = 5000
    large_df = pd.DataFrame(
        {
            "site_name": [f"Station {i:05d}" for i in range(n)],
            "site_title": [f"Station {i:05d}" for i in range(n)],
            "status": ["EV Desert (>2.0 mi)"] * n,
            "dist_miles": rng.uniform(0.1, 12.0, n),
            "trans_dist_miles": rng.uniform(0.1, 8.0, n),
            "real_grid_stress": rng.uniform(60.0, 140.0, n),
            "stress_score_str": ["95.0"] * n,
            "is_j40_dac": rng.choice([True, False], n),
            "j40_status": ["Yes (Priority Funding Eligible)"] * n,
            "source_lat": rng.uniform(30.0, 45.0, n),
            "source_lon": rng.uniform(-115.0, -75.0, n),
            "nearest_charger": ["Anchor Hub"] * n,
            "target_lat": rng.uniform(30.0, 45.0, n),
            "target_lon": rng.uniform(-115.0, -75.0, n),
            "insight": ["High impact EV desert"] * n,
            "site_iso_code": ["PJM"] * n,
            "site_iso_name": ["PJM Interconnection"] * n,
            "pillar_color": [[255, 45, 85, 230]] * n,
            "arc_color": [[255, 45, 85, 180]] * n,
            "arc_target_color": [[0, 255, 136, 250]] * n,
            "elevation": rng.uniform(40.0, 1500.0, n),
        }
    )

    fake_st, call_counts = _run_render_app_with_mocks(monkeypatch, large_df)
    assert call_counts == {"csv": 0, "geojson": 0}

    expected_ranked = compute_suitability_scores(large_df, DEFAULT_WEIGHTS)
    expected_csv = export_shortlist_csv(expected_ranked)
    expected_geojson = export_shortlist_geojson(expected_ranked)

    actual_csv = fake_st.download_buttons["national_download_csv"]["data"]()
    actual_geojson = fake_st.download_buttons["national_download_geojson"]["data"]()

    assert call_counts == {"csv": 1, "geojson": 1}
    assert actual_csv == expected_csv
    assert actual_geojson == expected_geojson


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


def test_vectorized_lookup_handles_missing_titles_and_coord_fallbacks():
    from simulator.site_dossier import _lookup_ranked_site

    ranked_df = pd.DataFrame(
        [
            {
                # Blank site_title falls back to site_name; NaN source_lat/lon fall back to lat/lon
                "site_title": "   ",
                "site_name": "Fallback Name Hub",
                "source_lat": np.nan,
                "source_lon": float("inf"),
                "lat": 40.123456,
                "lon": -79.654321,
                "suitability_score": 88.5,
                "rank": 1,
            },
            {
                # Missing both title and name -> "Unknown Site"; missing/NaN coords -> 0.00000
                "site_title": None,
                "site_name": np.nan,
                "source_lat": np.nan,
                "source_lon": None,
                "lat": np.nan,
                "lon": float("-inf"),
                "suitability_score": 61.2,
                "rank": 2,
            },
            {
                # Title with pipe character
                "site_title": "Corridor | North Hub",
                "site_name": "Ignored",
                "source_lat": 39.5,
                "source_lon": -80.25,
                "lat": np.nan,
                "lon": np.nan,
                "suitability_score": 91.0,
                "rank": 3,
            },
        ],
        index=[10, 25, 42],  # Non-default index to verify positional indexing safety
    )

    # Basket items using fallback aliases & stale scores
    basket = [
        {
            "site_name": "Fallback Name Hub",
            "lat": 40.123456,
            "lon": -79.654321,
            "suitability_score": 10.0,
        },
        {"suitability_score": 5.0},  # Unknown Site | 0.00000 | 0.00000
        {
            "site_title": "Corridor | North Hub",
            "source_lat": 39.5,
            "source_lon": -80.25,
            "suitability_score": 12.0,
        },
    ]

    synced = sync_basket_with_ranked_df(basket, ranked_df)
    assert [s["suitability_score"] for s in synced] == [88.5, 61.2, 91.0]
    assert synced[0]["site_title"] == "Fallback Name Hub"
    assert synced[1]["site_title"] == "Unknown Site"
    assert synced[2]["site_title"] == "Corridor | North Hub"

    # _lookup_ranked_site matches all three and merges raw ranked_df fields
    for idx, expected_score in enumerate((88.5, 61.2, 91.0)):
        enriched = _lookup_ranked_site(basket[idx], ranked_df)
        assert enriched["suitability_score"] == expected_score
        assert enriched["rank"] == idx + 1


def test_vectorized_lookup_handles_prepopulated_and_mixed_site_key_column():
    from simulator.site_dossier import _lookup_ranked_site

    ranked_df = pd.DataFrame(
        [
            {
                "site_key": "  custom-site-alpha  ",
                "site_title": "Alpha",
                "source_lat": 40.0,
                "source_lon": -79.0,
                "suitability_score": 94.0,
            },
            {
                # Blank site_key falls back to composite title|lat|lon key
                "site_key": "   ",
                "site_title": "Beta",
                "source_lat": 41.0,
                "source_lon": -80.0,
                "suitability_score": 77.5,
            },
            {
                # NaN site_key falls back to composite title|lat|lon key
                "site_key": np.nan,
                "site_title": "Gamma",
                "source_lat": 42.0,
                "source_lon": -81.0,
                "suitability_score": 66.0,
            },
        ]
    )

    basket = [
        {"site_key": "custom-site-alpha", "site_title": "Alpha", "suitability_score": 1.0},
        {"site_title": "Beta", "source_lat": 41.0, "source_lon": -80.0, "suitability_score": 2.0},
        {"site_title": "Gamma", "source_lat": 42.0, "source_lon": -81.0, "suitability_score": 3.0},
    ]

    synced = sync_basket_with_ranked_df(basket, ranked_df)
    assert [s["suitability_score"] for s in synced] == [94.0, 77.5, 66.0]

    assert (
        _lookup_ranked_site({"site_key": "custom-site-alpha"}, ranked_df)["suitability_score"]
        == 94.0
    )
    assert (
        _lookup_ranked_site(
            {"site_title": "Beta", "source_lat": 41.0, "source_lon": -80.0}, ranked_df
        )["suitability_score"]
        == 77.5
    )


def test_vectorized_lookup_duplicate_key_semantics_and_missing_columns():
    from simulator.site_dossier import _lookup_ranked_site

    dup_df = pd.DataFrame(
        [
            {
                "site_title": "Duplicate Hub",
                "source_lat": 40.4406,
                "source_lon": -79.9959,
                "suitability_score": 70.0,
                "rank": 1,
                "pillar_color": [255, 0, 0, 200],
            },
            {
                "site_title": "Duplicate Hub",
                "source_lat": 40.4406,
                "source_lon": -79.9959,
                "suitability_score": 95.0,
                "rank": 2,
                "pillar_color": [0, 255, 0, 200],
            },
        ]
    )

    pin = {
        "site_title": "Duplicate Hub",
        "source_lat": 40.4406,
        "source_lon": -79.9959,
        "suitability_score": 10.0,
    }

    # sync_basket_with_ranked_df keeps LAST match semantics and strips INTERNAL_RENDER_COLUMNS
    synced = sync_basket_with_ranked_df([pin], dup_df)
    assert len(synced) == 1
    assert synced[0]["suitability_score"] == 95.0
    assert synced[0]["rank"] == 2
    assert "pillar_color" not in synced[0]

    # _lookup_ranked_site keeps FIRST match semantics and merges raw record fields
    looked_up = _lookup_ranked_site(pin, dup_df)
    assert looked_up["suitability_score"] == 70.0
    assert looked_up["rank"] == 1
    assert looked_up["pillar_color"] == [255, 0, 0, 200]

    # Missing all key columns matches Unknown Site|0.00000|0.00000 without error
    no_key_cols_df = pd.DataFrame([{"suitability_score": 55.0}, {"suitability_score": 65.0}])
    assert (
        sync_basket_with_ranked_df([{"suitability_score": 1.0}], no_key_cols_df)[0][
            "suitability_score"
        ]
        == 65.0
    )
    assert (
        _lookup_ranked_site({"suitability_score": 1.0}, no_key_cols_df)["suitability_score"] == 55.0
    )

    # Empty DataFrame and None safety
    assert lookup_ranked_rows_by_keys(None, ["unknown site|0.00000|0.00000"]) == {}
    assert lookup_ranked_rows_by_keys(pd.DataFrame(), ["unknown site|0.00000|0.00000"]) == {}
    assert sync_basket_with_ranked_df([pin], pd.DataFrame())[0] == sanitize_pinned_site(pin)
    assert _lookup_ranked_site(pin, pd.DataFrame()) == pin


def test_basket_sync_and_site_lookup_never_call_full_dataframe_to_dict(
    monkeypatch: pytest.MonkeyPatch,
):
    from simulator.site_dossier import _lookup_ranked_site

    rng = np.random.default_rng(7)
    n = 2000
    ranked_df = pd.DataFrame(
        {
            "rank": np.arange(1, n + 1),
            "site_name": [f"Station {i:04d}" for i in range(n)],
            "site_title": [f"Station {i:04d}" for i in range(n)],
            "suitability_score": rng.uniform(0.0, 100.0, n),
            "source_lat": rng.uniform(30.0, 45.0, n),
            "source_lon": rng.uniform(-115.0, -75.0, n),
            "pillar_color": [[255, 45, 85, 230]] * n,
        }
    )

    basket = [
        {
            "site_title": ranked_df["site_title"].iat[i],
            "source_lat": float(ranked_df["source_lat"].iat[i]),
            "source_lon": float(ranked_df["source_lon"].iat[i]),
            "suitability_score": -1.0,
        }
        for i in (0, 500, 1000, 1500, 1999)
    ]
    selected = dict(basket[2])

    original_columns = list(ranked_df.columns)

    def _forbid_to_dict(self, *args, **kwargs):
        raise AssertionError(
            f"DataFrame.to_dict() must not be called during targeted lookup (rows={len(self)})"
        )

    monkeypatch.setattr(pd.DataFrame, "to_dict", _forbid_to_dict)

    synced = sync_basket_with_ranked_df(basket, ranked_df)
    looked_up = _lookup_ranked_site(selected, ranked_df)

    assert len(synced) == 5
    for idx, pos in enumerate((0, 500, 1000, 1500, 1999)):
        assert synced[idx]["suitability_score"] == pytest.approx(
            float(ranked_df["suitability_score"].iat[pos])
        )
        assert "pillar_color" not in synced[idx]
    assert looked_up["suitability_score"] == pytest.approx(
        float(ranked_df["suitability_score"].iat[1000])
    )
    # Verify ranked_df columns are not mutated (no site_key column added)
    assert list(ranked_df.columns) == original_columns
    assert "site_key" not in ranked_df.columns


def test_enrich_dataframe_with_financials_applies_iso_demand_defaults_and_zero_override():
    from grid_domain.payback import FinancialAssumptions, compute_site_financial_summary
    from shortlist_utils import FINANCIAL_EXPORT_COLUMNS, enrich_dataframe_with_financials

    multi_iso_df = pd.DataFrame(
        [
            {
                "site_name": "PJM Site",
                "site_title": "PJM Site",
                "site_iso_code": "PJM",
                "dist_miles": 3.5,
                "trans_dist_miles": 0.6,
                "real_grid_stress": 72.0,
                "is_j40_dac": True,
                "is_30c_eligible": True,
                "source_lat": 40.44,
                "source_lon": -79.99,
            },
            {
                "site_name": "CISO Site",
                "site_title": "CISO Site",
                "site_iso_code": "CISO",
                "dist_miles": 2.8,
                "trans_dist_miles": 1.1,
                "real_grid_stress": 94.3,
                "is_j40_dac": True,
                "is_30c_eligible": True,
                "source_lat": 37.20,
                "source_lon": -119.50,
            },
            {
                "site_name": "MISO Site",
                "site_title": "MISO Site",
                "site_iso_code": "MISO",
                "dist_miles": 4.6,
                "trans_dist_miles": 0.4,
                "real_grid_stress": 55.0,
                "is_j40_dac": False,
                "is_30c_eligible": False,
                "source_lat": 41.88,
                "source_lon": -87.63,
            },
            {
                "site_name": "ERCOT Site",
                "site_title": "ERCOT Site",
                "site_iso_code": "ERCO",
                "dist_miles": 1.9,
                "trans_dist_miles": 0.9,
                "real_grid_stress": 64.0,
                "is_j40_dac": True,
                "is_30c_eligible": True,
                "source_lat": 30.27,
                "source_lon": -97.74,
            },
        ]
    )

    enriched_default = enrich_dataframe_with_financials(multi_iso_df, assumptions=None)
    enriched_zero = enrich_dataframe_with_financials(
        multi_iso_df, assumptions=FinancialAssumptions(demand_charge_kw_mo=0.0)
    )

    for idx in range(len(multi_iso_df)):
        site_dict = multi_iso_df.iloc[idx].to_dict()
        expected_default = compute_site_financial_summary(site_dict, assumptions=None)
        expected_zero = compute_site_financial_summary(
            site_dict, assumptions=FinancialAssumptions(demand_charge_kw_mo=0.0)
        )
        for col in FINANCIAL_EXPORT_COLUMNS:
            val_def = enriched_default.loc[idx, col]
            exp_def = expected_default[col]
            if exp_def is None:
                assert pd.isna(val_def)
            else:
                assert float(val_def) == pytest.approx(float(exp_def), rel=1e-6, abs=1e-2)

            val_zero = enriched_zero.loc[idx, col]
            exp_zero = expected_zero[col]
            if exp_zero is None:
                assert pd.isna(val_zero)
            else:
                assert float(val_zero) == pytest.approx(float(exp_zero), rel=1e-6, abs=1e-2)

        assert float(enriched_zero.loc[idx, "annual_noi"]) > float(
            enriched_default.loc[idx, "annual_noi"]
        )


def test_enrich_dataframe_with_financials_restricts_30c_strictly_to_is_30c_eligible():
    """DAC-only tracts and missing is_30c_eligible columns must receive $0 Section 30C credit."""
    from grid_domain.payback import compute_site_financial_summary
    from shortlist_utils import FINANCIAL_EXPORT_COLUMNS, enrich_dataframe_with_financials

    df = pd.DataFrame(
        [
            {
                "site_name": "DAC Only 01003011202",
                "site_title": "DAC Only 01003011202",
                "tract_geoid": "01003011202",
                "site_iso_code": "MISO",
                "dist_miles": 3.4,
                "trans_dist_miles": 0.5,
                "real_grid_stress": 68.0,
                "is_j40_dac": True,
                "is_30c_eligible": False,
                "source_lat": 30.65,
                "source_lon": -87.75,
            },
            {
                "site_name": "DAC Only 01003011502",
                "site_title": "DAC Only 01003011502",
                "tract_geoid": "01003011502",
                "site_iso_code": "MISO",
                "dist_miles": 2.9,
                "trans_dist_miles": 0.8,
                "real_grid_stress": 74.0,
                "is_j40_dac": True,
                "is_30c_eligible": False,
                "source_lat": 30.40,
                "source_lon": -87.68,
            },
            {
                "site_name": "DAC Only 01007010002",
                "site_title": "DAC Only 01007010002",
                "tract_geoid": "01007010002",
                "site_iso_code": "MISO",
                "dist_miles": 4.1,
                "trans_dist_miles": 0.6,
                "real_grid_stress": 61.0,
                "is_j40_dac": True,
                "is_30c_eligible": False,
                "source_lat": 33.00,
                "source_lon": -87.12,
            },
            {
                "site_name": "Non-DAC 30C Eligible",
                "site_title": "Non-DAC 30C Eligible",
                "tract_geoid": "06019001407",
                "site_iso_code": "CISO",
                "dist_miles": 2.6,
                "trans_dist_miles": 1.0,
                "real_grid_stress": 82.0,
                "is_j40_dac": False,
                "is_30c_eligible": True,
                "source_lat": 37.20,
                "source_lon": -119.50,
            },
        ]
    )

    enriched = enrich_dataframe_with_financials(df, assumptions=None)

    for idx in range(len(df)):
        site_dict = df.iloc[idx].to_dict()
        expected = compute_site_financial_summary(site_dict, assumptions=None)
        if bool(site_dict["is_30c_eligible"]):
            assert float(enriched.loc[idx, "section_30c_credit"]) > 0.0
        else:
            assert float(enriched.loc[idx, "section_30c_credit"]) == 0.0
            assert float(enriched.loc[idx, "net_capex"]) == float(enriched.loc[idx, "gross_capex"])

        for col in FINANCIAL_EXPORT_COLUMNS:
            val = enriched.loc[idx, col]
            exp = expected[col]
            if exp is None:
                assert pd.isna(val)
            else:
                assert float(val) == pytest.approx(float(exp), rel=1e-6, abs=1e-2)

    # Omitting the is_30c_eligible column entirely must default to False (never fall back to is_j40_dac)
    df_no_30c_col = df.drop(columns=["is_30c_eligible"]).copy()
    enriched_no_col = enrich_dataframe_with_financials(df_no_30c_col, assumptions=None)
    assert (enriched_no_col["section_30c_credit"] == 0.0).all()
    for idx in range(len(df_no_30c_col)):
        expected = compute_site_financial_summary(
            df_no_30c_col.iloc[idx].to_dict(), assumptions=None
        )
        assert expected["section_30c_credit"] == 0.0
        assert float(enriched_no_col.loc[idx, "net_capex"]) == pytest.approx(
            float(expected["net_capex"]), rel=1e-6, abs=1e-2
        )

    # Justice40 DAC comparison highlights must remain driven by is_j40_dac
    best_flags = compute_comparison_best_flags(df.to_dict("records"))
    assert len(best_flags["is_j40_dac"]) == 3
