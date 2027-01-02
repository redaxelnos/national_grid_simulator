"""Regression tests for staged keyed caching, vectorized classification, and read-only frames."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import national_grid_simulator as ngs
from grid_domain import (
    MODE_STRESS_INDEX,
    VISUAL_MODES,
    classify_distance_tier,
    classify_stress_tier,
)
from shortlist_utils import DEFAULT_WEIGHTS, compute_suitability_scores

DISTANCE_VISUAL_MODE = next(m for m in VISUAL_MODES if m != MODE_STRESS_INDEX)

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = REPO_ROOT / "national_grid_simulator.py"


def _sample_candidates_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "site_name": "Alpha Station",
                "source_lon": -79.9959,
                "source_lat": 40.4406,
                "dist_miles": 2.456,
                "trans_dist_miles": 0.412,
                "nearest_charger": "Hub Pittsburgh",
                "target_lon": -80.01,
                "target_lat": 40.45,
                "is_j40_dac": True,
                "j40_status": "Qualified Disadvantaged Community (CEJST)",
                "is_30c_eligible": True,
                "section_30c_status": "Eligible (LIC)",
                "tract_geoid": "42003020100",
            },
            {
                "site_name": "Beta Station",
                "source_lon": -75.1652,
                "source_lat": 39.9526,
                "dist_miles": 1.25,
                "trans_dist_miles": 1.85,
                "nearest_charger": "Hub Philly",
                "target_lon": -75.18,
                "target_lat": 39.96,
                "is_j40_dac": False,
                "j40_status": "Not Designated",
                "is_30c_eligible": False,
                "section_30c_status": "Ineligible",
                "tract_geoid": "42101000100",
            },
            {
                "site_name": "Gamma Station",
                "source_lon": -77.0369,
                "source_lat": 38.9072,
                "dist_miles": 0.45,
                "trans_dist_miles": 3.5,
                "nearest_charger": "Hub DC",
                "target_lon": -77.04,
                "target_lat": 38.91,
                "is_j40_dac": True,
                "j40_status": "Qualified Disadvantaged Community (CEJST)",
                "is_30c_eligible": True,
                "section_30c_status": "Eligible (Rural)",
                "tract_geoid": "11001000100",
            },
        ]
    )


def _sample_chargers_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "station_name": "Hub Pittsburgh",
                "lon": -80.01,
                "lat": 40.45,
                "ports": 8,
                "ev_network": "Tesla",
            },
            {
                "station_name": "Hub Philly",
                "lon": -75.18,
                "lat": 39.96,
                "ports": 4,
                "ev_network": "Electrify America",
            },
        ]
    )


def _sample_transmission_rows() -> list[tuple[float, str]]:
    return [
        (
            500.0,
            json.dumps(
                {
                    "type": "LineString",
                    "coordinates": [[-80.1, 40.4], [-79.9, 40.5]],
                }
            ),
        ),
        (
            230.0,
            json.dumps(
                {
                    "type": "LineString",
                    "coordinates": [[-75.2, 39.9], [-75.1, 40.0]],
                }
            ),
        ),
    ]


class _FakeCursor:
    def __init__(
        self,
        cand_df: pd.DataFrame,
        chg_df: pd.DataFrame,
        trans_rows: list[tuple[float, str]],
    ) -> None:
        self._cand_df = cand_df
        self._chg_df = chg_df
        self._trans_rows = trans_rows
        self._last_sql = ""
        self.description: list[tuple[str]] | None = None

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(self, sql: str, params: object = None) -> None:
        self._last_sql = str(sql)
        sql_lower = self._last_sql.lower()
        if "information_schema.columns" in sql_lower:
            self.description = [("column_name",)]
        elif "st_simplify" in sql_lower or (
            "transmission_lines" in sql_lower and "candidate" not in sql_lower
        ):
            self.description = [("voltage",), ("geom_json",)]
        elif "station_name" in sql_lower and "nearest_charger" not in sql_lower:
            self.description = [(col,) for col in self._chg_df.columns]
        else:
            self.description = [(col,) for col in self._cand_df.columns]

    def fetchall(self) -> list[tuple[object, ...]]:
        sql_lower = self._last_sql.lower()
        if "information_schema.columns" in sql_lower:
            return [("station_name",), ("ports",), ("ev_network",), ("geom",)]
        if "st_simplify" in sql_lower or (
            "transmission_lines" in sql_lower and "candidate" not in sql_lower
        ):
            return self._trans_rows
        if "station_name" in sql_lower and "nearest_charger" not in sql_lower:
            return [tuple(row) for row in self._chg_df.itertuples(index=False, name=None)]
        return [tuple(row) for row in self._cand_df.itertuples(index=False, name=None)]


class _FakeConn:
    def __init__(
        self,
        cand_df: pd.DataFrame,
        chg_df: pd.DataFrame,
        trans_rows: list[tuple[float, str]],
    ) -> None:
        self.closed = 0
        self._cand_df = cand_df
        self._chg_df = chg_df
        self._trans_rows = trans_rows

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self._cand_df, self._chg_df, self._trans_rows)

    def rollback(self) -> None:
        return None


class _FakePool:
    def __init__(
        self,
        cand_df: pd.DataFrame,
        chg_df: pd.DataFrame,
        trans_rows: list[tuple[float, str]],
    ) -> None:
        self._cand_df = cand_df
        self._chg_df = chg_df
        self._trans_rows = trans_rows

    def getconn(self) -> _FakeConn:
        return _FakeConn(self._cand_df, self._chg_df, self._trans_rows)

    def putconn(self, conn: object, close: bool = False) -> None:
        return None


@pytest.fixture(autouse=True)
def _clear_streamlit_caches():
    st.cache_data.clear()
    st.cache_resource.clear()
    yield
    st.cache_data.clear()
    st.cache_resource.clear()


def test_vectorized_tier_classification_matches_scalar_helpers_exactly():
    """Vectorized stress and distance classification matches scalar helpers across edge cases."""
    df = pd.DataFrame(
        {
            "site_name": [f"Site {i}" for i in range(10)],
            "source_lon": [-79.9959] * 10,
            "source_lat": [40.4406] * 10,
            "dist_miles": [0.0, 0.5, 0.994, 0.996, 1.0, 1.5, 1.994, 1.996, 2.0, 4.25],
            "trans_dist_miles": [0.0, 0.2, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.5],
            "nearest_charger": ["Hub A"] * 10,
            "target_lon": [-80.01] * 10,
            "target_lat": [40.45] * 10,
        }
    )

    def _stub_load(_code: str) -> tuple[float, bool, str]:
        return (72.5, True, "EIA-930 PJM (2026-12-29T12)")

    for is_stress_mode in (True, False):
        enriched, _, _, _, _ = ngs.enrich_candidate_sites(
            df=df,
            is_stress_mode=is_stress_mode,
            j40_filter=False,
            tract_table_available=False,
            load_fetcher=_stub_load,
        )

        if is_stress_mode:
            expected_tiers = [
                classify_stress_tier(s, d)
                for s, d in zip(
                    enriched["real_grid_stress"], enriched["trans_dist_miles"], strict=True
                )
            ]
        else:
            expected_tiers = [classify_distance_tier(d) for d in enriched["dist_miles"]]

        assert enriched["status"].tolist() == [t.status for t in expected_tiers]
        assert enriched["insight"].tolist() == [t.insight for t in expected_tiers]
        assert enriched["pillar_color"].tolist() == [t.pillar_color for t in expected_tiers]
        assert enriched["arc_color"].tolist() == [t.arc_color for t in expected_tiers]


def test_enrichment_skips_resolve_site_isos_when_columns_exist():
    """enrich_candidate_sites and enrich_active_chargers skip resolve_site_isos if already present."""
    cand_df = _sample_candidates_df()
    cand_df["site_iso_code"] = "PJM"
    cand_df["site_iso_name"] = "PJM Interconnection"

    chg_df = _sample_chargers_df()
    chg_df["site_iso_code"] = "PJM"
    chg_df["site_iso_name"] = "PJM Interconnection"

    def _stub_load(_code: str) -> tuple[float, bool, str]:
        return (85.0, True, "EIA-930 PJM (2026-12-29T12)")

    with patch.object(ngs, "resolve_site_isos", side_effect=AssertionError("should not be called")):
        enriched_cand, iso_loads, _, _, _ = ngs.enrich_candidate_sites(
            df=cand_df,
            is_stress_mode=True,
            j40_filter=False,
            tract_table_available=True,
            load_fetcher=_stub_load,
        )
        enriched_chg = ngs.enrich_active_chargers(
            chargers_df=chg_df,
            iso_loads=iso_loads,
            load_fetcher=_stub_load,
        )

    assert len(enriched_cand) == len(cand_df)
    assert len(enriched_chg) == len(chg_df)
    assert set(enriched_cand["site_iso_code"]) == {"PJM"}
    assert set(enriched_chg["site_iso_code"]) == {"PJM"}


def test_snapshot_iso_loads_key_and_weight_normalization():
    """Snapshot keys are deterministic, order-independent, and sensitive to load/status changes."""
    loads_a = {
        "PJM": (84.2, True, "EIA-930 PJM (2026-12-29T12)"),
        "MISO": (79.1, False, "MISO: offline"),
    }
    loads_b = {
        "MISO": (79.1, False, "MISO: offline"),
        "PJM": (84.2, True, "EIA-930 PJM (2026-12-29T12)"),
    }
    loads_updated = {
        "PJM": (91.0, True, "EIA-930 PJM (2026-12-29T13)"),
        "MISO": (79.1, False, "MISO: offline"),
    }
    loads_stale = {
        "PJM": (84.2, True, "Stale cache · EIA-930 PJM (2026-12-29T12) (retry failed)"),
        "MISO": (79.1, False, "MISO: offline"),
    }

    assert ngs.snapshot_iso_loads_key(loads_a) == ngs.snapshot_iso_loads_key(loads_b)
    assert ngs.snapshot_iso_loads_key(loads_a) != ngs.snapshot_iso_loads_key(loads_updated)
    assert ngs.snapshot_iso_loads_key(loads_a) != ngs.snapshot_iso_loads_key(loads_stale)

    w1 = ngs.normalize_ranking_weights_key(
        {"ev_desert": 45.0, "grid_proximity": 35.0, "justice40": 20.0}
    )
    w2 = ngs.normalize_ranking_weights_key(
        {"ev_desert": 90.0, "grid_proximity": 70.0, "justice40": 40.0}
    )
    w3 = ngs.normalize_ranking_weights_key(
        {"ev_desert": 60.0, "grid_proximity": 20.0, "justice40": 20.0}
    )
    w_zero = ngs.normalize_ranking_weights_key(
        {"ev_desert": 0.0, "grid_proximity": 0.0, "justice40": 0.0}
    )
    assert w1 == w2
    assert w1 != w3
    assert w_zero == (0.0, 0.0, 0.0)


def test_read_only_cache_guardrails_and_bounded_cache_constants():
    """Source removes redundant deep copies and defines dedicated bounded cache constants."""
    source = APP_PATH.read_text(encoding="utf-8")
    assert "cached_df.copy(deep=True)" not in source
    assert "cached_chargers_df.copy(deep=True)" not in source
    assert "cached_trans_df.copy(deep=True)" not in source
    assert "trans_render = trans_df.copy()" not in source
    assert "trans_render.iloc[:LOD_TRANSMISSION_RENDER_CAP].copy()" not in source

    assert ngs.ENRICHMENT_CACHE_TTL > 0
    assert ngs.ENRICHMENT_CACHE_MAX_ENTRIES > 0
    assert ngs.RANKING_CACHE_TTL > 0
    assert ngs.RANKING_CACHE_MAX_ENTRIES > 0


def test_build_viewport_deck_layers_does_not_mutate_cached_frames():
    """build_viewport_deck_layers treats trans_df, candidates_df, and chargers_df as read-only."""
    cand_df, iso_loads, _, _, _ = ngs.enrich_candidate_sites(
        _sample_candidates_df(),
        is_stress_mode=True,
        j40_filter=False,
        tract_table_available=True,
        load_fetcher=lambda _c: (82.0, True, "EIA-930 PJM (2026-12-29T12)"),
    )
    chg_df = ngs.enrich_active_chargers(_sample_chargers_df(), iso_loads)
    trans_df = ngs.extract_transmission_paths(_sample_transmission_rows())

    cand_before = cand_df.copy(deep=True)
    chg_before = chg_df.copy(deep=True)
    trans_before = trans_df.copy(deep=True)

    layers, notes = ngs.build_viewport_deck_layers(
        trans_df=trans_df,
        candidates_df=cand_df,
        chargers_df=chg_df,
        show_transmission=True,
        show_arcs=True,
        show_candidates=True,
        show_chargers=True,
        zoom=5.5,
        render_mode=ngs.RENDER_MODES[0],
        is_stress_mode=True,
    )

    assert len(layers) >= 3
    assert notes["transmission_rendered"] == len(trans_df)
    pd.testing.assert_frame_equal(cand_df, cand_before)
    pd.testing.assert_frame_equal(chg_df, chg_before)
    pd.testing.assert_frame_equal(trans_df, trans_before)


def _run_app_entrypoint() -> None:
    import national_grid_simulator as app_mod

    app_mod.render_app()


@contextlib.contextmanager
def _instrumented_app_env(eia_load_box: list[tuple[float | None, str | None]]):
    """Patch DB, EIA, and count calls to resolve/enrich/rank functions."""
    cand_raw = _sample_candidates_df()
    chg_raw = _sample_chargers_df()
    trans_rows = _sample_transmission_rows()
    counts = {
        "resolve_site_isos": 0,
        "enrich_candidate_sites": 0,
        "enrich_active_chargers": 0,
        "compute_suitability_scores": 0,
    }

    orig_resolve = ngs.resolve_site_isos
    orig_enrich_cand = ngs.enrich_candidate_sites
    orig_enrich_chg = ngs.enrich_active_chargers
    orig_score = ngs.compute_suitability_scores

    def _count_resolve(*args, **kwargs):
        counts["resolve_site_isos"] += 1
        return orig_resolve(*args, **kwargs)

    def _count_enrich_cand(*args, **kwargs):
        counts["enrich_candidate_sites"] += 1
        return orig_enrich_cand(*args, **kwargs)

    def _count_enrich_chg(*args, **kwargs):
        counts["enrich_active_chargers"] += 1
        return orig_enrich_chg(*args, **kwargs)

    def _count_score(*args, **kwargs):
        counts["compute_suitability_scores"] += 1
        return orig_score(*args, **kwargs)

    def _fake_probe(respondent: str, timeout: tuple[float, float] = (5.0, 25.0)) -> dict:
        load_pct, err = eia_load_box[0]
        return {
            "respondent": respondent,
            "key_source": "test",
            "key_present": True,
            "key_len": 10,
            "http_status": 200 if err is None else 503,
            "attempts": 1,
            "row_count": 2 if err is None else 0,
            "paired_periods": 1 if err is None else 0,
            "latest_period": "2026-12-29T12" if err is None else None,
            "computed_load_pct": load_pct,
            "error": err,
        }

    with (
        patch.object(ngs, "get_db_pool", return_value=_FakePool(cand_raw, chg_raw, trans_rows)),
        patch.object(ngs, "probe_eia_endpoint", side_effect=_fake_probe),
        patch.object(ngs, "resolve_site_isos", side_effect=_count_resolve),
        patch.object(ngs, "enrich_candidate_sites", side_effect=_count_enrich_cand),
        patch.object(ngs, "enrich_active_chargers", side_effect=_count_enrich_chg),
        patch.object(ngs, "compute_suitability_scores", side_effect=_count_score),
    ):
        yield counts


def _find_slider(at: AppTest, label: str):
    for slider in at.sidebar.slider:
        if slider.label == label:
            return slider
    raise AssertionError(f"Slider not found: {label}")


def _find_radio(at: AppTest, label: str):
    for radio in at.sidebar.radio:
        if radio.label == label:
            return radio
    raise AssertionError(f"Radio not found: {label}")


def _find_checkbox(at: AppTest, label: str):
    for checkbox in at.sidebar.checkbox:
        if checkbox.label == label:
            return checkbox
    raise AssertionError(f"Checkbox not found: {label}")


def test_apptest_view_only_reruns_hit_staged_caches_with_zero_recomputations():
    """Pure view reruns hit caches with 0 resolve/enrich/rank calls."""
    eia_box: list[tuple[float | None, str | None]] = [(88.0, None)]
    with _instrumented_app_env(eia_box) as counts:
        at = AppTest.from_function(_run_app_entrypoint, default_timeout=30)
        at.secrets["DATABASE_URL"] = "postgresql://fake/db"
        at.secrets["EIA_API_KEY"] = "fake-key"
        at.run()
        assert not at.exception

        # Initial cold load: resolve_site_isos called twice (candidates + chargers),
        # each enrichment & ranking called once.
        assert counts["resolve_site_isos"] == 2
        assert counts["enrich_candidate_sites"] == 1
        assert counts["enrich_active_chargers"] == 1
        assert counts["compute_suitability_scores"] == 1

        # Pure view reruns: camera pitch, camera rotation, basemap, top-N arcs, and hexagon radius
        _find_slider(at, "Camera Pitch").set_value(45).run()
        assert not at.exception
        _find_slider(at, "Camera Rotation").set_value(20).run()
        assert not at.exception
        at.sidebar.selectbox(key="basemap_style_selector").select("Dark Matter").run()
        assert not at.exception
        _find_slider(at, "Top-N Impact Arcs").set_value(500).run()
        assert not at.exception
        _find_radio(at, "Layer Mode").set_value("HexagonLayer (All Points)").run()
        assert not at.exception
        _find_slider(at, "Hexagon Bin Radius (m)").set_value(2400).run()
        assert not at.exception

        assert counts == {
            "resolve_site_isos": 2,
            "enrich_candidate_sites": 1,
            "enrich_active_chargers": 1,
            "compute_suitability_scores": 1,
        }


def test_apptest_weight_mode_filter_and_eia_invalidation():
    """Weight, visual_mode, j40_filter, and EIA load refreshes invalidate only required stages."""
    eia_box: list[tuple[float | None, str | None]] = [(82.0, None)]
    with _instrumented_app_env(eia_box) as counts:
        at = AppTest.from_function(_run_app_entrypoint, default_timeout=30)
        at.secrets["DATABASE_URL"] = "postgresql://fake/db"
        at.secrets["EIA_API_KEY"] = "fake-key"
        at.run()
        assert not at.exception
        assert counts == {
            "resolve_site_isos": 2,
            "enrich_candidate_sites": 1,
            "enrich_active_chargers": 1,
            "compute_suitability_scores": 1,
        }

        # 1. Changing a suitability weight slider recomputes ONLY compute_suitability_scores
        _find_slider(at, "EV Desert Distance Weight").set_value(80).run()
        assert not at.exception
        assert counts == {
            "resolve_site_isos": 2,
            "enrich_candidate_sites": 1,
            "enrich_active_chargers": 1,
            "compute_suitability_scores": 2,
        }

        # 2. Switching visual_mode recomputes candidate enrichment + ranking, NOT ISO/chargers
        visual_radio = _find_radio(at, "3D Map Visualization Mode")
        next_mode = (
            DISTANCE_VISUAL_MODE if visual_radio.value == MODE_STRESS_INDEX else MODE_STRESS_INDEX
        )
        visual_radio.set_value(next_mode).run()
        assert not at.exception
        assert counts == {
            "resolve_site_isos": 2,
            "enrich_candidate_sites": 2,
            "enrich_active_chargers": 1,
            "compute_suitability_scores": 3,
        }

        # 3. Toggling Justice40 filter recomputes candidate enrichment + ranking, NOT ISO/chargers
        _find_checkbox(at, "Isolate Justice40 Disadvantaged Community Sites").set_value(True).run()
        assert not at.exception
        assert counts == {
            "resolve_site_isos": 2,
            "enrich_candidate_sites": 3,
            "enrich_active_chargers": 1,
            "compute_suitability_scores": 4,
        }
        # Only 2 of 3 sample candidates have is_j40_dac=True
        assert at.metric[0].value == "2"

        # 4. Refreshing live EIA-930 load invalidates enrichment & ranking caches immediately
        eia_box[0] = (97.5, None)
        ngs._fetch_eia_cached.clear()
        at.run()
        assert not at.exception
        assert counts["resolve_site_isos"] == 2
        assert counts["enrich_candidate_sites"] == 4
        assert counts["enrich_active_chargers"] == 2
        assert counts["compute_suitability_scores"] == 5

        # 5. EIA failure falls back to eia_last_good with new source_label -> new iso_loads_key
        eia_box[0] = (None, "EIA HTTP 503")
        ngs._fetch_eia_cached.clear()
        at.run()
        assert not at.exception
        assert counts["resolve_site_isos"] == 2
        assert counts["enrich_candidate_sites"] == 5
        assert counts["enrich_active_chargers"] == 3
        assert counts["compute_suitability_scores"] == 6


def test_cached_pipeline_matches_uncached_baseline_outputs_exactly():
    """Cached enrichment and ranking produce identical DataFrames and KPIs to uncached baseline."""
    cand_df = _sample_candidates_df()
    chg_df = _sample_chargers_df()

    def _stub_load(code: str) -> tuple[float, bool, str]:
        return (86.4, True, f"EIA-930 {code} (2026-12-29T12)")

    # Uncached baseline
    u_cand, u_loads, u_label, u_val, u_warns = ngs.enrich_candidate_sites(
        cand_df,
        is_stress_mode=True,
        j40_filter=False,
        tract_table_available=True,
        load_fetcher=_stub_load,
    )
    u_ranked = compute_suitability_scores(u_cand, DEFAULT_WEIGHTS)
    u_chg = ngs.enrich_active_chargers(chg_df, dict(u_loads), load_fetcher=_stub_load)

    # Staged cached path
    poly_key = '{"type":"Polygon","coordinates":[[[-81,38],[-74,38],[-74,41],[-81,41],[-81,38]]]}'
    c_base, h_base = ngs._resolve_dataset_isos_cached(poly_key, 50000, 50000, cand_df, chg_df)
    iso_loads_key = ngs.snapshot_iso_loads_key(u_loads)
    cand_key = (poly_key, 50000, 50000, True, False, True, iso_loads_key)
    norm_weights = ngs.normalize_ranking_weights_key(DEFAULT_WEIGHTS)

    c_cand, c_loads, c_label, c_val, c_warns = ngs._enrich_candidate_sites_cached(
        poly_key, 50000, 50000, True, False, True, iso_loads_key, c_base
    )
    c_ranked = ngs._compute_suitability_scores_cached(
        cand_key, norm_weights, c_cand, DEFAULT_WEIGHTS
    )
    c_chg = ngs._enrich_active_chargers_cached(poly_key, 50000, 50000, iso_loads_key, h_base)

    assert c_label == u_label
    assert c_val == u_val
    assert c_warns == u_warns
    assert c_loads == u_loads
    assert set(c_cand.columns) == set(u_cand.columns)
    assert set(c_ranked.columns) == set(u_ranked.columns)
    assert set(c_chg.columns) == set(u_chg.columns)
    pd.testing.assert_frame_equal(c_cand[u_cand.columns], u_cand)
    pd.testing.assert_frame_equal(c_ranked[u_ranked.columns], u_ranked)
    pd.testing.assert_frame_equal(c_chg[u_chg.columns], u_chg)
