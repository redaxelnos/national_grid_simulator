"""Unit tests for the shared grid_domain package and plain-language UI compliance."""

from __future__ import annotations

import ast
import io
import logging
import socket
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import requests
import shapely
from shapely.geometry import Polygon

from grid_domain import (
    ARCHITECTURE_MODULAR,
    ARCHITECTURE_PREFAB,
    BASELINE_REGION_LOAD_PCT,
    DEFAULT_EIA_MAX_WORKERS,
    ISO_FOOTPRINTS,
    UNMAPPED_ISO_CODE,
    UNMAPPED_ISO_NAME,
    build_map_legend_html,
    build_tooltip_html,
    calculate_capex,
    classify_distance_tier,
    classify_distance_tiers,
    classify_stress_tier,
    classify_stress_tiers,
    compute_grid_stress,
    compute_grid_stresses,
    create_eia_http_session,
    fetch_eia_region_load,
    fetch_loads_for_iso_codes,
    format_distance,
    format_stress_index,
    get_iso_for_point,
    get_or_fetch_iso_load,
    get_voltage_color,
    get_voltage_width,
    probe_eia_region_load,
    redact_eia_secret,
    resolve_site_iso,
    resolve_site_isos,
    round_distance,
    round_distance_columns,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_iso_polygons_are_valid_and_strictly_non_overlapping():
    """All 14 balancing authority polygons must be valid and have zero interior overlap."""
    assert len(ISO_FOOTPRINTS) == 14
    keys = list(ISO_FOOTPRINTS.keys())
    for key, data in ISO_FOOTPRINTS.items():
        assert data["polygon"].is_valid, f"Invalid polygon for {key}"

    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            poly_a = ISO_FOOTPRINTS[keys[i]]["polygon"]
            poly_b = ISO_FOOTPRINTS[keys[j]]["polygon"]
            assert poly_a.intersection(poly_b).area == 0.0, (
                f"Overlapping polygons: {keys[i]} and {keys[j]}"
            )


@pytest.mark.parametrize(
    "lon,lat,expected_code",
    [
        (-79.9959, 40.4406, "PJM"),  # Pittsburgh, PA
        (-83.0007, 39.9612, "PJM"),  # Columbus, OH
        (-86.1581, 39.7684, "MISO"),  # Indianapolis, IN
        (-83.0458, 42.3314, "MISO"),  # Detroit, MI
        (-74.0060, 40.7128, "NYIS"),  # New York, NY
        (-71.0589, 42.3601, "ISNE"),  # Boston, MA
        (-86.7816, 36.1627, "TVA"),  # Nashville, TN
        (-80.8431, 35.2271, "DUK"),  # Charlotte, NC
        (-84.3880, 33.7490, "SOCO"),  # Atlanta, GA
        (-80.1918, 25.7617, "FPL"),  # Miami, FL
        (-97.7431, 30.2672, "ERCO"),  # Austin, TX
        (-97.5164, 35.4676, "SWPP"),  # Oklahoma City, OK
        (-108.5007, 45.7833, "NWMT"),  # Billings, MT
        (-122.3321, 47.6062, "BPAT"),  # Seattle, WA
        (-118.2437, 34.0522, "CISO"),  # Los Angeles, CA
        (-112.0740, 33.4484, "AZPS"),  # Phoenix, AZ
    ],
)
def test_iso_point_lookup_maps_known_cities(lon: float, lat: float, expected_code: str):
    code, _name = resolve_site_iso(lon, lat)
    assert code == expected_code
    assert get_iso_for_point(lon, lat)[0][0] == expected_code


@pytest.mark.parametrize(
    "lon,lat",
    [
        (-104.9903, 39.7392),  # Denver, CO (outside 14 mapped polygons)
        (-157.8583, 21.3069),  # Honolulu, HI
        (-149.9003, 61.2181),  # Anchorage, AK
        (-70.0, 35.0),  # Atlantic Ocean
        (0.0, 0.0),  # Null Island
    ],
)
def test_unmapped_coordinates_return_explicit_unmapped_not_miso(lon: float, lat: float):
    code, name = resolve_site_iso(lon, lat)
    assert code == UNMAPPED_ISO_CODE
    assert name == UNMAPPED_ISO_NAME
    assert code != "MISO"


def test_distance_rounding_and_formatting():
    assert round_distance(1.2345678912345) == 1.23
    assert round_distance(2.999) == 3.0
    assert round_distance(None) == 0.0
    assert format_distance(1.2345678912345) == "1.23"
    assert format_distance(2.5) == "2.50"
    assert format_distance(None) == "N/A"
    assert format_distance(float("nan")) == "N/A"

    df = pd.DataFrame(
        {
            "dist_miles": [1.23456789, 2.98765432],
            "trans_dist_miles": [0.45678912, 3.14159265],
        }
    )
    rounded = round_distance_columns(df)
    assert list(rounded["dist_miles"]) == [1.23, 2.99]
    assert list(rounded["trans_dist_miles"]) == [0.46, 3.14]
    assert list(rounded["dist_miles_str"]) == ["1.23", "2.99"]
    assert list(rounded["trans_dist_miles_str"]) == ["0.46", "3.14"]


def test_unified_grid_stress_formula_and_tiers():
    # Offline baseline load (70.0%) + 1.5 mi -> 70*0.65 + 1.5*12 = 45.5 + 18.0 = 63.5 (Prime)
    assert compute_grid_stress(1.5) == 63.5
    assert compute_grid_stress(1.5, BASELINE_REGION_LOAD_PCT) == 63.5
    assert format_stress_index(63.5) == "63.5 / 100"

    # Clamped to [0, 100]
    assert compute_grid_stress(10.0, 120.0) == 100.0
    assert compute_grid_stress(0.0, 0.0) == 0.0

    # Shared thresholds: <65 Prime, 65-79.9 Moderate, >=80 Critical
    prime = classify_stress_tier(64.9, 1.2345)
    assert prime.status == "Prime Interconnection"
    assert "1.23 mi" in prime.insight
    assert "1.2345" not in prime.insight

    moderate = classify_stress_tier(65.0, 1.8)
    assert moderate.status == "Moderate Upgrade Needed"

    critical = classify_stress_tier(80.0, 2.555)
    assert critical.status == "Critical Transmission Constraint"
    assert "2.56 mi" in critical.insight

    # Distance tiers also use 2-decimal rounded values
    dist_tier = classify_distance_tier(2.3456789)
    assert "2.35 mi" in dist_tier.insight
    assert "2.3456789" not in dist_tier.insight


def test_unified_capex_calculator_architectures_and_30c_credit():
    modular = calculate_capex(
        ports=4,
        power_kw=150,
        stress_score=85.0,
        architecture=ARCHITECTURE_MODULAR,
        pwa_met=True,
        is_30c_eligible=True,
        tract_verified=True,
    )
    prefab = calculate_capex(
        ports=4,
        power_kw=150,
        stress_score=85.0,
        architecture=ARCHITECTURE_PREFAB,
        pwa_met=True,
        is_30c_eligible=True,
        tract_verified=True,
    )
    assert prefab.hardware_cost < modular.hardware_cost
    assert prefab.civil_cost < modular.civil_cost
    assert modular.make_ready_multiplier == 1.85
    assert modular.tax_credit == pytest.approx(min(modular.gross_capex * 0.30, 400000.0), abs=0.01)
    assert modular.net_capex == pytest.approx(modular.gross_capex - modular.tax_credit, abs=0.01)

    # Unverified tract forces $0 credit even if is_30c_eligible=True
    unverified = calculate_capex(
        ports=4,
        power_kw=350,
        stress_score=70.0,
        architecture=ARCHITECTURE_MODULAR,
        pwa_met=True,
        is_30c_eligible=True,
        tract_verified=False,
    )
    assert unverified.make_ready_multiplier == 1.35
    assert unverified.tax_credit == 0.0
    assert unverified.net_capex == unverified.gross_capex


def test_eia_930_fetch_deduplication_and_fallback():
    mock_session = MagicMock()
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "response": {
            "data": [
                {"type": "D", "value": 92000},
                {"type": "DF", "value": 100000},
            ]
        }
    }
    mock_session.get.return_value = mock_resp

    load_pct, is_live, label = fetch_eia_region_load(
        "PJM", api_key="TEST_KEY", session=mock_session
    )
    assert load_pct == 92.0
    assert is_live is True
    assert "PJM" in label

    # Unmapped ISO never calls network and returns documented baseline
    u_load, u_live, u_label = fetch_eia_region_load(
        UNMAPPED_ISO_CODE, api_key="TEST_KEY", session=mock_session
    )
    assert u_load == BASELINE_REGION_LOAD_PCT
    assert u_live is False
    assert UNMAPPED_ISO_NAME in u_label

    # Deduplication calls fetcher at most once per unique mapped ISO and skips UNMAPPED
    calls = []
    calls_lock = threading.Lock()

    def _fake_fetch(code: str):
        with calls_lock:
            calls.append(code)
        return (88.0 if code == "PJM" else 74.5, True, f"Live EIA-930 ({code})")

    loads = fetch_loads_for_iso_codes(
        ["PJM", "MISO", "PJM", UNMAPPED_ISO_CODE, "MISO"], _fake_fetch
    )
    assert len(calls) == 2
    assert set(calls) == {"PJM", "MISO"}
    assert list(loads.keys()) == ["PJM", "MISO", UNMAPPED_ISO_CODE]
    assert loads["PJM"][0] == 88.0
    assert loads["MISO"][0] == 74.5
    assert loads[UNMAPPED_ISO_CODE][0] == BASELINE_REGION_LOAD_PCT


def test_fetch_loads_for_iso_codes_parallel_benchmark_and_order():
    """Fetching all 14 ISO codes concurrently finishes well under 3x single-request latency."""
    all_codes = list(ISO_FOOTPRINTS.keys())
    assert len(all_codes) == 14
    request_delay = 0.05

    lock = threading.Lock()
    active = 0
    peak_active = 0
    calls: list[str] = []

    def _delayed_fetch(code: str) -> tuple[float, bool, str]:
        nonlocal active, peak_active
        with lock:
            calls.append(code)
            active += 1
            peak_active = max(peak_active, active)
        try:
            time.sleep(request_delay)
            return (80.0 + len(code), True, f"Live EIA-930 ({code})")
        finally:
            with lock:
                active -= 1

    input_codes = [all_codes[0], UNMAPPED_ISO_CODE, *all_codes, all_codes[-1], ""]
    start = time.perf_counter()
    loads = fetch_loads_for_iso_codes(input_codes, _delayed_fetch)
    elapsed = time.perf_counter() - start

    # 14 regions across 8 workers should complete in ~2 batches (< 3x single-request delay)
    assert elapsed < request_delay * 3.0, f"Expected parallel speedup, took {elapsed:.3f}s"
    assert peak_active > 1
    assert peak_active <= DEFAULT_EIA_MAX_WORKERS
    assert len(calls) == 14
    assert set(calls) == set(all_codes)
    assert list(loads.keys()) == [all_codes[0], UNMAPPED_ISO_CODE, *all_codes[1:]]
    assert loads[UNMAPPED_ISO_CODE] == (
        BASELINE_REGION_LOAD_PCT,
        False,
        f"Baseline Load ({UNMAPPED_ISO_NAME})",
    )
    for code in all_codes:
        assert loads[code] == (80.0 + len(code), True, f"Live EIA-930 ({code})")


def test_fetch_loads_for_iso_codes_skips_thread_pool_for_zero_or_one_mapped():
    """Zero or one mapped ISO code must not allocate a ThreadPoolExecutor."""
    with patch("ev_grid_shared.iso.ThreadPoolExecutor") as mock_pool:
        empty = fetch_loads_for_iso_codes([], lambda code: (90.0, True, code))
        assert empty == {}
        mock_pool.assert_not_called()

        unmapped_only = fetch_loads_for_iso_codes(
            [UNMAPPED_ISO_CODE, ""], lambda code: (90.0, True, code)
        )
        assert list(unmapped_only.keys()) == [UNMAPPED_ISO_CODE]
        mock_pool.assert_not_called()

        single = fetch_loads_for_iso_codes(
            ["PJM", UNMAPPED_ISO_CODE, "PJM"],
            lambda code: (91.5, True, f"Live EIA-930 ({code})"),
        )
        assert list(single.keys()) == ["PJM", UNMAPPED_ISO_CODE]
        assert single["PJM"] == (91.5, True, "Live EIA-930 (PJM)")
        mock_pool.assert_not_called()


def test_fetch_loads_partial_outage_falls_back_cleanly():
    """A failing balancing authority falls back to baseline while healthy regions stay live."""
    mock_session = MagicMock()

    def _side_effect(url: str, params=None, headers=None, timeout: int = 10):
        param_pairs = list(params.items()) if isinstance(params, dict) else list(params or [])
        if ("facets[respondent][]", "ERCO") in param_pairs or "ERCO" in url:
            raise requests.Timeout("timed out")
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {
            "response": {"data": [{"type": "D", "value": 85000}, {"type": "DF", "value": 100000}]}
        }
        return resp

    mock_session.get.side_effect = _side_effect

    loads = fetch_loads_for_iso_codes(
        ["PJM", "ERCO", "MISO"],
        lambda code: fetch_eia_region_load(code, api_key="TEST_KEY", session=mock_session),
    )
    assert list(loads.keys()) == ["PJM", "ERCO", "MISO"]
    assert loads["PJM"] == (85.0, True, "Live EIA-930 (PJM)")
    assert loads["MISO"] == (85.0, True, "Live EIA-930 (MISO)")
    assert loads["ERCO"] == (
        BASELINE_REGION_LOAD_PCT,
        False,
        "Baseline Fallback (ERCO, EIA-930 offline)",
    )


def test_fetch_eia_region_load_uses_header_auth_and_redacts_debug_logs():
    """EIA_API_KEY must be sent via X-Api-Key header and never leak into URLs or DEBUG logs."""
    marker = "DUMMY_EIA_KEY_MARKER_7F3A9B"
    buf = io.StringIO()
    iso_logger = logging.getLogger("grid_domain.iso")
    prev_level = iso_logger.level
    iso_logger.setLevel(logging.DEBUG)
    handler = logging.StreamHandler(buf)
    iso_logger.addHandler(handler)

    try:
        # 1. Mocked RequestException containing a URL with api_key=<marker>
        observed: dict[str, object] = {}
        mock_session = MagicMock()

        def _failing_get(url: str, *, params=None, headers=None, timeout=10):
            prepared = requests.Request("GET", url, params=params, headers=headers).prepare()
            observed["url"] = prepared.url
            observed["headers"] = dict(prepared.headers)
            observed["params"] = params
            raise requests.RequestException(
                f"Connection failed for https://api.eia.gov/v2/electricity/rto/region-data/data/?api_key={marker}&facets[respondent][]=PJM"
            )

        mock_session.get.side_effect = _failing_get
        result = fetch_eia_region_load("PJM", api_key=marker, session=mock_session, timeout=2)
        assert result == (
            BASELINE_REGION_LOAD_PCT,
            False,
            "Baseline Fallback (PJM, EIA-930 offline)",
        )
        assert marker not in str(observed["url"])
        assert "api_key" not in str(observed["url"]).lower()
        assert observed["headers"]["X-Api-Key"] == marker
        assert marker not in buf.getvalue(), "EIA_API_KEY leaked into DEBUG logs"
        assert "PJM" in buf.getvalue()
        assert "RequestException" in buf.getvalue()

        # 2. Offline ProxyError via real requests.Session against a closed local port
        buf.truncate(0)
        buf.seek(0)
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()

        sess = create_eia_http_session()
        try:
            sess.proxies = {"https": f"http://127.0.0.1:{port}"}
            proxy_result = fetch_eia_region_load("PJM", api_key=marker, session=sess, timeout=2)
            assert proxy_result == (
                BASELINE_REGION_LOAD_PCT,
                False,
                "Baseline Fallback (PJM, EIA-930 offline)",
            )
            assert marker not in buf.getvalue(), "EIA_API_KEY leaked into DEBUG logs"
        finally:
            sess.close()

        # 3. probe_eia_region_load redacts marker in returned error diagnostics
        probe = probe_eia_region_load("PJM", api_key=marker, session=mock_session, retries=0)
        assert probe["error"] is not None
        assert marker not in probe["error"]
        assert "api_key=[REDACTED]" in probe["error"]
    finally:
        iso_logger.removeHandler(handler)
        iso_logger.setLevel(prev_level)


def test_fetch_eia_region_load_rejects_unknown_respondent_without_network():
    """Unknown or injected respondent codes must fall back without issuing HTTP requests."""
    mock_session = MagicMock()
    for bad_respondent in ("PJM&api_key=evil", "INVALID_ISO", "", "   "):
        load_pct, is_live, label = fetch_eia_region_load(
            bad_respondent, api_key="TEST_KEY", session=mock_session
        )
        assert load_pct == BASELINE_REGION_LOAD_PCT
        assert is_live is False
        assert UNMAPPED_ISO_NAME in label
    mock_session.get.assert_not_called()


def test_redact_eia_secret_scrubs_query_param_and_exact_secret():
    marker = "SECRET+KEY/123"
    text = f"GET https://api.eia.gov/v2/?api_key=other_key&foo=1 error with {marker} and SECRET%2BKEY%2F123"
    redacted = redact_eia_secret(text, marker)
    assert "other_key" not in redacted
    assert marker not in redacted
    assert "SECRET%2BKEY%2F123" not in redacted
    assert "api_key=[REDACTED]" in redacted


def test_simulator_centralizes_eia_requests_in_grid_domain():
    """Simulator must have one fetch_real_time_grid_load and no direct EIA HTTP URLs."""
    files = [
        REPO_ROOT / "national_grid_simulator.py",
        *sorted((REPO_ROOT / "simulator").glob("*.py")),
    ]
    source = "\n".join(path.read_text(encoding="utf-8") for path in files)
    assert source.count("def fetch_real_time_grid_load(") == 1
    assert "api.eia.gov" not in source
    assert "probe_eia_region_load(" in source


def test_create_eia_http_session_configures_pooled_adapters():
    """create_eia_http_session mounts HTTPAdapters sized for the worker cap."""
    session = create_eia_http_session()
    try:
        assert isinstance(session, requests.Session)
        for prefix in ("https://", "http://"):
            adapter = session.get_adapter(f"{prefix}api.eia.gov")
            assert adapter._pool_connections >= DEFAULT_EIA_MAX_WORKERS
            assert adapter._pool_maxsize >= DEFAULT_EIA_MAX_WORKERS
    finally:
        session.close()


def test_get_or_fetch_iso_load_avoids_eager_fallback_calls():
    """Cached ISO codes return immediately without invoking fetch_fn."""
    iso_loads = {
        "PJM": (93.2, True, "Live EIA-930 (PJM)"),
        UNMAPPED_ISO_CODE: (
            BASELINE_REGION_LOAD_PCT,
            False,
            f"Baseline Load ({UNMAPPED_ISO_NAME})",
        ),
    }
    mock_fetch = MagicMock(return_value=(78.5, True, "Live EIA-930 (MISO)"))

    # Cache hit for mapped code and unmapped code variants triggers zero calls
    assert get_or_fetch_iso_load(iso_loads, "PJM", mock_fetch) == (
        93.2,
        True,
        "Live EIA-930 (PJM)",
    )
    assert get_or_fetch_iso_load(iso_loads, UNMAPPED_ISO_CODE, mock_fetch)[0] == (
        BASELINE_REGION_LOAD_PCT
    )
    assert get_or_fetch_iso_load(iso_loads, "", mock_fetch)[0] == BASELINE_REGION_LOAD_PCT
    mock_fetch.assert_not_called()

    # Cache miss invokes fetch_fn once and caches the result for subsequent lookups
    assert get_or_fetch_iso_load(iso_loads, "MISO", mock_fetch) == (
        78.5,
        True,
        "Live EIA-930 (MISO)",
    )
    assert get_or_fetch_iso_load(iso_loads, "MISO", mock_fetch) == (
        78.5,
        True,
        "Live EIA-930 (MISO)",
    )
    mock_fetch.assert_called_once_with("MISO")


def test_simulator_wires_pooled_session_and_lazy_iso_lookups():
    """Regression check that simulator uses pooled session and no eager iso_loads.get defaults."""
    files = [
        REPO_ROOT / "national_grid_simulator.py",
        REPO_ROOT / "grid_domain" / "dossier.py",
        *sorted((REPO_ROOT / "simulator").glob("*.py")),
    ]
    source = "\n".join(path.read_text(encoding="utf-8") for path in files)

    # fetch_real_time_grid_load must pass a pooled session to fetch_eia_region_load
    assert "def _get_eia_http_session()" in source
    assert "create_eia_http_session(" in source
    assert "session=_get_eia_http_session()" in source

    # Sidebar, telemetry summary, and site-detail lookups must not eagerly evaluate
    # fetch_real_time_grid_load inside iso_loads.get(...)
    assert "iso_loads.get(code, fetch_real_time_grid_load" not in source
    assert "iso_loads.get(\n                site_iso_code, fetch_real_time_grid_load" not in source
    assert source.count("get_or_fetch_iso_load(") >= 2


def test_legend_and_tooltip_cover_all_required_elements():
    for stress_mode in (False, True):
        legend = build_map_legend_html(is_stress_mode=stress_mode, show_arcs=True)
        assert "Map Legend" in legend
        assert "500 kV" in legend
        assert "230\u2013499 kV" in legend
        assert "230 kV" in legend
        assert "Active DC Fast-Charging Hub" in legend
        if stress_mode:
            assert "Critical Transmission Constraint" in legend
            assert "Moderate Upgrade Needed" in legend
            assert "Prime Interconnection" in legend
        else:
            assert "EV Charging Desert" in legend
            assert "Moderate Distance Gap" in legend
            assert "Well-Served" in legend

    tooltip = build_tooltip_html(include_iso_telemetry=True)
    assert "{site_title}" in tooltip
    assert "{status}" in tooltip
    assert "{dist_miles_str}" in tooltip
    assert "{trans_dist_miles_str}" in tooltip
    assert "{site_iso_name}" in tooltip
    assert "{site_load_display}" in tooltip

    assert get_voltage_color(500) != get_voltage_color(230)
    assert get_voltage_width(500) > get_voltage_width(230) > get_voltage_width(115)


def test_iso_polygons_are_prepared_valid_polygons():
    """Every ISO_FOOTPRINTS polygon is prepared once at import time and remains a valid Polygon."""
    for key, data in ISO_FOOTPRINTS.items():
        poly = data["polygon"]
        assert isinstance(poly, Polygon), f"Expected Polygon for {key}"
        assert poly.is_valid, f"Invalid polygon for {key}"
        assert shapely.is_prepared(poly), f"Polygon for {key} should be prepared"


def test_resolve_site_isos_matches_scalar_lookup_across_cities_and_unmapped():
    """Vectorized resolve_site_isos matches resolve_site_iso on mapped, unmapped, and Series inputs."""
    coords = [
        (-79.9959, 40.4406),  # PJM
        (-83.0007, 39.9612),  # PJM
        (-86.1581, 39.7684),  # MISO
        (-83.0458, 42.3314),  # MISO
        (-74.0060, 40.7128),  # NYIS
        (-71.0589, 42.3601),  # ISNE
        (-86.7816, 36.1627),  # TVA
        (-80.8431, 35.2271),  # DUK
        (-84.3880, 33.7490),  # SOCO
        (-80.1918, 25.7617),  # FPL
        (-97.7431, 30.2672),  # ERCO
        (-97.5164, 35.4676),  # SWPP
        (-108.5007, 45.7833),  # NWMT
        (-122.3321, 47.6062),  # BPAT
        (-118.2437, 34.0522),  # CISO
        (-112.0740, 33.4484),  # AZPS
        (-104.9903, 39.7392),  # Denver (unmapped)
        (-157.8583, 21.3069),  # Honolulu (unmapped)
        (-149.9003, 61.2181),  # Anchorage (unmapped)
        (-70.0, 35.0),  # Atlantic Ocean (unmapped)
        (0.0, 0.0),  # Null Island (unmapped)
    ]
    lons = [lon for lon, _ in coords]
    lats = [lat for _, lat in coords]
    expected = [resolve_site_iso(lon, lat) for lon, lat in coords]

    assert resolve_site_isos(lons, lats) == expected
    assert resolve_site_isos(np.array(lons), np.array(lats)) == expected
    assert resolve_site_isos(pd.Series(lons), pd.Series(lats)) == expected
    assert resolve_site_isos((x for x in lons), (y for y in lats)) == expected
    assert resolve_site_isos([], []) == []


def test_shared_boundary_points_resolve_deterministically_to_lowest_index():
    """Points on shared polygon edges deterministically resolve to the first ISO_FOOTPRINTS entry."""
    boundary_cases = [
        (-84.82, 39.0, "PJM"),  # PJM (0) / MISO (1)
        (-77.0, 42.0, "PJM"),  # PJM (0) / NYISO (5)
        (-97.0, 33.6, "ERCO"),  # ERCOT (3) / SPP (4)
        (-116.0, 46.5, "BPAT"),  # NW_BPAT (7) / NW_NWMT (8)
        (-84.0, 31.0, "SOCO"),  # SE_SOCO (10) / FLA_FPL (12)
    ]
    lons = [lon for lon, _, _ in boundary_cases]
    lats = [lat for _, lat, _ in boundary_cases]
    batch_results = resolve_site_isos(lons, lats)

    for (lon, lat, expected_code), batch_res in zip(boundary_cases, batch_results, strict=True):
        scalar_res = resolve_site_iso(lon, lat)
        assert scalar_res[0] == expected_code
        assert batch_res == scalar_res


def test_resolve_site_iso_and_isos_handle_invalid_and_non_finite_coordinates():
    """None, NaN, inf, and non-numeric inputs return UNMAPPED without raising."""
    unmapped = (UNMAPPED_ISO_CODE, UNMAPPED_ISO_NAME)
    mixed_cases = [
        (-79.9959, 40.4406, "PJM"),
        ("-86.1581", "39.7684", "MISO"),
        (None, 40.4406, UNMAPPED_ISO_CODE),
        (-79.9959, None, UNMAPPED_ISO_CODE),
        (float("nan"), 40.4406, UNMAPPED_ISO_CODE),
        (-79.9959, float("nan"), UNMAPPED_ISO_CODE),
        (float("inf"), 40.4406, UNMAPPED_ISO_CODE),
        (-79.9959, float("-inf"), UNMAPPED_ISO_CODE),
        ("not-a-lon", 40.4406, UNMAPPED_ISO_CODE),
        (-79.9959, "", UNMAPPED_ISO_CODE),
        (pd.NA, 40.4406, UNMAPPED_ISO_CODE),
    ]

    lons = [lon for lon, _, _ in mixed_cases]
    lats = [lat for _, lat, _ in mixed_cases]
    batch_results = resolve_site_isos(lons, lats)

    for (lon, lat, expected_code), batch_res in zip(mixed_cases, batch_results, strict=True):
        scalar_res = resolve_site_iso(lon, lat)
        assert scalar_res[0] == expected_code
        assert batch_res == scalar_res
        if expected_code == UNMAPPED_ISO_CODE:
            assert scalar_res == unmapped
            assert batch_res == unmapped

    # All-invalid batch short-circuits cleanly
    assert resolve_site_isos([None, float("nan"), float("inf")], [1.0, 2.0, 3.0]) == [unmapped] * 3

    # Mismatched sequence lengths raise ValueError
    with pytest.raises(ValueError, match="same length"):
        resolve_site_isos([-79.9959, -86.1581], [40.4406])


def test_simulator_enrichment_uses_vectorized_resolve_site_isos():
    """enrich_candidate_sites and enrich_active_chargers resolve ISOs in bulk via resolve_site_isos."""
    source = (REPO_ROOT / "simulator" / "data_access.py").read_text(encoding="utf-8")
    assert 'resolve_site_isos(enriched["source_lon"], enriched["source_lat"])' in source
    assert 'resolve_site_isos(out["lon"], out["lat"])' in source
    assert "resolve_site_iso(lon, lat)" not in source


def test_compute_grid_stresses_matches_scalar_across_random_boundaries_and_edge_cases():
    """Vectorized compute_grid_stresses matches scalar compute_grid_stress with zero mismatches."""
    rng = np.random.default_rng(12345)
    random_dists = rng.uniform(-1.0, 8.0, size=200).tolist()
    random_loads = rng.uniform(30.0, 125.0, size=200).tolist()

    edge_dists = [
        0.0,
        0.99,
        1.0,
        1.99,
        2.0,
        -0.5,
        -2.345,
        10.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        None,
        "invalid",
    ]
    edge_loads = [
        0.0,
        65.0,
        70.0,
        80.0,
        95.0,
        70.0,
        85.0,
        120.0,
        75.0,
        82.0,
        60.0,
        None,
        70.0,
    ]

    all_dists = edge_dists + random_dists
    all_loads = edge_loads + random_loads

    expected = [compute_grid_stress(d, load) for d, load in zip(all_dists, all_loads, strict=True)]
    actual = compute_grid_stresses(all_dists, all_loads)
    assert list(actual) == expected

    # Scalar and None load broadcasts
    assert list(compute_grid_stresses(edge_dists, None)) == [
        compute_grid_stress(d, None) for d in edge_dists
    ]
    assert list(compute_grid_stresses(edge_dists, 82.5)) == [
        compute_grid_stress(d, 82.5) for d in edge_dists
    ]

    # Empty input and mismatched length handling
    empty = compute_grid_stresses([], [])
    assert len(empty) == 0
    assert empty.dtype == np.float64

    with pytest.raises(ValueError, match="same length"):
        compute_grid_stresses([1.0, 2.0], [70.0])


def test_classify_stress_tiers_matches_scalar_across_random_boundaries_and_edge_cases():
    """Vectorized classify_stress_tiers matches scalar classify_stress_tier across all columns."""
    rng = np.random.default_rng(54321)
    boundary_scores = [0.0, 64.9, 64.94, 64.96, 65.0, 79.9, 79.94, 79.96, 80.0, 100.0, float("nan")]
    boundary_dists = [
        0.0,
        0.99,
        1.0,
        1.99,
        2.0,
        -0.5,
        -2.5,
        float("nan"),
        float("inf"),
        float("-inf"),
        None,
    ]

    rand_scores = np.round(rng.uniform(0.0, 100.0, size=200), 1).tolist()
    rand_dists = np.round(rng.uniform(-1.0, 6.0, size=200), 2).tolist()

    scores = boundary_scores + rand_scores
    dists = boundary_dists + rand_dists

    batch = classify_stress_tiers(scores, dists)
    assert list(batch.columns) == ["status", "insight", "pillar_color", "arc_color"]

    for idx, (s, d) in enumerate(zip(scores, dists, strict=True)):
        scalar = classify_stress_tier(s, d)
        row = batch.iloc[idx]
        assert row["status"] == scalar.status
        assert row["insight"] == scalar.insight
        assert row["pillar_color"] == scalar.pillar_color
        assert row["arc_color"] == scalar.arc_color

    # Empty input returns empty DataFrame with expected columns
    empty = classify_stress_tiers([], [])
    assert empty.empty
    assert list(empty.columns) == ["status", "insight", "pillar_color", "arc_color"]

    with pytest.raises(ValueError, match="same length"):
        classify_stress_tiers([65.0, 80.0], [1.0])


def test_classify_distance_tiers_matches_scalar_across_random_boundaries_and_edge_cases():
    """Vectorized classify_distance_tiers matches scalar classify_distance_tier across all columns."""
    rng = np.random.default_rng(98765)
    edge_dists = [
        0.0,
        0.99,
        0.999,
        1.0,
        1.99,
        1.999,
        2.0,
        2.5,
        -0.5,
        -2.34,
        float("nan"),
        float("inf"),
        float("-inf"),
        None,
        "invalid",
    ]
    rand_dists = np.round(rng.uniform(-0.5, 5.0, size=200), 2).tolist()
    all_dists = edge_dists + rand_dists

    batch = classify_distance_tiers(all_dists)
    assert list(batch.columns) == ["status", "insight", "pillar_color", "arc_color"]

    for idx, d in enumerate(all_dists):
        scalar = classify_distance_tier(d)
        row = batch.iloc[idx]
        assert row["status"] == scalar.status
        assert row["insight"] == scalar.insight
        assert row["pillar_color"] == scalar.pillar_color
        assert row["arc_color"] == scalar.arc_color

    # Explicit NaN check: insight uses 0.00 to match scalar classify_distance_tier
    nan_row = classify_distance_tiers([float("nan")]).iloc[0]
    assert nan_row["status"] == "Well-Served (< 1.00 mi)"
    assert "0.00 mi" in nan_row["insight"]

    # Empty input returns empty DataFrame with expected columns
    empty = classify_distance_tiers([])
    assert empty.empty
    assert list(empty.columns) == ["status", "insight", "pillar_color", "arc_color"]


def test_enrich_candidate_sites_and_chargers_match_scalar_helpers_and_edge_cases():
    """End-to-end enrichment matches scalar helpers across boundaries, NaN, inf, negatives, and filtering."""
    import national_grid_simulator as ngs

    raw_df = pd.DataFrame(
        [
            {
                "site_name": "Boundary Low",
                "source_lon": -79.9959,
                "source_lat": 40.4406,
                "nearest_charger": "Hub A",
                "target_lon": -79.99,
                "target_lat": 40.44,
                "dist_miles": 0.99,
                "trans_dist_miles": 1.61,
                "is_j40_dac": False,
            },
            {
                "site_name": "Boundary Mid",
                "source_lon": -86.1581,
                "source_lat": 39.7684,
                "nearest_charger": "Hub B",
                "target_lon": -86.15,
                "target_lat": 39.77,
                "dist_miles": 1.0,
                "trans_dist_miles": 1.625,
                "is_j40_dac": True,
            },
            {
                "site_name": "Boundary Desert",
                "source_lon": -104.9903,
                "source_lat": 39.7392,
                "nearest_charger": "Hub C",
                "target_lon": -104.99,
                "target_lat": 39.74,
                "dist_miles": 2.0,
                "trans_dist_miles": 2.88,
                "is_j40_dac": True,
            },
            {
                "site_name": "NaN Distance",
                "source_lon": -79.9959,
                "source_lat": 40.4406,
                "nearest_charger": "Hub D",
                "target_lon": -79.99,
                "target_lat": 40.44,
                "dist_miles": float("nan"),
                "trans_dist_miles": float("nan"),
                "is_j40_dac": True,
            },
            {
                "site_name": "Inf And Negative",
                "source_lon": -86.1581,
                "source_lat": 39.7684,
                "nearest_charger": "Hub E",
                "target_lon": -86.15,
                "target_lat": 39.77,
                "dist_miles": -0.5,
                "trans_dist_miles": float("inf"),
                "is_j40_dac": False,
            },
        ]
    )

    def _fake_load(code: str) -> tuple[float, bool, str]:
        if code == "PJM":
            return (90.0, True, "Live EIA-930 (PJM)")
        if code == "MISO":
            return (70.0, True, "Live EIA-930 (MISO)")
        return (BASELINE_REGION_LOAD_PCT, False, f"Baseline Fallback ({code})")

    for is_stress in (True, False):
        enriched, iso_loads, _label, metric_val, _warnings = ngs.enrich_candidate_sites(
            raw_df,
            is_stress_mode=is_stress,
            load_fetcher=_fake_load,
        )
        assert len(enriched) == len(raw_df)

        for _, row in enriched.iterrows():
            expected_stress = compute_grid_stress(row["trans_dist_miles"], row["site_region_load"])
            assert row["real_grid_stress"] == expected_stress
            tier = (
                classify_stress_tier(row["real_grid_stress"], row["trans_dist_miles"])
                if is_stress
                else classify_distance_tier(row["dist_miles"])
            )
            assert row["status"] == tier.status
            assert row["insight"] == tier.insight
            assert row["pillar_color"] == tier.pillar_color
            assert row["arc_color"] == tier.arc_color

        # NaN row preserves dist_miles_str == "N/A" while distance insight uses "0.00 mi"
        nan_row = enriched.loc[enriched["site_name"] == "NaN Distance"].iloc[0]
        assert nan_row["dist_miles_str"] == "N/A"
        assert nan_row["trans_dist_miles_str"] == "N/A"
        if not is_stress:
            assert "0.00 mi" in nan_row["insight"]
            assert metric_val == 1

    # Filtering with non-contiguous index preserves alignment without NaNs
    filtered_df = raw_df.iloc[[1, 3]].copy()
    filtered_enriched, _, _, _, _ = ngs.enrich_candidate_sites(
        filtered_df,
        is_stress_mode=True,
        load_fetcher=_fake_load,
    )
    assert list(filtered_enriched.index) == [1, 3]
    assert filtered_enriched["status"].notna().all()
    assert filtered_enriched["insight"].notna().all()

    # Empty DataFrame returns cleanly
    empty_out, empty_loads, _, empty_val, _ = ngs.enrich_candidate_sites(
        pd.DataFrame(),
        is_stress_mode=True,
        load_fetcher=_fake_load,
    )
    assert empty_out.empty
    assert empty_loads == {}
    assert empty_val == 0

    # enrich_active_chargers maps ISO loads via dictionary lookups
    chargers_df = pd.DataFrame(
        [
            {"station_name": "Pgh Hub", "lon": -79.9959, "lat": 40.4406, "ports": 8},
            {"station_name": "Indy Hub", "lon": -86.1581, "lat": 39.7684, "ports": 4},
        ]
    )
    enriched_chargers = ngs.enrich_active_chargers(chargers_df, iso_loads.copy(), _fake_load)
    assert list(enriched_chargers["site_iso_code"]) == ["PJM", "MISO"]
    assert list(enriched_chargers["site_region_load"]) == [90.0, 70.0]
    assert list(enriched_chargers["site_load_is_live"]) == [True, True]
    assert list(enriched_chargers["site_load_display"]) == [
        "90.0% (Live EIA-930)",
        "70.0% (Live EIA-930)",
    ]


def test_enrich_candidate_sites_structural_regression_no_axis1_apply_or_duplicate_format():
    """Verify enrichment avoids axis=1 apply, duplicate format_distance, and ISO .apply lambdas."""
    source = (REPO_ROOT / "simulator" / "data_access.py").read_text(encoding="utf-8")
    tree = ast.parse(source)

    funcs = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name in {"enrich_candidate_sites", "enrich_active_chargers"}
    }
    assert set(funcs.keys()) == {"enrich_candidate_sites", "enrich_active_chargers"}

    cand_fn = funcs["enrich_candidate_sites"]
    cand_src = ast.get_source_segment(source, cand_fn) or ""

    # No axis=1 apply calls in enrich_candidate_sites
    for node in ast.walk(cand_fn):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "apply"
        ):
            for kw in node.keywords:
                assert not (
                    kw.arg == "axis" and isinstance(kw.value, ast.Constant) and kw.value.value == 1
                ), "enrich_candidate_sites must not use DataFrame.apply(..., axis=1)"

    # No duplicate format_distance calls on dist_miles / trans_dist_miles
    assert "format_distance" not in cand_src
    assert "round_distance_columns(" in cand_src

    # Batch domain helpers are used for stress scoring and tier classification
    assert "compute_grid_stresses(" in cand_src
    assert "classify_stress_tiers(" in cand_src
    assert "classify_distance_tiers(" in cand_src

    # Both enrichment functions use .map for ISO load columns rather than site_iso_code.apply
    for fn_name, fn_node in funcs.items():
        fn_src = ast.get_source_segment(source, fn_node) or ""
        assert '["site_iso_code"].apply(' not in fn_src, (
            f"{fn_name} must not use site_iso_code.apply(lambda ...)"
        )
        assert fn_src.count('["site_iso_code"].map(') >= 4, (
            f"{fn_name} must map all 4 ISO load columns via .map(...)"
        )


def test_float_coercion_helpers_preserve_1d_error_messages_and_none_handling():
    """Shared float coercion helpers preserve module-specific 1D ValueError text and None -> NaN."""
    import math

    from grid_domain import iso as iso_mod
    from grid_domain import metrics as metrics_mod

    assert math.isnan(iso_mod._to_float_or_nan(None))
    assert math.isnan(metrics_mod._to_float_or_nan(None))
    assert math.isnan(iso_mod._to_float_or_nan("not-a-number"))

    with pytest.raises(ValueError, match=r"^Coordinate sequences must be one-dimensional\.$"):
        resolve_site_isos([[-79.9959, -86.1581]], [[40.4406, 39.7684]])

    with pytest.raises(ValueError, match=r"^Input sequences must be one-dimensional\.$"):
        compute_grid_stresses([[1.0, 2.0]])

    with pytest.raises(ValueError, match=r"^Input sequences must be one-dimensional\.$"):
        classify_stress_tiers([[70.0, 80.0]], [[1.0, 2.0]])

    with pytest.raises(ValueError, match=r"^Input sequences must be one-dimensional\.$"):
        classify_distance_tiers([[1.0, 2.0]])


def test_probe_eia_region_load_enforces_total_budget_on_timeouts_and_503():
    """Timeout and HTTP 503 retries stay strictly within total_budget and redact API keys."""
    from grid_domain.iso import (
        DEFAULT_EIA_RETRIES,
        DEFAULT_EIA_TIMEOUT,
        DEFAULT_EIA_TOTAL_BUDGET_SECONDS,
        EIA_CACHE_TTL_SECONDS,
    )

    # Canonical defaults guardrails
    assert BASELINE_REGION_LOAD_PCT == 70.0
    assert EIA_CACHE_TTL_SECONDS == 3600
    assert DEFAULT_EIA_MAX_WORKERS == 8
    assert DEFAULT_EIA_TOTAL_BUDGET_SECONDS == 8.0
    assert DEFAULT_EIA_RETRIES == 1
    assert isinstance(DEFAULT_EIA_TIMEOUT, tuple) and len(DEFAULT_EIA_TIMEOUT) == 2
    assert sum(DEFAULT_EIA_TIMEOUT) <= DEFAULT_EIA_TOTAL_BUDGET_SECONDS

    secret = "CANARY_SECRET_EIA_KEY_9911"

    # 1. Simulated timeouts respect total_budget and clamp per-attempt timeout
    timeout_calls: list[object] = []
    timeout_session = MagicMock()

    def _slow_timeout(url, *, params=None, headers=None, timeout=None):
        timeout_calls.append(timeout)
        time.sleep(0.18)
        raise requests.Timeout(f"read timed out for {url}?api_key={secret}")

    timeout_session.get.side_effect = _slow_timeout

    start = time.monotonic()
    probe = probe_eia_region_load(
        "PJM",
        api_key=secret,
        session=timeout_session,
        timeout=(0.2, 0.3),
        retries=5,
        backoffs=(0.15, 0.15, 0.15, 0.15, 0.15),
        total_budget=0.30,
    )
    elapsed = time.monotonic() - start

    assert elapsed < 1.0
    assert probe["attempts"] == 1, (
        "Retry must be aborted when remaining budget (<=0.12s) cannot cover backoff (0.15s)"
    )
    assert probe["computed_load_pct"] is None
    assert probe["error"] is not None
    assert secret not in probe["error"]
    assert "api_key=[REDACTED]" in probe["error"]

    # 2. Simulated HTTP 503 retries at most once with default retries=1 and stops within budget
    http_503_calls = 0
    session_503 = MagicMock()

    def _http_503(url, *, params=None, headers=None, timeout=None):
        nonlocal http_503_calls
        http_503_calls += 1
        resp = MagicMock()
        resp.status_code = 503
        resp.text = f"Service Unavailable api_key={secret}"
        return resp

    session_503.get.side_effect = _http_503
    start_503 = time.monotonic()
    probe_503 = probe_eia_region_load(
        "PJM",
        api_key=secret,
        session=session_503,
        backoffs=(0.05,),
        total_budget=2.0,
    )
    elapsed_503 = time.monotonic() - start_503

    assert http_503_calls == 2
    assert probe_503["attempts"] == 2
    assert probe_503["http_status"] == 503
    assert elapsed_503 < 1.0
    assert secret not in str(probe_503["error"])
    assert "api_key=[REDACTED]" in str(probe_503["error"])

    # 3. Regression check: many configured retries cannot exceed total_budget
    many_calls = 0
    many_session = MagicMock()

    def _slow_503(url, *, params=None, headers=None, timeout=None):
        nonlocal many_calls
        many_calls += 1
        time.sleep(0.12)
        resp = MagicMock()
        resp.status_code = 503
        resp.text = "503 Service Unavailable"
        return resp

    many_session.get.side_effect = _slow_503
    reg_start = time.monotonic()
    reg_probe = probe_eia_region_load(
        "MISO",
        api_key=secret,
        session=many_session,
        timeout=(0.2, 0.2),
        retries=8,
        backoffs=(0.02,) * 8,
        total_budget=0.28,
    )
    reg_elapsed = time.monotonic() - reg_start
    assert many_calls <= 3
    assert reg_probe["attempts"] == many_calls
    assert reg_elapsed < 0.6


def test_fetch_loads_for_iso_codes_worker_threads_use_thread_safe_stale_cache():
    """Multi-ISO worker threads without Streamlit ScriptRunContext preserve stale-cache fallback."""
    import streamlit as st

    import simulator.data_access as da
    from grid_domain.iso import clear_last_good_iso_loads

    clear_last_good_iso_loads()
    da.get_eia_telemetry_manager().shutdown(wait=True, timeout=2.0)
    st.cache_resource.clear()
    st.cache_data.clear()

    phase = {"fail_codes": set(), "loads": {"PJM": 84.2, "MISO": 76.5, "ERCO": 91.3}}

    def _fake_probe(respondent: str, **_kwargs):
        if respondent in phase["fail_codes"]:
            return {
                "respondent": respondent,
                "http_status": 503,
                "computed_load_pct": None,
                "latest_period": None,
                "error": "Service Unavailable",
            }
        return {
            "respondent": respondent,
            "http_status": 200,
            "computed_load_pct": phase["loads"][respondent],
            "latest_period": "2026-12-30T12",
            "error": None,
        }

    try:
        with patch.object(da, "probe_eia_endpoint", side_effect=_fake_probe):
            # Phase 1: Live multi-ISO fetch populates background snapshots without ScriptRunContext
            fetch_loads_for_iso_codes(
                ["PJM", "MISO", "ERCO"],
                da.fetch_real_time_grid_load,
            )
            assert da.get_eia_telemetry_manager().wait_for_idle(timeout=5.0)
            live_loads = fetch_loads_for_iso_codes(
                ["PJM", "MISO", "ERCO"],
                da.fetch_real_time_grid_load,
            )
            assert live_loads["PJM"][0] == 84.2 and live_loads["PJM"][1] is True
            assert live_loads["MISO"][0] == 76.5 and live_loads["MISO"][1] is True
            assert live_loads["ERCO"][0] == 91.3 and live_loads["ERCO"][1] is True

            # Phase 2: Cache expires; MISO & ERCO fail while PJM updates live
            da._fetch_eia_cached.clear()
            phase["fail_codes"] = {"MISO", "ERCO"}
            phase["loads"]["PJM"] = 85.0

            fetch_loads_for_iso_codes(
                ["PJM", "MISO", "ERCO"],
                da.fetch_real_time_grid_load,
            )
            assert da.get_eia_telemetry_manager().wait_for_idle(timeout=5.0)
            fallback_loads = fetch_loads_for_iso_codes(
                ["PJM", "MISO", "ERCO"],
                da.fetch_real_time_grid_load,
            )
            assert fallback_loads["PJM"][0] == 85.0 and fallback_loads["PJM"][1] is True
            assert fallback_loads["MISO"][0] == 76.5
            assert fallback_loads["MISO"][1] is False
            assert "Stale cache" in fallback_loads["MISO"][2]
            assert fallback_loads["ERCO"][0] == 91.3
            assert fallback_loads["ERCO"][1] is False
            assert "Stale cache" in fallback_loads["ERCO"][2]
    finally:
        da.get_eia_telemetry_manager().shutdown(wait=True, timeout=2.0)
        clear_last_good_iso_loads()
        st.cache_resource.clear()
        st.cache_data.clear()


def test_fetch_loads_for_iso_codes_enforces_batch_deadline_when_worker_hangs():
    """Hung ISO worker returns stale/baseline fallback at batch deadline without stalling caller."""
    from grid_domain.iso import clear_last_good_iso_loads, record_last_good_iso_load

    clear_last_good_iso_loads()
    release_hung = threading.Event()

    def _fetch_with_hang(code: str) -> tuple[float, bool, str]:
        if code == "ERCO":
            release_hung.wait(timeout=5.0)
            return (99.9, True, "Late ERCO")
        return (83.0 if code == "PJM" else 75.5, True, f"Live EIA-930 ({code})")

    try:
        # 1. Without prior last-good reading -> hung ISO returns baseline fallback
        start = time.monotonic()
        loads = fetch_loads_for_iso_codes(
            ["PJM", "ERCO", "MISO"],
            _fetch_with_hang,
            timeout=0.25,
        )
        elapsed = time.monotonic() - start

        assert elapsed < 1.0, f"Batch fetch waited on hung worker: {elapsed:.3f}s"
        assert list(loads.keys()) == ["PJM", "ERCO", "MISO"]
        assert loads["PJM"] == (83.0, True, "Live EIA-930 (PJM)")
        assert loads["MISO"] == (75.5, True, "Live EIA-930 (MISO)")
        assert loads["ERCO"][0] == BASELINE_REGION_LOAD_PCT
        assert loads["ERCO"][1] is False
        assert "timeout" in loads["ERCO"][2].lower()

        # 2. With prior last-good reading -> hung ISO returns stale-cache fallback
        record_last_good_iso_load("ERCO", 89.4, "EIA-930 ERCO (2026-12-30T11)")
        start_stale = time.monotonic()
        loads_stale = fetch_loads_for_iso_codes(
            ["PJM", "ERCO", "MISO"],
            _fetch_with_hang,
            timeout=0.25,
        )
        elapsed_stale = time.monotonic() - start_stale

        assert elapsed_stale < 1.0
        assert loads_stale["PJM"] == (83.0, True, "Live EIA-930 (PJM)")
        assert loads_stale["MISO"] == (75.5, True, "Live EIA-930 (MISO)")
        assert loads_stale["ERCO"][0] == 89.4
        assert loads_stale["ERCO"][1] is False
        assert "Stale cache" in loads_stale["ERCO"][2]
    finally:
        release_hung.set()
        clear_last_good_iso_loads()


def test_redact_eia_secret_scrubs_query_bounded_key_param():
    """redact_eia_secret scrubs ?key= and &key= query params without corrupting unrelated words."""
    census_marker = "CENSUS+KEY/999"
    text = (
        "403 Client Error: Forbidden for url: "
        f"https://api.census.gov/data/2024/acs/acs5?get=NAME&key={census_marker}&monkey=keepme"
    )
    redacted = redact_eia_secret(text, census_marker)
    assert census_marker not in redacted
    assert "&key=[REDACTED]" in redacted
    assert "monkey=keepme" in redacted

    first_param = "https://api.census.gov/data/2024/acs/acs5?key=TOP_SECRET_123&get=NAME"
    redacted_first = redact_eia_secret(first_param)
    assert "TOP_SECRET_123" not in redacted_first
    assert "?key=[REDACTED]&get=NAME" in redacted_first


def test_federal_benchmarks_redact_api_keys_in_errors_and_debug_logs(monkeypatch, caplog):
    """HTTP 403 failures in federal_benchmarks never leak API keys into notes, provenance, or logs."""
    import logging
    from urllib.parse import quote, urlencode

    from grid_domain import federal_benchmarks as fb

    afdc_marker = "AFDC_INERT+KEY/001"
    openei_marker = "OPENEI_INERT+KEY/002"
    eia_marker = "EIA_INERT+KEY/003"
    census_marker = "CENSUS_INERT+KEY/004"

    class _Mock403Session:
        def get(self, url, params=None, headers=None, timeout=None):
            query = urlencode(params or {}, doseq=True)
            full_url = f"{url}?{query}" if query else url
            resp = requests.Response()
            resp.status_code = 403
            resp.reason = "Forbidden"
            resp.url = full_url
            return resp

    session_403 = _Mock403Session()

    with caplog.at_level(logging.DEBUG, logger="grid_domain.federal_benchmarks"):
        comp = fb.fetch_competitive_landscape(
            39.7392,
            -104.9903,
            nrel_api_key=afdc_marker,
            allow_live_api=True,
            session=session_403,
        )
        assert comp.status == "UNAVAILABLE"
        assert afdc_marker not in comp.notes
        assert quote(afdc_marker, safe="") not in comp.notes
        assert "[REDACTED]" in comp.notes

        monkeypatch.setenv("NREL_API_KEY", afdc_marker)
        monkeypatch.setenv("OPENEI_API_KEY", openei_marker)
        monkeypatch.setenv("EIA_API_KEY", eia_marker)
        monkeypatch.setenv("CENSUS_API_KEY", census_marker)
        intel = fb.evaluate_site_federal_intelligence(
            {
                "site_title": "Test Site",
                "lat": 39.7392,
                "lon": -104.9903,
                "county_fips": "08031",
                "state_abbr": "ZZ",
            },
            allow_live_api=True,
            session=session_403,
        )
        assert afdc_marker not in intel.competition.notes
        assert quote(afdc_marker, safe="") not in intel.competition.notes
        for item in intel.provenance:
            for marker in (afdc_marker, openei_marker, eia_marker, census_marker):
                assert marker not in item.notes
                assert quote(marker, safe="") not in item.notes

        fb.fetch_site_tariff(
            39.7392,
            -104.9903,
            state_abbr="ZZ",
            allow_live_api=True,
            openei_api_key=openei_marker,
            eia_api_key=eia_marker,
            session=session_403,
        )
        fb.fetch_county_acs_context(
            "08031",
            allow_live_api=True,
            census_api_key=census_marker,
            session=session_403,
        )

    debug_logs = [
        record.getMessage()
        for record in caplog.records
        if record.name == "grid_domain.federal_benchmarks"
    ]
    assert debug_logs, "Expected debug logs from failed federal benchmark HTTP 403 lookups"
    for marker in (afdc_marker, openei_marker, eia_marker, census_marker):
        encoded = quote(marker, safe="")
        assert all(marker not in msg and encoded not in msg for msg in debug_logs)


def test_federal_benchmarks_standalone_fallback_redactor(monkeypatch):
    """Standalone loading of federal_benchmarks.py works without grid_domain.iso and redacts keys."""
    import builtins
    import importlib.util
    import sys

    real_import = builtins.__import__

    def _blocking_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "grid_domain.iso" or (name == "grid_domain" and "iso" in (fromlist or ())):
            raise ImportError("Simulated standalone CI environment without grid_domain.iso")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _blocking_import)
    module_path = REPO_ROOT / "grid_domain" / "federal_benchmarks.py"
    spec = importlib.util.spec_from_file_location("_test_standalone_fb", module_path)
    assert spec is not None and spec.loader is not None
    standalone_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = standalone_mod
    try:
        spec.loader.exec_module(standalone_mod)
        secret = "STANDALONE+SECRET/42"
        sample = (
            f"403 for https://example.gov/api?api_key=LEAK1&key={secret}&monkey=ok "
            f"and {secret} and STANDALONE%2BSECRET%2F42"
        )
        redacted = standalone_mod._redact_api_secret(sample, secret)
        assert "LEAK1" not in redacted
        assert secret not in redacted
        assert "STANDALONE%2BSECRET%2F42" not in redacted
        assert "api_key=[REDACTED]" in redacted
        assert "&key=[REDACTED]" in redacted
        assert "monkey=ok" in redacted
    finally:
        sys.modules.pop(spec.name, None)
