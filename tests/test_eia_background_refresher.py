"""Tests for background EIA-930 telemetry refresher, single-flight deduplication, and EIA_DEBUG."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from unittest.mock import MagicMock, patch

import pytest
import streamlit as st

from grid_domain import (
    BASELINE_REGION_LOAD_PCT,
    DEFAULT_EIA_MAX_WORKERS,
    EIA_BACKGROUND_BACKOFFS,
    EIA_BACKGROUND_MAX_RETRIES,
    EIA_BACKGROUND_TIMEOUT,
    EIA_CACHE_TTL_SECONDS,
    ISO_FOOTPRINTS,
    UNMAPPED_ISO_CODE,
    EIATelemetryManager,
    fetch_loads_for_iso_codes,
)
from simulator import data_access, sidebar


@pytest.fixture(autouse=True)
def _reset_eia_manager():
    prior = data_access.get_eia_telemetry_manager()
    prior.wait_for_idle(timeout=2.0)
    prior.shutdown(wait=True, timeout=2.0)
    st.cache_resource.clear()
    st.cache_data.clear()
    pre_existing = {
        t.ident for t in threading.enumerate() if t.name.startswith("eia-telemetry-worker-")
    }
    yield
    manager = data_access.get_eia_telemetry_manager()
    manager.wait_for_idle(timeout=2.0)
    manager.shutdown(wait=True, timeout=2.0)
    st.cache_resource.clear()
    st.cache_data.clear()
    leaked = [
        t
        for t in threading.enumerate()
        if t.name.startswith("eia-telemetry-worker-") and t.ident not in pre_existing
    ]
    assert leaked == [], f"Leaked background EIA threads after teardown: {leaked}"


def _ok_probe(respondent: str, load_pct: float = 84.5, period: str = "2026-12-30T12") -> dict:
    return {
        "respondent": respondent,
        "key_source": "test",
        "key_present": True,
        "key_len": 8,
        "http_status": 200,
        "attempts": 1,
        "row_count": 2,
        "paired_periods": 1,
        "latest_period": period,
        "computed_load_pct": load_pct,
        "error": None,
    }


def _fail_probe(respondent: str, status: int = 503, error: str = "Service Unavailable") -> dict:
    return {
        "respondent": respondent,
        "key_source": "test",
        "key_present": True,
        "key_len": 8,
        "http_status": status,
        "attempts": 2,
        "row_count": 0,
        "paired_periods": 0,
        "latest_period": None,
        "computed_load_pct": None,
        "error": error,
    }


def test_benchmark_single_and_multi_iso_reads_under_10ms_including_30s_stall():
    """Cold misses, cache hits, and simulated 30s upstream stalls all return in under 10ms."""
    release_stall = threading.Event()
    stall_started = threading.Event()

    def _stalled_probe(respondent: str) -> dict:
        stall_started.set()
        release_stall.wait(timeout=30.0)
        return _ok_probe(respondent, load_pct=91.2)

    try:
        with patch.object(data_access, "probe_eia_endpoint", side_effect=_stalled_probe):
            # 1. Cold miss on single ISO while upstream stalls for 30s
            t0 = time.perf_counter()
            load_pct, is_live, source = data_access.fetch_real_time_grid_load("PJM")
            cold_single_ms = (time.perf_counter() - t0) * 1000.0
            assert cold_single_ms < 10.0, f"Cold single-ISO read took {cold_single_ms:.2f}ms"
            assert load_pct == BASELINE_REGION_LOAD_PCT
            assert is_live is False
            assert "refreshing" in source.lower()

            # Wait until background worker is actively stalled in upstream call
            assert stall_started.wait(timeout=2.0)

            # 2. Repeated read during active 30s upstream stall still returns in < 10ms
            t0 = time.perf_counter()
            stall_result = data_access.fetch_real_time_grid_load("PJM")
            stall_single_ms = (time.perf_counter() - t0) * 1000.0
            assert stall_single_ms < 10.0, f"Stalled single-ISO read took {stall_single_ms:.2f}ms"
            assert stall_result[0] == BASELINE_REGION_LOAD_PCT
            assert stall_result[1] is False

            # 3. Multi-ISO read across 5 balancing authorities + unmapped during 30s stall < 10ms
            multi_codes = ["PJM", "MISO", "ERCO", "CISO", "NYIS", UNMAPPED_ISO_CODE]
            t0 = time.perf_counter()
            multi_loads = fetch_loads_for_iso_codes(
                multi_codes, data_access.fetch_real_time_grid_load
            )
            stall_multi_ms = (time.perf_counter() - t0) * 1000.0
            assert stall_multi_ms < 10.0, f"Stalled multi-ISO read took {stall_multi_ms:.2f}ms"
            assert list(multi_loads.keys()) == multi_codes
            assert all(
                v[0] == BASELINE_REGION_LOAD_PCT and v[1] is False for v in multi_loads.values()
            )

        # Release stalled background workers so snapshots populate
        release_stall.set()
        assert data_access.get_eia_telemetry_manager().wait_for_idle(timeout=5.0)

        # 4. Warm cache hit on single ISO and multi-ISO < 10ms
        t0 = time.perf_counter()
        hit_single = data_access.fetch_real_time_grid_load("PJM")
        hit_single_ms = (time.perf_counter() - t0) * 1000.0
        assert hit_single_ms < 10.0, f"Warm single-ISO hit took {hit_single_ms:.2f}ms"
        assert hit_single[0] == 91.2
        assert hit_single[1] is True

        t0 = time.perf_counter()
        hit_multi = fetch_loads_for_iso_codes(multi_codes, data_access.fetch_real_time_grid_load)
        hit_multi_ms = (time.perf_counter() - t0) * 1000.0
        assert hit_multi_ms < 10.0, f"Warm multi-ISO hit took {hit_multi_ms:.2f}ms"
        for code in ("PJM", "MISO", "ERCO", "CISO", "NYIS"):
            assert hit_multi[code][0] == 91.2
            assert hit_multi[code][1] is True
        assert hit_multi[UNMAPPED_ISO_CODE][1] is False
    finally:
        release_stall.set()


def test_single_flight_deduplicates_ten_concurrent_calls_for_same_respondent():
    """10 concurrent calls for the same respondent must trigger only 1 outbound HTTP probe."""
    probe_started = threading.Event()
    release_probe = threading.Event()
    probe_calls = 0
    probe_lock = threading.Lock()

    def _counting_probe(respondent: str) -> dict:
        nonlocal probe_calls
        with probe_lock:
            probe_calls += 1
        probe_started.set()
        release_probe.wait(timeout=5.0)
        return _ok_probe(respondent, load_pct=87.3)

    barrier = threading.Barrier(10)
    results: list[tuple[float, bool, str]] = []
    results_lock = threading.Lock()

    def _caller() -> None:
        barrier.wait(timeout=5.0)
        res = data_access.fetch_real_time_grid_load("PJM")
        with results_lock:
            results.append(res)

    try:
        with patch.object(data_access, "probe_eia_endpoint", side_effect=_counting_probe):
            with ThreadPoolExecutor(max_workers=10) as pool:
                futures = [pool.submit(_caller) for _ in range(10)]
                for f in futures:
                    f.result(timeout=5.0)

            assert probe_started.wait(timeout=2.0)
            assert probe_calls == 1
            assert len(results) == 10
            assert all(r[0] == BASELINE_REGION_LOAD_PCT and r[1] is False for r in results)

            release_probe.set()
            assert data_access.get_eia_telemetry_manager().wait_for_idle(timeout=5.0)
            assert probe_calls == 1

            # Subsequent read serves the populated live snapshot
            live_pct, live_flag, live_source = data_access.fetch_real_time_grid_load("PJM")
            assert live_pct == 87.3
            assert live_flag is True
            assert "EIA-930 PJM" in live_source
    finally:
        release_probe.set()


def test_stale_fallback_persists_across_single_iso_multi_iso_and_worker_threads():
    """After a successful refresh, subsequent upstream failure serves last-good stale data everywhere."""
    now_box = [1000.0]
    manager = EIATelemetryManager(
        ttl_seconds=float(EIA_CACHE_TTL_SECONDS),
        max_workers=DEFAULT_EIA_MAX_WORKERS,
        clock=lambda: now_box[0],
    )
    should_fail = [False]

    def _probe(respondent: str) -> dict:
        if should_fail[0]:
            return _fail_probe(respondent, status=503, error="EIA upstream 503")
        return _ok_probe(respondent, load_pct=88.5 if respondent == "PJM" else 76.2)

    try:
        with (
            patch.object(data_access, "get_eia_telemetry_manager", return_value=manager),
            patch.object(data_access, "probe_eia_endpoint", side_effect=_probe),
        ):
            # Initial cold fetch triggers background population
            fetch_loads_for_iso_codes(["PJM", "MISO"], data_access.fetch_real_time_grid_load)
            assert manager.wait_for_idle(timeout=5.0)

            assert data_access.fetch_real_time_grid_load("PJM")[0] == 88.5
            assert data_access.fetch_real_time_grid_load("MISO")[0] == 76.2

            # Advance clock past TTL and simulate upstream 503 outage
            now_box[0] += float(EIA_CACHE_TTL_SECONDS) + 10.0
            should_fail[0] = True

            # Expired read immediately serves stale last-good and schedules background refresh
            stale_pjm = data_access.fetch_real_time_grid_load("PJM")
            assert stale_pjm[0] == 88.5
            assert stale_pjm[1] is True
            assert "Stale cache" in stale_pjm[2]

            stale_multi = fetch_loads_for_iso_codes(
                ["PJM", "MISO"], data_access.fetch_real_time_grid_load
            )
            assert stale_multi["PJM"][0] == 88.5
            assert stale_multi["PJM"][1] is True
            assert stale_multi["MISO"][0] == 76.2
            assert stale_multi["MISO"][1] is True
            assert "Stale cache" in stale_multi["MISO"][2]

            # Wait for failing background refreshes to complete
            assert manager.wait_for_idle(timeout=5.0)

            # Even after failed refresh and from worker threads without ScriptRunContext,
            # last-good reading is served with stale metadata
            def _worker_reads():
                single = data_access.fetch_real_time_grid_load("PJM")
                multi = fetch_loads_for_iso_codes(
                    ["PJM", "MISO"], data_access.fetch_real_time_grid_load
                )
                return single, multi

            with ThreadPoolExecutor(max_workers=2) as pool:
                worker_single, worker_multi = pool.submit(_worker_reads).result(timeout=5.0)

            assert worker_single[0] == 88.5
            assert worker_single[1] is True
            assert "Stale cache" in worker_single[2]
            assert "retry failed" in worker_single[2]

            assert worker_multi["PJM"][0] == 88.5
            assert worker_multi["PJM"][1] is True
            assert "Stale cache" in worker_multi["PJM"][2]
            assert worker_multi["MISO"][0] == 76.2
            assert worker_multi["MISO"][1] is True
            assert "Stale cache" in worker_multi["MISO"][2]
            assert "retry failed" in worker_multi["MISO"][2]
    finally:
        manager.shutdown(wait=True, timeout=2.0)


def test_eia_debug_expander_reads_stored_diagnostics_without_uncached_probe():
    """EIA_DEBUG renders stored diagnostic metadata by default and probes only on button click."""
    probe_calls: list[str] = []

    def _probe(respondent: str) -> dict:
        probe_calls.append(respondent)
        return _ok_probe(respondent, load_pct=83.1)

    def _make_fake_st(*, click_diagnostic_btn: bool = False):
        fake_st = MagicMock()
        fake_st.sidebar.expander.return_value = nullcontext()
        json_payloads: list[dict] = []
        fake_st.json.side_effect = lambda payload: json_payloads.append(payload)

        def _button(_label: str, *, key: str | None = None, **_kwargs) -> bool:
            return click_diagnostic_btn and key == "run_eia_diagnostic_probe_btn"

        fake_st.button.side_effect = _button
        return fake_st, json_payloads

    with (
        patch.object(sidebar, "_get_secret", return_value="true"),
        patch.object(data_access, "probe_eia_endpoint", side_effect=_probe),
    ):
        # Normal rerun with EIA_DEBUG=true must NOT invoke probe_eia_endpoint
        fake_st, payloads = _make_fake_st(click_diagnostic_btn=False)
        sidebar.render_sidebar_telemetry_status(
            primary_iso_code="PJM",
            primary_load=70.0,
            primary_is_live=False,
            primary_load_source="Baseline Fallback (PJM — refreshing live EIA-930 in background)",
            st_mod=fake_st,
        )
        assert probe_calls == []
        assert len(payloads) == 1
        assert payloads[0]["respondent"] == "PJM"
        assert payloads[0]["status"] == "not_probed"

        # Clicking the explicit on-demand diagnostic button executes one probe and stores it
        fake_st_click, click_payloads = _make_fake_st(click_diagnostic_btn=True)
        sidebar.render_sidebar_telemetry_status(
            primary_iso_code="PJM",
            primary_load=70.0,
            primary_is_live=False,
            primary_load_source="Baseline Fallback (PJM)",
            st_mod=fake_st_click,
        )
        assert probe_calls == ["PJM"]
        assert len(click_payloads) == 1
        assert click_payloads[0]["computed_load_pct"] == 83.1
        assert click_payloads[0]["status"] == "live"

        # Subsequent normal rerun reads stored diagnostics with zero additional probes
        fake_st_after, after_payloads = _make_fake_st(click_diagnostic_btn=False)
        sidebar.render_sidebar_telemetry_status(
            primary_iso_code="PJM",
            primary_load=83.1,
            primary_is_live=True,
            primary_load_source="EIA-930 PJM (2026-12-30T12)",
            st_mod=fake_st_after,
        )
        assert probe_calls == ["PJM"]
        assert len(after_payloads) == 1
        assert after_payloads[0]["computed_load_pct"] == 83.1


def test_worker_pool_bounded_to_default_max_workers_and_uses_daemon_threads():
    """All 14 ISOs run across at most DEFAULT_EIA_MAX_WORKERS daemon threads and exit cleanly."""
    lock = threading.Lock()
    active = 0
    peak_active = 0
    worker_daemon_flags: list[bool] = []

    def _slow_probe(respondent: str) -> dict:
        nonlocal active, peak_active
        with lock:
            active += 1
            peak_active = max(peak_active, active)
            worker_daemon_flags.append(threading.current_thread().daemon)
        try:
            time.sleep(0.03)
            return _ok_probe(respondent, load_pct=80.0)
        finally:
            with lock:
                active -= 1

    all_codes = [data["code"] for data in ISO_FOOTPRINTS.values()]
    with patch.object(data_access, "probe_eia_endpoint", side_effect=_slow_probe):
        loads = fetch_loads_for_iso_codes(all_codes, data_access.fetch_real_time_grid_load)
        assert len(loads) == 14
        assert data_access.get_eia_telemetry_manager().wait_for_idle(timeout=5.0)

    assert peak_active > 1
    assert peak_active <= DEFAULT_EIA_MAX_WORKERS
    assert len(worker_daemon_flags) == 14
    assert all(worker_daemon_flags)


def test_probe_eia_endpoint_applies_bounded_timeouts_and_short_retry_cap():
    """probe_eia_endpoint enforces bounded connect/read timeouts and short retry cap."""
    with (
        patch.object(data_access, "_get_secret_with_source", return_value=("mock-key", "test")),
        patch.object(
            data_access, "probe_eia_region_load", return_value=_ok_probe("PJM")
        ) as mock_fn,
    ):
        result = data_access.probe_eia_endpoint("PJM")
        assert result["computed_load_pct"] == 84.5
        mock_fn.assert_called_once()
        kwargs = mock_fn.call_args.kwargs
        assert kwargs["timeout"] == EIA_BACKGROUND_TIMEOUT
        assert kwargs["retries"] == EIA_BACKGROUND_MAX_RETRIES
        assert kwargs["backoffs"] == EIA_BACKGROUND_BACKOFFS
