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
    TELEMETRY_FRESHNESS_FALLBACK,
    TELEMETRY_FRESHNESS_LIVE,
    TELEMETRY_FRESHNESS_REFRESHING,
    TELEMETRY_FRESHNESS_STALE,
    UNMAPPED_ISO_CODE,
    EIATelemetryManager,
    fetch_loads_for_iso_codes,
    infer_telemetry_freshness,
)
from grid_domain.dossier import _badge_html, _format_load_display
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
            assert stale_pjm[1] is False
            assert "Stale cache" in stale_pjm[2]
            assert (
                infer_telemetry_freshness(stale_pjm[1], stale_pjm[2]) == TELEMETRY_FRESHNESS_STALE
            )

            stale_multi = fetch_loads_for_iso_codes(
                ["PJM", "MISO"], data_access.fetch_real_time_grid_load
            )
            assert stale_multi["PJM"][0] == 88.5
            assert stale_multi["PJM"][1] is False
            assert stale_multi["MISO"][0] == 76.2
            assert stale_multi["MISO"][1] is False
            assert "Stale cache" in stale_multi["MISO"][2]

            # Wait for failing background refreshes to complete
            assert manager.wait_for_idle(timeout=5.0)

            # Even after failed refresh and from worker threads without ScriptRunContext,
            # last-good reading is served with stale metadata and is_live=False
            def _worker_reads():
                single = data_access.fetch_real_time_grid_load("PJM")
                multi = fetch_loads_for_iso_codes(
                    ["PJM", "MISO"], data_access.fetch_real_time_grid_load
                )
                return single, multi

            with ThreadPoolExecutor(max_workers=2) as pool:
                worker_single, worker_multi = pool.submit(_worker_reads).result(timeout=5.0)

            assert worker_single[0] == 88.5
            assert worker_single[1] is False
            assert "Stale cache" in worker_single[2]
            assert "retry failed" in worker_single[2]

            assert worker_multi["PJM"][0] == 88.5
            assert worker_multi["PJM"][1] is False
            assert "Stale cache" in worker_multi["PJM"][2]
            assert worker_multi["MISO"][0] == 76.2
            assert worker_multi["MISO"][1] is False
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
            return click_diagnostic_btn and key == "run_eia_probe_btn"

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


def test_four_state_freshness_lifecycle_in_telemetry_manager():
    """Verify refreshing -> live -> stale (TTL expiry) -> stale (retry failed) -> fallback states."""
    now_box = [1000.0]
    release_probe = threading.Event()
    probe_started = threading.Event()
    mode = ["ok"]

    def _probe(respondent: str) -> dict:
        probe_started.set()
        release_probe.wait(timeout=5.0)
        if mode[0] == "fail":
            return _fail_probe(respondent, status=503, error="Upstream outage")
        return _ok_probe(respondent, load_pct=82.4)

    manager = EIATelemetryManager(
        ttl_seconds=60.0,
        failure_ttl_seconds=30.0,
        clock=lambda: now_box[0],
    )
    try:
        # 1. Cold start -> refreshing (is_live=False, in_flight=True)
        cold = manager.get_load_reading("PJM", probe_fn=_probe)
        assert probe_started.wait(timeout=2.0)
        assert cold.load_pct == BASELINE_REGION_LOAD_PCT
        assert cold.is_live is False
        assert cold.freshness == TELEMETRY_FRESHNESS_REFRESHING
        assert cold.in_flight is True

        # 2. Complete probe -> live (is_live=True, freshness="live")
        release_probe.set()
        assert manager.wait_for_idle(timeout=5.0)
        live = manager.get_load_reading("PJM", probe_fn=_probe)
        assert live.load_pct == 82.4
        assert live.is_live is True
        assert live.freshness == TELEMETRY_FRESHNESS_LIVE
        assert live.in_flight is False

        # 3. Advance past TTL -> stale while refreshing in background (is_live=False)
        now_box[0] += 65.0
        mode[0] = "fail"
        release_probe.clear()
        probe_started.clear()
        stale_refreshing = manager.get_load_reading("PJM", probe_fn=_probe)
        assert stale_refreshing.load_pct == 82.4
        assert stale_refreshing.is_live is False
        assert stale_refreshing.freshness == TELEMETRY_FRESHNESS_STALE
        assert stale_refreshing.in_flight is True
        assert "Stale cache" in stale_refreshing.source

        # 4. Retry fails -> stale with retry failed reason (is_live=False)
        release_probe.set()
        assert manager.wait_for_idle(timeout=5.0)
        stale_failed = manager.get_load_reading("PJM", probe_fn=_probe)
        assert stale_failed.load_pct == 82.4
        assert stale_failed.is_live is False
        assert stale_failed.freshness == TELEMETRY_FRESHNESS_STALE
        assert stale_failed.in_flight is False
        assert "retry failed" in stale_failed.source
        assert manager.get_diagnostics("PJM")["freshness"] == TELEMETRY_FRESHNESS_STALE

        # 5. Cold ISO that fails with no last-good -> fallback (is_live=False)
        manager.get_load_reading("MISO", probe_fn=_probe)
        assert manager.wait_for_idle(timeout=5.0)
        fallback = manager.get_load_reading("MISO", probe_fn=_probe)
        assert fallback.load_pct == BASELINE_REGION_LOAD_PCT
        assert fallback.is_live is False
        assert fallback.freshness == TELEMETRY_FRESHNESS_FALLBACK

        # 6. Unmapped ISO -> fallback
        unmapped = manager.get_load_reading(UNMAPPED_ISO_CODE, probe_fn=_probe)
        assert unmapped.is_live is False
        assert unmapped.freshness == TELEMETRY_FRESHNESS_FALLBACK
    finally:
        release_probe.set()
        manager.shutdown(wait=True, timeout=2.0)


def test_sidebar_renders_distinct_badges_for_all_four_freshness_states():
    """Sidebar renders live, stale, refreshing, and fallback badges accurately."""
    cases = [
        (
            84.5,
            True,
            "EIA-930 PJM (2026-12-30T12)",
            TELEMETRY_FRESHNESS_LIVE,
            "live-badge",
            "LIVE EIA-930 LOAD (PJM): 84.5%",
        ),
        (
            84.5,
            False,
            "Stale cache · EIA-930 PJM (2026-12-30T12) (retry failed: HTTP 503)",
            TELEMETRY_FRESHNESS_STALE,
            "stale-badge",
            "STALE CACHE (PJM): 84.5%",
        ),
        (
            70.0,
            False,
            "Baseline Fallback (PJM — refreshing live EIA-930 in background)",
            TELEMETRY_FRESHNESS_REFRESHING,
            "refreshing-badge",
            "REFRESHING EIA-930 (PJM): 70.0%",
        ),
        (
            70.0,
            False,
            "Baseline Fallback (PJM, EIA-930 offline)",
            TELEMETRY_FRESHNESS_FALLBACK,
            "fallback-badge",
            "FALLBACK LOAD: 70.0%",
        ),
    ]

    with patch.object(sidebar, "_get_secret", return_value="false"):
        for load_pct, is_live, source, freshness, expected_cls, expected_text in cases:
            fake_st = MagicMock()
            fake_st.sidebar.button.return_value = False
            fake_st.session_state = {}
            sidebar.render_sidebar_telemetry_status(
                primary_iso_code="PJM",
                primary_load=load_pct,
                primary_is_live=is_live,
                primary_load_source=source,
                primary_freshness=freshness,
                st_mod=fake_st,
            )
            first_md = fake_st.sidebar.markdown.call_args_list[0].args[0]
            assert f"class='{expected_cls}'" in first_md
            assert expected_text in first_md
            if freshness != TELEMETRY_FRESHNESS_LIVE:
                assert "live-badge" not in first_md
                assert "LIVE EIA-930 LOAD" not in first_md


def test_refresh_telemetry_button_visible_without_eia_debug_and_triggers_invalidation():
    """Normal users see Refresh Telemetry when EIA_DEBUG=false and clicking invalidates + reruns."""
    fake_st = MagicMock()
    fake_st.session_state = {
        sidebar.TELEMETRY_POLL_STATE_KEY: {"scope": ("PJM",), "exhausted": True}
    }
    fake_st.sidebar.button.return_value = True

    with (
        patch.object(sidebar, "_get_secret", return_value="false"),
        patch.object(sidebar._fetch_eia_cached, "clear") as mock_clear,
    ):
        sidebar.render_sidebar_telemetry_status(
            primary_iso_code="PJM",
            primary_load=84.5,
            primary_is_live=False,
            primary_load_source="Stale cache · EIA-930 PJM (retry failed)",
            st_mod=fake_st,
        )

    fake_st.sidebar.button.assert_called_once_with(
        "Refresh Telemetry",
        key="refresh_eia_cache_btn",
        width="stretch",
    )
    mock_clear.assert_called_once()
    fake_st.rerun.assert_called_once()
    assert sidebar.TELEMETRY_POLL_STATE_KEY not in fake_st.session_state
    # Diagnostics expander must NOT open when EIA_DEBUG=false
    expander_labels = [call.args[0] for call in fake_st.sidebar.expander.call_args_list]
    assert "EIA-930 Diagnostics" not in expander_labels


def test_format_load_display_and_dossier_formatter_all_four_states():
    """format_load_display and _format_load_display emit consistent labels for all 4 states."""
    for formatter in (data_access.format_load_display, _format_load_display):
        assert formatter(84.5, True, "PJM", "EIA-930 PJM (2026-12-30T12)") == "84.5% (Live EIA-930)"
        assert (
            formatter(84.5, False, "PJM", "Stale cache · EIA-930 PJM (retry failed)")
            == "84.5% (Stale EIA-930)"
        )
        assert (
            formatter(
                70.0,
                False,
                "PJM",
                "Baseline Fallback (PJM — refreshing live EIA-930 in background)",
            )
            == "70.0% (Refreshing EIA-930)"
        )
        assert (
            formatter(70.0, False, "PJM", "Baseline Fallback (PJM, EIA-930 offline)")
            == "70.0% (Baseline Fallback)"
        )
        # Explicit freshness parameter overrides legacy flags
        assert formatter(81.0, False, "PJM", "", freshness="stale") == "81.0% (Stale EIA-930)"
        assert (
            formatter(70.0, False, "PJM", "", freshness="refreshing")
            == "70.0% (Refreshing EIA-930)"
        )

    assert "stale-badge" in _badge_html("Stale", "stale")
    assert "refreshing-badge" in _badge_html("Refreshing", "refreshing")


def test_cold_start_poller_reruns_on_completion_and_stops_when_idle_or_exhausted():
    """Bounded cold-start poller triggers one app rerun on probe completion and stops after budget."""
    now_box = [100.0]
    in_flight_set = {"PJM"}
    completed_probes: set[str] = set()

    class _StubManager:
        def is_in_flight(self, code: str) -> bool:
            return code in in_flight_set

        def get_diagnostics(self, code: str) -> dict:
            return {
                "respondent": code,
                "last_probe_utc": "2026-12-30T12:00:00+00:00" if code in completed_probes else None,
            }

    class _FakeSt:
        def __init__(self) -> None:
            self.session_state: dict = {}
            self.fragment_calls: list[float] = []
            self.fragment_fn = None
            self.rerun_scopes: list[str | None] = []

        def fragment(self, *, run_every: float):
            self.fragment_calls.append(run_every)

            def _decorator(fn):
                self.fragment_fn = fn
                return fn

            return _decorator

        def rerun(self, *, scope: str | None = None) -> None:
            self.rerun_scopes.append(scope)

    mgr = _StubManager()

    # Case 1: Cold-start probe finishes on tick 2 -> triggers one app rerun, then stops polling
    fake_st = _FakeSt()
    mounted = sidebar.render_telemetry_cold_start_poller(
        ["PJM", UNMAPPED_ISO_CODE],
        iso_loads={
            "PJM": (
                70.0,
                False,
                "Baseline Fallback (PJM — refreshing live EIA-930 in background)",
            )
        },
        st_mod=fake_st,
        manager=mgr,
        clock=lambda: now_box[0],
        poll_interval=3.0,
        max_duration=15.0,
    )
    assert mounted is True
    assert fake_st.fragment_calls == [3.0]
    assert fake_st.rerun_scopes == []  # Still in-flight on initial render

    # Tick at +3s while still in-flight -> no rerun yet
    now_box[0] += 3.0
    fake_st.fragment_fn()
    assert fake_st.rerun_scopes == []

    # Probe completes at +6s -> triggers one full app rerun and clears poll state
    now_box[0] += 3.0
    in_flight_set.clear()
    completed_probes.add("PJM")
    fake_st.fragment_fn()
    assert fake_st.rerun_scopes == ["app"]
    assert sidebar.TELEMETRY_POLL_STATE_KEY not in fake_st.session_state

    # After rerun with live data, poller does NOT mount
    mounted_after = sidebar.render_telemetry_cold_start_poller(
        ["PJM"],
        iso_loads={"PJM": (84.5, True, "EIA-930 PJM (2026-12-30T12)")},
        st_mod=fake_st,
        manager=mgr,
        clock=lambda: now_box[0],
    )
    assert mounted_after is False

    # Case 2: Offline / stalled probe exceeds 15s budget -> one final rerun, then exhausted & stops
    in_flight_set.add("MISO")
    now_box[0] = 500.0
    fake_st_offline = _FakeSt()
    assert (
        sidebar.render_telemetry_cold_start_poller(
            ["MISO"],
            iso_loads={
                "MISO": (
                    70.0,
                    False,
                    "Baseline Fallback (MISO — refreshing live EIA-930 in background)",
                )
            },
            st_mod=fake_st_offline,
            manager=mgr,
            clock=lambda: now_box[0],
            poll_interval=3.0,
            max_duration=15.0,
        )
        is True
    )
    assert fake_st_offline.rerun_scopes == []

    # Advance past 15s budget while still in-flight -> triggers one final rerun and marks exhausted
    now_box[0] += 15.0
    fake_st_offline.fragment_fn()
    assert fake_st_offline.rerun_scopes == ["app"]
    assert fake_st_offline.session_state[sidebar.TELEMETRY_POLL_STATE_KEY]["exhausted"] is True

    # Next render with exhausted budget must NOT mount poller again (no infinite rerun loop)
    assert (
        sidebar.render_telemetry_cold_start_poller(
            ["MISO"],
            iso_loads={
                "MISO": (
                    70.0,
                    False,
                    "Baseline Fallback (MISO — refreshing live EIA-930 in background)",
                )
            },
            st_mod=fake_st_offline,
            manager=mgr,
            clock=lambda: now_box[0],
            poll_interval=3.0,
            max_duration=15.0,
        )
        is False
    )


def test_finalize_primary_telemetry_marks_last_good_as_stale_on_worker_error_and_timeout():
    """_finalize_primary_telemetry sets is_live=False and freshness='stale' on error/timeout."""
    import national_grid_simulator as ngs
    from grid_domain.iso import clear_last_good_iso_loads, record_last_good_iso_load
    from tests.test_render_app_smoke import (
        _LiveRegionStub,
        _make_sidebar_state,
        _StopExecution,
        _StreamlitStub,
    )

    clear_last_good_iso_loads()
    record_last_good_iso_load("PJM", 86.2, "EIA-930 PJM (2026-12-30T11)")
    release_timeout = threading.Event()

    def _run_primary_telemetry_only(fetch_side_effect, *, deadline: float = 0.05) -> dict:
        captured_status: list[dict] = []
        st_stub = _StreamlitStub()
        sidebar_state = _make_sidebar_state(
            input_mode=ngs.CONTROL_CUSTOM_BOUNDARY,
            show_transmission=False,
            basemap_style=ngs.DEFAULT_BASEMAP_STYLE,
        )
        with (
            patch.object(ngs, "st", st_stub),
            patch.object(ngs, "_safe_inject_theme"),
            patch.object(
                ngs, "mount_live_region", side_effect=lambda r, **kw: _LiveRegionStub(r, [])
            ),
            patch.object(
                ngs,
                "mount_and_flush_live_channels",
                side_effect=lambda regions=None, **_kw: regions or {},
            ),
            patch.object(ngs, "render_sidebar", return_value=sidebar_state),
            patch.object(
                ngs,
                "render_custom_boundary_selector",
                side_effect=lambda **kw: kw["active_polygon"],
            ),
            patch.object(ngs, "resolve_site_iso", return_value=("PJM", "PJM Interconnection")),
            patch.object(
                ngs, "validate_custom_polygon", return_value=(None, "stop after telemetry")
            ),
            patch.object(ngs, "DEFAULT_EIA_BATCH_DEADLINE_SECONDS", deadline),
            patch.object(ngs, "fetch_real_time_grid_load", side_effect=fetch_side_effect),
            patch.object(
                ngs,
                "render_sidebar_telemetry_status",
                side_effect=lambda **kwargs: captured_status.append(kwargs),
            ),
            patch.object(ngs, "_get_secret", return_value="dummy-key"),
            patch.object(ngs, "render_heading"),
        ):
            try:
                ngs.render_app()
            except _StopExecution:
                pass
        assert len(captured_status) == 1
        return captured_status[0]

    try:
        # 1. Worker exception with last-good cache -> stale & is_live=False
        err_status = _run_primary_telemetry_only(RuntimeError("simulated worker failure"))
        assert err_status["primary_load"] == 86.2
        assert err_status["primary_is_live"] is False
        assert err_status["primary_freshness"] == TELEMETRY_FRESHNESS_STALE
        assert "Stale cache" in err_status["primary_load_source"]
        assert "worker error" in err_status["primary_load_source"]

        # 2. Timeout with last-good cache -> stale & is_live=False
        def _slow_fetch(_code: str):
            release_timeout.wait(timeout=2.0)
            return (99.0, True, "Late PJM")

        timeout_status = _run_primary_telemetry_only(_slow_fetch, deadline=0.05)
        assert timeout_status["primary_load"] == 86.2
        assert timeout_status["primary_is_live"] is False
        assert timeout_status["primary_freshness"] == TELEMETRY_FRESHNESS_STALE
        assert "Stale cache" in timeout_status["primary_load_source"]
        assert "timeout" in timeout_status["primary_load_source"].lower()
    finally:
        release_timeout.set()
        clear_last_good_iso_loads()
