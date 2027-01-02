"""Tests for concurrent federal API lookups, pooled HTTP sessions, and fault isolation."""

from __future__ import annotations

import inspect
import threading
import time
from typing import Any

import pytest
import requests

from grid_domain import federal_benchmarks as fb


def _make_site(idx: int, *, with_fips: bool = True) -> dict[str, Any]:
    site: dict[str, Any] = {
        "site_title": f"Finalist Site {idx}",
        "lat": 39.70 + (idx * 0.05),
        "lon": -104.95 - (idx * 0.05),
        "is_30c_eligible": True,
        "is_j40_dac": False,
    }
    if with_fips:
        site["county_fips"] = f"080{30 + idx:02d}"
        site["state_abbr"] = "CO"
        site["county_name"] = f"County {idx}"
    return site


def _make_cost_index(county_fips: str, county_name: str = "") -> fb.CountyCostIndex:
    fips = county_fips or "08031"
    return fb.CountyCostIndex(
        county_fips=fips,
        state_abbr="CO",
        county_name=county_name or f"County {fips}",
        resolution_level="county_23821",
        qcew_period="2025 Q2",
        electrical_avg_weekly_wage=1650.0,
        national_avg_weekly_wage=1500.0,
        electrical_wage_ratio=1.1,
        dod_acf=None,
        ppi_switchgear_latest=120.0,
        ppi_switchgear_base=100.0,
        ppi_switchgear_ratio=1.2,
        ppi_civil_latest=110.0,
        ppi_civil_base=100.0,
        ppi_civil_ratio=1.1,
        hardware_multiplier=1.2,
        civil_multiplier=1.21,
        make_ready_multiplier=1.145,
        sam_dba_url=fb.SAM_WAGE_DETERMINATIONS_URL,
        status="VERIFIED",
        notes="Mocked QCEW/PPI",
    )


def _make_tariff(state_abbr: str = "CO") -> fb.TariffBenchmark:
    return fb.TariffBenchmark(
        source="OpenEI URDB v8",
        utility_name=f"{state_abbr or 'CO'} Electric Co",
        rate_schedule_name="Commercial TOU-1",
        energy_rate_kwh=0.142,
        demand_charge_kw=18.5,
        fixed_monthly_charge=45.0,
        vintage="2026-01-01",
        uri=fb.OPENEI_URDB_URL,
        status="VERIFIED",
        notes="Mocked URDB tariff",
    )


def _make_competition() -> fb.CompetitiveLandscape:
    return fb.CompetitiveLandscape(
        radius_miles=25.0,
        active_stations_5mi=1,
        active_dcfc_ports_5mi=6,
        active_stations_15mi=3,
        active_dcfc_ports_15mi=18,
        active_stations_25mi=5,
        active_dcfc_ports_25mi=30,
        planned_stations_15mi=1,
        planned_dcfc_ports_15mi=4,
        planned_stations_25mi=2,
        planned_dcfc_ports_25mi=8,
        temp_unavailable_stations_25mi=0,
        network_hhi=2200.0,
        top_network_name="ChargePoint Network",
        top_network_share_pct=40.0,
        open_network_port_share_pct=80.0,
        nearest_active_name="Downtown Hub",
        nearest_active_miles=2.4,
        nearest_active_network="ChargePoint Network",
        nearest_planned_name="North Corridor",
        nearest_planned_miles=6.1,
        network_breakdown={"ChargePoint Network": 12, "EVgo": 10},
        status="VERIFIED",
        vintage="2026-02-01",
        notes="Mocked AFDC response",
    )


def _make_demographics(county_fips: str) -> fb.CountyDemandContext:
    return fb.CountyDemandContext(
        county_fips=county_fips or "08031",
        county_name="Denver County, Colorado",
        acs_year=2024,
        population=715000,
        median_household_income=88000.0,
        multi_unit_10plus_share_pct=31.2,
        drove_alone_commute_share_pct=64.5,
        status="VERIFIED",
        notes="Mocked ACS 5-Year",
    )


def test_create_federal_http_session_configures_pooled_adapters():
    """create_federal_http_session mounts HTTPAdapters sized for the worker cap."""
    session = fb.create_federal_http_session(pool_size=fb.DEFAULT_FEDERAL_BATCH_MAX_WORKERS)
    try:
        assert isinstance(session, requests.Session)
        for prefix in ("https://", "http://"):
            adapter = session.get_adapter(f"{prefix}api.census.gov")
            assert adapter._pool_connections >= fb.DEFAULT_FEDERAL_BATCH_MAX_WORKERS
            assert adapter._pool_maxsize >= fb.DEFAULT_FEDERAL_BATCH_MAX_WORKERS
    finally:
        session.close()


def test_single_site_live_fetch_runs_concurrently_and_reuses_pooled_session(monkeypatch):
    """Single-site live fetch resolves geocoder first, then runs 4 lookups concurrently on one session."""
    endpoint_delay = 0.12
    call_order: list[str] = []
    seen_sessions: list[Any] = []
    order_lock = threading.Lock()

    def _record(name: str, session: Any) -> None:
        with order_lock:
            call_order.append(name)
            seen_sessions.append(session)

    def _fake_geocode(lat: float, lon: float, *, session=None, **_kwargs):
        _record("geocode", session)
        time.sleep(0.03)
        return "08031", "CO", "Denver County", "08031000100"

    def _fake_cost(county_fips: str, *, county_name="", session=None, **_kwargs):
        assert county_fips == "08031"
        _record("cost", session)
        time.sleep(endpoint_delay)
        return _make_cost_index(county_fips, county_name=county_name)

    def _fake_tariff(lat: float, lon: float, *, state_abbr="", session=None, **_kwargs):
        assert state_abbr == "CO"
        _record("tariff", session)
        time.sleep(endpoint_delay)
        return _make_tariff(state_abbr)

    def _fake_comp(lat: float, lon: float, *, session=None, **_kwargs):
        _record("competition", session)
        time.sleep(endpoint_delay)
        return _make_competition()

    def _fake_acs(county_fips: str, *, session=None, **_kwargs):
        assert county_fips == "08031"
        _record("acs", session)
        time.sleep(endpoint_delay)
        return _make_demographics(county_fips)

    monkeypatch.setattr(fb, "resolve_county_fips_from_coords", _fake_geocode)
    monkeypatch.setattr(fb, "resolve_county_cost_index", _fake_cost)
    monkeypatch.setattr(fb, "fetch_site_tariff", _fake_tariff)
    monkeypatch.setattr(fb, "fetch_competitive_landscape", _fake_comp)
    monkeypatch.setattr(fb, "fetch_county_acs_context", _fake_acs)

    site = _make_site(1, with_fips=False)
    t0 = time.perf_counter()
    intel = fb.evaluate_site_federal_intelligence(site, allow_live_api=True)
    elapsed = time.perf_counter() - t0

    # Geocoder must run before the four dependent lookups
    assert call_order[0] == "geocode"
    assert set(call_order[1:]) == {"cost", "tariff", "competition", "acs"}

    # All 5 calls share the exact same pooled requests.Session instance
    assert len(seen_sessions) == 5
    first_session = seen_sessions[0]
    assert isinstance(first_session, requests.Session)
    assert all(s is first_session for s in seen_sessions)

    # 4 lookups x 0.12s = 0.48s serial; concurrent wall-clock must be well under half (0.24s)
    serial_four_lookup_sum = 4 * endpoint_delay
    assert elapsed < (serial_four_lookup_sum * 0.5) + 0.03

    # Exact RFPSiteIntelligence structure and canonical 6-item ProvenanceItem ordering
    assert intel.site_title == "Finalist Site 1"
    assert intel.county_fips == "08031"
    assert intel.state_abbr == "CO"
    assert intel.tract_geoid == "08031000100"
    assert [p.domain for p in intel.provenance] == [
        "Regional Electrical Labor",
        "Equipment & Civil Escalation",
        "Commercial Utility Tariff",
        "Competitive DCFC & Pipeline",
        "County Demand Demographics",
        "Prevailing Wage (IRS 30C PWA)",
    ]


def test_five_site_batch_runs_concurrently_under_worker_cap(monkeypatch):
    """Five-site batch runs concurrently under max_workers cap and preserves input order."""
    endpoint_delay = 0.10
    max_workers = 6
    active = 0
    peak_active = 0
    concurrency_lock = threading.Lock()
    seen_sessions: list[Any] = []

    def _enter(session: Any) -> None:
        nonlocal active, peak_active
        with concurrency_lock:
            active += 1
            peak_active = max(peak_active, active)
            seen_sessions.append(session)

    def _exit() -> None:
        nonlocal active
        with concurrency_lock:
            active -= 1

    def _fake_cost(county_fips: str, *, county_name="", session=None, **_kwargs):
        _enter(session)
        try:
            time.sleep(endpoint_delay)
            return _make_cost_index(county_fips, county_name=county_name)
        finally:
            _exit()

    def _fake_tariff(lat: float, lon: float, *, state_abbr="", session=None, **_kwargs):
        _enter(session)
        try:
            time.sleep(endpoint_delay)
            return _make_tariff(state_abbr)
        finally:
            _exit()

    def _fake_comp(lat: float, lon: float, *, session=None, **_kwargs):
        _enter(session)
        try:
            time.sleep(endpoint_delay)
            return _make_competition()
        finally:
            _exit()

    def _fake_acs(county_fips: str, *, session=None, **_kwargs):
        _enter(session)
        try:
            time.sleep(endpoint_delay)
            return _make_demographics(county_fips)
        finally:
            _exit()

    monkeypatch.setattr(fb, "resolve_county_cost_index", _fake_cost)
    monkeypatch.setattr(fb, "fetch_site_tariff", _fake_tariff)
    monkeypatch.setattr(fb, "fetch_competitive_landscape", _fake_comp)
    monkeypatch.setattr(fb, "fetch_county_acs_context", _fake_acs)

    sites = [_make_site(i, with_fips=True) for i in range(1, 6)]
    t0 = time.perf_counter()
    results = fb.evaluate_sites_federal_intelligence(
        sites, allow_live_api=True, max_workers=max_workers
    )
    elapsed = time.perf_counter() - t0

    assert len(results) == 5
    assert [r.site_title for r in results] == [f"Finalist Site {i}" for i in range(1, 6)]
    assert [r.county_fips for r in results] == [f"080{30 + i:02d}" for i in range(1, 6)]

    # Bounded concurrency: actually ran in parallel, never exceeding max_workers
    assert peak_active >= 2
    assert peak_active <= max_workers

    # 5 sites x 4 lookups x 0.10s = 2.0s serial; with 6 workers (~4 waves = ~0.40s) well below 5x serial
    single_site_serial = 4 * endpoint_delay
    assert elapsed < (5 * single_site_serial) * 0.5

    # Every call in the batch reused the same pooled requests.Session
    assert len(seen_sessions) == 20
    assert isinstance(seen_sessions[0], requests.Session)
    assert all(s is seen_sessions[0] for s in seen_sessions)


def test_lookup_exception_and_timeout_isolation(monkeypatch):
    """Timeout or unexpected exception in one lookup does not crash or alter remaining lookups or sites."""

    def _fake_cost(county_fips: str, *, county_name="", **_kwargs):
        return _make_cost_index(county_fips, county_name=county_name)

    def _fake_tariff(lat: float, lon: float, *, state_abbr="", **_kwargs):
        if round(lat, 2) == 39.75:
            raise requests.Timeout("OpenEI URDB timed out")
        return _make_tariff(state_abbr)

    def _fake_comp(lat: float, lon: float, **_kwargs):
        if round(lat, 2) == 39.80:
            raise RuntimeError("Unexpected AFDC parser failure")
        return _make_competition()

    def _fake_acs(county_fips: str, **_kwargs):
        return _make_demographics(county_fips)

    monkeypatch.setattr(fb, "resolve_county_cost_index", _fake_cost)
    monkeypatch.setattr(fb, "fetch_site_tariff", _fake_tariff)
    monkeypatch.setattr(fb, "fetch_competitive_landscape", _fake_comp)
    monkeypatch.setattr(fb, "fetch_county_acs_context", _fake_acs)

    # Single-site isolation: tariff times out, other 3 lookups remain VERIFIED
    single = fb.evaluate_site_federal_intelligence(_make_site(1), allow_live_api=True)
    assert single.tariff.status == "UNAVAILABLE"
    assert "timed out" in single.tariff.notes
    assert single.cost_index.status == "VERIFIED"
    assert single.competition.status == "VERIFIED"
    assert single.demographics.status == "VERIFIED"

    # Multi-site batch isolation: site 1 tariff fails, site 2 competition fails, site 3 fully succeeds
    sites = [_make_site(1), _make_site(2), _make_site(3)]
    batch = fb.evaluate_sites_federal_intelligence(sites, allow_live_api=True)
    assert len(batch) == 3

    assert batch[0].tariff.status == "UNAVAILABLE"
    assert batch[0].cost_index.status == "VERIFIED"
    assert batch[0].competition.status == "VERIFIED"
    assert batch[0].demographics.status == "VERIFIED"

    assert batch[1].competition.status == "UNAVAILABLE"
    assert batch[1].cost_index.status == "VERIFIED"
    assert batch[1].tariff.status == "VERIFIED"
    assert batch[1].demographics.status == "VERIFIED"

    assert batch[2].cost_index.status == "VERIFIED"
    assert batch[2].tariff.status == "VERIFIED"
    assert batch[2].competition.status == "VERIFIED"
    assert batch[2].demographics.status == "VERIFIED"


def test_allow_live_api_false_stays_synchronous_without_session_or_pool(monkeypatch):
    """Passive allow_live_api=False renders never spawn a ThreadPoolExecutor or HTTP session."""

    def _forbid_pool(*_args, **_kwargs):
        raise AssertionError("ThreadPoolExecutor must not be created when allow_live_api=False")

    def _forbid_session(*_args, **_kwargs):
        raise AssertionError(
            "create_federal_http_session must not be called when allow_live_api=False"
        )

    monkeypatch.setattr(fb, "ThreadPoolExecutor", _forbid_pool)
    monkeypatch.setattr(fb, "create_federal_http_session", _forbid_session)

    site = _make_site(1, with_fips=True)
    single = fb.evaluate_site_federal_intelligence(site, allow_live_api=False)
    batch = fb.evaluate_sites_federal_intelligence([site, _make_site(2)], allow_live_api=False)

    assert single.site_title == "Finalist Site 1"
    assert len(batch) == 2
    assert batch[0].county_fips == single.county_fips
    assert [p.domain for p in single.provenance] == [p.domain for p in batch[0].provenance]


def test_batch_validates_financials_length_and_handles_empty():
    """evaluate_sites_federal_intelligence returns [] for empty input and validates financials_list."""
    assert fb.evaluate_sites_federal_intelligence([], allow_live_api=True) == []
    with pytest.raises(ValueError, match="same length"):
        fb.evaluate_sites_federal_intelligence(
            [_make_site(1), _make_site(2)], financials_list=[{}], allow_live_api=False
        )


def test_dossier_and_site_dossier_wire_pooled_session_and_batch_helper():
    """Both dossier modules expose a cached pooled session and wire it into live federal fetches."""
    from grid_domain import dossier
    from simulator import site_dossier

    dossier_session = dossier._get_federal_http_session()
    comparison_session = site_dossier._get_federal_http_session()
    assert isinstance(dossier_session, requests.Session)
    assert isinstance(comparison_session, requests.Session)
    assert dossier._get_federal_http_session() is dossier_session
    assert site_dossier._get_federal_http_session() is comparison_session

    dossier_src = inspect.getsource(dossier._render_candidate_dossier)
    assert "session=_get_federal_http_session()" in dossier_src

    comparison_src = inspect.getsource(site_dossier)
    assert "evaluate_sites_federal_intelligence(" in comparison_src
    assert "session=_get_federal_http_session()" in comparison_src
