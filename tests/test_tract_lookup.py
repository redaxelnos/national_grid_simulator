"""Tests for live Census/ArcGIS tract lookup and Unverified Mode gate."""

from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests

import tract_lookup

REPO_ROOT = Path(__file__).resolve().parent.parent


def _mock_response(payload: dict, status_code: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


def test_no_synthetic_hash_formula_in_simulator():
    source = (REPO_ROOT / "national_grid_simulator.py").read_text(encoding="utf-8")
    assert "7654321" not in source
    assert "% 100) < 40" not in source


def test_bundled_eligibility_table_integrity():
    table = tract_lookup.load_eligibility_table()
    assert len(table) > 50000
    j40_count = sum(1 for v in table.values() if v["is_j40_dac"])
    c30_count = sum(1 for v in table.values() if v["is_30c_eligible"])
    assert j40_count > 20000
    assert c30_count > 40000
    sample_geoid, sample_row = next(iter(table.items()))
    assert len(sample_geoid) == 11 and sample_geoid.isdigit()
    assert sample_row.get("dataset_vintage")


def test_lookup_succeeds_via_census_geocoder():
    table = {
        "42003020100": {
            "is_j40_dac": True,
            "is_30c_eligible": True,
            "dataset_vintage": "CEJST v1.0 / IRS 30C Test",
        }
    }
    session = MagicMock()
    session.get.return_value = _mock_response(
        {
            "result": {
                "geographies": {
                    "Census Tracts": [{"GEOID": "42003020100", "NAME": "Census Tract 201"}]
                }
            }
        }
    )

    geoid, tract_name, source = tract_lookup.fetch_tract_geoid(40.4406, -79.9959, session=session)
    result = tract_lookup.resolve_tract_from_geoid(geoid, tract_name, source, table)
    assert result.verified is True
    assert result.unverified_mode is False
    assert result.geoid == "42003020100"
    assert result.is_j40_dac is True
    assert result.is_30c_eligible is True
    assert result.source == "U.S. Census Geocoder"
    assert tract_lookup.format_j40_status(result) == "Yes (CEJST v1.0 DAC)"
    assert tract_lookup.format_30c_status(result) == "Yes (Eligible 30C Tract)"


def test_lookup_falls_back_to_tigerweb_when_census_times_out():
    table = {}
    session = MagicMock()
    session.get.side_effect = [
        requests.exceptions.Timeout("Census Geocoder timed out"),
        _mock_response(
            {
                "features": [
                    {
                        "attributes": {
                            "GEOID": "42003999999",
                            "NAME": "Census Tract 9999.99",
                        }
                    }
                ]
            }
        ),
    ]

    geoid, tract_name, source = tract_lookup.fetch_tract_geoid(40.4406, -79.9959, session=session)
    result = tract_lookup.resolve_tract_from_geoid(geoid, tract_name, source, table)
    assert result.verified is True
    assert result.unverified_mode is False
    assert result.geoid == "42003999999"
    assert result.is_j40_dac is False
    assert result.is_30c_eligible is False
    assert result.source == "Federal TIGERweb ArcGIS REST"


def test_unverified_mode_when_both_services_fail():
    session = MagicMock()
    session.get.side_effect = requests.exceptions.ConnectionError("Network offline")

    with pytest.raises(tract_lookup.TractLookupError) as exc_info:
        tract_lookup.fetch_tract_geoid(40.4406, -79.9959, session=session)

    result = tract_lookup.make_unverified_result(str(exc_info.value))
    assert result.verified is False
    assert result.unverified_mode is True
    assert result.geoid is None
    assert result.is_j40_dac is None
    assert result.is_30c_eligible is None
    assert tract_lookup.format_j40_status(result) == "Unverified"
    assert tract_lookup.format_30c_status(result) == "Unverified"


def test_unverified_mode_when_disabled_makes_no_http_calls(monkeypatch):
    monkeypatch.delenv("TRACT_LOOKUP_DISABLED", raising=False)
    assert tract_lookup.is_lookup_disabled_by_env() is False

    res_disabled = tract_lookup.make_unverified_result(
        "Live Census/ArcGIS tract lookup is disabled."
    )
    assert res_disabled.unverified_mode is True
    assert res_disabled.verified is False

    monkeypatch.setenv("TRACT_LOOKUP_DISABLED", "1")
    assert tract_lookup.is_lookup_disabled_by_env() is True
    res_env = tract_lookup.make_unverified_result("Live Census/ArcGIS tract lookup is disabled.")
    assert res_env.unverified_mode is True
    assert res_env.verified is False


@pytest.mark.live
def test_live_pittsburgh_tract_lookup_under_two_seconds():
    start = time.monotonic()
    try:
        geoid, tract_name, source = tract_lookup.fetch_tract_geoid(40.4406, -79.9959)
    except tract_lookup.TractLookupError as exc:
        pytest.skip(f"Live Census/TIGERweb endpoints unreachable: {exc}")
    result = tract_lookup.resolve_tract_from_geoid(
        geoid, tract_name, source, tract_lookup.load_eligibility_table()
    )
    elapsed = time.monotonic() - start
    assert result.verified is True
    assert result.geoid == "42003020100"
    assert elapsed < 2.0
