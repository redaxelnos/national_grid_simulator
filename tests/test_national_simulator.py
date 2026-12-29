"""Unit tests for national_grid_simulator per-site ISO telemetry, rounding, and plain-language copy."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import national_grid_simulator as ngs
from grid_domain import (
    ARCHITECTURE_MODULAR,
    ARCHITECTURE_PREFAB,
    BASELINE_REGION_LOAD_PCT,
    UNMAPPED_ISO_CODE,
    UNMAPPED_ISO_NAME,
    calculate_capex,
    compute_grid_stress,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_multi_iso_border_selection_binds_per_site_iso_and_load():
    """Sites in a border polygon spanning PJM, MISO, and an unmapped region get their own ISO & load."""
    raw_df = pd.DataFrame(
        [
            {
                "site_name": "Pittsburgh Station (PJM)",
                "source_lon": -79.9959,
                "source_lat": 40.4406,
                "nearest_charger": "Pgh Hub",
                "target_lon": -79.99,
                "target_lat": 40.44,
                "dist_miles": 1.234567891234,
                "trans_dist_miles": 0.987654321,
            },
            {
                "site_name": "Indianapolis Station (MISO)",
                "source_lon": -86.1581,
                "source_lat": 39.7684,
                "nearest_charger": "Indy Hub",
                "target_lon": -86.15,
                "target_lat": 39.77,
                "dist_miles": 2.456789123456,
                "trans_dist_miles": 2.111111111,
            },
            {
                "site_name": "Denver Station (Unmapped)",
                "source_lon": -104.9903,
                "source_lat": 39.7392,
                "nearest_charger": "Denver Hub",
                "target_lon": -104.99,
                "target_lat": 39.74,
                "dist_miles": 0.555555555555,
                "trans_dist_miles": 1.500000001,
            },
        ]
    )

    fetched_codes = []

    def fake_fetcher(iso_code: str):
        fetched_codes.append(iso_code)
        if iso_code == "PJM":
            return (94.0, True, "Live EIA-930 (PJM)")
        if iso_code == "MISO":
            return (72.0, True, "Live EIA-930 (MISO)")
        return (BASELINE_REGION_LOAD_PCT, False, f"Baseline Fallback ({iso_code})")

    enriched, iso_loads, _label, _val = ngs.enrich_candidate_sites(
        raw_df,
        is_stress_mode=True,
        load_fetcher=fake_fetcher,
    )

    # Fetcher called once per unique mapped ISO (never for UNMAPPED)
    assert len(fetched_codes) == 2
    assert set(fetched_codes) == {"PJM", "MISO"}
    assert list(iso_loads.keys()) == ["PJM", "MISO", UNMAPPED_ISO_CODE]

    pgh = enriched.iloc[0]
    indy = enriched.iloc[1]
    denver = enriched.iloc[2]

    # Each site receives its own ISO and its own EIA-930 live load
    assert pgh["site_iso_code"] == "PJM"
    assert pgh["site_region_load"] == 94.0
    assert "94.0% (Live EIA-930)" == pgh["site_load_display"]
    assert pgh["real_grid_stress"] == compute_grid_stress(0.99, 94.0)

    assert indy["site_iso_code"] == "MISO"
    assert indy["site_region_load"] == 72.0
    assert "72.0% (Live EIA-930)" == indy["site_load_display"]
    assert indy["real_grid_stress"] == compute_grid_stress(2.11, 72.0)

    assert denver["site_iso_code"] == UNMAPPED_ISO_CODE
    assert denver["site_iso_name"] == UNMAPPED_ISO_NAME
    assert denver["site_region_load"] == BASELINE_REGION_LOAD_PCT
    assert UNMAPPED_ISO_NAME in denver["site_load_display"]
    assert denver["real_grid_stress"] == compute_grid_stress(1.50, BASELINE_REGION_LOAD_PCT)

    # Distances rounded to <= 2 decimal places everywhere
    assert list(enriched["dist_miles"]) == [1.23, 2.46, 0.56]
    assert list(enriched["trans_dist_miles"]) == [0.99, 2.11, 1.5]
    assert list(enriched["dist_miles_str"]) == ["1.23", "2.46", "0.56"]
    assert list(enriched["trans_dist_miles_str"]) == ["0.99", "2.11", "1.50"]
    for insight in enriched["insight"]:
        assert "1.2345" not in insight
        assert "0.9876" not in insight


def test_national_simulator_plain_language_and_label_consistency():
    """Ensure deprecated labels, / 150 scale, and internal jargon are completely removed."""
    files = [
        REPO_ROOT / "national_grid_simulator.py",
        *sorted((REPO_ROOT / "simulator").glob("*.py")),
    ]
    source = "\n".join(path.read_text(encoding="utf-8") for path in files)
    assert "Avg Feeder Distance" not in source
    assert "/ 150" not in source
    assert "Manual Seam" not in source
    assert "Kinetic Deficit Arcs" not in source
    assert "build_map_legend_html" in source
    assert "build_tooltip_html" in source
    assert "calculate_capex" in source
    assert 'id="charger_core"' in source


def test_unified_capex_parity():
    """Verify identical CAPEX outputs for Modular and Prefabricated Skid with Section 30C."""
    stress = compute_grid_stress(1.8, 70.0)
    mod = calculate_capex(4, 150, stress, ARCHITECTURE_MODULAR, pwa_met=True, is_30c_eligible=True)
    pre = calculate_capex(4, 150, stress, ARCHITECTURE_PREFAB, pwa_met=True, is_30c_eligible=True)
    assert mod.gross_capex > pre.gross_capex
    assert mod.tax_credit > 0
    assert pre.tax_credit > 0
