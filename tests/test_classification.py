"""Unit tests and performance benchmark for vectorized site classification."""

import json
import time

import numpy as np
import pandas as pd

from classification import classify_spatial_distance, classify_transmission_stress


def _legacy_evaluate_transmission_stress(row):
    score = row["real_grid_stress"]
    dist = row["trans_dist_miles"]
    if score >= 95.0 or dist > 3.0:
        return pd.Series(
            [
                "Critical Transmission Constraint",
                f"🛑 High Cost: Combined load {score}% + {dist:.1f}mi to transmission corridor.",
                [255, 0, 128, 255],
                [255, 0, 128, 150],
            ]
        )
    elif score >= 80.0:
        return pd.Series(
            [
                "Moderate Upgrade Needed",
                f"⚠️ Moderate Cost: Transmission line {dist:.1f}mi away.",
                [255, 140, 0, 240],
                [255, 140, 0, 150],
            ]
        )
    else:
        return pd.Series(
            [
                "Prime Interconnection",
                f"✅ Ready to Build: High-voltage corridor stable ({dist:.1f}mi).",
                [0, 229, 255, 200],
                [0, 229, 255, 100],
            ]
        )


def _legacy_evaluate_distance(row):
    dist = row["dist_miles"]
    if dist >= 2.0:
        return pd.Series(
            [
                "EV Desert (>2.0 mi)",
                f"⭐ High Impact: Site is {dist}mi from nearest active node.",
                [255, 45, 85, 230],
                [255, 45, 85, 180],
            ]
        )
    elif dist >= 1.0:
        return pd.Series(
            [
                "Moderate Gap",
                f"📊 Moderate Impact: Site is {dist}mi away.",
                [255, 179, 0, 200],
                [255, 179, 0, 140],
            ]
        )
    else:
        return pd.Series(
            [
                "Well-Served",
                f"📉 Low Priority: Nearest hub is {dist}mi away.",
                [0, 229, 255, 160],
                [0, 229, 255, 80],
            ]
        )


def test_transmission_stress_boundaries():
    df = pd.DataFrame(
        {
            "real_grid_stress": [95.0, 94.9, 80.0, 79.9, 50.0, 50.0],
            "trans_dist_miles": [0.5, 1.2, 3.0, 3.0, 3.01, 2.99],
        }
    )

    status, insight, pillar_color, arc_color = classify_transmission_stress(df)

    assert list(status) == [
        "Critical Transmission Constraint",
        "Moderate Upgrade Needed",
        "Moderate Upgrade Needed",
        "Prime Interconnection",
        "Critical Transmission Constraint",
        "Prime Interconnection",
    ]
    assert insight == [
        "🛑 High Cost: Combined load 95.0% + 0.5mi to transmission corridor.",
        "⚠️ Moderate Cost: Transmission line 1.2mi away.",
        "⚠️ Moderate Cost: Transmission line 3.0mi away.",
        "✅ Ready to Build: High-voltage corridor stable (3.0mi).",
        "🛑 High Cost: Combined load 50.0% + 3.0mi to transmission corridor.",
        "✅ Ready to Build: High-voltage corridor stable (3.0mi).",
    ]
    assert pillar_color == [
        [255, 0, 128, 255],
        [255, 140, 0, 240],
        [255, 140, 0, 240],
        [0, 229, 255, 200],
        [255, 0, 128, 255],
        [0, 229, 255, 200],
    ]
    assert arc_color == [
        [255, 0, 128, 150],
        [255, 140, 0, 150],
        [255, 140, 0, 150],
        [0, 229, 255, 100],
        [255, 0, 128, 150],
        [0, 229, 255, 100],
    ]

    # Verify plain Python lists of 4 ints for PyDeck JSON serialization
    for color in pillar_color + arc_color:
        assert type(color) is list
        assert len(color) == 4
        assert all(type(c) is int for c in color)
    json.dumps({"pillar_color": pillar_color, "arc_color": arc_color})


def test_spatial_distance_boundaries():
    df = pd.DataFrame({"dist_miles": [2.0, 2.5, 1.99, 1.0, 0.99, 0.0]})

    status, insight, pillar_color, arc_color = classify_spatial_distance(df)

    assert list(status) == [
        "EV Desert (>2.0 mi)",
        "EV Desert (>2.0 mi)",
        "Moderate Gap",
        "Moderate Gap",
        "Well-Served",
        "Well-Served",
    ]
    assert insight == [
        "⭐ High Impact: Site is 2.0mi from nearest active node.",
        "⭐ High Impact: Site is 2.5mi from nearest active node.",
        "📊 Moderate Impact: Site is 1.99mi away.",
        "📊 Moderate Impact: Site is 1.0mi away.",
        "📉 Low Priority: Nearest hub is 0.99mi away.",
        "📉 Low Priority: Nearest hub is 0.0mi away.",
    ]
    assert pillar_color == [
        [255, 45, 85, 230],
        [255, 45, 85, 230],
        [255, 179, 0, 200],
        [255, 179, 0, 200],
        [0, 229, 255, 160],
        [0, 229, 255, 160],
    ]
    assert arc_color == [
        [255, 45, 85, 180],
        [255, 45, 85, 180],
        [255, 179, 0, 140],
        [255, 179, 0, 140],
        [0, 229, 255, 80],
        [0, 229, 255, 80],
    ]

    for color in pillar_color + arc_color:
        assert type(color) is list
        assert len(color) == 4
        assert all(type(c) is int for c in color)
    json.dumps({"pillar_color": pillar_color, "arc_color": arc_color})


def test_empty_dataframes():
    empty_stress_df = pd.DataFrame(columns=["real_grid_stress", "trans_dist_miles"])
    status, insight, pillar_color, arc_color = classify_transmission_stress(empty_stress_df)
    assert len(status) == 0
    assert insight == []
    assert pillar_color == []
    assert arc_color == []

    # Direct assignment onto empty DataFrame (e.g., after j40_filter removes all rows)
    empty_stress_df["status"] = status
    empty_stress_df["insight"] = insight
    empty_stress_df["pillar_color"] = pillar_color
    empty_stress_df["arc_color"] = arc_color
    assert len(empty_stress_df) == 0
    assert list(empty_stress_df.columns) == [
        "real_grid_stress",
        "trans_dist_miles",
        "status",
        "insight",
        "pillar_color",
        "arc_color",
    ]

    empty_dist_df = pd.DataFrame(columns=["dist_miles"])
    status, insight, pillar_color, arc_color = classify_spatial_distance(empty_dist_df)
    assert len(status) == 0
    assert insight == []
    assert pillar_color == []
    assert arc_color == []

    empty_dist_df["status"] = status
    empty_dist_df["insight"] = insight
    empty_dist_df["pillar_color"] = pillar_color
    empty_dist_df["arc_color"] = arc_color
    assert len(empty_dist_df) == 0


def test_nan_values():
    stress_df = pd.DataFrame(
        {
            "real_grid_stress": [np.nan, np.nan, 85.0, 96.0],
            "trans_dist_miles": [np.nan, 4.0, np.nan, np.nan],
        }
    )
    status, insight, pillar_color, arc_color = classify_transmission_stress(stress_df)
    legacy = stress_df.apply(_legacy_evaluate_transmission_stress, axis=1)

    assert list(status) == [
        "Prime Interconnection",
        "Critical Transmission Constraint",
        "Moderate Upgrade Needed",
        "Critical Transmission Constraint",
    ]
    assert list(status) == legacy[0].tolist()
    assert insight == legacy[1].tolist()
    assert pillar_color == legacy[2].tolist()
    assert arc_color == legacy[3].tolist()

    dist_df = pd.DataFrame({"dist_miles": [np.nan, 0.5, 1.5, 2.5]})
    status, insight, pillar_color, arc_color = classify_spatial_distance(dist_df)
    legacy_dist = dist_df.apply(_legacy_evaluate_distance, axis=1)

    assert list(status) == [
        "Well-Served",
        "Well-Served",
        "Moderate Gap",
        "EV Desert (>2.0 mi)",
    ]
    assert list(status) == legacy_dist[0].tolist()
    assert insight == legacy_dist[1].tolist()
    assert pillar_color == legacy_dist[2].tolist()
    assert arc_color == legacy_dist[3].tolist()


def test_benchmark_and_equivalence_5000_sites():
    rng = np.random.default_rng(42)
    n = 5000
    df = pd.DataFrame(
        {
            "real_grid_stress": np.round(rng.uniform(50.0, 120.0, size=n), 1),
            "trans_dist_miles": np.round(rng.uniform(0.0, 6.0, size=n), 2),
            "dist_miles": np.round(rng.uniform(0.0, 5.0, size=n), 2),
        }
    )

    # Legacy df.apply timing
    t0 = time.perf_counter()
    legacy_stress = df.apply(_legacy_evaluate_transmission_stress, axis=1)
    legacy_dist = df.apply(_legacy_evaluate_distance, axis=1)
    legacy_ms = (time.perf_counter() - t0) * 1000.0

    # Vectorized timing
    t1 = time.perf_counter()
    vec_stress = classify_transmission_stress(df)
    vec_dist = classify_spatial_distance(df)
    vec_ms = (time.perf_counter() - t1) * 1000.0

    # Exact output equivalence
    assert list(vec_stress[0]) == legacy_stress[0].tolist()
    assert vec_stress[1] == legacy_stress[1].tolist()
    assert vec_stress[2] == legacy_stress[2].tolist()
    assert vec_stress[3] == legacy_stress[3].tolist()

    assert list(vec_dist[0]) == legacy_dist[0].tolist()
    assert vec_dist[1] == legacy_dist[1].tolist()
    assert vec_dist[2] == legacy_dist[2].tolist()
    assert vec_dist[3] == legacy_dist[3].tolist()

    speedup = legacy_ms / vec_ms
    print(
        f"\n[Benchmark 5,000 sites] legacy df.apply: {legacy_ms:.1f} ms | "
        f"vectorized: {vec_ms:.1f} ms | speedup: {speedup:.1f}x"
    )
    assert speedup > 10.0
