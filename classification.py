"""Vectorized candidate site classification helpers."""

import numpy as np


def classify_transmission_stress(df):
    """Classify candidate sites by combined grid stress and transmission proximity.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing ``real_grid_stress`` and ``trans_dist_miles`` columns.

    Returns
    -------
    tuple[np.ndarray, list[str], list[list[int]], list[list[int]]]
        ``(status, insight, pillar_color, arc_color)`` matching the length of ``df``.
    """
    scores = df["real_grid_stress"].to_numpy(dtype=float)
    dists = df["trans_dist_miles"].to_numpy(dtype=float)

    crit_mask = (scores >= 95.0) | (dists > 3.0)
    mod_mask = ~crit_mask & (scores >= 80.0)

    status = np.select(
        [crit_mask, mod_mask],
        ["Critical Transmission Constraint", "Moderate Upgrade Needed"],
        default="Prime Interconnection",
    )

    crit_list = crit_mask.tolist()
    mod_list = mod_mask.tolist()
    scores_list = scores.tolist()
    dists_list = dists.tolist()

    insight = [
        f"🛑 High Cost: Combined load {s}% + {d:.1f}mi to transmission corridor."
        if c
        else (
            f"⚠️ Moderate Cost: Transmission line {d:.1f}mi away."
            if m
            else f"✅ Ready to Build: High-voltage corridor stable ({d:.1f}mi)."
        )
        for c, m, s, d in zip(crit_list, mod_list, scores_list, dists_list, strict=True)
    ]

    pillar_color = [
        [255, 0, 128, 255] if c else ([255, 140, 0, 240] if m else [0, 229, 255, 200])
        for c, m in zip(crit_list, mod_list, strict=True)
    ]

    arc_color = [
        [255, 0, 128, 150] if c else ([255, 140, 0, 150] if m else [0, 229, 255, 100])
        for c, m in zip(crit_list, mod_list, strict=True)
    ]

    return status, insight, pillar_color, arc_color


def classify_spatial_distance(df):
    """Classify candidate sites by spatial distance to the nearest active EV hub.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing the ``dist_miles`` column.

    Returns
    -------
    tuple[np.ndarray, list[str], list[list[int]], list[list[int]]]
        ``(status, insight, pillar_color, arc_color)`` matching the length of ``df``.
    """
    dists = df["dist_miles"].to_numpy(dtype=float)

    desert_mask = dists >= 2.0
    mod_mask = ~desert_mask & (dists >= 1.0)

    status = np.select(
        [desert_mask, mod_mask],
        ["EV Desert (>2.0 mi)", "Moderate Gap"],
        default="Well-Served",
    )

    desert_list = desert_mask.tolist()
    mod_list = mod_mask.tolist()
    dists_list = dists.tolist()

    insight = [
        f"⭐ High Impact: Site is {d}mi from nearest active node."
        if des
        else (
            f"📊 Moderate Impact: Site is {d}mi away."
            if m
            else f"📉 Low Priority: Nearest hub is {d}mi away."
        )
        for des, m, d in zip(desert_list, mod_list, dists_list, strict=True)
    ]

    pillar_color = [
        [255, 45, 85, 230] if des else ([255, 179, 0, 200] if m else [0, 229, 255, 160])
        for des, m in zip(desert_list, mod_list, strict=True)
    ]

    arc_color = [
        [255, 45, 85, 180] if des else ([255, 179, 0, 140] if m else [0, 229, 255, 80])
        for des, m in zip(desert_list, mod_list, strict=True)
    ]

    return status, insight, pillar_color, arc_color
