"""Shared spatial polygon validation guardrails for all custom boundary paths."""

from __future__ import annotations

import math
from typing import Any

from shapely.errors import ShapelyError
from shapely.geometry import MultiPolygon, Polygon, shape

from grid_domain.iso import ISO_FOOTPRINTS

CONUS_BOUNDS: tuple[float, float, float, float] = (-125.5, 24.0, -66.5, 49.5)
MAX_CUSTOM_POLYGON_VERTICES: int = 500
MAX_GEOJSON_TEXT_BYTES: int = 64 * 1024


def _iso_bounds(info: dict[str, Any]) -> tuple[float, float, float, float]:
    if "bounds" in info and info["bounds"] is not None:
        return tuple(info["bounds"])
    if "polygon" in info and info["polygon"] is not None:
        return tuple(info["polygon"].bounds)
    return CONUS_BOUNDS


MAX_CUSTOM_POLYGON_AREA_DEG2: float = max(
    (b[2] - b[0]) * (b[3] - b[1]) for b in (_iso_bounds(info) for info in ISO_FOOTPRINTS.values())
)


def _validate_geojson_coordinates(
    geom_dict: dict[str, Any], max_vertices: int
) -> tuple[int | None, str | None]:
    geom_type = geom_dict.get("type")
    coords = geom_dict.get("coordinates")
    if not isinstance(coords, (list, tuple)):
        return None, "Drawn polygon coordinates are malformed."

    polygons = [coords] if geom_type == "Polygon" else coords
    total = 0
    for poly in polygons:
        if not isinstance(poly, (list, tuple)):
            return None, "Drawn polygon coordinates are malformed."
        for ring in poly:
            if not isinstance(ring, (list, tuple)):
                return None, "Drawn polygon coordinates are malformed."
            total += len(ring)
            if total > max_vertices:
                return (
                    None,
                    f"Drawn polygon has too many vertices (maximum {max_vertices}). "
                    "Please simplify your boundary.",
                )
            for coord in ring:
                if not isinstance(coord, (list, tuple)) or len(coord) < 2:
                    return None, "Drawn polygon coordinates are malformed."
                for val in coord:
                    if (
                        isinstance(val, bool)
                        or not isinstance(val, (int, float))
                        or not math.isfinite(val)
                    ):
                        return None, "Drawn polygon contains non-finite coordinates."
    return total, None


def validate_custom_polygon(
    geom_dict: Any,
) -> tuple[Polygon | MultiPolygon | None, str | None]:
    if not isinstance(geom_dict, dict):
        return None, "Drawn geometry is missing or malformed."

    geom_type = geom_dict.get("type")
    if geom_type not in ("Polygon", "MultiPolygon"):
        return (
            None,
            f"Only Polygon or MultiPolygon boundaries are supported (received '{geom_type}').",
        )

    _, precheck_err = _validate_geojson_coordinates(geom_dict, MAX_CUSTOM_POLYGON_VERTICES)
    if precheck_err:
        return None, precheck_err

    try:
        geom = shape(geom_dict)
    except (TypeError, ValueError, ShapelyError):
        return None, "Could not parse drawn geometry into a valid polygon."

    if not isinstance(geom, (Polygon, MultiPolygon)):
        return (
            None,
            f"Only Polygon or MultiPolygon boundaries are supported (received '{geom.geom_type}').",
        )

    if geom.is_empty:
        return None, "Drawn polygon is empty. Please draw a closed area on the map."

    polygons = [geom] if isinstance(geom, Polygon) else list(geom.geoms)
    vertex_count = 0
    for poly in polygons:
        for ring in [poly.exterior, *poly.interiors]:
            coords = list(ring.coords)
            vertex_count += len(coords)
            if vertex_count > MAX_CUSTOM_POLYGON_VERTICES:
                return (
                    None,
                    f"Drawn polygon has too many vertices (maximum {MAX_CUSTOM_POLYGON_VERTICES}). "
                    "Please simplify your boundary.",
                )
            for coord in coords:
                if len(coord) < 2 or not all(math.isfinite(val) for val in coord):
                    return None, "Drawn polygon contains non-finite coordinates."

    if not geom.is_valid:
        return (
            None,
            "Drawn polygon is invalid or self-intersecting. Please draw a simple closed boundary.",
        )

    if geom.area <= 0:
        return None, "Drawn polygon must enclose a non-zero area."

    minx, miny, maxx, maxy = geom.bounds
    conus_minx, conus_miny, conus_maxx, conus_maxy = CONUS_BOUNDS
    if minx < conus_minx or miny < conus_miny or maxx > conus_maxx or maxy > conus_maxy:
        return (
            None,
            "Drawn polygon extends outside the continental U.S. service area "
            f"(lon {conus_minx} to {conus_maxx}, lat {conus_miny} to {conus_maxy}).",
        )

    if geom.area > MAX_CUSTOM_POLYGON_AREA_DEG2:
        return (
            None,
            f"Drawn polygon area ({geom.area:.1f} deg²) exceeds the maximum allowed "
            f"({MAX_CUSTOM_POLYGON_AREA_DEG2:.1f} deg²). "
            "Please draw a smaller region or select a preset ISO.",
        )

    return geom, None
