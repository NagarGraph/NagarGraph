"""Resolve a plain-language placement ("hospital near the center") to a concrete map pin.

Pure geometry, no Streamlit. ``resolve_placement`` works in the site's local UTM CRS:

1. Candidates are a regular grid of points (about 15 m apart, never more than ``MAX_CANDIDATES``) whose
   whole footprint lies inside the site, outside every no-build zone (manual and automatic, buffered by the
   brush's half-diagonal plus ``NOBUILD_MARGIN_M``) and clear of existing pins.
2. Each relation defines a *target*: a point (center, north, south, east, west) or a set of zones
   (near_water, near_road). The candidate closest to the target wins; ties go to the candidate closest to
   the site centroid, then to the lowest (x, y), so the answer is deterministic.

Relations:

* ``center``: the site's representative centroid.
* ``north/south/east/west``: the point on that axis half-way between the centroid and the edge of the
  site's bounding box.
* ``near_water``: closest to water zones, i.e. rows of ``auto_gdf`` whose name contains "Water" plus the
  manual no-build zones in ``nobuild_gdf`` (rows of ``nobuild_gdf`` named like a highway or railway are not
  water). With no water at all the result is ``None``.
* ``near_road``: closest to the highway/railway zones of ``auto_gdf`` (every row that is not water; rows of
  ``nobuild_gdf`` named like a highway or railway count too). Without any road data it falls back to the
  midpoint of the site-boundary edge that is nearest to the centroid (very short edges are ignored), because
  the site boundary is the best available proxy for "where the surrounding road is".
"""

from __future__ import annotations

import math

import geopandas as gpd
import numpy as np
import shapely
from pyproj import CRS
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from core.manual_edits import BRUSHES, _footprint, _site_m, normalize_pins
from core.validation import _to_crs

PLACEMENT_RELATIONS = ("center", "north", "south", "east", "west", "near_water", "near_road")

GRID_SPACING_M = 15.0
MAX_CANDIDATES = 4000
NOBUILD_MARGIN_M = 3.0  # extra clearance beyond the footprint's half-diagonal
PIN_MARGIN_M = 2.0
MIN_INSIDE_FRACTION = 0.6
_ROAD_WORDS = ("highway", "railway", "road")

_RELATION_LABELS = {
    "center": "near the center",
    "north": "in the north",
    "south": "in the south",
    "east": "in the east",
    "west": "in the west",
    "near_water": "near water",
    "near_road": "near the highway",
}


def relation_label(relation: str) -> str:
    """Plain phrase for a relation, e.g. ``near_water`` -> ``near water``."""
    return _RELATION_LABELS.get(relation, str(relation).replace("_", " "))


def short_brush_name(brush_label: str) -> str:
    """Brush label without the parenthesised detail: ``Landmark Tower (12 floors)`` -> ``Landmark Tower``."""
    return brush_label.split(" (")[0]


def placement_label(brush_label: str, relation: str) -> str:
    """Readable summary such as ``Hospital near the center``."""
    return f"{short_brush_name(brush_label)} {relation_label(relation)}"


# ---- geometry helpers ------------------------------------------------------------------------------


def _zones(gdf, utm: CRS) -> list[tuple[str, BaseGeometry]]:
    """``(lower-case name, geometry in UTM)`` for every usable row of a zone frame."""
    if gdf is None or len(gdf) == 0:
        return []
    frame = gdf.set_crs(4326) if gdf.crs is None else gdf.to_crs(4326)
    names = frame["name"].fillna("").astype(str).str.lower().tolist() if "name" in frame.columns else [""] * len(frame)
    wgs = CRS.from_epsg(4326)
    out = []
    for name, geom in zip(names, frame.geometry):
        if geom is None or geom.is_empty:
            continue
        out.append((name, _to_crs(geom, wgs, utm)))
    return out


def _union(geoms: list[BaseGeometry]) -> BaseGeometry | None:
    return unary_union(geoms) if geoms else None


def _boundary_midpoint(site_m: BaseGeometry, centroid) -> tuple[float, float]:
    """Midpoint of the exterior edge nearest the centroid (edges under 5% of the perimeter are ignored)."""
    polys = [site_m] if site_m.geom_type == "Polygon" else list(getattr(site_m, "geoms", []))
    edges = []
    for poly in polys:
        coords = list(poly.exterior.coords)
        for (x1, y1), (x2, y2) in zip(coords[:-1], coords[1:]):
            length = math.hypot(x2 - x1, y2 - y1)
            if length > 0:
                edges.append((length, (x1 + x2) / 2, (y1 + y2) / 2, shapely.LineString([(x1, y1), (x2, y2)])))
    longest_total = sum(e[0] for e in edges)
    kept = [e for e in edges if e[0] >= 0.05 * longest_total] or edges
    best = min(kept, key=lambda e: (round(e[3].distance(centroid), 3), -e[0], e[1], e[2]))
    return best[1], best[2]


def _candidates(site_m: BaseGeometry, w: float, d: float) -> tuple[np.ndarray, np.ndarray]:
    minx, miny, maxx, maxy = site_m.bounds
    step = max(GRID_SPACING_M, math.sqrt(max((maxx - minx) * (maxy - miny), 1.0) / MAX_CANDIDATES))
    xs = np.arange(minx + step / 2, maxx, step)
    ys = np.arange(miny + step / 2, maxy, step)
    if len(xs) == 0:
        xs = np.array([(minx + maxx) / 2])
    if len(ys) == 0:
        ys = np.array([(miny + maxy) / 2])
    gx, gy = np.meshgrid(xs, ys)
    x, y = gx.ravel(), gy.ravel()
    shapely.prepare(site_m)
    inside = shapely.contains_xy(site_m, x, y)
    x, y = x[inside], y[inside]
    if len(x) == 0:
        return x, y
    boxes = shapely.box(x - w / 2, y - d / 2, x + w / 2, y + d / 2)
    fits = shapely.covers(site_m, boxes)
    if not fits.any():  # a small or thin site: accept footprints that are mostly inside, as manual pins are
        fits = shapely.area(shapely.intersection(boxes, site_m)) >= MIN_INSIDE_FRACTION * w * d
    return x[fits], y[fits]


# ---- public API ------------------------------------------------------------------------------------


def resolve_placement(
    site_gdf: gpd.GeoDataFrame,
    nobuild_gdf: gpd.GeoDataFrame | None,
    brush_label: str,
    relation: str,
    auto_gdf: gpd.GeoDataFrame | None = None,
    existing_pins=(),
) -> dict | None:
    """Best pin ``{"lon", "lat", "brush"}`` (EPSG:4326) for ``brush_label`` at ``relation``, or ``None``.

    ``None`` means no valid place exists (unknown brush or relation, no free room, or ``near_water`` with no
    water in the data). See the module docstring for the algorithm and for how each relation is resolved.
    """
    brush = BRUSHES.get(brush_label)
    if brush is None or relation not in PLACEMENT_RELATIONS:
        return None
    site_m, utm = _site_m(site_gdf)
    if site_m.is_empty:
        return None
    wgs = CRS.from_epsg(4326)
    w, d = brush.width_m, brush.depth_m
    half_diag = math.hypot(w, d) / 2

    x, y = _candidates(site_m, w, d)
    if len(x) == 0:
        return None

    manual = _zones(nobuild_gdf, utm)
    auto = _zones(auto_gdf, utm)

    # Remove candidates that touch a no-build zone or an existing pin.
    blockers = [g.buffer(half_diag + NOBUILD_MARGIN_M) for _, g in manual + auto]
    pins, _ = normalize_pins(existing_pins)
    blockers += [_footprint(p, utm).buffer(half_diag + PIN_MARGIN_M) for p in pins]
    blocked = _union(blockers)
    if blocked is not None:
        shapely.prepare(blocked)
        free = ~shapely.contains_xy(blocked, x, y)
        x, y = x[free], y[free]
    if len(x) == 0:
        return None

    centroid = site_m.centroid
    if not site_m.contains(centroid):
        centroid = site_m.representative_point()
    cx, cy = centroid.x, centroid.y
    minx, miny, maxx, maxy = site_m.bounds

    if relation == "near_water":
        water = _union([g for n, g in auto if "water" in n] +
                       [g for n, g in manual if not any(r in n for r in _ROAD_WORDS)])
        if water is None:
            return None
        dist = shapely.distance(shapely.points(x, y), water)
    elif relation == "near_road":
        road = _union([g for n, g in auto if "water" not in n] +
                      [g for n, g in manual if any(r in n for r in _ROAD_WORDS)])
        if road is not None:
            dist = shapely.distance(shapely.points(x, y), road)
        else:
            tx, ty = _boundary_midpoint(site_m, centroid)
            dist = np.hypot(x - tx, y - ty)
    else:
        tx, ty = {
            "center": (cx, cy),
            "north": (cx, (cy + maxy) / 2),
            "south": (cx, (cy + miny) / 2),
            "east": ((cx + maxx) / 2, cy),
            "west": ((cx + minx) / 2, cy),
        }[relation]
        dist = np.hypot(x - tx, y - ty)

    to_centroid = np.hypot(x - cx, y - cy)
    order = np.lexsort((y, x, np.round(to_centroid, 3), np.round(dist, 3)))
    best = int(order[0])
    lon, lat = _to_crs(shapely.Point(float(x[best]), float(y[best])), utm, wgs).coords[0]
    return {"lon": float(lon), "lat": float(lat), "brush": brush.label}
