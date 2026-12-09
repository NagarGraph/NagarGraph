"""Block extraction, parcel subdivision and land-use allocation.

All geometry work happens in the site's local metric UTM CRS; inputs and
outputs are EPSG:4326 GeoDataFrames.
"""

from __future__ import annotations

import math

import geopandas as gpd
import pandas as pd
from shapely import LineString, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import split, unary_union

from core.roads import _as_wgs84, estimate_utm_crs

LAND_USES = ("residential", "commercial", "park")
DEFAULT_HALF_WIDTHS_M = {"arterial": 6.0, "secondary": 4.0}
NOBUILD_MARGIN_M = 0.5  # parcels stay this far from no-build zones
MIN_BLOCK_AREA_M2 = 250.0
_MAX_DEPTH = 14
_ABUT_TOL_M = 0.5  # parcels this close to a feature are treated as touching it
_NEAR_NOBUILD_M = 1.5

_COLUMNS = ["parcel_id", "block_id", "land_use", "area_m2", "geometry"]


def _polygons(geom: BaseGeometry) -> list[Polygon]:
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    return [p for g in getattr(geom, "geoms", []) for p in _polygons(g)]


def _sorted(polys: list[Polygon]) -> list[Polygon]:
    return sorted(polys, key=lambda p: (round(p.bounds[0], 3), round(p.bounds[1], 3), round(p.area, 3)))


def road_right_of_way(roads_m: gpd.GeoDataFrame, half_widths: dict[str, float]) -> BaseGeometry:
    """Union of road centrelines buffered by half the width of their class."""
    default = max(half_widths.values())
    shapes = [
        geom.buffer(half_widths.get(cls, default), cap_style="flat")
        for geom, cls in zip(roads_m.geometry, roads_m["road_class"])
    ]
    return unary_union(shapes) if shapes else Polygon()


def extract_blocks_metric(
    site_m: BaseGeometry,
    nobuild_m: BaseGeometry | None,
    row_m: BaseGeometry,
    min_area_m2: float = MIN_BLOCK_AREA_M2,
) -> list[Polygon]:
    """Site minus road rights-of-way and no-build zones, as clean block polygons."""
    free = site_m.difference(row_m)
    if nobuild_m is not None and not nobuild_m.is_empty:
        free = free.difference(nobuild_m.buffer(NOBUILD_MARGIN_M))
    blocks: list[Polygon] = []
    for poly in _sorted(_polygons(free)):
        # Morphological opening removes slivers narrower than 2 m.
        opened = poly.buffer(-1.0, join_style="mitre").buffer(1.0, join_style="mitre")
        for part in _sorted(_polygons(opened.intersection(poly))):
            if part.area >= min_area_m2:
                blocks.append(part)
    return blocks


def subdivide_block(block: Polygon, max_area_m2: float, min_area_m2: float) -> list[Polygon]:
    """Recursively split a block across the middle of its oriented bounding box.

    Splitting stops once a piece is no larger than ``max_area_m2`` or when a
    cut would create a piece smaller than ``min_area_m2``.
    """
    leaves: list[Polygon] = []

    def recurse(poly: Polygon, depth: int) -> None:
        if poly.area <= max_area_m2 or depth >= _MAX_DEPTH:
            leaves.append(poly)
            return
        rect = poly.minimum_rotated_rectangle
        if not isinstance(rect, Polygon):
            leaves.append(poly)
            return
        c = list(rect.exterior.coords)
        e0 = (c[1][0] - c[0][0], c[1][1] - c[0][1])
        e1 = (c[2][0] - c[1][0], c[2][1] - c[1][1])
        long_axis = e0 if math.hypot(*e0) >= math.hypot(*e1) else e1
        norm = math.hypot(*long_axis)
        if norm == 0:
            leaves.append(poly)
            return
        # Cut is perpendicular to the long axis and passes through the box centre.
        nx, ny = -long_axis[1] / norm, long_axis[0] / norm
        centre = rect.centroid
        reach = 2 * math.hypot(*e0) + 2 * math.hypot(*e1)
        cutter = LineString(
            [(centre.x - nx * reach, centre.y - ny * reach), (centre.x + nx * reach, centre.y + ny * reach)]
        )
        pieces = _sorted([p for p in _polygons(split(poly, cutter)) if p.area > 0])
        if len(pieces) < 2 or min(p.area for p in pieces) < min_area_m2:
            leaves.append(poly)
            return
        for piece in pieces:
            recurse(piece, depth + 1)

    recurse(block, 0)
    return leaves


def _closer(current: float, add: float, target: float) -> bool:
    """True if adding ``add`` brings ``current`` closer to ``target``."""
    return abs(target - (current + add)) < abs(target - current)


def allocate_land_use(
    parcels_m: gpd.GeoDataFrame,
    nobuild_m: BaseGeometry | None,
    arterial_row_m: BaseGeometry | None,
    shares: dict[str, float],
) -> list[str]:
    """Assign a land use to every parcel; returns labels in row order.

    Park comes first (parcels next to no-build zones, then spread across
    blocks), then commercial (next to arterials, near the site centre), and
    the rest is residential. Each step adds parcels only while that brings
    the running area closer to its target.
    """
    geoms = list(parcels_m.geometry)
    areas = [g.area for g in geoms]
    blocks = list(parcels_m["block_id"])
    total = sum(areas)
    centre = unary_union(geoms).centroid
    labels: list[str | None] = [None] * len(geoms)

    def free() -> list[int]:
        return [i for i, lab in enumerate(labels) if lab is None]

    # 1. Park: first parcels bordering no-build zones...
    park_target = shares["park"] * total
    park_area = 0.0
    if nobuild_m is not None and not nobuild_m.is_empty:
        near = [i for i in free() if geoms[i].distance(nobuild_m) <= _NEAR_NOBUILD_M]
        near.sort(key=lambda i: (blocks[i], geoms[i].distance(nobuild_m), i))
        for i in near:
            if _closer(park_area, areas[i], park_target):
                labels[i] = "park"
                park_area += areas[i]
    # ...then spread across blocks, round-robin, nearest the block centre first.
    block_ids = sorted(set(blocks))
    block_centre = {
        b: unary_union([geoms[i] for i in range(len(geoms)) if blocks[i] == b]).centroid for b in block_ids
    }
    progress = True
    while progress:
        progress = False
        for b in block_ids:
            cands = sorted(
                (i for i in free() if blocks[i] == b),
                key=lambda i: (geoms[i].centroid.distance(block_centre[b]), i),
            )
            for i in cands:
                if _closer(park_area, areas[i], park_target):
                    labels[i] = "park"
                    park_area += areas[i]
                    progress = True
                    break

    # 2. Commercial: along arterials, closest to the site centre first.
    com_target = shares["commercial"] * total
    com_area = 0.0
    on_art = [
        arterial_row_m is not None and not arterial_row_m.is_empty and geoms[i].distance(arterial_row_m) <= _ABUT_TOL_M
        for i in range(len(geoms))
    ]
    order = sorted(free(), key=lambda i: (not on_art[i], geoms[i].centroid.distance(centre), i))
    for i in order:
        if _closer(com_area, areas[i], com_target):
            labels[i] = "commercial"
            com_area += areas[i]

    # 3. Everything else is residential.
    return [lab or "residential" for lab in labels]


def generate_parcels(
    site_gdf: gpd.GeoDataFrame,
    nobuild_gdf: gpd.GeoDataFrame | None,
    roads_gdf: gpd.GeoDataFrame,
    residential_pct: float,
    commercial_pct: float,
    park_pct: float,
    max_parcel_area_m2: float = 1600.0,
    min_parcel_area_m2: float = 250.0,
    road_half_widths: dict[str, float] | None = None,
) -> gpd.GeoDataFrame:
    """Cut the site into labelled parcels.

    The three percentages are normalised to shares of the total parcel area
    (road space comes from the road geometry, not from a percentage).
    Returns an EPSG:4326 GeoDataFrame with ``parcel_id``, ``block_id``,
    ``land_use``, ``area_m2`` (computed in UTM) and ``geometry``.
    """
    pcts = {"residential": residential_pct, "commercial": commercial_pct, "park": park_pct}
    if any(v < 0 for v in pcts.values()) or sum(pcts.values()) <= 0:
        raise ValueError("Land-use percentages must be non-negative and not all zero")
    if max_parcel_area_m2 <= 0 or min_parcel_area_m2 <= 0 or min_parcel_area_m2 > max_parcel_area_m2:
        raise ValueError("Parcel area limits must be positive with min <= max")
    shares = {k: v / sum(pcts.values()) for k, v in pcts.items()}

    site_wgs = _as_wgs84(site_gdf)
    if site_wgs is None:
        raise ValueError("site_gdf is empty")
    utm = estimate_utm_crs(site_wgs)
    site_m = unary_union(list(site_wgs.to_crs(utm).geometry))
    nobuild_wgs = _as_wgs84(nobuild_gdf)
    nobuild_m = unary_union(list(nobuild_wgs.to_crs(utm).geometry)) if nobuild_wgs is not None else None
    roads_m = roads_gdf.to_crs(utm) if len(roads_gdf) else roads_gdf
    widths = {**DEFAULT_HALF_WIDTHS_M, **(road_half_widths or {})}

    row_m = road_right_of_way(roads_m, widths) if len(roads_m) else Polygon()
    blocks = extract_blocks_metric(site_m, nobuild_m, row_m)

    rows = []
    for block_id, block in enumerate(blocks):
        for geom in subdivide_block(block, max_parcel_area_m2, min_parcel_area_m2):
            rows.append((block_id, geom))
    if not rows:
        return gpd.GeoDataFrame({c: [] for c in _COLUMNS[:-1]}, geometry=[], crs=4326)

    parcels_m = gpd.GeoDataFrame(
        {"block_id": [r[0] for r in rows]}, geometry=[r[1] for r in rows], crs=utm
    )
    arterial = roads_m[roads_m["road_class"] == "arterial"] if len(roads_m) else roads_m
    arterial_row = road_right_of_way(arterial, widths) if len(arterial) else None
    parcels_m["land_use"] = allocate_land_use(parcels_m, nobuild_m, arterial_row, shares)
    parcels_m["area_m2"] = parcels_m.geometry.area.round(3)
    parcels_m.insert(0, "parcel_id", range(len(parcels_m)))
    return parcels_m[_COLUMNS].to_crs(4326)


def landuse_breakdown(
    parcels: gpd.GeoDataFrame, residential_pct: float, commercial_pct: float, park_pct: float
) -> pd.DataFrame:
    """Area and share per land use against the (normalised) targets."""
    total_pct = residential_pct + commercial_pct + park_pct
    targets = {
        "residential": residential_pct / total_pct,
        "commercial": commercial_pct / total_pct,
        "park": park_pct / total_pct,
    }
    area = parcels.groupby("land_use")["area_m2"].sum() if len(parcels) else pd.Series(dtype=float)
    total = float(area.sum())
    rows = []
    for use in LAND_USES:
        a = float(area.get(use, 0.0))
        rows.append(
            {
                "land_use": use,
                "parcels": int((parcels["land_use"] == use).sum()) if len(parcels) else 0,
                "area_m2": round(a, 1),
                "share_actual": a / total if total else 0.0,
                "share_target": targets[use],
            }
        )
    return pd.DataFrame(rows)
