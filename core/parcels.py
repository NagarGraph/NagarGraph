"""Block extraction, parcel subdivision and land-use allocation.

All geometry work happens in the site's local metric UTM CRS; inputs and
outputs are EPSG:4326 GeoDataFrames.
"""

from __future__ import annotations

import math

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import nearest_points, split, unary_union

from core.roads import _as_wgs84, estimate_utm_crs

LAND_USES = ("residential", "commercial", "park")
DEFAULT_HALF_WIDTHS_M = {"arterial": 6.0, "secondary": 4.0}
NOBUILD_MARGIN_M = 0.5  # parcels stay this far from no-build zones
MIN_BLOCK_AREA_M2 = 250.0
_MAX_DEPTH = 14
_ABUT_TOL_M = 0.5  # parcels this close to a feature are treated as touching it
_NEAR_NOBUILD_M = 1.5

_COLUMNS = ["parcel_id", "block_id", "land_use", "facility_type", "facility_name", "locked", "pin_floors", "area_m2",
            "geometry"]

# ---- Civic facilities -------------------------------------------------------
CIVIC_USE = "civic"
FACILITY_TYPES = ("hospital", "police", "school")
FACILITY_PER_POP = {"hospital": 25_000, "police": 30_000, "school": 12_000}  # at least 1 per this many people
FACILITY_LABELS = {
    "hospital": "Hospital / Primary Health Center",
    "police": "Police / Emergency Station",
    "school": "Public School",
}
CIVIC_MIN_AREA_M2 = {"hospital": 900.0, "school": 700.0, "police": 400.0}  # preferred parcel sizes
CIVIC_MAX_SHARE = 0.15  # civic never takes more than this share of the non-park parcels

# ---- Park amenities ---------------------------------------------------------
AMENITY_MIN_PARK_M2 = 1500.0  # only parks larger than this get micro-zones
AMENITY_EDGE_INSET_M = 3.0
GYM_LENGTH_M, GYM_WIDTH_M = 24.0, 13.0
PATH_WIDTH_M = 2.5
TREE_CLUSTER_RING_M = 2.2  # the four outer trees of a cluster sit this far from its centre
TREE_CANOPY_RADIUS_M = 2.4  # matches the 3D canopy size
TREE_CLUSTER_RADIUS_M = TREE_CLUSTER_RING_M + TREE_CANOPY_RADIUS_M  # drawn disc: ring plus canopy
CLUSTER_EDGE_CLEAR_M = TREE_CLUSTER_RING_M + 2.6  # cluster centres stay this far inside the park edge
TREE_CLUSTER_SIZE = 5
MAX_TREE_CLUSTERS = 4
AMENITY_ZONES = ("gym_court", "path", "tree_cluster")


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
    riparian_m: float = 0.0,
) -> list[str]:
    """Assign a land use to every parcel; returns labels in row order.

    Park comes first (parcels next to no-build zones, then spread across
    blocks), then commercial (next to arterials, near the site centre), and
    the rest is residential. Each step adds parcels only while that brings
    the running area closer to its target.

    ``riparian_m`` keeps every parcel within that distance of a no-build zone green (a widened riparian buffer).
    Those parcels count towards the park target, which is raised to cover them when the buffer alone exceeds it.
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
    if riparian_m > 0 and nobuild_m is not None and not nobuild_m.is_empty:
        for i in free():
            if geoms[i].distance(nobuild_m) <= riparian_m:
                labels[i] = "park"
                park_area += areas[i]
        park_target = max(park_target, park_area)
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


def civic_requirements(
    target_population: float, overrides: dict[str, int] | None = None
) -> dict[str, int]:
    """Facility counts: 1 hospital per 25,000, 1 police station per 30,000, 1 school per 12,000 people.

    ``overrides`` (``{"hospital": 2, ...}``) replace the population rule for the types the user asked for
    by number; zero or a missing entry keeps the automatic count.
    """
    pop = max(0.0, float(target_population))
    out = {t: max(1, math.ceil(pop / FACILITY_PER_POP[t])) for t in FACILITY_TYPES}
    for t, n in (overrides or {}).items():
        if t in out and n and int(n) > 0:
            out[t] = int(n)
    return out


def assign_civic(
    parcels_m: gpd.GeoDataFrame,
    labels: list[str],
    arterial_row_m: BaseGeometry | None,
    required: dict[str, int],
) -> tuple[list[str], list[str | None], list[str | None]]:
    """Turn parcels into civic facilities; returns (land_use, facility_type, facility_name) per row.

    Parcels on arterials come first (large enough for the facility), then other non-park parcels. Each
    facility of one type is placed as far as possible from the others of its type. Park parcels are never used,
    and civic takes at most ``CIVIC_MAX_SHARE`` of the non-park parcels (at least three, one of each type).
    """
    geoms = list(parcels_m.geometry)
    areas = [g.area for g in geoms]
    centroids = np.array([[g.centroid.x, g.centroid.y] for g in geoms]) if geoms else np.empty((0, 2))
    site_centre = centroids.mean(axis=0) if len(geoms) else np.zeros(2)
    out_use, out_type, out_name = list(labels), [None] * len(geoms), [None] * len(geoms)
    free = {i for i, lab in enumerate(labels) if lab != "park"}
    on_art = {
        i: arterial_row_m is not None and not arterial_row_m.is_empty and geoms[i].distance(arterial_row_m) <= _ABUT_TOL_M
        for i in free
    }
    art_dist = {
        i: (geoms[i].distance(arterial_row_m) if arterial_row_m is not None and not arterial_row_m.is_empty else 0.0)
        for i in free
    }
    # Round-robin over the types so that a cap or a shortage never drops a whole facility type.
    queue, remaining = [], dict(required)
    while any(remaining.values()):
        for t in ("hospital", "school", "police"):
            if remaining.get(t, 0) > 0:
                queue.append(t)
                remaining[t] -= 1
    queue = queue[: max(3, int(CIVIC_MAX_SHARE * len(free)))]

    placed: dict[str, list[int]] = {t: [] for t in FACILITY_TYPES}
    for t in queue:
        big = {i for i in free if areas[i] >= CIVIC_MIN_AREA_M2[t]}
        pool = sorted(i for i in big if on_art[i])  # best: big enough and on an arterial
        if not pool:  # otherwise the big parcels nearest an arterial, then anything left
            ranked = sorted(big, key=lambda i: (art_dist[i], i)) or sorted(free, key=lambda i: (art_dist[i], i))
            pool = ranked[: max(1, len(ranked) // 4)]
        if not pool:
            break
        if placed[t]:  # spread out: farthest from the facilities of the same type
            others = centroids[placed[t]]
            pick = max(pool, key=lambda i: (float(np.min(np.hypot(*(others - centroids[i]).T))), -i))
        else:  # first of its type: closest to the site centre
            pick = min(pool, key=lambda i: (float(np.hypot(*(centroids[i] - site_centre))), i))
        free.discard(pick)
        placed[t].append(pick)
        out_use[pick] = CIVIC_USE
        out_type[pick] = t
        out_name[pick] = f"{FACILITY_LABELS[t]} {len(placed[t])}"
    return out_use, out_type, out_name


def civic_summary(
    parcels: gpd.GeoDataFrame, target_population: float | None = None, overrides: dict[str, int] | None = None
) -> dict[str, dict[str, int]]:
    """Facilities present per type and, when a target population is given, the number required."""
    present = {t: 0 for t in FACILITY_TYPES}
    if len(parcels) and "facility_type" in parcels.columns:
        for t, n in parcels.loc[parcels["land_use"] == CIVIC_USE, "facility_type"].value_counts().items():
            if t in present:
                present[t] = int(n)
    required = civic_requirements(target_population, overrides) if target_population else {t: 0 for t in FACILITY_TYPES}
    return {"present": present, "required": required}


def _largest_poly(geom: BaseGeometry) -> Polygon | None:
    polys = _polygons(geom)
    return max(polys, key=lambda p: p.area) if polys else None


def cluster_tree_points(cx: float, cy: float) -> list[tuple[float, float]]:
    """The five tree positions (metres) of one canopy cluster: its centre plus four around it."""
    d = TREE_CLUSTER_RING_M / math.sqrt(2)
    return [(cx, cy), (cx + d, cy + d), (cx - d, cy + d), (cx - d, cy - d), (cx + d, cy - d)]


def _park_zones(park: Polygon) -> list[tuple[str, BaseGeometry, int]]:
    """Gym pad, walking paths and tree clusters inside one park (metres). Fully deterministic."""
    inner = _largest_poly(park.buffer(-AMENITY_EDGE_INSET_M, join_style="mitre"))
    if inner is None or inner.area < 300:
        return []
    rect = inner.minimum_rotated_rectangle
    if not isinstance(rect, Polygon):
        return []
    c = list(rect.exterior.coords)
    e0, e1 = (c[1][0] - c[0][0], c[1][1] - c[0][1]), (c[2][0] - c[1][0], c[2][1] - c[1][1])
    long_e, short_e = (e0, e1) if math.hypot(*e0) >= math.hypot(*e1) else (e1, e0)
    length, width = math.hypot(*long_e), math.hypot(*short_e)
    if width == 0:
        return []
    u = (long_e[0] / length, long_e[1] / length)
    v = (-u[1], u[0])
    centre = rect.centroid if inner.contains(rect.centroid) else inner.representative_point()
    cx, cy = centre.x, centre.y

    def at(a: float, b: float) -> tuple[float, float]:
        return cx + u[0] * a + v[0] * b, cy + u[1] * a + v[1] * b

    zones: list[tuple[str, BaseGeometry, int]] = []
    # 1. Open-air gym & sports court pad, shrunk until it sits inside the park interior.
    gl, gw = min(GYM_LENGTH_M, 0.45 * length), min(GYM_WIDTH_M, 0.38 * width)
    pad = None
    for _ in range(6):
        cand = Polygon([at(-gl / 2, -gw / 2), at(gl / 2, -gw / 2), at(gl / 2, gw / 2), at(-gl / 2, gw / 2)])
        if inner.buffer(-0.5).contains(cand):
            pad = cand
            break
        gl, gw = gl * 0.85, gw * 0.85
    if pad is not None and pad.area >= 60:
        zones.append(("gym_court", pad, 0))
    # 2. Walking paths: a spine beside the pad, a connector to it and a cross path past its end.
    clear = inner.buffer(-1.0)
    paths: list[LineString] = []
    reach = length
    best = None
    for side in (1, -1):
        off = (gw / 2 + 2.5) * side if pad is not None else 0.0
        piece = _longest_line(LineString([at(-reach, off), at(reach, off)]).intersection(clear))
        if piece is not None and (best is None or piece.length > best.length + 1e-6):
            best = piece
    if best is not None and best.length >= 5:
        paths.append(best)
        if pad is not None:
            a, b = nearest_points(best, pad)
            if a.distance(b) >= 1.0:
                paths.append(LineString([(a.x, a.y), (b.x, b.y)]))
        end = gl / 2 + 3.5 if pad is not None else 0.0
        if end < length / 2 - 2:
            cross = _longest_line(LineString([at(end, -width), at(end, width)]).intersection(clear))
            if cross is not None and cross.length >= 5:
                paths.append(cross)
    for line in paths:
        zones.append(("path", line, 0))
    # 3. Tree clusters in the largest clear spaces, spread out and away from the pad and the paths.
    r = TREE_CLUSTER_RADIUS_M
    room = park.buffer(-CLUSTER_EDGE_CLEAR_M)
    if not room.is_empty:
        minx, miny, maxx, maxy = room.bounds
        gx, gy = np.meshgrid(np.arange(minx, maxx + 1e-9, 1.5), np.arange(miny, maxy + 1e-9, 1.5))
        pts = np.column_stack([gx.ravel(), gy.ravel()])
        pts = pts[shapely.contains_xy(room, pts[:, 0], pts[:, 1])]
        obstacle = unary_union(([pad.buffer(r + 0.1)] if pad is not None else []) + [p.buffer(2.75) for p in paths])
        if len(pts) and not obstacle.is_empty:
            pts = pts[~shapely.contains_xy(obstacle, pts[:, 0], pts[:, 1])]
        chosen: list[np.ndarray] = []
        while len(pts) and len(chosen) < MAX_TREE_CLUSTERS:
            if chosen:
                dist = np.min([np.hypot(*(pts - q).T) for q in chosen], axis=0)
            else:  # first cluster: the spot closest to the park centre
                dist = -np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
            k = int(np.argmax(dist))
            if chosen and dist[k] < 2 * r + 0.3:
                break
            chosen.append(pts[k])
            pts = np.delete(pts, k, axis=0)
        for q in chosen:
            zones.append(("tree_cluster", Point(float(q[0]), float(q[1])).buffer(r, quad_segs=8), TREE_CLUSTER_SIZE))
    return zones


def _longest_line(geom: BaseGeometry) -> LineString | None:
    parts = [geom] if isinstance(geom, LineString) else [g for g in getattr(geom, "geoms", []) if isinstance(g, LineString)]
    parts = [p for p in parts if not p.is_empty]
    return max(parts, key=lambda p: p.length) if parts else None


def generate_park_amenities(
    parcels_gdf: gpd.GeoDataFrame | None, min_area_m2: float = AMENITY_MIN_PARK_M2
) -> gpd.GeoDataFrame:
    """Micro-zones inside park parcels larger than ``min_area_m2`` (EPSG:4326).

    Columns: ``parcel_id``, ``zone`` (``gym_court`` pad, ``path`` line, ``tree_cluster`` disc),
    ``area_m2`` (0 for paths), ``tree_count`` (trees in a cluster) and ``geometry``.
    """
    cols = ["parcel_id", "zone", "area_m2", "tree_count"]
    if parcels_gdf is None or len(parcels_gdf) == 0 or "land_use" not in parcels_gdf.columns:
        return gpd.GeoDataFrame({c: [] for c in cols}, geometry=[], crs=4326)
    utm = estimate_utm_crs(parcels_gdf)
    parks = parcels_gdf[parcels_gdf["land_use"] == "park"].to_crs(utm).sort_values("parcel_id")
    rows, geoms = [], []
    for _, p in parks.iterrows():
        if p.geometry.area <= min_area_m2:
            continue
        for zone, geom, trees in _park_zones(p.geometry):
            rows.append({"parcel_id": int(p["parcel_id"]), "zone": zone,
                         "area_m2": round(geom.area, 3), "tree_count": trees})
            geoms.append(geom)
    if not rows:
        return gpd.GeoDataFrame({c: [] for c in cols}, geometry=[], crs=4326)
    return gpd.GeoDataFrame(rows, columns=cols, geometry=geoms, crs=utm).to_crs(4326)


def gym_area_m2(amenities: gpd.GeoDataFrame | None) -> float:
    """Total gym & sports court pad area (m²)."""
    if amenities is None or len(amenities) == 0:
        return 0.0
    return float(amenities.loc[amenities["zone"] == "gym_court", "area_m2"].sum())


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
    target_population: float | None = None,
    civic_counts: dict[str, int] | None = None,
    locked: gpd.GeoDataFrame | None = None,
    riparian_green_m: float = 0.0,
) -> gpd.GeoDataFrame:
    """Cut the site into labelled parcels.

    ``riparian_green_m`` (> 0) keeps all parcels within that distance of a no-build zone as park.

    ``locked`` holds user-placed footprints (see ``core.manual_edits.locked_footprints``). They are kept
    exactly as given, with ``locked=True`` and their own land use and floors (``pin_floors``), and the
    surrounding blocks are cut around them. Locked civic facilities count towards the required facility
    numbers, so only the missing ones are added.

    With ``target_population`` the result also holds ``"civic"`` parcels (hospitals, police stations,
    schools; see ``civic_requirements``) taken from non-park parcels, preferably on arterials. Their
    ``facility_type`` and ``facility_name`` columns say which facility each one is.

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
    locked_rows: list[tuple[BaseGeometry, dict]] = []
    if locked is not None and len(locked):
        for _, lr in locked.to_crs(utm).iterrows():
            if lr.geometry is not None and not lr.geometry.is_empty:
                locked_rows.append((lr.geometry, {
                    "land_use": lr["land_use"], "facility_type": lr.get("facility_type"),
                    "facility_name": lr.get("facility_name"), "pin_floors": float(lr.get("floors") or 0),
                }))
    locked_m = unary_union([g for g, _ in locked_rows]) if locked_rows else None
    # Blocks are cut around the user's footprints exactly as they are cut around no-build zones.
    keep_clear = unary_union([g for g in (nobuild_m, locked_m) if g is not None and not g.is_empty] or [Polygon()])
    blocks = extract_blocks_metric(site_m, keep_clear, row_m)

    rows = []
    for block_id, block in enumerate(blocks):
        for geom in subdivide_block(block, max_parcel_area_m2, min_parcel_area_m2):
            rows.append((block_id, geom))
    if not rows and not locked_rows:
        return gpd.GeoDataFrame({c: [] for c in _COLUMNS[:-1]}, geometry=[], crs=4326)

    parcels_m = gpd.GeoDataFrame(
        {"block_id": [r[0] for r in rows]}, geometry=[r[1] for r in rows], crs=utm
    )
    arterial = roads_m[roads_m["road_class"] == "arterial"] if len(roads_m) else roads_m
    arterial_row = road_right_of_way(arterial, widths) if len(arterial) else None
    if rows:
        labels = allocate_land_use(parcels_m, nobuild_m, arterial_row, shares, riparian_green_m)
        if target_population is not None and target_population > 0:
            required = civic_requirements(target_population, civic_counts)
            for _, meta in locked_rows:  # placed facilities already count
                if meta["land_use"] == CIVIC_USE and meta["facility_type"] in required:
                    required[meta["facility_type"]] = max(0, required[meta["facility_type"]] - 1)
            labels, ftypes, fnames = assign_civic(parcels_m, labels, arterial_row, required)
        else:
            ftypes = fnames = [None] * len(labels)
    else:
        labels, ftypes, fnames = [], [], []
    parcels_m["land_use"] = labels
    parcels_m["facility_type"] = ftypes
    parcels_m["facility_name"] = fnames
    parcels_m["locked"] = False
    parcels_m["pin_floors"] = float("nan")
    if locked_rows:
        extra = gpd.GeoDataFrame(
            {"block_id": [-1] * len(locked_rows), "land_use": [m["land_use"] for _, m in locked_rows],
             "facility_type": [m["facility_type"] for _, m in locked_rows],
             "facility_name": [m["facility_name"] for _, m in locked_rows],
             "locked": [True] * len(locked_rows), "pin_floors": [m["pin_floors"] for _, m in locked_rows]},
            geometry=[g for g, _ in locked_rows], crs=utm,
        )
        parcels_m = pd.concat([parcels_m, extra], ignore_index=True) if len(parcels_m) else extra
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
    area = area.drop(CIVIC_USE, errors="ignore")  # civic is a fixed overlay, not one of the share targets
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
