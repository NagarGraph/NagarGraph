"""Deterministic road-network generation for a greenfield site."""

from __future__ import annotations

import math

import geopandas as gpd
import networkx as nx
import numpy as np
from pyproj import CRS
from shapely import LineString, MultiLineString
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from core.validation import utm_crs_for

PATTERNS = ("orthogonal_grid", "offset_grid")
SETBACK_M = 1.0  # roads stay this far inside the site boundary
# Roads stay this far from no-build zones: the widest road half-width (6 m,
# see core.parcels.DEFAULT_HALF_WIDTHS_M) plus 1 m, so rights-of-way never reach them.
CLEARANCE_M = 7.0
MIN_SEGMENT_M = 1.0  # drop slivers shorter than this
ARTERIAL_EVERY = 3  # every Nth grid line is an arterial
_SNAP_DECIMALS = 3


def _as_wgs84(gdf: gpd.GeoDataFrame | None) -> gpd.GeoDataFrame | None:
    if gdf is None or len(gdf) == 0:
        return None
    return gdf.set_crs(4326) if gdf.crs is None else gdf.to_crs(4326)


def estimate_utm_crs(gdf: gpd.GeoDataFrame) -> CRS:
    """Return the local WGS84 UTM CRS for a GeoDataFrame's centroid."""
    wgs = _as_wgs84(gdf)
    if wgs is None:
        raise ValueError("Cannot estimate a UTM CRS from an empty GeoDataFrame")
    return utm_crs_for(unary_union(list(wgs.geometry)))


def _line_parts(geom: BaseGeometry) -> list[LineString]:
    if geom.is_empty:
        return []
    if isinstance(geom, LineString):
        return [geom]
    return [p for g in getattr(geom, "geoms", []) for p in _line_parts(g)]


def _frame(origin, angle_deg):
    a = math.radians(angle_deg)
    u = np.array([math.cos(a), math.sin(a)])
    v = np.array([-math.sin(a), math.cos(a)])
    return np.array(origin), u, v


def _raw_lines(pattern, site_m, spacing, angle_deg, seed):
    """Return (arterial_lines, secondary_lines) in metric coordinates."""
    c = site_m.centroid
    origin, u, v = _frame((c.x, c.y), angle_deg)
    minx, miny, maxx, maxy = site_m.bounds
    radius = math.hypot(maxx - minx, maxy - miny) / 2 + spacing
    n = int(math.ceil(radius / spacing)) + 1
    phase = float(np.random.default_rng(seed).uniform(0, spacing))
    idx = range(-n, n + 1)

    arterial: list[LineString] = []
    secondary: list[LineString] = []

    def line(p, q):
        return LineString([tuple(p), tuple(q)])

    # Lines running along u, offset along v (shared by both patterns).
    for i in idx:
        t = i * spacing + phase
        seg = line(origin + t * v - radius * u, origin + t * v + radius * u)
        (arterial if i % ARTERIAL_EVERY == 0 else secondary).append(seg)

    if pattern == "orthogonal_grid":
        for i in idx:
            s = i * spacing + phase
            seg = line(origin + s * u - radius * v, origin + s * u + radius * v)
            (arterial if i % ARTERIAL_EVERY == 0 else secondary).append(seg)
    else:  # offset_grid: cross streets only span one row and alternate by half a block
        for j in idx:
            t0, t1 = j * spacing + phase, (j + 1) * spacing + phase
            shift = spacing / 2 if j % 2 else 0.0
            for k in idx:
                s = k * spacing + phase + shift
                secondary.append(line(origin + s * u + t0 * v, origin + s * u + t1 * v))
    return arterial, secondary


def _canonical(line: LineString) -> LineString:
    coords = list(line.coords)
    return LineString(coords[::-1]) if coords[-1] < coords[0] else line


def _component_count(lines: list[LineString]) -> int:
    graph = nx.Graph()
    for ln in lines:
        coords = list(ln.coords)
        a = tuple(round(x, _SNAP_DECIMALS) for x in coords[0])
        b = tuple(round(x, _SNAP_DECIMALS) for x in coords[-1])
        graph.add_edge(a, b)
    return nx.number_connected_components(graph)


def generate_road_network(
    site_gdf: gpd.GeoDataFrame,
    nobuild_gdf: gpd.GeoDataFrame | None,
    spacing_m: float,
    angle_deg: float,
    pattern: str = "orthogonal_grid",
    seed: int = 42,
) -> tuple[gpd.GeoDataFrame, str]:
    """Generate road centrelines inside the site, avoiding no-build zones.

    Returns ``(roads, warning)``. ``roads`` is an EPSG:4326 GeoDataFrame with
    columns ``road_id``, ``road_class`` ('arterial' or 'secondary'),
    ``length_m`` and ``geometry``. ``warning`` is empty unless the network is
    split into disconnected components. The seed sets the grid phase, so the
    same inputs and seed always give identical output.
    """
    if pattern not in PATTERNS:
        raise ValueError(f"Unknown pattern {pattern!r}; choose from {PATTERNS}")
    if spacing_m <= 0:
        raise ValueError("spacing_m must be positive")
    site_wgs = _as_wgs84(site_gdf)
    if site_wgs is None:
        raise ValueError("site_gdf is empty")
    nobuild_wgs = _as_wgs84(nobuild_gdf)

    utm = estimate_utm_crs(site_wgs)
    site_m = unary_union(list(site_wgs.to_crs(utm).geometry))
    allowed = site_m.buffer(-SETBACK_M)
    if allowed.is_empty:
        raise ValueError("Site is too small to place roads")
    blocked = None
    if nobuild_wgs is not None:
        blocked = unary_union(list(nobuild_wgs.to_crs(utm).geometry)).buffer(CLEARANCE_M)

    arterial_raw, secondary_raw = _raw_lines(pattern, site_m, float(spacing_m), angle_deg, seed)
    arterial = [p for ln in arterial_raw for p in _line_parts(ln.intersection(allowed))]
    secondary = [p for ln in secondary_raw for p in _line_parts(ln.intersection(allowed))]
    arterial_union = unary_union(arterial) if arterial else None

    # Node all lines together so every intersection becomes an edge endpoint.
    noded = _line_parts(unary_union(arterial + secondary)) if (arterial or secondary) else []
    edges: list[tuple[LineString, str]] = []
    for edge in noded:
        if edge.length < MIN_SEGMENT_M:
            continue
        if blocked is not None and edge.intersects(blocked):
            continue
        mid = edge.interpolate(0.5, normalized=True)
        is_art = arterial_union is not None and arterial_union.distance(mid) < 1e-6
        edges.append((_canonical(edge), "arterial" if is_art else "secondary"))
    edges.sort(key=lambda e: (list(e[0].coords), e[1]))

    geoms = [e[0] for e in edges]
    roads = gpd.GeoDataFrame(
        {
            "road_id": list(range(len(edges))),
            "road_class": [e[1] for e in edges],
            "length_m": [round(g.length, 3) for g in geoms],
        },
        geometry=geoms,
        crs=utm,
    ).to_crs(4326)

    warning = ""
    if geoms:
        n = _component_count(geoms)
        if n > 1:
            warning = (
                f"Road network has {n} disconnected components after clipping "
                "to the site and no-build zones"
            )
    else:
        warning = "No roads could be placed inside the site"
    return roads, warning
