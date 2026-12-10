"""Automatic real-world no-build zones (highways, railways, rivers, lakes) from OpenStreetMap.

``fetch_osm_no_build`` asks the free Overpass API for linear infrastructure and water
inside the site's bounding box, buffers it into realistic rights-of-way, clips it to the
site and returns it labelled ``no_build`` / ``source="osm_auto"``. It never raises: any
network problem yields an empty frame and a plain-language warning.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from dataclasses import replace
from typing import Any

import geopandas as gpd
from pyproj import CRS
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from core.validation import NO_BUILD_TYPE, SiteAnalysis, _to_crs, utm_crs_for

OVERPASS_URLS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
)
OSM_SOURCE = "osm_auto"
OFFLINE_WARNING = "OSM auto-detection timed out or offline; using manual no-build zones only."
TOO_LARGE_WARNING = "Site is too large for OSM auto-detection; using manual no-build zones only."
MAX_BBOX_SPAN_DEG = 0.2  # about 20 km: larger areas would overload the public Overpass servers
_TUNNEL_VALUES = {"yes", "culvert", "building_passage"}  # underground: nothing to protect at the surface
_OUT_COLUMNS = ["type", "source", "name", "geometry"]


def _empty(crs) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame({"type": [], "source": [], "name": []}, geometry=[], crs=crs)


def build_query(bbox: tuple[float, float, float, float], timeout_sec: float) -> str:
    """One union query for roads, railways, waterways and water bodies; ``bbox`` is (west, south, east, north)."""
    west, south, east, north = bbox
    box = f"({south:.6f},{west:.6f},{north:.6f},{east:.6f})"
    return (
        f"[out:json][timeout:{max(1, int(timeout_sec))}];("
        f'way["highway"~"motorway|trunk|primary|secondary|bridge"]{box};'
        f'way["railway"]{box};'
        f'way["waterway"]{box};'
        f'way["natural"="water"]{box};'
        ");out geom;"
    )


def _query_endpoint(url: str, query: str, timeout_sec: float) -> dict[str, Any]:
    """POST ``query`` to one Overpass endpoint and return the parsed JSON (raises on any failure)."""
    body = urllib.parse.urlencode({"data": query}).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers={"User-Agent": "nagargraph-osm-context/1.0"})
    with urllib.request.urlopen(request, timeout=timeout_sec) as response:  # noqa: S310 (fixed https URLs)
        data = json.loads(response.read().decode("utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("elements"), list):
        raise ValueError("unexpected Overpass response")
    return data


def _classify(tags: dict[str, str]) -> str | None:
    """Human-readable label for an OSM way, or None when it should be ignored."""
    if any(tags.get(k) in _TUNNEL_VALUES for k in ("tunnel", "covered")):
        return None
    if "highway" in tags:
        return "Existing Highway"
    if "railway" in tags:
        return "Existing Railway"
    if "waterway" in tags:
        return "Existing Waterway"
    if tags.get("natural") == "water":
        return "Existing Water Body"
    return None


def _way_geometry(element: dict[str, Any], label: str) -> BaseGeometry | None:
    pts = [(p["lon"], p["lat"]) for p in element.get("geometry") or [] if "lon" in p and "lat" in p]
    if len(pts) < 2:
        return None
    if label == "Existing Water Body" and len(pts) >= 4 and pts[0] == pts[-1]:
        return Polygon(pts)
    return LineString(pts)


def _polygons(geom: BaseGeometry) -> list[Polygon]:
    if isinstance(geom, Polygon):
        return [geom] if not geom.is_empty else []
    if isinstance(geom, MultiPolygon) or hasattr(geom, "geoms"):
        return [p for g in geom.geoms for p in _polygons(g)]
    return []


def osm_elements_to_no_build(
    elements: list[dict[str, Any]],
    site_gdf: gpd.GeoDataFrame,
    buffer_highway_m: float,
    buffer_water_m: float,
) -> gpd.GeoDataFrame:
    """Buffer Overpass ways in the site's UTM CRS, clip them strictly to the site, label them."""
    crs = site_gdf.crs or CRS.from_epsg(4326)
    site_wgs = site_gdf.set_crs(4326) if site_gdf.crs is None else site_gdf.to_crs(4326)
    site_geom = unary_union(list(site_wgs.geometry))
    wgs84 = CRS.from_epsg(4326)
    utm = utm_crs_for(site_geom)
    site_m = _to_crs(site_geom, wgs84, utm)

    by_label: dict[str, list[BaseGeometry]] = {}
    for element in elements:
        if element.get("type") != "way":
            continue
        label = _classify(element.get("tags") or {})
        geom = _way_geometry(element, label) if label else None
        if geom is None:
            continue
        width = buffer_water_m if label in ("Existing Waterway", "Existing Water Body") else buffer_highway_m
        by_label.setdefault(label, []).append(_to_crs(geom, wgs84, utm).buffer(width))

    rows = []
    for label, geoms in by_label.items():
        clipped = unary_union(geoms).intersection(site_m)
        for poly in _polygons(clipped):
            if poly.area > 0:
                rows.append({"type": NO_BUILD_TYPE, "source": OSM_SOURCE, "name": label, "geometry": poly})
    if not rows:
        return _empty(crs)
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=utm).to_crs(crs)[_OUT_COLUMNS]


def fetch_osm_no_build(
    site_gdf: gpd.GeoDataFrame,
    buffer_highway_m: float = 15.0,
    buffer_water_m: float = 12.0,
    timeout_sec: float = 6,
) -> tuple[gpd.GeoDataFrame, str]:
    """Existing infrastructure inside the site as ``no_build`` polygons, plus a status warning.

    Returns ``(gdf, warning)``. ``gdf`` is in the site's CRS with columns ``type``
    (``"no_build"``), ``source`` (``"osm_auto"``), ``name`` and ``geometry``; ``warning`` is
    ``""`` on success. Never raises: offline, timeouts, rate limits and bad responses return
    an empty frame and ``OFFLINE_WARNING``.
    """
    crs = getattr(site_gdf, "crs", None) or CRS.from_epsg(4326)
    try:
        if site_gdf is None or len(site_gdf) == 0:
            return _empty(crs), ""
        site_wgs = site_gdf.set_crs(4326) if site_gdf.crs is None else site_gdf.to_crs(4326)
        west, south, east, north = site_wgs.total_bounds
        if east - west > MAX_BBOX_SPAN_DEG or north - south > MAX_BBOX_SPAN_DEG:
            return _empty(crs), TOO_LARGE_WARNING
        query = build_query((west, south, east, north), timeout_sec)
        data = None
        for url in OVERPASS_URLS:
            try:
                data = _query_endpoint(url, query, timeout_sec)
                break
            except Exception:  # timeout, DNS, HTTP 429/5xx, bad JSON: try the next mirror
                continue
        if data is None:
            return _empty(crs), OFFLINE_WARNING
        return osm_elements_to_no_build(data["elements"], site_gdf, buffer_highway_m, buffer_water_m), ""
    except Exception:  # never let optional enrichment break the app
        return _empty(crs), OFFLINE_WARNING


def merge_osm_into_analysis(analysis: SiteAnalysis, osm_gdf: gpd.GeoDataFrame | None) -> SiteAnalysis:
    """Copy of ``analysis`` whose ``no_build`` also holds the auto-detected polygons, areas recomputed."""
    if osm_gdf is None or len(osm_gdf) == 0:
        return analysis
    auto = [p for g in osm_gdf.to_crs(4326).geometry for p in _polygons(g)]
    if not auto:
        return analysis
    wgs84, utm = CRS.from_epsg(4326), CRS.from_epsg(analysis.utm_epsg)
    no_build = list(analysis.no_build) + auto
    site_m = _to_crs(analysis.site, wgs84, utm)
    blocked = unary_union([_to_crs(g, wgs84, utm) for g in no_build]).intersection(site_m).area
    return replace(
        analysis, no_build=no_build, no_build_area_m2=blocked, net_area_m2=analysis.gross_area_m2 - blocked
    )
