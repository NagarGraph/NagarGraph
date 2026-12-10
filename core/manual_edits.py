"""Architect brushes: pins dropped on the map become locked footprints.

A pin is ``{"lon": ..., "lat": ..., "brush": <name from BRUSHES>}``. Each pin turns into a fixed
rectangle centred on the click, clipped to the site:

* facility and tower brushes become *locked parcels* with exact footprints, land use and floors.
  ``generate_parcels(..., locked=...)`` keeps them as they are and cuts the surrounding blocks
  around them, and ``generate_buildings`` uses the footprint as the building (no setback, fixed floors);
* ``Park Pocket`` becomes a locked park parcel;
* ``No-Build Zone`` becomes an extra no-build polygon (see ``no_build_zones``).

Roads are generated with the locked footprints as obstacles (``with_obstacles``), so they route around
what the user placed. Everything here is deterministic and works in the site's local UTM CRS.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import geopandas as gpd
import shapely
from pyproj import CRS
from shapely.geometry import Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from core.validation import SiteAnalysis, _to_crs, utm_crs_for

MAX_PINS = 200
MIN_INSIDE_FRACTION = 0.6  # a pin whose footprint is less than this far inside the site is dropped
PIN_GAP_M = 1.0  # clear gap kept between two placed footprints
NOBUILD_GAP_M = 0.5  # and between a footprint and a no-build zone
NO_BUILD_BRUSH = "No-Build Zone"


@dataclass(frozen=True)
class Brush:
    label: str
    kind: str  # "civic", "commercial", "park" or "no_build"
    width_m: float  # east-west size of the footprint
    depth_m: float  # north-south size
    floors: int
    facility_type: str | None = None
    color: str = "#64748b"
    help: str = ""

    @property
    def land_use(self) -> str | None:
        return {"civic": "civic", "commercial": "commercial", "park": "park"}.get(self.kind)


BRUSHES: dict[str, Brush] = {
    b.label: b
    for b in (
        Brush("Hospital", "civic", 40, 30, 5, "hospital", "#c8102e", "40 x 30 m, 5 floors"),
        Brush("Police/Fire Station", "civic", 30, 25, 2, "police", "#14286e", "30 x 25 m, 2 floors"),
        Brush("School", "civic", 50, 40, 3, "school", "#0d9488", "50 x 40 m, 3 floors"),
        Brush("Transit Hub", "civic", 40, 25, 2, "transit", "#7c3aed", "40 x 25 m, 2 floors"),
        Brush("Utility Yard / STP", "civic", 40, 40, 1, "utility", "#64748b", "40 x 40 m, 1 floor"),
        Brush("Landmark Tower (12 floors)", "commercial", 25, 25, 12, None, "#f59e0b", "25 x 25 m, 12 floors"),
        Brush("Park Pocket", "park", 30, 30, 0, None, "#16a34a", "30 x 30 m of locked green space"),
        Brush(NO_BUILD_BRUSH, "no_build", 40, 40, 0, None, "#dc2626", "40 x 40 m kept clear of everything"),
    )
}
BRUSH_NAMES = tuple(BRUSHES)
LOCKED_COLUMNS = ["pin_id", "brush", "land_use", "facility_type", "facility_name", "floors", "locked", "geometry"]


@dataclass
class LockedResult:
    """Locked footprints (EPSG:4326) and a readable warning for every pin that could not be used."""

    gdf: gpd.GeoDataFrame
    warnings: list[str] = field(default_factory=list)


def empty_locked(crs=4326) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame({c: [] for c in LOCKED_COLUMNS[:-1]}, geometry=[], crs=crs)


# ---- Pins ------------------------------------------------------------------------------------------


def normalize_pins(raw, max_pins: int = MAX_PINS) -> tuple[list[dict], list[str]]:
    """Valid pins (``lon``, ``lat``, ``brush``) from loosely typed input, plus warnings for the rest."""
    pins: list[dict] = []
    warnings: list[str] = []
    for i, p in enumerate(raw or [], start=1):
        try:
            lon, lat, brush = float(p["lon"]), float(p["lat"]), p["brush"]
        except (KeyError, TypeError, ValueError):
            warnings.append(f"Pin {i} was ignored: it needs lon, lat and brush.")
            continue
        if not (math.isfinite(lon) and math.isfinite(lat)) or not (-180 <= lon <= 180 and -90 <= lat <= 90):
            warnings.append(f"Pin {i} was ignored: its position is not a valid longitude/latitude.")
            continue
        if brush not in BRUSHES:
            warnings.append(f"Pin {i} was ignored: unknown brush {brush!r}.")
            continue
        if len(pins) >= max_pins:
            warnings.append(f"Only the first {max_pins} pins are used.")
            break
        pins.append({"lon": lon, "lat": lat, "brush": brush})
    return pins, warnings


def _site_m(site_gdf: gpd.GeoDataFrame):
    site = site_gdf.set_crs(4326) if site_gdf.crs is None else site_gdf.to_crs(4326)
    geom = unary_union(list(site.geometry))
    utm = utm_crs_for(geom)
    return _to_crs(geom, CRS.from_epsg(4326), utm), utm


def _footprint(pin: dict, utm: CRS) -> Polygon:
    brush = BRUSHES[pin["brush"]]
    x, y = _to_crs(shapely.Point(pin["lon"], pin["lat"]), CRS.from_epsg(4326), utm).coords[0]
    return box(x - brush.width_m / 2, y - brush.depth_m / 2, x + brush.width_m / 2, y + brush.depth_m / 2)


def _largest(geom: BaseGeometry) -> Polygon | None:
    polys = [geom] if isinstance(geom, Polygon) else [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon)]
    polys = [p for p in polys if not p.is_empty]
    return max(polys, key=lambda p: p.area) if polys else None


def _clip_to_site(fp: Polygon, site_m: BaseGeometry) -> Polygon | None:
    clipped = _largest(fp.intersection(site_m))
    if clipped is None or clipped.area < MIN_INSIDE_FRACTION * fp.area:
        return None
    return clipped


def no_build_zones(pins, site_gdf: gpd.GeoDataFrame) -> list[BaseGeometry]:
    """Polygons (EPSG:4326, clipped to the site) for every ``No-Build Zone`` pin."""
    valid, _ = normalize_pins(pins)
    site_m, utm = _site_m(site_gdf)
    wgs = CRS.from_epsg(4326)
    zones = []
    for pin in valid:
        if BRUSHES[pin["brush"]].kind != "no_build":
            continue
        clipped = _clip_to_site(_footprint(pin, utm), site_m)
        if clipped is not None:
            zones.append(_to_crs(clipped, utm, wgs))
    return zones


def locked_footprints(
    pins, site_gdf: gpd.GeoDataFrame, nobuild_gdf: gpd.GeoDataFrame | None = None
) -> LockedResult:
    """Locked parcels for every facility, tower and park pin that fits.

    Pins are used in order. One is skipped, with a warning, when its footprint would leave the site,
    land in a no-build zone or overlap an earlier pin.
    """
    valid, warnings = normalize_pins(pins)
    site_m, utm = _site_m(site_gdf)
    wgs = CRS.from_epsg(4326)
    blocked = None
    if nobuild_gdf is not None and len(nobuild_gdf):
        nb = nobuild_gdf.set_crs(4326) if nobuild_gdf.crs is None else nobuild_gdf.to_crs(4326)
        blocked = unary_union([_to_crs(g, wgs, utm) for g in nb.geometry]).buffer(NOBUILD_GAP_M)
    taken: list[Polygon] = []
    rows, geoms = [], []
    for i, pin in enumerate(valid, start=1):
        brush = BRUSHES[pin["brush"]]
        if brush.kind == "no_build":
            continue
        fp = _clip_to_site(_footprint(pin, utm), site_m)
        if fp is None:
            warnings.append(f"{brush.label} pin {i} is too close to (or outside) the site boundary and was skipped.")
            continue
        if blocked is not None and fp.intersects(blocked):
            warnings.append(f"{brush.label} pin {i} is inside a no-build zone and was skipped.")
            continue
        if any(fp.distance(t) < PIN_GAP_M for t in taken):
            warnings.append(f"{brush.label} pin {i} overlaps another placed structure and was skipped.")
            continue
        taken.append(fp)
        rows.append({
            "pin_id": len(rows), "brush": brush.label, "land_use": brush.land_use,
            "facility_type": brush.facility_type,
            "facility_name": f"{brush.label} (placed)" if brush.kind != "park" else "Park pocket (placed)",
            "floors": brush.floors, "locked": True,
        })
        geoms.append(_to_crs(fp, utm, wgs))
    if not rows:
        return LockedResult(empty_locked(), warnings)
    return LockedResult(gpd.GeoDataFrame(rows, columns=LOCKED_COLUMNS[:-1], geometry=geoms, crs=4326), warnings)


def with_obstacles(nobuild_gdf: gpd.GeoDataFrame | None, locked_gdf: gpd.GeoDataFrame | None) -> gpd.GeoDataFrame | None:
    """No-build zones plus the locked footprints: what the road generator must keep clear of."""
    if locked_gdf is None or len(locked_gdf) == 0:
        return nobuild_gdf
    parts = [g.geometry.set_crs(4326) if g.crs is None else g.geometry.to_crs(4326)
             for g in (nobuild_gdf, locked_gdf) if g is not None and len(g)]
    if not parts:
        return nobuild_gdf
    return gpd.GeoDataFrame(geometry=[geom for part in parts for geom in part], crs=4326)


def merge_no_build(analysis: SiteAnalysis, zones: list[BaseGeometry]) -> SiteAnalysis:
    """Copy of ``analysis`` whose no-build list also holds ``zones`` (EPSG:4326), with areas recomputed."""
    polys = [p for z in zones for p in ([z] if isinstance(z, Polygon) else list(getattr(z, "geoms", []))) if not p.is_empty]
    if not polys:
        return analysis
    wgs, utm = CRS.from_epsg(4326), CRS.from_epsg(analysis.utm_epsg)
    no_build = list(analysis.no_build) + polys
    site_m = _to_crs(analysis.site, wgs, utm)
    blocked = unary_union([_to_crs(g, wgs, utm) for g in no_build]).intersection(site_m).area
    return replace(analysis, no_build=no_build, no_build_area_m2=blocked, net_area_m2=analysis.gross_area_m2 - blocked)


def pins_summary(pins) -> dict[str, int]:
    """Number of pins per brush (valid pins only), in brush order."""
    valid, _ = normalize_pins(pins)
    counts = {name: 0 for name in BRUSH_NAMES}
    for p in valid:
        counts[p["brush"]] += 1
    return {k: v for k, v in counts.items() if v}


def boundary_to_geojson(geometry: dict) -> dict:
    """A FeatureCollection holding one drawn polygon as the site, ready for ``load_and_analyze``."""
    return {
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "properties": {"type": "site", "name": "Drawn boundary"},
                      "geometry": geometry}],
    }


def split_drawings(drawings, brush: str, allow_pins: bool = True) -> tuple[dict | None, list[dict]]:
    """Sort the shapes returned by the map's draw tool into ``(boundary_polygon, new_pins)``.

    ``drawings`` is the ``all_drawings`` list of GeoJSON features. The last drawn polygon is the candidate
    site boundary (a GeoJSON geometry dict); every drawn marker becomes a pin carrying ``brush``.
    Malformed or unsupported shapes are ignored. With ``allow_pins=False`` markers are dropped.
    """
    polygon: dict | None = None
    pins: list[dict] = []
    for feature in drawings or []:
        geom = (feature or {}).get("geometry") if isinstance(feature, dict) else None
        if not isinstance(geom, dict):
            continue
        coords = geom.get("coordinates")
        if geom.get("type") == "Polygon" and isinstance(coords, list) and coords and isinstance(coords[0], list) and len(coords[0]) >= 4:
            polygon = {"type": "Polygon", "coordinates": coords}
        elif allow_pins and geom.get("type") == "Point" and isinstance(coords, (list, tuple)) and len(coords) >= 2:
            try:
                pins.append({"lon": float(coords[0]), "lat": float(coords[1]), "brush": brush})
            except (TypeError, ValueError):
                continue
    valid, _ = normalize_pins(pins)
    return polygon, valid
