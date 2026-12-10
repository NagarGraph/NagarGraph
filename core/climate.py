"""Seasonal / weather-condition indices (monsoon, summer, winter).

Every index here is a **conceptual planning heuristic**: a transparent formula
over the generated geometry, not a hydrological, thermal or solar simulation.
All areas and lengths are computed in the site's local UTM CRS; inputs are
EPSG:4326 GeoDataFrames.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import geopandas as gpd
import numpy as np
import shapely
from shapely.affinity import translate
from shapely.geometry import LineString, MultiPolygon, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from core.buildings import FLOOR_HEIGHT_M
from core.parcels import DEFAULT_HALF_WIDTHS_M, road_right_of_way
from core.roads import _as_wgs84, estimate_utm_crs

SEASONS = ("monsoon", "summer", "winter")
SEASON_LABELS = {
    "all": "All Seasons Overview",
    "monsoon": "Monsoon (Heavy Rain)",
    "summer": "Summer (Peak Heat)",
    "winter": "Winter (Solar & Wind)",
}
SEASON_TITLES = {
    "monsoon": "Monsoon: heavy rain and drainage",
    "summer": "Summer: peak heat and cooling",
    "winter": "Winter: solar access and open space",
}
HEADLINE = {
    "monsoon": "Flood resilience score",
    "summer": "Thermal comfort score",
    "winter": "Open-space exposure score",
}

CLIMATE_DISCLAIMER = (
    "Seasonal indices are conceptual planning heuristics. They are simple formulas over the "
    "generated layout, not hydrological, thermal or solar simulations, and must not be used "
    "for drainage design, comfort certification or regulatory submissions."
)

# Map tints (RGBA, alpha 0-255) laid over the basemap; subtle on purpose.
SEASON_TINTS = {
    "monsoon": [71, 85, 105, 56],  # cool slate
    "summer": [255, 196, 110, 40],  # warm daylight
    "winter": [186, 214, 245, 46],  # pale cool light
}

# Monsoon
IMPERVIOUS_WARN = 0.65  # runoff warning above this impervious ratio
WATER_BUFFER_M = 20.0  # built parcels must stay this far from no-build water zones
FLOOD_WEIGHTS = {"runoff": 0.6, "buffer": 0.4}
# Summer
TREE_STRIP_WIDTH_M = 3.0  # street-tree proxy: 1.5 m canopy strip each side of every road
GREEN_WARN = 0.18  # heat warning when green cooling coverage is below this share
GREEN_FULL = 0.30  # green score reaches 1 at this coverage
HEAT_ISLAND_GREEN_OFFSET = 0.5  # share of green coverage that offsets built-up heat
HEAT_ISLAND_WARN = 60.0
THERMAL_WEIGHTS = {"green": 0.6, "cool": 0.4}
# Winter
ASPECT_ZERO = 1.0  # exposure score is 0 at this height-to-spacing ratio
ASPECT_WARN = 0.5  # low-sunlight warning above this ratio (score below 50)

_BUILT_USES = ("residential", "commercial")


@dataclass(frozen=True)
class SeasonalResult:
    season: str
    title: str
    headline_label: str
    score: float  # 0-100 headline score for the season
    metrics: dict[str, float]
    warnings: list[str]
    notes: list[str]
    assumptions_dict: dict
    disclaimer: str = CLIMATE_DISCLAIMER


def assumptions_dict() -> dict:
    """Constants and formulas behind every seasonal index, marked as conceptual."""
    return {
        "status": "conceptual planning heuristics, not simulations",
        "monsoon": {
            "impervious_surface_ratio": "(road right-of-way area + building footprint area) / net site area",
            "road_half_widths_m": dict(DEFAULT_HALF_WIDTHS_M),
            "water_buffer_m": WATER_BUFFER_M,
            "water_buffer_safety": "100 x (1 - built parcels within the buffer / all parcels); all no_build zones are treated as water",
            "flood_resilience_score": f"100 x ({FLOOD_WEIGHTS['runoff']} x (1 - impervious ratio) + {FLOOD_WEIGHTS['buffer']} x buffer safety / 100)",
            "runoff_warning_above": IMPERVIOUS_WARN,
        },
        "summer": {
            "street_tree_strip_width_m": TREE_STRIP_WIDTH_M,
            "green_cooling_coverage": "(park parcel area + road length x tree strip width) / net site area",
            "heat_island_index": f"100 x clamp(impervious ratio - {HEAT_ISLAND_GREEN_OFFSET} x green coverage, 0, 1)",
            "thermal_comfort_score": f"100 x ({THERMAL_WEIGHTS['green']} x min(1, green coverage / {GREEN_FULL}) + {THERMAL_WEIGHTS['cool']} x (1 - heat island index / 100))",
            "heat_warning_below_green_share": GREEN_WARN,
            "heat_island_warning_above": HEAT_ISLAND_WARN,
        },
        "winter": {
            "floor_height_m": FLOOR_HEIGHT_M,
            "aspect_ratio": "average building height / road spacing",
            "open_space_exposure_score": f"100 x max(0, 1 - aspect ratio / {ASPECT_ZERO})",
            "low_sunlight_warning_above_aspect_ratio": ASPECT_WARN,
            "not_modelled": "wind, sun angle and shading by individual buildings",
        },
    }


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _union(gdf: gpd.GeoDataFrame | None, utm) -> BaseGeometry | None:
    wgs = _as_wgs84(gdf)
    if wgs is None:
        return None
    return unary_union(list(wgs.to_crs(utm).geometry))


@dataclass
class _Layout:
    """Metric-space quantities shared by all three seasons."""

    net_area: float
    road_area: float  # right-of-way inside the site
    road_length: float
    building_area: float
    impervious_area: float
    park_area: float
    parcels: list[tuple[str, BaseGeometry]]
    zone: BaseGeometry | None
    heights: list[float]


def _prepare(site_gdf, nobuild_gdf, roads_gdf, parcels_gdf, buildings_gdf, half_widths) -> _Layout:
    site_wgs = _as_wgs84(site_gdf)
    if site_wgs is None:
        raise ValueError("site_gdf is empty")
    utm = estimate_utm_crs(site_wgs)
    site_m = _union(site_wgs, utm)
    zone = _union(nobuild_gdf, utm)
    net = site_m.area - (site_m.intersection(zone).area if zone is not None else 0.0)

    row = None
    road_length = 0.0
    roads_wgs = _as_wgs84(roads_gdf)
    if roads_wgs is not None:
        roads_m = roads_wgs.to_crs(utm)
        widths = {**DEFAULT_HALF_WIDTHS_M, **(half_widths or {})}
        if "road_class" not in roads_m.columns:
            roads_m = roads_m.assign(road_class="secondary")
        row = road_right_of_way(roads_m, widths).intersection(site_m)
        road_length = float(roads_m.length.sum())

    buildings_m = None
    heights: list[float] = []
    buildings_wgs = _as_wgs84(buildings_gdf)
    if buildings_wgs is not None:
        bm = buildings_wgs.to_crs(utm)
        buildings_m = unary_union(list(bm.geometry))
        raised = list(bm["podium_m"].fillna(0.0)) if "podium_m" in bm.columns else [0.0] * len(bm)
        heights = [float(f) * FLOOR_HEIGHT_M + float(r) for f, r in zip(bm["floors"], raised)]  # podium raises the roof

    parts = [g for g in (row, buildings_m) if g is not None]
    impervious = unary_union(parts).area if parts else 0.0

    parcels: list[tuple[str, BaseGeometry]] = []
    park_area = 0.0
    parcels_wgs = _as_wgs84(parcels_gdf)
    if parcels_wgs is not None:
        for use, geom in zip(parcels_wgs["land_use"], parcels_wgs.to_crs(utm).geometry):
            parcels.append((use, geom))
            if use == "park":
                park_area += geom.area
    return _Layout(
        net_area=net,
        road_area=row.area if row is not None else 0.0,
        road_length=road_length,
        building_area=buildings_m.area if buildings_m is not None else 0.0,
        impervious_area=impervious,
        park_area=park_area,
        parcels=parcels,
        zone=zone,
        heights=heights,
    )


def _ratio(part: float, whole: float) -> float:
    return part / whole if whole > 0 else 0.0


def _monsoon(lay: _Layout) -> SeasonalResult:
    isr = _ratio(lay.impervious_area, lay.net_area)
    total = len(lay.parcels)
    notes: list[str] = []
    if lay.zone is None:
        unsafe = 0
        notes.append("No no-build zones in the site: water-buffer safety is 100% by definition.")
    else:
        unsafe = sum(1 for use, g in lay.parcels if use in _BUILT_USES and g.distance(lay.zone) < WATER_BUFFER_M)
    buffer_pct = 100.0 * (1 - unsafe / total) if total else 100.0
    score = 100.0 * (FLOOD_WEIGHTS["runoff"] * (1 - _clamp(isr)) + FLOOD_WEIGHTS["buffer"] * buffer_pct / 100.0)
    warnings: list[str] = []
    if isr > IMPERVIOUS_WARN:
        warnings.append(
            f"Runoff warning: impervious surfaces (roads and buildings) cover {100 * isr:.2f}% of the net site "
            f"area, above the {100 * IMPERVIOUS_WARN:.0f}% limit. Heavy rain is likely to overload drainage; "
            "add permeable paving, bioswales or more open space."
        )
    if unsafe:
        warnings.append(
            f"Water-buffer warning: {unsafe} built parcel(s) sit within {WATER_BUFFER_M:g} m of a no-build "
            f"water zone ({buffer_pct:.2f}% of parcels keep the buffer). Keep a green buffer along the water edge."
        )
    if lay.net_area <= 0:
        warnings.append("No developable area: monsoon indices cannot be meaningful for this site.")
    return SeasonalResult(
        season="monsoon",
        title=SEASON_TITLES["monsoon"],
        headline_label=HEADLINE["monsoon"],
        score=_clamp(score, 0, 100),
        metrics={
            "impervious_ratio_pct": 100.0 * isr,
            "impervious_area_m2": lay.impervious_area,
            "water_buffer_safety_pct": buffer_pct,
            "built_parcels_in_buffer": float(unsafe),
            "flood_resilience_score": _clamp(score, 0, 100),
        },
        warnings=warnings,
        notes=notes,
        assumptions_dict=assumptions_dict(),
    )


def _summer(lay: _Layout) -> SeasonalResult:
    isr = _ratio(lay.impervious_area, lay.net_area)
    tree_area = lay.road_length * TREE_STRIP_WIDTH_M
    green = _clamp(_ratio(lay.park_area + tree_area, lay.net_area))
    heat_index = 100.0 * _clamp(isr - HEAT_ISLAND_GREEN_OFFSET * green)
    score = 100.0 * (
        THERMAL_WEIGHTS["green"] * min(1.0, green / GREEN_FULL) + THERMAL_WEIGHTS["cool"] * (1 - heat_index / 100.0)
    )
    warnings: list[str] = []
    if green < GREEN_WARN:
        warnings.append(
            f"Heat warning: green cooling coverage (parks plus street-tree corridors) is {100 * green:.2f}% of the "
            f"net site area, below {100 * GREEN_WARN:.0f}%. Add parks or tree-lined streets to reduce peak heat."
        )
    if heat_index > HEAT_ISLAND_WARN:
        warnings.append(
            f"Heat-island warning: the built-up heat island index is {heat_index:.2f}, above {HEAT_ISLAND_WARN:g}. "
            "Roads and buildings dominate the site with little green offset."
        )
    if lay.net_area <= 0:
        warnings.append("No developable area: summer indices cannot be meaningful for this site.")
    return SeasonalResult(
        season="summer",
        title=SEASON_TITLES["summer"],
        headline_label=HEADLINE["summer"],
        score=_clamp(score, 0, 100),
        metrics={
            "green_cooling_coverage_pct": 100.0 * green,
            "park_area_m2": lay.park_area,
            "street_tree_area_m2": tree_area,
            "heat_island_index": heat_index,
            "thermal_comfort_score": _clamp(score, 0, 100),
        },
        warnings=warnings,
        notes=[],
        assumptions_dict=assumptions_dict(),
    )


def _winter(lay: _Layout, road_spacing_m: float | None) -> SeasonalResult:
    notes: list[str] = []
    avg_height = sum(lay.heights) / len(lay.heights) if lay.heights else 0.0
    if road_spacing_m is not None and road_spacing_m > 0:
        spacing = float(road_spacing_m)
    elif lay.road_length > 0 and lay.net_area > 0:
        spacing = 2.0 * lay.net_area / lay.road_length  # a square grid has road length ~ 2 x area / spacing
        notes.append(f"Road spacing was not given; estimated as {spacing:.1f} m from road length and site area.")
    else:
        spacing = 0.0
        notes.append("No road spacing available: aspect ratio is taken as 0.")
    if not lay.heights:
        notes.append("No buildings: nothing shades the streets, so exposure is 100.")
    aspect = avg_height / spacing if spacing > 0 else 0.0
    score = 100.0 * max(0.0, 1.0 - aspect / ASPECT_ZERO)
    warnings: list[str] = []
    if aspect > ASPECT_WARN:
        warnings.append(
            f"Low-sunlight warning: buildings average {avg_height:.1f} m high on streets about {spacing:.0f} m apart "
            f"(aspect ratio {aspect:.2f}, above {ASPECT_WARN:g}). Winter sun will struggle to reach the streets; "
            "widen the spacing or lower the buildings."
        )
    return SeasonalResult(
        season="winter",
        title=SEASON_TITLES["winter"],
        headline_label=HEADLINE["winter"],
        score=_clamp(score, 0, 100),
        metrics={
            "avg_building_height_m": avg_height,
            "road_spacing_m": spacing,
            "aspect_ratio": aspect,
            "open_space_exposure_score": _clamp(score, 0, 100),
        },
        warnings=warnings,
        notes=notes,
        assumptions_dict=assumptions_dict(),
    )


def evaluate_all_seasons(
    site_gdf: gpd.GeoDataFrame,
    nobuild_gdf: gpd.GeoDataFrame | None,
    roads_gdf: gpd.GeoDataFrame | None,
    parcels_gdf: gpd.GeoDataFrame | None,
    buildings_gdf: gpd.GeoDataFrame | None,
    road_spacing_m: float | None = None,
    road_half_widths: dict[str, float] | None = None,
) -> dict[str, SeasonalResult]:
    """Monsoon, summer and winter results, sharing one pass over the geometry."""
    lay = _prepare(site_gdf, nobuild_gdf, roads_gdf, parcels_gdf, buildings_gdf, road_half_widths)
    return {"monsoon": _monsoon(lay), "summer": _summer(lay), "winter": _winter(lay, road_spacing_m)}


def evaluate_seasonal_performance(
    site_gdf: gpd.GeoDataFrame,
    nobuild_gdf: gpd.GeoDataFrame | None,
    roads_gdf: gpd.GeoDataFrame | None,
    parcels_gdf: gpd.GeoDataFrame | None,
    buildings_gdf: gpd.GeoDataFrame | None,
    season: str = "monsoon",
    road_spacing_m: float | None = None,
    road_half_widths: dict[str, float] | None = None,
) -> SeasonalResult:
    """Conceptual seasonal indices for one season.

    ``road_spacing_m`` is used by the winter aspect ratio; when omitted it is
    estimated from road length and net area. Every result carries an
    ``assumptions_dict`` marking the indices as conceptual heuristics.
    """
    if season not in SEASONS:
        raise ValueError(f"Unknown season {season!r}; choose from {SEASONS}")
    lay = _prepare(site_gdf, nobuild_gdf, roads_gdf, parcels_gdf, buildings_gdf, road_half_widths)
    if season == "monsoon":
        return _monsoon(lay)
    if season == "summer":
        return _summer(lay)
    return _winter(lay, road_spacing_m)


def flatten_seasonal(results: dict[str, SeasonalResult]) -> dict[str, float]:
    """Flat, JSON-safe ``{season}_{metric}`` keys, identical for every scenario."""
    out: dict[str, float] = {}
    for season in SEASONS:
        for key, value in results[season].metrics.items():
            out[f"{season}_{key}"] = float(value)
        out[f"{season}_warning_count"] = float(len(results[season].warnings))
    out["seasonal_warning_count"] = float(sum(len(r.warnings) for r in results.values()))
    return out


# ---- Sun position and live weather overlays --------------------------------------------------------------
#
# Everything below is a conceptual visual aid built from the generated geometry. The sun position is a textbook
# solar-angle formula for one representative moment per season, the shadows are straight projections of building
# footprints (no terrain, no neighbouring-roof interception), and the flood and heat overlays are rankings of the
# layout, not hydrological or thermal simulations.

# Representative moment per season: (declination in the site's own hemisphere sense, solar hour angle in degrees, label).
# Hour angle is 15 degrees per hour from solar noon (negative = morning).
_SEASON_SUN = {
    "winter": ("winter", 52.5, "winter afternoon sun, about 15:30 solar time"),
    "summer": ("summer", 0.0, "summer solar noon"),
    "monsoon": ("monsoon", -30.0, "late-morning sun behind cloud, about 10:00 solar time"),
    "all": ("equinox", -30.0, "equinox mid-morning sun, about 10:00 solar time"),
}
_DECLINATION_DEG = {"winter": -23.44, "summer": 23.44, "monsoon": 15.0, "equinox": 0.0}
MIN_SUN_ALTITUDE_DEG = 6.0  # keeps shadow lengths finite when the sun is grazing the horizon


@dataclass(frozen=True)
class SunPosition:
    azimuth_deg: float  # compass bearing of the sun seen from the site (0 = north, 90 = east)
    altitude_deg: float  # angle above the horizon
    label: str

    @property
    def shadow_length_factor(self) -> float:
        """Shadow length as a multiple of the object's height (1 / tan(altitude))."""
        return 1.0 / math.tan(math.radians(self.altitude_deg))

    @property
    def shadow_bearing_deg(self) -> float:
        """Compass bearing in which shadows fall (opposite the sun)."""
        return (self.azimuth_deg + 180.0) % 360.0


def sun_position(season: str, latitude: float) -> SunPosition:
    """Conceptual sun position for ``season`` at ``latitude`` (degrees, north positive)."""
    key, hour_angle, label = _SEASON_SUN.get(season, _SEASON_SUN["all"])
    decl = _DECLINATION_DEG[key]
    if key in ("winter", "summer") and latitude < 0:  # seasons are mirrored in the southern hemisphere
        decl = -decl
    phi, delta, h = (math.radians(v) for v in (latitude, decl, hour_angle))
    up = math.sin(phi) * math.sin(delta) + math.cos(phi) * math.cos(delta) * math.cos(h)
    east = -math.cos(delta) * math.sin(h)
    north = math.sin(delta) * math.cos(phi) - math.cos(delta) * math.sin(phi) * math.cos(h)
    altitude = max(MIN_SUN_ALTITUDE_DEG, math.degrees(math.asin(max(-1.0, min(1.0, up)))))
    return SunPosition(azimuth_deg=round(math.degrees(math.atan2(east, north)) % 360.0, 2),
                       altitude_deg=round(altitude, 2), label=label)


# RGBA colours shared by the 2D and 3D overlays
OVERLAY_COLORS = {
    "flood": [37, 99, 235, 135],  # translucent blue ponding
    "flood_deep": [29, 78, 216, 175],
    "heat_hot": [239, 68, 68, 150],  # asphalt heat zones
    "heat_warm": [251, 146, 60, 120],
    "heat_cool": [20, 184, 166, 130],  # green park microclimates
    "shadow": [15, 23, 42, 95],  # long winter shadows
    "canyon": [56, 189, 248, 235],  # shaded street canyons
    "sun_vector": [250, 204, 21, 255],
}
OVERLAY_LEGEND = {
    "monsoon": [("Flood ponding (lowest-lying parcels, conceptual)", "flood")],
    "summer": [("Hot asphalt zone", "heat_hot"), ("Warm", "heat_warm"), ("Cool green microclimate", "heat_cool")],
    "winter": [("Long solar shadow", "shadow"), ("Shaded street canyon", "canyon"), ("Sun ray (roof to shadow tip)", "sun_vector")],
}

# Monsoon ponding
PONDING_SHARE_OF_IMPERVIOUS = 0.4  # share of non-park parcels that pond = 0.4 x impervious ratio...
PONDING_SHARE_MIN, PONDING_SHARE_MAX = 0.05, 0.30  # ...kept between 5% and 30%
PONDING_LOW_WEIGHT = 0.7  # weight of "low-lying" (near water / site outlet) versus paved share
PONDING_OUTLET_RANGE_M = 150.0
PONDING_STREET_MARGIN_M = 3.0  # the ponded area also covers the street edge next to the parcel
# Summer heat
HEAT_CELL_M = 40.0
HEAT_MAX_CELLS = 1600
HEAT_HOT_INDEX = 55.0  # local heat index (0-100) at or above which a cell is "hot"
HEAT_HOT_ASPHALT_PCT = 40.0  # ...or when this much of the cell is road surface
HEAT_WARM_INDEX = 35.0
HEAT_COOL_GREEN_PCT = 40.0  # cell is a cool microclimate at this much park cover
# Winter shadows
CANYON_SHADE_MIN = 0.6  # share of a street's right-of-way in shadow to call it a shaded canyon
MAX_SHADOW_VECTORS = 80


def _utm_of(site_gdf):
    site_wgs = _as_wgs84(site_gdf)
    if site_wgs is None:
        raise ValueError("site_gdf is empty")
    return site_wgs, estimate_utm_crs(site_wgs)


def _empty_overlay(columns: list[str]) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame({c: [] for c in columns}, geometry=[], crs=4326)


def _polys(geom: BaseGeometry) -> list[Polygon]:
    if geom is None or geom.is_empty:
        return []
    return [g for g in (geom.geoms if hasattr(geom, "geoms") else [geom]) if isinstance(g, Polygon) and not g.is_empty]


def flood_ponding_zones(
    site_gdf, nobuild_gdf, roads_gdf, parcels_gdf, buildings_gdf, road_half_widths: dict[str, float] | None = None
) -> gpd.GeoDataFrame:
    """Parcels most likely to collect runoff in heavy rain (EPSG:4326 polygons; conceptual ranking).

    Without elevation data, "lowest-lying" is approximated: a parcel scores higher the nearer it is to the water
    (no-build zones) that drains the site, or to the site boundary when there is no water, and the more of it is
    paved. The top share of non-park parcels, ``0.4 x impervious ratio`` clamped to 5-30%, is returned, so a more
    permeable layout shows less ponding. Columns: ``parcel_id``, ``rank``, ``score``, ``depth_cm`` (a conceptual
    5-30 cm figure scaled by score) and ``geometry``.
    """
    cols = ["parcel_id", "rank", "score", "depth_cm"]
    if parcels_gdf is None or len(parcels_gdf) == 0:
        return _empty_overlay(cols)
    site_wgs, utm = _utm_of(site_gdf)
    lay = _prepare(site_gdf, nobuild_gdf, roads_gdf, parcels_gdf, buildings_gdf, road_half_widths)
    site_m = _union(site_wgs, utm)
    parcels = _as_wgs84(parcels_gdf).to_crs(utm)
    parcels = parcels[parcels["land_use"] != "park"]
    if len(parcels) == 0:
        return _empty_overlay(cols)
    outlet = lay.zone if lay.zone is not None and not lay.zone.is_empty else site_m.boundary
    footprints = None
    buildings_wgs = _as_wgs84(buildings_gdf)
    if buildings_wgs is not None and len(buildings_wgs):
        footprints = shapely.STRtree(list(buildings_wgs.to_crs(utm).geometry))
    rows = []
    for _, p in parcels.sort_values("parcel_id").iterrows():
        geom = p.geometry
        low = 1.0 - _clamp(geom.distance(outlet) / PONDING_OUTLET_RANGE_M)
        paved = 0.0
        if footprints is not None and geom.area > 0:
            hit = footprints.geometries.take(footprints.query(geom, predicate="intersects"))
            paved = _clamp(2.0 * sum(g.intersection(geom).area for g in hit) / geom.area)
        rows.append((int(p["parcel_id"]), PONDING_LOW_WEIGHT * low + (1 - PONDING_LOW_WEIGHT) * paved, geom))
    isr = _ratio(lay.impervious_area, lay.net_area)
    share = _clamp(PONDING_SHARE_OF_IMPERVIOUS * isr, PONDING_SHARE_MIN, PONDING_SHARE_MAX)
    count = max(1, int(round(share * len(rows))))
    rows.sort(key=lambda r: (-r[1], r[0]))
    top = rows[:count]
    top_score = top[0][1] or 1.0
    out_rows, geoms = [], []
    for rank, (pid, score, geom) in enumerate(top, start=1):
        patch = geom.buffer(PONDING_STREET_MARGIN_M).intersection(site_m)
        if lay.zone is not None:
            patch = patch.difference(lay.zone)
        for part in _polys(patch):
            out_rows.append({"parcel_id": pid, "rank": rank, "score": round(score, 4),
                             "depth_cm": round(5.0 + 25.0 * _clamp(score / top_score), 1)})
            geoms.append(part)
    if not out_rows:
        return _empty_overlay(cols)
    return gpd.GeoDataFrame(out_rows, columns=cols, geometry=geoms, crs=utm).to_crs(4326)


def _cell_coverage(cells: np.ndarray, geoms: list[BaseGeometry]) -> np.ndarray:
    """Area of ``geoms`` inside each cell (m2), via a spatial index."""
    cov = np.zeros(len(cells))
    if not geoms:
        return cov
    tree = shapely.STRtree(geoms)
    ci, gi = tree.query(cells, predicate="intersects")
    if len(ci):
        areas = shapely.area(shapely.intersection(cells[ci], np.asarray(geoms, dtype=object)[gi]))
        np.add.at(cov, ci, areas)
    return cov


def heat_island_zones(
    site_gdf, nobuild_gdf, roads_gdf, parcels_gdf, buildings_gdf, road_half_widths: dict[str, float] | None = None
) -> gpd.GeoDataFrame:
    """Local heat map over the site: hot asphalt zones against cool park microclimates (EPSG:4326 cells).

    The site is cut into square cells (40 m, larger for very big sites). In each, the local heat index uses the
    same formula as the site-wide one: ``100 x clamp(paved share - 0.5 x green share, 0, 1)``, with paved = road
    surface + building footprints and green = parks. A cell is ``hot`` at index 55+ or 40%+ road surface, ``warm``
    from 35, ``cool`` at 40%+ park cover; neutral cells are left out. Columns: ``zone``, ``heat_index``,
    ``asphalt_pct``, ``green_pct``, ``geometry``.
    """
    cols = ["zone", "heat_index", "asphalt_pct", "green_pct"]
    site_wgs, utm = _utm_of(site_gdf)
    site_m = _union(site_wgs, utm)
    zone = _union(nobuild_gdf, utm)
    minx, miny, maxx, maxy = site_m.bounds
    size = max(HEAT_CELL_M, math.sqrt(max(site_m.area, 1.0) / HEAT_MAX_CELLS))
    xs = np.arange(minx, maxx, size)
    ys = np.arange(miny, maxy, size)
    cells = np.array([box(x, y, x + size, y + size) for x in xs for y in ys], dtype=object)
    cells = shapely.intersection(cells, site_m)
    keep = ~shapely.is_empty(cells)
    cells = cells[keep]
    if len(cells) == 0:
        return _empty_overlay(cols)
    areas = shapely.area(cells)
    roads_wgs = _as_wgs84(roads_gdf)
    widths = {**DEFAULT_HALF_WIDTHS_M, **(road_half_widths or {})}
    road_geoms: list[BaseGeometry] = []
    if roads_wgs is not None and len(roads_wgs):
        rm = roads_wgs.to_crs(utm)
        classes = list(rm["road_class"]) if "road_class" in rm.columns else ["secondary"] * len(rm)
        road_geoms = [g.buffer(widths.get(c, widths["secondary"]), cap_style="flat") for g, c in zip(rm.geometry, classes)]
    buildings_wgs = _as_wgs84(buildings_gdf)
    building_geoms = list(buildings_wgs.to_crs(utm).geometry) if buildings_wgs is not None else []
    parcels_wgs = _as_wgs84(parcels_gdf)
    park_geoms = []
    if parcels_wgs is not None and len(parcels_wgs):
        pm = parcels_wgs.to_crs(utm)
        park_geoms = list(pm.loc[pm["land_use"] == "park"].geometry)
    road_cov = np.minimum(_cell_coverage(cells, road_geoms), areas)
    built_cov = _cell_coverage(cells, building_geoms)
    green_cov = _cell_coverage(cells, park_geoms)
    water_cov = _cell_coverage(cells, [zone]) if zone is not None else np.zeros(len(cells))
    rows, geoms = [], []
    for k in range(len(cells)):
        a = areas[k]
        if a < 0.2 * size * size or water_cov[k] > 0.5 * a:
            continue
        asphalt = _clamp(road_cov[k] / a)
        paved = _clamp((road_cov[k] + built_cov[k]) / a)
        green = _clamp(green_cov[k] / a)
        index = 100.0 * _clamp(paved - HEAT_ISLAND_GREEN_OFFSET * green)
        if green * 100 >= HEAT_COOL_GREEN_PCT:
            label = "cool"
        elif index >= HEAT_HOT_INDEX or asphalt * 100 >= HEAT_HOT_ASPHALT_PCT:
            label = "hot"
        elif index >= HEAT_WARM_INDEX:
            label = "warm"
        else:
            continue
        for part in _polys(cells[k] if zone is None else cells[k].difference(zone)):
            rows.append({"zone": label, "heat_index": round(index, 1), "asphalt_pct": round(100 * asphalt, 1),
                         "green_pct": round(100 * green, 1)})
            geoms.append(part)
    if not rows:
        return _empty_overlay(cols)
    return gpd.GeoDataFrame(rows, columns=cols, geometry=geoms, crs=utm).to_crs(4326)


@dataclass
class WinterShadows:
    sun: SunPosition
    shadows: gpd.GeoDataFrame  # building shadows (polygons)
    canyons: gpd.GeoDataFrame  # street segments mostly in shadow (lines)
    vectors: gpd.GeoDataFrame  # roof-centre to shadow-tip lines for the tallest buildings


def winter_shadows(site_gdf, roads_gdf, buildings_gdf, sun: SunPosition | None = None,
                   road_half_widths: dict[str, float] | None = None) -> WinterShadows:
    """Low-angle solar shadows, shaded street canyons and shadow vectors (EPSG:4326).

    Each building's shadow is the convex hull of its footprint and the footprint moved by
    ``height x shadow_length_factor`` away from the sun. A street segment is a *shaded canyon* when at least
    60% of its right-of-way lies in shadow. Vectors run from the roof centre to the shadow tip for the tallest
    buildings. ``sun`` defaults to the winter sun at the site's latitude.
    """
    site_wgs, utm = _utm_of(site_gdf)
    if sun is None:
        sun = sun_position("winter", site_wgs.geometry.union_all().centroid.y)
    empty_poly = _empty_overlay(["building_id", "height_m", "shadow_len_m"])
    empty_lines = _empty_overlay(["shade_pct", "road_class"])
    empty_vec = _empty_overlay(["building_id", "height_m", "shadow_len_m"])
    buildings_wgs = _as_wgs84(buildings_gdf)
    if buildings_wgs is None or len(buildings_wgs) == 0:
        return WinterShadows(sun, empty_poly, empty_lines, empty_vec)
    bm = buildings_wgs.to_crs(utm)
    base = np.array(list(bm["podium_m"])) if "podium_m" in bm.columns else np.zeros(len(bm))
    bearing = math.radians(sun.shadow_bearing_deg)
    ux, uy = math.sin(bearing), math.cos(bearing)
    rows, geoms, vec_rows, vec_geoms = [], [], [], []
    for k, (b, geom) in enumerate(zip(bm.itertuples(index=False), bm.geometry)):
        height = float(b.floors) * FLOOR_HEIGHT_M + float(np.nan_to_num(base[k]))
        length = height * sun.shadow_length_factor
        moved = translate(geom, ux * length, uy * length)
        hull = unary_union([geom, moved]).convex_hull
        rows.append({"building_id": int(b.building_id), "height_m": round(height, 2), "shadow_len_m": round(length, 2)})
        geoms.append(hull)
        c = geom.centroid
        vec_rows.append(rows[-1])
        vec_geoms.append(LineString([(c.x, c.y), (c.x + ux * length, c.y + uy * length)]))
    shadows = gpd.GeoDataFrame(rows, geometry=geoms, crs=utm)
    tall = sorted(range(len(vec_rows)), key=lambda i: (-vec_rows[i]["height_m"], vec_rows[i]["building_id"]))[:MAX_SHADOW_VECTORS]
    vectors = gpd.GeoDataFrame([vec_rows[i] for i in tall], geometry=[vec_geoms[i] for i in tall], crs=utm)
    canyon_rows, canyon_geoms = [], []
    roads_wgs = _as_wgs84(roads_gdf)
    if roads_wgs is not None and len(roads_wgs):
        shade = unary_union(geoms)
        widths = {**DEFAULT_HALF_WIDTHS_M, **(road_half_widths or {})}
        rm = roads_wgs.to_crs(utm)
        classes = list(rm["road_class"]) if "road_class" in rm.columns else ["secondary"] * len(rm)
        for line, cls in zip(rm.geometry, classes):
            row = line.buffer(widths.get(cls, widths["secondary"]), cap_style="flat")
            if row.area <= 0:
                continue
            frac = row.intersection(shade).area / row.area
            if frac >= CANYON_SHADE_MIN:
                canyon_rows.append({"shade_pct": round(100 * frac, 1), "road_class": cls})
                canyon_geoms.append(line)
    canyons = (gpd.GeoDataFrame(canyon_rows, geometry=canyon_geoms, crs=utm).to_crs(4326)
               if canyon_rows else empty_lines)
    return WinterShadows(sun, shadows.to_crs(4326), canyons, vectors.to_crs(4326))


@dataclass
class WeatherOverlay:
    """Everything a map needs to draw one season's live weather visuals."""

    season: str
    sun: SunPosition
    layers: dict[str, gpd.GeoDataFrame]  # keys: flood | heat | shadows, canyons, vectors
    summary: str
    legend: list[tuple[str, list[int]]]


def weather_overlay(
    season: str, site_gdf, nobuild_gdf, roads_gdf, parcels_gdf, buildings_gdf,
    road_half_widths: dict[str, float] | None = None,
) -> WeatherOverlay | None:
    """Overlay geometry for ``monsoon``, ``summer`` or ``winter``; ``None`` for ``all``."""
    if season == "all":
        return None
    if season not in SEASONS:
        raise ValueError(f"Unknown season {season!r}; choose 'all' or one of {SEASONS}")
    site_wgs, _ = _utm_of(site_gdf)
    lat = float(site_wgs.geometry.union_all().centroid.y)
    sun = sun_position(season, lat)
    legend = [(label, OVERLAY_COLORS[key]) for label, key in OVERLAY_LEGEND[season]]
    if season == "monsoon":
        flood = flood_ponding_zones(site_gdf, nobuild_gdf, roads_gdf, parcels_gdf, buildings_gdf, road_half_widths)
        n = int(flood["parcel_id"].nunique()) if len(flood) else 0
        return WeatherOverlay(season, sun, {"flood": flood},
                              f"{n} low-lying parcel(s) pond in heavy rain (conceptual ranking, no terrain model).", legend)
    if season == "summer":
        heat = heat_island_zones(site_gdf, nobuild_gdf, roads_gdf, parcels_gdf, buildings_gdf, road_half_widths)
        hot = int((heat["zone"] == "hot").sum()) if len(heat) else 0
        cool = int((heat["zone"] == "cool").sum()) if len(heat) else 0
        return WeatherOverlay(season, sun, {"heat": heat},
                              f"{hot} hot asphalt cell(s) against {cool} cool green cell(s) (conceptual heat map).", legend)
    ws = winter_shadows(site_gdf, roads_gdf, buildings_gdf, sun, road_half_widths)
    return WeatherOverlay(
        season, sun, {"shadows": ws.shadows, "canyons": ws.canyons, "vectors": ws.vectors},
        f"Sun {sun.altitude_deg:.0f} degrees above the horizon from bearing {sun.azimuth_deg:.0f}: shadows reach "
        f"{sun.shadow_length_factor:.1f} x building height; {len(ws.canyons)} street segment(s) are shaded canyons.",
        legend,
    )
