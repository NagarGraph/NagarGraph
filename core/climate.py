"""Seasonal / weather-condition indices (monsoon, summer, winter).

Every index here is a **conceptual planning heuristic**: a transparent formula
over the generated geometry, not a hydrological, thermal or solar simulation.
All areas and lengths are computed in the site's local UTM CRS; inputs are
EPSG:4326 GeoDataFrames.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import geopandas as gpd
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
        heights = [float(f) * FLOOR_HEIGHT_M for f in bm["floors"]]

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
