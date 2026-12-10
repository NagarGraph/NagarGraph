"""Transparent evaluation metrics and warnings for a generated scenario.

All areas and lengths are computed in the site's local metric UTM CRS; inputs
are EPSG:4326 GeoDataFrames.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import geopandas as gpd
import networkx as nx
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from core.buildings import BuildingAssumptions, CapacityEstimate
from core.parcels import (
    DEFAULT_HALF_WIDTHS_M,
    FACILITY_LABELS,
    FACILITY_TYPES,
    LAND_USES,
    civic_summary,
    road_right_of_way,
)
from core.roads import _as_wgs84, estimate_utm_crs

DEVIATION_WARN_PP = 5.0  # warn when a land-use share is further than this from target
VIOLATION_TOL_M2 = 0.01  # overlaps below this are projection round-off, not violations
POPULATION_TOL_PCT = 5.0  # warn when capacity is more than this far below target
_SNAP_DECIMALS = 3


@dataclass(frozen=True)
class LandUseDeviation:
    land_use: str
    area_m2: float
    actual_pct: float
    target_pct: float
    deviation_pp: float  # absolute percentage-point deviation


@dataclass(frozen=True)
class ConstraintReport:
    by_layer: dict[str, float]  # overlap with no-build zones, m²
    total_m2: float


@dataclass(frozen=True)
class ConnectivityMetrics:
    components: int
    nodes: int
    edges: int
    intersection_nodes: int  # nodes where three or more segments meet
    avg_degree: float
    dead_end_ratio: float  # degree-1 nodes / all nodes
    degree_histogram: dict[int, int]
    road_length_m: float


@dataclass(frozen=True)
class PopulationComparison:
    estimated: int
    target: int
    delta: int  # estimated - target
    delta_pct: float  # delta as % of target


@dataclass
class ScenarioMetrics:
    landuse: list[LandUseDeviation]
    constraints: ConstraintReport
    connectivity: ConnectivityMetrics
    population: PopulationComparison
    net_developable_area_m2: float
    max_feasible_population: int
    warnings: list[str] = field(default_factory=list)


def _metric(gdf: gpd.GeoDataFrame | None, utm) -> gpd.GeoDataFrame | None:
    wgs = _as_wgs84(gdf)
    return None if wgs is None else wgs.to_crs(utm)


def _union(gdf: gpd.GeoDataFrame | None) -> BaseGeometry | None:
    if gdf is None or len(gdf) == 0:
        return None
    return unary_union(list(gdf.geometry))


def compute_landuse_deviation(
    parcels_gdf: gpd.GeoDataFrame,
    residential_pct: float,
    commercial_pct: float,
    park_pct: float,
    utm=None,
) -> list[LandUseDeviation]:
    """Actual vs target share of parcel area per land use.

    Targets are the three percentages normalised to sum to 100, matching how
    parcels are allocated.
    """
    targets = {"residential": residential_pct, "commercial": commercial_pct, "park": park_pct}
    total_target = sum(targets.values())
    if total_target <= 0:
        raise ValueError("Target percentages must not all be zero")
    pm = _metric(parcels_gdf, utm or estimate_utm_crs(parcels_gdf))
    areas = {u: 0.0 for u in LAND_USES}
    if pm is not None:
        for use, geom in zip(pm["land_use"], pm.geometry):
            if use in areas:  # civic parcels are a fixed overlay and stay out of the share targets
                areas[use] += geom.area
    total = sum(areas.values())
    out = []
    for use in LAND_USES:
        actual = 100.0 * areas[use] / total if total else 0.0
        target = 100.0 * targets[use] / total_target
        out.append(LandUseDeviation(use, areas[use], actual, target, abs(actual - target)))
    return out


def compute_constraint_violation(
    nobuild_gdf: gpd.GeoDataFrame | None,
    roads_gdf: gpd.GeoDataFrame | None,
    parcels_gdf: gpd.GeoDataFrame | None,
    buildings_gdf: gpd.GeoDataFrame | None,
    utm,
    road_half_widths: dict[str, float] | None = None,
) -> ConstraintReport:
    """Area (m²) of roads (with right-of-way), parcels and buildings inside no-build zones."""
    zone = _union(_metric(nobuild_gdf, utm))
    layers = {"roads": 0.0, "parcels": 0.0, "buildings": 0.0}
    if zone is not None:
        roads_m = _metric(roads_gdf, utm)
        if roads_m is not None:
            widths = {**DEFAULT_HALF_WIDTHS_M, **(road_half_widths or {})}
            layers["roads"] = road_right_of_way(roads_m, widths).intersection(zone).area
        for name, gdf in (("parcels", parcels_gdf), ("buildings", buildings_gdf)):
            geom = _union(_metric(gdf, utm))
            if geom is not None:
                layers[name] = geom.intersection(zone).area
    return ConstraintReport(by_layer=layers, total_m2=sum(layers.values()))


def compute_road_connectivity(roads_gdf: gpd.GeoDataFrame | None, utm=None) -> ConnectivityMetrics:
    """Graph metrics from road segment endpoints (segments are noded at junctions)."""
    graph = nx.Graph()
    length = 0.0
    if roads_gdf is not None and len(roads_gdf):
        rm = _metric(roads_gdf, utm or estimate_utm_crs(roads_gdf))
        for geom in rm.geometry:
            coords = list(geom.coords)
            a = tuple(round(v, _SNAP_DECIMALS) for v in coords[0])
            b = tuple(round(v, _SNAP_DECIMALS) for v in coords[-1])
            graph.add_edge(a, b)
            length += geom.length
    n = graph.number_of_nodes()
    degrees = [d for _, d in graph.degree()]
    return ConnectivityMetrics(
        components=nx.number_connected_components(graph) if n else 0,
        nodes=n,
        edges=graph.number_of_edges(),
        intersection_nodes=sum(1 for d in degrees if d >= 3),
        avg_degree=sum(degrees) / n if n else 0.0,
        dead_end_ratio=sum(1 for d in degrees if d == 1) / n if n else 0.0,
        degree_histogram=dict(sorted(Counter(degrees).items())),
        road_length_m=length,
    )


def floor_area_ratio(buildings_gdf: gpd.GeoDataFrame | None, net_developable_area_m2: float) -> float:
    """Net FSI / FAR: total gross floor area of every building (civic included) / net developable area."""
    if buildings_gdf is None or len(buildings_gdf) == 0 or net_developable_area_m2 <= 0:
        return 0.0
    return float(buildings_gdf["floor_area_m2"].sum()) / float(net_developable_area_m2)


def compare_population(estimated: int, target: int) -> PopulationComparison:
    if target <= 0:
        raise ValueError("target population must be positive")
    delta = int(estimated) - int(target)
    return PopulationComparison(int(estimated), int(target), delta, 100.0 * delta / target)


def max_feasible_population(net_area_m2: float, a: BuildingAssumptions) -> int:
    """Upper bound: the whole net developable area built residential at full coverage."""
    floor_area = net_area_m2 * a.max_coverage * a.residential_floors
    return int(floor_area * a.efficiency / a.net_area_per_household_m2 * a.household_size)


def evaluate_scenario(
    site_gdf: gpd.GeoDataFrame,
    nobuild_gdf: gpd.GeoDataFrame | None,
    roads_gdf: gpd.GeoDataFrame,
    parcels_gdf: gpd.GeoDataFrame,
    buildings_gdf: gpd.GeoDataFrame,
    targets_pct: dict[str, float],
    target_population: int,
    capacity: CapacityEstimate,
    assumptions: BuildingAssumptions,
    road_half_widths: dict[str, float] | None = None,
    civic_counts: dict[str, int] | None = None,
) -> ScenarioMetrics:
    """Compute all evaluation metrics and the human-readable warnings."""
    utm = estimate_utm_crs(site_gdf)
    site_m = _union(_metric(site_gdf, utm))
    zone_m = _union(_metric(nobuild_gdf, utm))
    net_area = site_m.area - (site_m.intersection(zone_m).area if zone_m is not None else 0.0)

    landuse = compute_landuse_deviation(
        parcels_gdf, targets_pct["residential"], targets_pct["commercial"], targets_pct["park"], utm
    )
    constraints = compute_constraint_violation(
        nobuild_gdf, roads_gdf, parcels_gdf, buildings_gdf, utm, road_half_widths
    )
    connectivity = compute_road_connectivity(roads_gdf, utm)
    population = compare_population(capacity.population, target_population)
    bound = max_feasible_population(net_area, assumptions)

    warnings: list[str] = []
    for layer, area in constraints.by_layer.items():
        if area > VIOLATION_TOL_M2:
            warnings.append(
                f"Constraint violation: {area:,.2f} m² of {layer} overlaps no-build zones."
            )
    if connectivity.components == 0:
        warnings.append("No roads were generated, so the site has no road network.")
    elif connectivity.components > 1:
        warnings.append(
            f"Road network is split into {connectivity.components} disconnected islands "
            "(ideal is 1). Try a different spacing, angle or pattern."
        )
    for d in landuse:
        if round(d.deviation_pp, 2) > DEVIATION_WARN_PP:
            warnings.append(
                f"{d.land_use.capitalize()} share is {d.deviation_pp:.2f} percentage points "
                f"off target (actual {d.actual_pct:.2f}% vs target {d.target_pct:.2f}%)."
            )
    civic = civic_summary(parcels_gdf, target_population, civic_counts)
    for t in FACILITY_TYPES:
        if civic["present"][t] < civic["required"][t]:
            warnings.append(
                f"Civic shortfall: {civic['present'][t]} of {civic['required'][t]} required "
                f"{FACILITY_LABELS[t]} facilities fit on the available parcels."
            )
    if target_population > bound:
        warnings.append(
            f"Target population {target_population:,} is infeasible: even with the whole "
            f"net developable area ({net_area / 10_000:,.2f} ha) built as residential under the "
            f"current assumptions, capacity tops out near {bound:,}."
        )
    elif population.delta_pct < -POPULATION_TOL_PCT:
        warnings.append(
            f"Estimated capacity {population.estimated:,} is {abs(population.delta_pct):.2f}% below "
            f"the target of {population.target:,}. Raise the residential share, floors or "
            "coverage, or lower the target."
        )
    return ScenarioMetrics(
        landuse=landuse,
        constraints=constraints,
        connectivity=connectivity,
        population=population,
        net_developable_area_m2=net_area,
        max_feasible_population=bound,
        warnings=warnings,
    )
