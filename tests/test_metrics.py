"""Metrics tests on a hand-calculated 200 m x 200 m synthetic site.

Layout (metres, local UTM 44N, origin at the site's south-west corner)::

    y=200 +----------+------+----------+
          | commercl |      |   park   |    parcels are 90 x 90 m
          |  0-90    | road |  110-200 |    road = two crossing 200 m lines
    y=110 +----------+ x=100+----------+    (right-of-way 8 m wide, x 96..104
          |          |  &   |          |     and y 96..104)
    y=90  +----------+ y=100+----------+
          | resident |      | resident |
          |  0-90    |      |  110-200 |
    y=0   +----------+------+----------+
    no-build: 4 x 20 m strip at x 91..95, y 10..30 (in the gap, 80 m²)
"""

import geopandas as gpd
import pytest
from pyproj import CRS
from shapely.geometry import LineString, box

from core.buildings import BuildingAssumptions, estimate_capacity
from core.metrics import (
    compare_population,
    compute_constraint_violation,
    compute_landuse_deviation,
    compute_road_connectivity,
    evaluate_scenario,
)

UTM = CRS.from_epsg(32644)
X0, Y0 = 500_000.0, 2_330_000.0  # south-west corner in UTM metres


def gdf(geoms, **cols):
    """Build a GeoDataFrame from site-relative metric geometries, in EPSG:4326."""
    from shapely.affinity import translate

    moved = [translate(g, X0, Y0) for g in geoms]
    return gpd.GeoDataFrame(cols, geometry=moved, crs=UTM).to_crs(4326)


@pytest.fixture
def site():
    return gdf([box(0, 0, 200, 200)])


@pytest.fixture
def nobuild():
    return gdf([box(91, 10, 95, 30)])


@pytest.fixture
def roads():
    segs = [
        LineString([(0, 100), (100, 100)]),
        LineString([(100, 100), (200, 100)]),
        LineString([(100, 0), (100, 100)]),
        LineString([(100, 100), (100, 200)]),
    ]
    return gdf(segs, road_class=["secondary"] * 4)


@pytest.fixture
def parcels():
    return gdf(
        [box(0, 0, 90, 90), box(110, 0, 200, 90), box(0, 110, 90, 200), box(110, 110, 200, 200)],
        parcel_id=[0, 1, 2, 3],
        land_use=["residential", "residential", "commercial", "park"],
    )


def make_buildings(extra=None):
    geoms = [box(10, 10, 30, 30), box(130, 10, 150, 30), box(10, 130, 30, 150)]
    rows = {
        "building_id": [0, 1, 2],
        "parcel_id": [0, 1, 2],
        "land_use": ["residential", "residential", "commercial"],
        "floors": [4, 4, 3],
        "footprint_area_m2": [400.0] * 3,
        "floor_area_m2": [1600.0, 1600.0, 1200.0],
    }
    if extra is not None:
        geoms.append(extra)
        for key, val in zip(rows, (3, 0, "residential", 4, 40.0, 160.0)):
            rows[key].append(val)
    return gdf(geoms, **rows)


def test_landuse_actual_vs_target(parcels):
    # Areas: residential 2 x 8100 = 16200, commercial 8100, park 8100; total 32400.
    dev = {d.land_use: d for d in compute_landuse_deviation(parcels, 50, 30, 20)}
    assert dev["residential"].area_m2 == pytest.approx(16200.0, abs=0.01)
    assert dev["commercial"].area_m2 == pytest.approx(8100.0, abs=0.01)
    assert dev["park"].area_m2 == pytest.approx(8100.0, abs=0.01)
    assert dev["residential"].actual_pct == pytest.approx(50.0, abs=0.01)
    assert dev["commercial"].actual_pct == pytest.approx(25.0, abs=0.01)
    assert dev["park"].actual_pct == pytest.approx(25.0, abs=0.01)
    assert dev["residential"].deviation_pp == pytest.approx(0.0, abs=0.01)
    assert dev["commercial"].deviation_pp == pytest.approx(5.0, abs=0.01)
    assert dev["park"].deviation_pp == pytest.approx(5.0, abs=0.01)


def test_targets_are_normalised(parcels):
    dev = {d.land_use: d for d in compute_landuse_deviation(parcels, 100, 50, 50)}
    assert dev["residential"].target_pct == pytest.approx(50.0, abs=0.01)
    assert dev["commercial"].target_pct == pytest.approx(25.0, abs=0.01)


def test_zero_constraint_violation(nobuild, roads, parcels):
    rep = compute_constraint_violation(nobuild, roads, parcels, make_buildings(), UTM)
    assert rep.by_layer["roads"] == pytest.approx(0.0, abs=0.01)
    assert rep.by_layer["parcels"] == pytest.approx(0.0, abs=0.01)
    assert rep.by_layer["buildings"] == pytest.approx(0.0, abs=0.01)
    assert rep.total_m2 == pytest.approx(0.0, abs=0.01)


def test_constraint_violation_detected(nobuild, roads, parcels):
    # Extra building x 90..100, y 15..25 overlaps the strip (x 91..95) over 4 x 10 = 40 m².
    bad = make_buildings(box(90, 15, 100, 25))
    rep = compute_constraint_violation(nobuild, roads, parcels, bad, UTM)
    assert rep.by_layer["buildings"] == pytest.approx(40.0, abs=0.01)
    assert rep.total_m2 == pytest.approx(40.0, abs=0.01)


def test_road_connectivity_plus_junction(roads):
    c = compute_road_connectivity(roads)
    assert c.components == 1
    assert c.nodes == 5
    assert c.edges == 4
    assert c.intersection_nodes == 1
    assert c.avg_degree == pytest.approx(1.60, abs=0.01)  # (4 + 4 x 1) / 5
    assert c.dead_end_ratio == pytest.approx(0.80, abs=0.01)  # 4 of 5 nodes
    assert c.degree_histogram == {1: 4, 4: 1}
    assert c.road_length_m == pytest.approx(400.0, abs=0.01)


def test_road_connectivity_detects_islands():
    island = gdf(
        [LineString([(0, 0), (50, 0)]), LineString([(100, 100), (150, 100)])],
        road_class=["secondary"] * 2,
    )
    c = compute_road_connectivity(island)
    assert c.components == 2
    assert c.nodes == 4
    assert c.avg_degree == pytest.approx(1.0, abs=0.01)
    assert c.dead_end_ratio == pytest.approx(1.0, abs=0.01)


def test_population_capacity_hand_calc():
    a = BuildingAssumptions()
    est = estimate_capacity(make_buildings(), a)
    # Residential floor area 1600 + 1600 = 3200 m²; x 0.8 / 75 = 34.13 households; x 4 = 136.53.
    assert est.residential_floor_area_m2 == pytest.approx(3200.0, abs=0.01)
    assert est.households == 34
    assert est.population == 137
    cmp = compare_population(est.population, 150)
    assert cmp.delta == -13
    assert cmp.delta_pct == pytest.approx(-8.67, abs=0.01)


def test_evaluate_scenario_hand_calc(site, nobuild, roads, parcels):
    a = BuildingAssumptions()
    b = make_buildings()
    m = evaluate_scenario(
        site, nobuild, roads, parcels, b,
        {"residential": 40, "commercial": 30, "park": 30}, 150, estimate_capacity(b, a), a,
    )
    assert m.net_developable_area_m2 == pytest.approx(39920.0, abs=0.01)  # 40000 - 80
    assert m.constraints.total_m2 == pytest.approx(0.0, abs=0.01)
    assert m.connectivity.components == 1
    # Upper bound: 39920 x 0.5 x 4 floors x 0.8 / 75 x 4 = 3406.5 people.
    assert m.max_feasible_population == 3406
    text = " ".join(m.warnings)
    assert "Residential share is 10.00 percentage points off target" in text  # 50 vs 40
    assert "Commercial" not in text and "Park" not in text  # both exactly 5.00 pp
    assert "8.67% below" in text
    assert "violation" not in text and "disconnected" not in text
    assert "infeasible" not in text


def test_warnings_for_violation_island_and_infeasible_target(site, nobuild, parcels):
    a = BuildingAssumptions()
    b = make_buildings(box(90, 15, 100, 25))
    split = gdf(
        [LineString([(0, 100), (40, 100)]), LineString([(120, 100), (200, 100)])],
        road_class=["secondary"] * 2,
    )
    m = evaluate_scenario(
        site, nobuild, split, parcels, b,
        {"residential": 50, "commercial": 25, "park": 25}, 1_000_000, estimate_capacity(b, a), a,
    )
    text = " ".join(m.warnings)
    assert "40.00 m² of buildings overlaps no-build zones" in text
    assert "2 disconnected islands" in text
    assert "infeasible" in text
    assert "below" not in text  # infeasible replaces the shortfall message
