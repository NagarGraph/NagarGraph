from pathlib import Path

import geopandas as gpd
import pytest
from shapely.ops import unary_union

from core.buildings import (
    CONCEPTUAL_DISCLAIMER,
    BuildingAssumptions,
    estimate_capacity,
    generate_buildings,
)
from core.parcels import (
    DEFAULT_HALF_WIDTHS_M,
    LAND_USES,
    generate_parcels,
    landuse_breakdown,
    road_right_of_way,
)
from core.roads import estimate_utm_crs, generate_road_network
from core.validation import load_and_analyze

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample_site.geojson"
PCT = (50, 15, 15)


@pytest.fixture(scope="module")
def world():
    a = load_and_analyze(SAMPLE)
    site = gpd.GeoDataFrame(geometry=[a.site], crs=4326)
    nobuild = gpd.GeoDataFrame(geometry=a.no_build, crs=4326)
    roads, _ = generate_road_network(site, nobuild, 120, 0)
    parcels = generate_parcels(site, nobuild, roads, *PCT)
    return site, nobuild, roads, parcels


def test_parcels_valid_and_nonempty(world):
    _, _, _, parcels = world
    assert len(parcels) > 20
    assert parcels.crs.to_epsg() == 4326
    assert parcels.geometry.is_valid.all()
    assert not parcels.geometry.is_empty.any()
    assert (parcels.geometry.geom_type == "Polygon").all()
    assert (parcels.area_m2 > 0).all()
    assert set(parcels.land_use) == set(LAND_USES)


def test_parcels_inside_site_and_clear_of_no_build(world):
    site, nobuild, _, parcels = world
    utm = estimate_utm_crs(site)
    pm = parcels.to_crs(utm)
    assert pm.within(site.to_crs(utm).geometry.iloc[0].buffer(0.01)).all()
    zone = nobuild.to_crs(utm).geometry.union_all()
    assert pm.intersection(zone).area.sum() < 1e-3


def test_parcels_clear_of_roads(world):
    site, _, roads, parcels = world
    utm = estimate_utm_crs(site)
    row = road_right_of_way(roads.to_crs(utm), DEFAULT_HALF_WIDTHS_M)
    assert parcels.to_crs(utm).intersection(row).area.sum() < 0.1


def test_parcels_do_not_overlap_each_other(world):
    site, _, _, parcels = world
    pm = parcels.to_crs(estimate_utm_crs(site))
    assert unary_union(list(pm.geometry)).area == pytest.approx(pm.geometry.area.sum(), abs=0.5)


def test_land_use_areas_sum_and_match_targets(world):
    _, _, _, parcels = world
    table = landuse_breakdown(parcels, *PCT)
    assert table.area_m2.sum() == pytest.approx(parcels.area_m2.sum(), rel=1e-6)
    assert table.share_actual.sum() == pytest.approx(1.0)
    assert table.share_target.sum() == pytest.approx(1.0)
    # Discrete parcels: each share lands within 2 percentage points of target.
    assert (table.share_actual - table.share_target).abs().max() < 0.02


def test_parcels_repeatable(world):
    site, nobuild, roads, parcels = world
    again = generate_parcels(site, nobuild, roads, *PCT)
    assert parcels.equals(again)


def test_parks_border_no_build_zone(world):
    site, nobuild, _, parcels = world
    utm = estimate_utm_crs(site)
    zone = nobuild.to_crs(utm).geometry.union_all()
    park = parcels[parcels.land_use == "park"].to_crs(utm)
    assert (park.distance(zone) <= 1.5).any()


def test_invalid_percentages(world):
    site, nobuild, roads, _ = world
    with pytest.raises(ValueError):
        generate_parcels(site, nobuild, roads, 0, 0, 0)
    with pytest.raises(ValueError):
        generate_parcels(site, nobuild, roads, -1, 50, 50)


def test_buildings_and_capacity(world):
    site, _, _, parcels = world
    a = BuildingAssumptions()
    buildings = generate_buildings(parcels, a)
    assert len(buildings) > 0
    assert set(buildings.land_use) <= {"residential", "commercial"}
    utm = estimate_utm_crs(site)
    bm = buildings.to_crs(utm)
    pm = parcels.set_index("parcel_id").to_crs(utm)
    for _, b in bm.iterrows():
        parcel = pm.loc[b["parcel_id"], "geometry"]
        assert parcel.buffer(0.01).contains(b.geometry)
        assert b.geometry.area <= a.max_coverage * parcel.area + 1e-6
    est = estimate_capacity(buildings, a)
    expected = est.residential_floor_area_m2 * a.efficiency / a.net_area_per_household_m2 * a.household_size
    assert est.population == pytest.approx(expected, abs=1)
    assert est.population > 0
    assert est.assumptions_dict["household_size"] == 4.0
    assert est.disclaimer == CONCEPTUAL_DISCLAIMER


def test_assumption_validation():
    with pytest.raises(ValueError):
        BuildingAssumptions(max_coverage=0)
    with pytest.raises(ValueError):
        BuildingAssumptions(residential_floors=0)
