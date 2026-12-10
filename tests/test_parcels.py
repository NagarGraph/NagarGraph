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
    AMENITY_MIN_PARK_M2,
    DEFAULT_HALF_WIDTHS_M,
    civic_requirements,
    civic_summary,
    generate_park_amenities,
    gym_area_m2,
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


# ---- civic facilities -------------------------------------------------------


@pytest.mark.parametrize(
    "pop, expected",
    [
        (1_000, (1, 1, 1)),  # never fewer than one of each
        (12_000, (1, 1, 1)),
        (12_001, (1, 1, 2)),
        (25_000, (1, 1, 3)),
        (25_001, (2, 1, 3)),
        (30_001, (2, 2, 3)),
        (60_000, (3, 2, 5)),
        (100_000, (4, 4, 9)),
    ],
)
def test_civic_requirements_scale_with_population(pop, expected):
    r = civic_requirements(pop)
    assert (r["hospital"], r["police"], r["school"]) == expected


@pytest.fixture(scope="module")
def civic_world(world):
    site, nobuild, roads, _ = world
    return {pop: generate_parcels(site, nobuild, roads, *PCT, target_population=pop) for pop in (5_000, 40_000, 90_000)}


def test_civic_counts_meet_the_population_rules(civic_world):
    for pop, parcels in civic_world.items():
        s = civic_summary(parcels, pop)
        assert s["required"] == civic_requirements(pop)
        assert s["present"] == s["required"], pop
        civic = parcels[parcels.land_use == "civic"]
        assert len(civic) == sum(s["present"].values())
        assert set(civic.facility_type) == {"hospital", "police", "school"}
        assert civic.facility_name.str.contains("Hospital|Police|School").all()
        assert civic.facility_name.is_unique
        assert parcels.loc[parcels.land_use != "civic", "facility_type"].isna().all()


def test_civic_parcels_prefer_arterials_and_never_use_parks(world, civic_world):
    site, _, roads, base = world
    utm = estimate_utm_crs(site)
    art = road_right_of_way(roads[roads.road_class == "arterial"].to_crs(utm), DEFAULT_HALF_WIDTHS_M)
    parcels = civic_world[40_000]
    civic = parcels[parcels.land_use == "civic"].to_crs(utm)
    assert all(g.distance(art) <= 0.5 for g in civic.geometry)  # every one touches an arterial
    # parks are unchanged by the civic step
    assert (parcels.land_use == "park").sum() == (base.land_use == "park").sum()
    assert set(base.land_use) <= set(LAND_USES)  # no population given: no civic parcels
    assert base.facility_type.isna().all()


def test_civic_allocation_is_deterministic(world, civic_world):
    site, nobuild, roads, _ = world
    again = generate_parcels(site, nobuild, roads, *PCT, target_population=40_000)
    a, b = civic_world[40_000], again
    assert list(a.land_use) == list(b.land_use) and list(a.facility_type) == list(b.facility_type)


def test_civic_is_capped_so_it_cannot_swallow_the_site(world):
    site, nobuild, roads, base = world
    huge = generate_parcels(site, nobuild, roads, *PCT, target_population=5_000_000)
    non_park = int((base.land_use != "park").sum())
    assert 3 <= int((huge.land_use == "civic").sum()) <= max(3, int(0.15 * non_park))
    s = civic_summary(huge, 5_000_000)
    assert min(s["present"].values()) >= 1  # one of each type survives the cap


def test_civic_buildings_carry_facility_metadata_and_stay_out_of_capacity(world, civic_world):
    parcels = civic_world[40_000]
    a = BuildingAssumptions()
    buildings = generate_buildings(parcels, a)
    civic = buildings[buildings.land_use == "civic"]
    assert len(civic) > 0 and set(civic.facility_type) == {"hospital", "police", "school"}
    floors = dict(zip(civic.facility_type, civic.floors))
    assert floors == {"hospital": 5, "police": 2, "school": 3}
    assert civic.facility_name.notna().all() and buildings[buildings.land_use != "civic"].facility_type.isna().all()
    plain = buildings[buildings.land_use != "civic"]
    assert estimate_capacity(buildings, a).population == estimate_capacity(plain, a).population
    by_parcel = parcels.set_index("parcel_id")
    for _, b in civic.iterrows():
        assert by_parcel.loc[b.parcel_id, "facility_type"] == b.facility_type


def test_civic_share_does_not_distort_land_use_targets(world, civic_world):
    breakdown = landuse_breakdown(civic_world[40_000], *PCT)
    assert abs(breakdown.share_actual.sum() - 1.0) < 1e-9  # civic excluded from the share total
    assert list(breakdown.land_use) == list(LAND_USES)


# ---- park amenities ---------------------------------------------------------


def test_park_amenities_only_for_large_parks(world):
    site, _, _, parcels = world
    am = generate_park_amenities(parcels)
    assert AMENITY_MIN_PARK_M2 == 1500.0
    assert set(am.zone) == {"gym_court", "path", "tree_cluster"}
    parks = parcels[parcels.land_use == "park"].set_index("parcel_id")
    assert set(am.parcel_id) == set(parks.index[parks.area_m2 > 1500])
    assert 0 < len(set(am.parcel_id)) < len(parks)  # smaller parks stay plain
    assert am.crs.to_epsg() == 4326


def test_park_amenities_sit_inside_their_park_and_do_not_collide(world):
    site, _, _, parcels = world
    utm = estimate_utm_crs(site)
    am = generate_park_amenities(parcels).to_crs(utm)
    parks = parcels.to_crs(utm).set_index("parcel_id")
    for pid, group in am.groupby("parcel_id"):
        park = parks.loc[pid, "geometry"]
        assert park.buffer(0.01).contains(unary_union(list(group.geometry)))
        gyms = group[group.zone == "gym_court"]
        assert len(gyms) == 1 and 60 <= gyms.area_m2.iloc[0] <= 24 * 13 + 1
        pad = gyms.geometry.iloc[0]
        assert not group[group.zone == "path"].geometry.intersection(pad).length.gt(1e-6).any()  # paths skirt the pad
        assert (group[group.zone == "path"].geometry.length >= 1).all()
        clusters = list(group[group.zone == "tree_cluster"].geometry)
        assert 1 <= len(clusters) <= 4 and (group[group.zone == "tree_cluster"].tree_count == 5).all()
        assert all(not c.intersects(pad) for c in clusters)
        assert all(not a.intersects(b) for i, a in enumerate(clusters) for b in clusters[i + 1:])


def test_park_amenities_are_deterministic_and_gym_area_is_summed(world):
    _, _, _, parcels = world
    a, b = generate_park_amenities(parcels), generate_park_amenities(parcels)
    assert a.equals(b)
    assert gym_area_m2(a) > 0
    assert gym_area_m2(a) == pytest.approx(a.loc[a.zone == "gym_court", "area_m2"].sum())
    assert gym_area_m2(None) == 0.0 and gym_area_m2(a.iloc[0:0]) == 0.0


def test_park_amenities_empty_inputs(world):
    _, _, _, parcels = world
    assert len(generate_park_amenities(None)) == 0
    assert len(generate_park_amenities(parcels[parcels.land_use != "park"])) == 0
    assert len(generate_park_amenities(parcels.iloc[0:0])) == 0
