"""Architect brushes: pins become locked footprints that stay exactly where they were placed."""

from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point, box
from shapely.ops import unary_union

from core import manual_edits as me
from core.buildings import BuildingAssumptions, estimate_capacity, generate_buildings
from core.manual_edits import BRUSHES, locked_footprints, no_build_zones, normalize_pins, with_obstacles
from core.parcels import civic_summary, generate_parcels
from core.roads import estimate_utm_crs, generate_road_network
from core.scenarios import BaseTargets, generate_scenario_suite, run_scenario
from core.validation import load_and_analyze

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample_site.geojson"
PCT = (50, 15, 15)


@pytest.fixture(scope="module")
def base():
    a = load_and_analyze(SAMPLE)
    site = gpd.GeoDataFrame(geometry=[a.site], crs=4326)
    nobuild = gpd.GeoDataFrame(geometry=a.no_build, crs=4326)
    return a, site, nobuild, estimate_utm_crs(site)


def pin(site, dx_m, dy_m, brush, utm):
    """A pin ``dx_m``/``dy_m`` metres from the site's south-west corner, clear of the sample pond."""
    minx, miny, *_ = site.to_crs(utm).total_bounds
    p = gpd.GeoSeries([Point(minx + dx_m, miny + dy_m)], crs=utm).to_crs(4326).iloc[0]
    return {"lon": p.x, "lat": p.y, "brush": brush}


@pytest.fixture(scope="module")
def pins(base):
    _, site, _, utm = base
    return [
        pin(site, 150, 150, "Hospital", utm),
        pin(site, 400, 150, "Landmark Tower (12 floors)", utm),
        pin(site, 650, 150, "Park Pocket", utm),
        pin(site, 150, 500, "Transit Hub", utm),
        pin(site, 800, 500, "Utility Yard / STP", utm),
    ]


@pytest.fixture(scope="module")
def world(base, pins):
    _, site, nobuild, utm = base
    locked = locked_footprints(pins, site, nobuild)
    roads, _ = generate_road_network(site, with_obstacles(nobuild, locked.gdf), 120, 0)
    parcels = generate_parcels(site, nobuild, roads, *PCT, target_population=40_000, locked=locked.gdf)
    buildings = generate_buildings(parcels, BuildingAssumptions())
    return locked, roads, parcels, buildings


# ---- brushes and pin validation -------------------------------------------------------------------------


def test_the_eight_architect_brushes_exist():
    assert list(BRUSHES) == ["Hospital", "Police/Fire Station", "School", "Transit Hub", "Utility Yard / STP",
                             "Landmark Tower (12 floors)", "Park Pocket", "No-Build Zone"]
    assert BRUSHES["Landmark Tower (12 floors)"].floors == 12
    assert BRUSHES["Hospital"].facility_type == "hospital" and BRUSHES["School"].facility_type == "school"
    assert BRUSHES["Park Pocket"].land_use == "park" and BRUSHES["No-Build Zone"].land_use is None


def test_normalize_pins_drops_bad_input_with_a_reason():
    good = {"lon": 79.005, "lat": 21.105, "brush": "School"}
    pins, warnings = normalize_pins([good, {"lon": "x", "lat": 1, "brush": "School"}, {"lon": 500, "lat": 0, "brush": "School"},
                                     {"lon": 79, "lat": 21, "brush": "Casino"}, {"lon": 79}, None, {"lon": float("nan"), "lat": 1, "brush": "School"}])
    assert pins == [good] and len(warnings) == 6
    assert normalize_pins(None) == ([], []) and normalize_pins([]) == ([], [])
    many, w = normalize_pins([good] * 5, max_pins=3)
    assert len(many) == 3 and any("first 3" in x for x in w)


# ---- locked footprints ----------------------------------------------------------------------------------


def test_each_pin_becomes_a_footprint_of_the_brush_size_centred_on_the_click(base, pins):
    _, site, nobuild, utm = base
    locked = locked_footprints(pins, site, nobuild)
    assert locked.warnings == [] and len(locked.gdf) == len(pins)
    gm = locked.gdf.to_crs(utm)
    for p, (_, row), geom in zip(pins, locked.gdf.iterrows(), gm.geometry):
        b = BRUSHES[p["brush"]]
        minx, miny, maxx, maxy = geom.bounds
        assert maxx - minx == pytest.approx(b.width_m, abs=0.05) and maxy - miny == pytest.approx(b.depth_m, abs=0.05)
        centre = gpd.GeoSeries([Point(p["lon"], p["lat"])], crs=4326).to_crs(utm).iloc[0]
        assert geom.centroid.distance(centre) < 0.05  # exactly where the user clicked
        assert row["brush"] == p["brush"] and bool(row["locked"]) is True
    assert list(locked.gdf.land_use) == ["civic", "commercial", "park", "civic", "civic"]
    assert list(locked.gdf.floors) == [5, 12, 0, 2, 1]
    assert [None if pd.isna(t) else t for t in locked.gdf.facility_type] == ["hospital", None, None, "transit", "utility"]


def test_pins_outside_inside_nobuild_or_overlapping_are_skipped_with_a_warning(base):
    a, site, nobuild, utm = base
    pond = a.no_build[0].centroid
    far = {"lon": 80.5, "lat": 22.0, "brush": "School"}
    in_pond = {"lon": pond.x, "lat": pond.y, "brush": "Hospital"}
    first = pin(site, 300, 300, "School", utm)
    overlap = pin(site, 310, 305, "Hospital", utm)
    locked = locked_footprints([far, in_pond, first, overlap], site, nobuild)
    assert list(locked.gdf.brush) == ["School"]
    text = " ".join(locked.warnings)
    assert "boundary" in text and "no-build zone" in text and "overlaps another placed structure" in text


def test_a_pin_straddling_the_boundary_is_dropped_but_a_slightly_clipped_one_is_kept(base):
    _, site, nobuild, utm = base
    minx, miny, *_ = site.to_crs(utm).total_bounds
    on_edge = gpd.GeoSeries([Point(minx, miny + 300)], crs=utm).to_crs(4326).iloc[0]
    near_edge = gpd.GeoSeries([Point(minx + 12, miny + 300)], crs=utm).to_crs(4326).iloc[0]  # 40 m wide: 8 m outside
    r = locked_footprints([{"lon": on_edge.x, "lat": on_edge.y, "brush": "Hospital"}], site, nobuild)
    assert r.gdf.empty and r.warnings
    r = locked_footprints([{"lon": near_edge.x, "lat": near_edge.y, "brush": "Hospital"}], site, nobuild)
    assert len(r.gdf) == 1
    assert r.gdf.to_crs(utm).geometry.iloc[0].area < 40 * 30  # clipped to the site


def test_no_build_pins_become_zones_not_parcels(base):
    _, site, nobuild, utm = base
    p = pin(site, 300, 300, "No-Build Zone", utm)
    zones = no_build_zones([p], site)
    assert len(zones) == 1 and zones[0].area > 0
    assert locked_footprints([p], site, nobuild).gdf.empty
    assert no_build_zones([pin(site, 300, 300, "School", utm)], site) == []


def test_no_build_pin_zones_merge_into_the_analysis(base):
    a, site, _, utm = base
    zones = no_build_zones([pin(site, 300, 300, "No-Build Zone", utm)], site)
    merged = me.merge_no_build(a, zones)
    assert len(merged.no_build) == len(a.no_build) + 1 and merged.no_build_area_m2 > a.no_build_area_m2
    assert merged.net_area_m2 == pytest.approx(merged.gross_area_m2 - merged.no_build_area_m2)
    assert me.merge_no_build(a, []) is a and len(a.no_build) == 1  # original untouched


# ---- locked structures survive the procedural pipeline --------------------------------------------------


def test_parcels_keep_the_locked_land_use_and_floors_exactly(base, pins, world):
    _, site, _, utm = base
    locked, _, parcels, _ = world
    got = parcels[parcels.locked == True].to_crs(utm)  # noqa: E712
    assert len(got) == len(pins) and (got.block_id == -1).all()
    want = locked.gdf.to_crs(utm)
    for (_, g), (_, w) in zip(got.iterrows(), want.iterrows()):
        assert g.geometry.symmetric_difference(w.geometry).area < 1e-6  # not moved, not resized
        assert g.land_use == w.land_use and g.pin_floors == w.floors
        assert (g.facility_type == w.facility_type) or (pd.isna(g.facility_type) and pd.isna(w.facility_type))
    assert (parcels[parcels.locked != True].pin_floors.isna()).all()  # noqa: E712
    assert parcels.parcel_id.is_unique and list(parcels.parcel_id) == list(range(len(parcels)))


def test_buildings_for_locked_pins_are_the_exact_footprint_with_the_pinned_floors(base, world):
    _, _, utm = None, None, base[3]
    locked, _, parcels, buildings = world
    lb = buildings[buildings.locked == True].to_crs(utm)  # noqa: E712
    assert len(lb) == 4  # hospital, tower, transit hub, utility yard (the park pocket has no building)
    by_parcel = parcels.set_index("parcel_id").to_crs(utm)
    for _, b in lb.iterrows():
        parcel = by_parcel.loc[b.parcel_id]
        assert b.geometry.symmetric_difference(parcel.geometry).area < 1e-6  # no setback, no shrinking
        assert b.floors == int(parcel.pin_floors)
    tower = lb[lb.land_use == "commercial"].iloc[0]
    assert tower.floors == 12 and tower.footprint_area_m2 == pytest.approx(625.0, abs=0.5)
    assert tower.floor_area_m2 == pytest.approx(12 * 625.0, rel=1e-3)
    hospital = lb[lb.facility_type == "hospital"].iloc[0]
    assert hospital.floors == 5 and "Hospital" in hospital.facility_name
    assert set(lb[lb.land_use == "civic"].facility_type) == {"hospital", "transit", "utility"}


def test_procedural_parcels_and_buildings_never_overlap_the_locked_footprints(base, world):
    _, _, utm = None, None, base[3]
    locked, _, parcels, buildings = world
    lock = unary_union(list(locked.gdf.to_crs(utm).geometry))
    procedural = parcels[parcels.locked != True].to_crs(utm)  # noqa: E712
    assert procedural.geometry.intersection(lock).area.sum() < 1e-6
    assert procedural.geometry.distance(lock).min() >= me.NOBUILD_GAP_M - 0.01  # a clear gap around each pin
    others = buildings[buildings.locked != True].to_crs(utm)  # noqa: E712
    assert len(others) > 100
    assert others.geometry.intersection(lock).area.sum() < 1e-6


def test_roads_route_around_the_pins(base, pins, world):
    a, site, nobuild, utm = base
    locked, roads, _, _ = world
    lock = unary_union(list(locked.gdf.to_crs(utm).geometry))
    assert roads.to_crs(utm).geometry.distance(lock).min() > 6.0  # right-of-way never touches a pin
    plain, _ = generate_road_network(site, nobuild, 120, 0)
    assert len(roads) < len(plain) or roads.geometry.union_all().length < plain.geometry.union_all().length  # segments were dropped near pins


def test_without_pins_nothing_changes(base):
    _, site, nobuild, _ = base
    roads, _ = generate_road_network(site, nobuild, 120, 0)
    a = generate_parcels(site, nobuild, roads, *PCT, target_population=40_000)
    b = generate_parcels(site, nobuild, roads, *PCT, target_population=40_000, locked=me.empty_locked())
    assert list(a.land_use) == list(b.land_use) and a.geometry.geom_equals(b.geometry).all()
    assert not a.locked.any() and a.pin_floors.isna().all()
    assert with_obstacles(nobuild, None) is nobuild and with_obstacles(nobuild, me.empty_locked()) is nobuild


def test_placed_facilities_count_towards_the_civic_requirements(base, pins, world):
    _, _, parcels, _ = world
    s = civic_summary(parcels, 40_000)
    assert s["required"] == {"hospital": 2, "police": 2, "school": 4}
    assert s["present"]["hospital"] == 2 and s["present"]["police"] == 2  # the placed hospital is one of the two
    only_auto = civic_summary(world[2][world[2].locked != True], 40_000)  # noqa: E712
    assert only_auto["present"]["hospital"] == 1  # the procedural pass only added the missing one


def test_a_locked_tower_adds_commercial_floor_area_but_no_population(base, world):
    _, _, _, buildings = world
    a = BuildingAssumptions()
    with_tower = estimate_capacity(buildings, a)
    without = estimate_capacity(buildings[~((buildings.locked == True) & (buildings.land_use == "commercial"))], a)  # noqa: E712
    assert with_tower.population == without.population
    assert with_tower.commercial_floor_area_m2 - without.commercial_floor_area_m2 == pytest.approx(12 * 625.0, rel=1e-3)


# ---- scenarios -----------------------------------------------------------------------------------------


def test_pins_flow_through_a_scenario_and_into_every_comparison_scenario(base, pins):
    _, site, nobuild, _ = base
    inputs = dict(pattern="orthogonal_grid", spacing_m=120, angle_deg=0, residential_pct=50, commercial_pct=15,
                  park_pct=15, target_population=40_000, seed=42, manual_pins=pins)
    s = run_scenario(site, nobuild, "A", "pinned", inputs, BuildingAssumptions())
    assert int(s.parcels.locked.sum()) == len(pins) and int(s.buildings.locked.sum()) == 4
    assert s.metrics["violation_total_m2"] == pytest.approx(0.0, abs=0.01)  # nothing placed inside a no-build zone
    assert s.metrics["floor_area_ratio"] > 0
    assert s.inputs["manual_pins"] == pins  # saved with the scenario
    suite = generate_scenario_suite(site, nobuild, BaseTargets(
        120.0, 0.0, "orthogonal_grid", 50.0, 15.0, 15.0, 40_000,
        pins=tuple((p["lon"], p["lat"], p["brush"]) for p in pins)))
    assert all(int(x.parcels.locked.sum()) >= 1 for x in suite)  # the pins hold in B and C as well


# ---- map drawings -> pins / pending boundary -------------------------------------------------------------

def test_split_drawings_separates_the_boundary_from_markers():
    from core.manual_edits import split_drawings

    drawings = [
        {"type": "Feature", "geometry": {"type": "Point", "coordinates": [79.005, 21.104]}},
        {"type": "Feature", "geometry": {"type": "Polygon",
                                         "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}},
        {"type": "Feature", "geometry": {"type": "Point", "coordinates": [79.006, 21.105]}},
    ]
    polygon, pins = split_drawings(drawings, "School")
    assert polygon["type"] == "Polygon"
    assert pins == [{"lon": 79.005, "lat": 21.104, "brush": "School"},
                    {"lon": 79.006, "lat": 21.105, "brush": "School"}]


def test_split_drawings_ignores_malformed_shapes_and_can_drop_markers():
    from core.manual_edits import split_drawings

    junk = [None, {}, {"geometry": None}, {"geometry": {"type": "Point", "coordinates": ["x", 1]}},
            {"geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1, 1]]]}},
            {"geometry": {"type": "Point", "coordinates": [999, 999]}}]
    assert split_drawings(junk, "School") == (None, [])
    assert split_drawings(None, "School") == (None, [])
    point = [{"geometry": {"type": "Point", "coordinates": [79.0, 21.1]}}]
    assert split_drawings(point, "School", allow_pins=False) == (None, [])


def test_drawn_boundary_round_trips_through_the_normal_site_loader():
    from core.manual_edits import split_drawings, boundary_to_geojson
    from core.validation import load_and_analyze

    ring = [[79.0, 21.1], [79.006, 21.1], [79.006, 21.105], [79.0, 21.105], [79.0, 21.1]]
    polygon, _ = split_drawings([{"geometry": {"type": "Polygon", "coordinates": [ring]}}], "School")
    analysis = load_and_analyze(boundary_to_geojson(polygon))
    assert analysis.gross_area_m2 > 100_000
