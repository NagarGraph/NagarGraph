"""Spatial placement: "hospital near the center" -> a concrete, valid map pin."""

from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import Point, box

from core import placement as pl
from core.manual_edits import BRUSHES, locked_footprints, normalize_pins
from core.placement import PLACEMENT_RELATIONS, placement_label, relation_label, resolve_placement
from core.roads import estimate_utm_crs
from core.validation import load_and_analyze

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample_site.geojson"


@pytest.fixture(scope="module")
def world():
    a = load_and_analyze(SAMPLE)
    site = gpd.GeoDataFrame(geometry=[a.site], crs=4326)
    nobuild = gpd.GeoDataFrame(geometry=a.no_build, crs=4326)
    return a, site, nobuild, estimate_utm_crs(site)


def m(utm, pin):
    """The pin as a point in metres."""
    return gpd.GeoSeries([Point(pin["lon"], pin["lat"])], crs=4326).to_crs(utm).iloc[0]


def place(world, brush, relation, **kw):
    _, site, nobuild, _ = world
    return resolve_placement(site, nobuild, brush, relation, **kw)


def test_every_relation_resolves_on_the_sample_site(world):
    for relation in PLACEMENT_RELATIONS:
        pin = place(world, "Hospital", relation)
        if relation == "near_water":
            assert pin is not None  # the sample pond is a manual no-build zone
        assert pin is not None and pin["brush"] == "Hospital" and set(pin) == {"lon", "lat", "brush"}


def test_center_is_near_the_site_centroid(world):
    a, _, _, utm = world
    centroid = gpd.GeoSeries([a.site.centroid], crs=4326).to_crs(utm).iloc[0]
    # the sample pond sits on the centroid, so the pin is pushed just outside it (pond half-height plus clearance)
    assert m(utm, place(world, "Hospital", "center")).distance(centroid) < 220


def test_compass_relations_order_the_pins(world):
    north, south = place(world, "School", "north"), place(world, "School", "south")
    east, west = place(world, "School", "east"), place(world, "School", "west")
    assert north["lat"] > south["lat"]
    assert east["lon"] > west["lon"]
    a, *_ = world
    c = a.site.centroid
    assert north["lat"] > c.y > south["lat"] and east["lon"] > c.x > west["lon"]


def test_near_water_lands_close_to_but_outside_the_pond(world):
    a, _, nobuild, utm = world
    pond = gpd.GeoSeries(list(nobuild.geometry), crs=4326).to_crs(utm).union_all()
    pin = place(world, "Hospital", "near_water")
    p = m(utm, pin)
    assert not pond.contains(p)
    assert p.distance(pond) < 60
    footprint = box(p.x - 20, p.y - 15, p.x + 20, p.y + 15)
    assert not footprint.intersects(pond)


def test_near_water_prefers_auto_water_rows_and_needs_some_water(world):
    _, site, nobuild, utm = world
    # no water at all: manual zones named like a road do not count
    roads_only = gpd.GeoDataFrame({"name": ["Existing Highway"]}, geometry=list(nobuild.geometry), crs=4326)
    assert resolve_placement(site, roads_only, "Park Pocket", "near_water") is None
    assert resolve_placement(site, None, "Park Pocket", "near_water") is None
    # an automatic waterway in the east edge pulls the park there
    minx, miny, maxx, maxy = site.total_bounds
    river = gpd.GeoDataFrame({"name": ["Existing Waterway"]}, geometry=[box(maxx - 0.0004, miny, maxx, maxy)], crs=4326)
    pin = resolve_placement(site, None, "Park Pocket", "near_water", auto_gdf=river)
    assert pin is not None and pin["lon"] > site.union_all().centroid.x


def test_near_road_uses_highway_zones_then_falls_back_to_the_boundary(world):
    _, site, nobuild, utm = world
    minx, miny, maxx, maxy = site.total_bounds
    highway = gpd.GeoDataFrame({"name": ["Existing Highway"]}, geometry=[box(minx, maxy - 0.0004, maxx, maxy)], crs=4326)
    with_road = resolve_placement(site, nobuild, "Transit Hub", "near_road", auto_gdf=highway)
    assert with_road is not None and with_road["lat"] > site.union_all().centroid.y  # next to the northern highway
    fallback = place(world, "Transit Hub", "near_road")
    assert fallback is not None
    p = m(utm, fallback)  # no road data: the nearest site-boundary edge stands in for the road
    bounds = gpd.GeoSeries([site.union_all()], crs=4326).to_crs(utm).total_bounds
    assert min(p.x - bounds[0], bounds[2] - p.x, p.y - bounds[1], bounds[3] - p.y) < 60


def test_results_are_inside_the_site_and_outside_no_build(world):
    a, site, nobuild, utm = world
    site_m = gpd.GeoSeries([a.site], crs=4326).to_crs(utm).iloc[0]
    zones = gpd.GeoSeries(list(nobuild.geometry), crs=4326).to_crs(utm).union_all()
    for brush in BRUSHES:
        for relation in PLACEMENT_RELATIONS:
            pin = place(world, brush, relation)
            assert pin is not None, (brush, relation)
            b = BRUSHES[brush]
            p = m(utm, pin)
            fp = box(p.x - b.width_m / 2, p.y - b.depth_m / 2, p.x + b.width_m / 2, p.y + b.depth_m / 2)
            assert site_m.contains(fp), (brush, relation)
            assert fp.distance(zones) > 2.9, (brush, relation)


def test_deterministic(world):
    assert place(world, "Hospital", "near_water") == place(world, "Hospital", "near_water")
    assert place(world, "School", "north") == place(world, "School", "north")


def test_two_placements_do_not_overlap(world):
    _, site, nobuild, utm = world
    first = place(world, "Hospital", "center")
    second = place(world, "School", "center", existing_pins=[first])
    third = place(world, "Police/Fire Station", "center", existing_pins=[first, second])
    assert second != first and third not in (first, second)
    pins = [first, second, third]
    result = locked_footprints(pins, site, nobuild)
    assert len(result.gdf) == 3 and result.warnings == []
    geoms = list(result.gdf.to_crs(utm).geometry)
    assert all(geoms[i].distance(geoms[j]) >= 1.0 for i in range(3) for j in range(i + 1, 3))


def test_pin_is_accepted_by_manual_edits_without_warnings(world):
    _, site, nobuild, _ = world
    pins = [place(world, b, r) for b, r in [("Hospital", "center"), ("Park Pocket", "near_water"),
                                            ("Transit Hub", "near_road"), ("Landmark Tower (12 floors)", "east")]]
    valid, warnings = normalize_pins(pins)
    assert valid == pins and warnings == []
    result = locked_footprints(pins, site, nobuild)
    assert result.warnings == [] and len(result.gdf) == len(pins)


def test_unknown_brush_or_relation_gives_none(world):
    assert place(world, "Casino", "center") is None
    assert place(world, "Hospital", "upstairs") is None


def test_no_room_gives_none(world):
    _, site, nobuild, _ = world
    minx, miny, maxx, maxy = site.total_bounds
    everything = gpd.GeoDataFrame(geometry=[box(minx - 0.01, miny - 0.01, maxx + 0.01, maxy + 0.01)], crs=4326)
    assert resolve_placement(site, everything, "Hospital", "center") is None


def test_candidate_grid_is_capped():
    big = box(0, 0, 20_000, 20_000)
    x, y = pl._candidates(big, 40, 30)
    assert 0 < len(x) <= pl.MAX_CANDIDATES * 1.1


def test_labels():
    assert relation_label("center") == "near the center"
    assert relation_label("north") == "in the north"
    assert relation_label("near_water") == "near water"
    assert relation_label("near_road") == "near the highway"
    assert placement_label("Hospital", "center") == "Hospital near the center"
    assert placement_label("Landmark Tower (12 floors)", "south") == "Landmark Tower in the south"
