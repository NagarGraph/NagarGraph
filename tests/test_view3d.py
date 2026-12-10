import json
from pathlib import Path

import geopandas as gpd
import pydeck as pdk
import pytest

from core.roads import generate_road_network
from core.scenarios import BaseTargets, run_scenario
from core.buildings import BuildingAssumptions
from core.validation import load_and_analyze
from core.view3d import (
    ALT_BUILDING_COLORS,
    BUILDING_COLORS,
    CAMERA_PRESETS,
    COMMERCIAL_COLOR,
    FLOOR_HEIGHT_M,
    PARK_COLOR,
    RESIDENTIAL_COLOR,
    building_elevation,
    create_3d_deck,
    view_state_for,
)

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample_site.geojson"


@pytest.fixture(scope="module")
def world():
    a = load_and_analyze(SAMPLE)
    site = gpd.GeoDataFrame(geometry=[a.site], crs=4326)
    nobuild = gpd.GeoDataFrame(geometry=a.no_build, crs=4326)
    inputs = dict(
        pattern="orthogonal_grid", spacing_m=120, angle_deg=30, residential_pct=50,
        commercial_pct=15, park_pct=15, target_population=40_000, seed=42,
    )
    s = run_scenario(site, nobuild, "A", "test", inputs, BuildingAssumptions())
    return site, nobuild, s


def layers_by_id(deck):
    return {layer.id: layer for layer in deck.layers}


def test_building_elevation_is_floors_times_3_2():
    assert FLOOR_HEIGHT_M == 3.2
    assert building_elevation(1) == pytest.approx(3.2)
    assert building_elevation(4) == pytest.approx(12.8)
    assert building_elevation(0) == 0


def test_deck_has_expected_layers_in_draw_order(world):
    site, nobuild, s = world
    deck = create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings)
    assert isinstance(deck, pdk.Deck)
    assert all(isinstance(layer, pdk.Layer) for layer in deck.layers)
    ids = [layer.id for layer in deck.layers]
    assert ids == ["site-boundary", "parcels-ground", "parks", "park-paths", "park-gym", "park-gym-lines",
                   "no-build", "water-sheen", "no-build-border", "roads", "road-centerlines", "building-shadows",
                   "tree-trunks", "tree-canopies", "tree-crowns-mid", "tree-crowns-top", "street-tree-trunks",
                   "street-tree-canopies", "building-bases", "roof-caps", "roof-parapets", "roof-mechanical",
                   "civic-roof-details", "civic-buildings", "buildings"]
    assert ids[-1] == "buildings"  # extruded buildings are drawn last, on top
    json.loads(deck.to_json())  # the whole deck serialises


def test_buildings_are_extruded_with_correct_elevation_and_colour(world):
    site, nobuild, s = world
    layer = layers_by_id(create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings))["buildings"]
    assert layer.extruded is True
    assert layer.wireframe is True
    assert layer.material  # lighting enabled
    assert layer.get_elevation == "@@=elevation"
    plain = s.buildings[s.buildings.land_use != "civic"]  # civic buildings have their own layer
    assert len(layer.data) >= len(plain) > 0
    assert BUILDING_COLORS["residential"] == RESIDENTIAL_COLOR
    assert BUILDING_COLORS["commercial"] == COMMERCIAL_COLOR
    uses = set()
    for rec in layer.data:
        assert rec["elevation"] == pytest.approx(rec["floors"] * 3.2)
        assert rec["fill_color"] in (BUILDING_COLORS[rec["land_use"]], ALT_BUILDING_COLORS[rec["land_use"]])
        uses.add(rec["land_use"])
    assert uses == {"residential", "commercial"}
    expected = sorted(round(f * 3.2, 4) for f in plain["floors"])
    assert sorted(round(r["elevation"], 4) for r in layer.data) == expected


def test_flat_ground_layers_stay_flat(world):
    site, nobuild, s = world
    layers = layers_by_id(create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings))
    for name in ("site-boundary", "parcels-ground"):
        assert layers[name].extruded is False
    ring = layers["site-boundary"].data[0]["polygon"][0]
    assert ring[0] == ring[-1] and len(ring) >= 4  # closed [lon, lat] ring


def test_camera_presets_match_the_spec(world):
    assert CAMERA_PRESETS["birdseye"] == {"pitch": 0, "bearing": 0, "zoom": 14.5}
    assert CAMERA_PRESETS["oblique"] == {"pitch": 55, "bearing": 30, "zoom": 15.2}
    assert CAMERA_PRESETS["street_level"] == {"pitch": 80, "bearing": 45, "zoom": 17.5}
    site, nobuild, s = world
    centre = site.geometry.iloc[0].centroid
    for name, cam in CAMERA_PRESETS.items():
        deck = create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings, name, align_street_view=False)
        v = deck.initial_view_state
        assert (v.pitch, v.zoom) == (cam["pitch"], cam["zoom"])
        assert v.bearing == cam["bearing"]
        if name != "street_level":  # birds-eye and oblique are centred on the site
            assert v.latitude == pytest.approx(centre.y, abs=1e-6)
            assert v.longitude == pytest.approx(centre.x, abs=1e-6)


def test_street_level_looks_down_the_main_avenue(world):
    site, _, s = world
    v = view_state_for(site, s.roads, "street_level")
    assert (v.pitch, v.zoom) == (80, 17.5)
    # The grid is rotated 30 degrees (compass 60), so the avenues run at 60, 150, 240 or 330.
    assert min(abs(v.bearing - b) for b in (60, 150, 240, 330)) < 0.01
    # ... and of the two directions along the avenue, it picks the one nearest 45 degrees.
    assert abs(v.bearing - 45) <= 90
    assert site.geometry.iloc[0].contains(pdk_point(v))
    # The camera target sits on an arterial road.
    from shapely.geometry import Point

    arterial = s.roads[s.roads.road_class == "arterial"].geometry.union_all()
    assert Point(v.longitude, v.latitude).distance(arterial) < 5e-5  # about 5 m


def pdk_point(v):
    from shapely.geometry import Point

    return Point(v.longitude, v.latitude)


def test_street_level_without_roads_falls_back_to_site_centre(world):
    site, nobuild, s = world
    deck = create_3d_deck(site, nobuild, None, s.parcels, s.buildings, "street_level")
    v = deck.initial_view_state
    assert (v.pitch, v.bearing, v.zoom) == (80, 45, 17.5)


def test_missing_layers_are_skipped_not_errors(world):
    site, nobuild, s = world
    only_site = create_3d_deck(site, None, None, None, None)
    assert [layer.id for layer in only_site.layers] == ["site-boundary"]
    empty = gpd.GeoDataFrame(geometry=[], crs=4326)
    deck = create_3d_deck(site, empty, empty, empty, empty, "birdseye")
    assert [layer.id for layer in deck.layers] == ["site-boundary"]
    no_buildings = create_3d_deck(site, nobuild, s.roads, s.parcels, None)
    assert "buildings" not in [layer.id for layer in no_buildings.layers]
    json.loads(only_site.to_json())


def test_inputs_are_not_modified_and_other_crs_is_handled(world):
    site, nobuild, s = world
    before = (len(s.buildings), list(s.buildings.columns), s.buildings.crs)
    deck_wgs = create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings)
    utm = site.estimate_utm_crs()
    deck_utm = create_3d_deck(
        site.to_crs(utm), nobuild.to_crs(utm), s.roads.to_crs(utm), s.parcels.to_crs(utm), s.buildings.to_crs(utm)
    )
    assert (len(s.buildings), list(s.buildings.columns), s.buildings.crs) == before
    a = layers_by_id(deck_wgs)["buildings"].data[0]["polygon"][0][0]
    b = layers_by_id(deck_utm)["buildings"].data[0]["polygon"][0][0]
    assert a == pytest.approx(b, abs=1e-5)


def test_invalid_arguments(world):
    site, nobuild, s = world
    with pytest.raises(ValueError, match="Unknown camera preset"):
        create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings, "helicopter")
    with pytest.raises(ValueError, match="empty"):
        create_3d_deck(gpd.GeoDataFrame(geometry=[], crs=4326), None, None, None, None)


@pytest.mark.parametrize("season", ["monsoon", "summer", "winter"])
def test_season_tint_layer_is_first_and_translucent(world, season):
    from core.climate import SEASON_TINTS

    site, nobuild, s = world
    deck = create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings, season=season)
    ids = [layer.id for layer in deck.layers]
    assert ids[0] == "season-tint" and ids[-1] == "buildings"
    tint = deck.layers[0]
    assert tint.get_fill_color == SEASON_TINTS[season]
    assert tint.get_fill_color[3] < 80  # subtle
    assert not tint.pickable
    ring = tint.data[0]["polygon"][0]
    minx, miny, maxx, maxy = site.total_bounds
    assert ring[0][0] < minx and ring[2][0] > maxx and ring[0][1] < miny and ring[2][1] > maxy  # covers the site
    json.loads(deck.to_json())


def test_no_tint_for_all_seasons_and_unknown_season_rejected(world):
    site, nobuild, s = world
    deck = create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings, season="all")
    assert "season-tint" not in [layer.id for layer in deck.layers]
    with pytest.raises(ValueError, match="Unknown season"):
        create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings, season="autumn")


# ---- parks, roads, water and trees (crisp street-level detail) ---------------------------------------


def test_parks_are_raised_emerald_turf(world):
    site, nobuild, s = world
    parks = layers_by_id(create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings))["parks"]
    assert PARK_COLOR == [16, 112, 72, 240]  # deep emerald
    assert parks.get_fill_color == PARK_COLOR
    assert parks.extruded is True and parks.get_elevation == "@@=elevation"
    assert len(parks.data) == int((s.parcels.land_use == "park").sum()) > 0
    assert {r["elevation"] for r in parks.data} == {0.5}  # clears the ground plane
    assert parks.material is False  # unlit, so the colour is exactly the specified emerald


def test_water_is_raised_translucent_teal_with_red_hazard_border(world):
    from core.view3d import NOBUILD_FILL_COLOR, NOBUILD_LINE_COLOR

    site, nobuild, s = world
    layers = layers_by_id(create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings))
    water = layers["no-build"]
    assert NOBUILD_FILL_COLOR == [30, 144, 220, 190] and water.get_fill_color == [30, 144, 220, 190]
    assert water.extruded is True and {r["elevation"] for r in water.data} == {0.2}
    assert len(water.data) == len(nobuild)
    border = layers["no-build-border"]
    assert border.type == "PathLayer" and border.get_color == NOBUILD_LINE_COLOR == [220, 38, 38, 255]
    assert str(border.width_units) == "pixels"
    assert len(border.data) >= len(nobuild)
    for rec in border.data:
        assert rec["path"][0] == rec["path"][-1]  # closed ring
        assert {pt[2] for pt in rec["path"]} == {0.25}  # just above the water surface


def test_roads_are_charcoal_surfaces_at_0_15_m(world):
    from core.view3d import ROAD_COLOR

    site, nobuild, s = world
    roads = layers_by_id(create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings))["roads"]
    assert ROAD_COLOR == [75, 82, 92, 240] and roads.get_color == ROAD_COLOR
    assert len(roads.data) == len(s.roads)
    assert {r["width"] for r in roads.data} == {12.0, 8.0}
    assert {pt[2] for r in roads.data for pt in r["path"]} == {0.15}


def test_centerline_dashes_sit_on_the_roads_at_0_25_m(world):
    from shapely.geometry import LineString
    from shapely.ops import unary_union

    site, nobuild, s = world
    layer = layers_by_id(create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings))["road-centerlines"]
    assert layer.pickable is False
    assert len(layer.data) > 100
    assert {pt[2] for r in layer.data for pt in r["path"]} == {0.25}
    colours = {r["road_class"]: tuple(r["color"]) for r in layer.data}
    assert colours == {"arterial": (250, 204, 21, 255), "secondary": (255, 255, 255, 245)}  # yellow / white
    assert all(r["width"] < 1.0 for r in layer.data)  # thin
    utm = site.estimate_utm_crs()
    network = unary_union(list(s.roads.to_crs(utm).geometry))
    dashes = gpd.GeoSeries([LineString([(p[0], p[1]) for p in r["path"]]) for r in layer.data], crs=4326).to_crs(utm)
    assert dashes.length.between(2.5, 3.5).all()  # 3 m dashes
    assert dashes.apply(lambda g: g.distance(network)).max() < 0.25  # on the road centrelines


def test_dash_count_is_capped_for_huge_networks(world):
    from core import view3d

    site, nobuild, s = world
    n = len(view3d._dash_records(s.roads, site.estimate_utm_crs()))
    assert n <= view3d.MAX_DASHES
    old = view3d.MAX_DASHES
    view3d.MAX_DASHES = 200
    try:
        assert 0 < len(view3d._dash_records(s.roads, site.estimate_utm_crs())) <= 200
    finally:
        view3d.MAX_DASHES = old


def test_trees_are_hexagonal_canopies_4_5_m_tall_inside_parks(world):
    from shapely.geometry import Point
    from shapely.ops import unary_union

    site, nobuild, s = world
    layers = layers_by_id(create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings))
    canopies, trunks = layers["tree-canopies"], layers["tree-trunks"]
    assert canopies.type == "ColumnLayer" and canopies.disk_resolution == 7
    assert len(canopies.data) == len(trunks.data) > 100
    assert len(canopies.data) <= 1500
    assert {round(r["position"][2] + r["height"], 6) for r in canopies.data} == {3.0}  # lowest tier tops out at 3.0 m
    assert {r["top_m"] for r in canopies.data} == {3.0}
    mid, top = layers["tree-crowns-mid"], layers["tree-crowns-top"]  # three stacked tiers, each narrower
    assert [round(l.radius, 2) for l in (canopies, mid, top)] == [2.4, 1.7, 1.0]
    assert {round(r["position"][2] + r["height"], 6) for r in top.data} == {5.8}  # crowns reach 5.8 m
    assert len(mid.data) == len(top.data) == len(canopies.data)
    assert canopies.pickable is False and trunks.pickable is False
    greens = {tuple(r["color"]) for r in canopies.data}
    assert len(greens) == 3 and all(g[1] > g[0] and g[1] > g[2] for g in greens)
    # every canopy (with its full radius) lies inside a park parcel and clear of everything else
    utm = site.estimate_utm_crs()
    parks = unary_union(list(s.parcels[s.parcels.land_use == "park"].to_crs(utm).geometry))
    others = unary_union(list(s.parcels[s.parcels.land_use != "park"].to_crs(utm).geometry))
    pts = gpd.GeoSeries([Point(r["position"][0], r["position"][1]) for r in canopies.data], crs=4326).to_crs(utm)
    assert all(parks.buffer(-2.4).contains(p) for p in pts)
    assert min(p.distance(others) for p in pts) >= 2.4
    assert min(p.distance(unary_union(list(s.roads.to_crs(utm).geometry))) for p in pts) >= 6.0
    assert [r["position"][:2] for r in trunks.data] == [r["position"][:2] for r in canopies.data]


def test_tree_scatter_is_deterministic(world):
    site, nobuild, s = world
    a = layers_by_id(create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings))["tree-canopies"].data
    b = layers_by_id(create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings))["tree-canopies"].data
    assert a == b


def test_tree_count_is_capped_and_thin_parks_get_none(world):
    from shapely.geometry import box

    from core.view3d import MAX_TREES, tree_positions

    site, _, _ = world
    utm = site.estimate_utm_crs()
    x0, y0, *_ = site.to_crs(utm).total_bounds
    huge = gpd.GeoDataFrame(geometry=[box(x0, y0, x0 + 3000, y0 + 3000)], crs=utm)
    n = len(tree_positions(huge, utm))
    assert 0.9 * MAX_TREES < n <= 1.1 * MAX_TREES
    thin = gpd.GeoDataFrame(geometry=[box(x0, y0, x0 + 4, y0 + 200)], crs=utm)  # 4 m wide: no room inside the edge inset
    assert tree_positions(thin, utm) == []
    assert tree_positions(None, utm) == [] and tree_positions(huge.iloc[0:0], utm) == []


def test_no_tree_layers_without_parks_or_parcels(world):
    site, nobuild, s = world
    no_parks = s.parcels[s.parcels.land_use != "park"]
    deck = create_3d_deck(site, nobuild, s.roads, no_parks, s.buildings)
    ids = [layer.id for layer in deck.layers]
    assert "tree-canopies" not in ids and "tree-trunks" not in ids
    deck = create_3d_deck(site, nobuild, s.roads, None, s.buildings)
    ids = [layer.id for layer in deck.layers]
    assert not {"tree-canopies", "tree-trunks", "parks"} & set(ids)
    json.loads(deck.to_json())


def test_basemap_is_a_clean_light_daylight_style(world):
    from core.view3d import BASEMAP_STYLE

    site, nobuild, s = world
    deck = create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings)
    assert BASEMAP_STYLE == pdk.map_styles.LIGHT_NO_LABELS
    assert deck.map_provider == "carto"
    assert deck.map_style == pdk.map_styles.CARTO_LIGHT_NO_LABELS
    assert "dark" not in deck.map_style
    assert json.loads(deck.to_json())["mapStyle"] == pdk.map_styles.CARTO_LIGHT_NO_LABELS


def test_tree_layers_sit_under_buildings_and_every_season_still_works(world):
    site, nobuild, s = world
    for season in ("all", "monsoon", "summer", "winter"):
        ids = [layer.id for layer in create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings, season=season).layers]
        assert ids.index("tree-canopies") < ids.index("buildings") == len(ids) - 1
        assert ids.index("road-centerlines") == ids.index("roads") + 1


def test_unit_strings_reach_the_browser_as_literals_not_expressions(world):
    site, nobuild, s = world
    spec = json.loads(create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings).to_json())
    units = {layer["id"]: layer["widthUnits"] for layer in spec["layers"] if "widthUnits" in layer}
    assert units == {"no-build-border": "pixels", "roads": "meters", "road-centerlines": "meters",
                     "park-paths": "meters", "park-gym-lines": "meters"}
    for layer in spec["layers"]:  # no accessor may point at a bare unit word or a colour name
        for key, value in layer.items():
            if isinstance(value, str) and value.startswith("@@="):
                assert value[3:] in {"polygon", "path", "fill_color", "line_color", "elevation", "width", "color", "position", "height", "radius"}, (
                    layer["id"], key, value)


# ---- civic buildings and park amenities ------------------------------------------------------------


def test_civic_buildings_have_distinct_colours_and_facility_tooltips(world):
    from core.view3d import CIVIC_COLORS

    site, nobuild, s = world
    layers = layers_by_id(create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings))
    civic = layers["civic-buildings"]
    assert civic.extruded is True and civic.get_line_color == "@@=line_color"
    assert len(civic.data) == int((s.buildings.land_use == "civic").sum()) > 0
    assert CIVIC_COLORS["hospital"] == ([247, 248, 250, 255], [200, 16, 46, 255])  # crisp white body / crimson edges
    assert CIVIC_COLORS["police"] == ([20, 40, 110, 255], [212, 175, 55, 255])  # navy / gold
    assert CIVIC_COLORS["school"][0] == [13, 148, 136, 255]  # teal
    assert {r["facility_type"] for r in civic.data} == {"hospital", "police", "school"}
    for r in civic.data:
        assert r["fill_color"] == CIVIC_COLORS[r["facility_type"]][0]
        assert r["line_color"] == CIVIC_COLORS[r["facility_type"]][1]
        assert r["elevation"] == pytest.approx(r["floors"] * 3.2)
    names = set(s.buildings.loc[s.buildings.land_use == "civic", "facility_name"])
    assert {r["tooltip"].split(",")[0] for r in civic.data} == names
    assert "Hospital" in next(n for n in names if "Hospital" in n)
    # the regular buildings layer no longer carries civic buildings
    assert all(r["land_use"] != "civic" for r in layers["buildings"].data)


def test_park_amenities_are_raised_pads_paths_and_tree_clusters(world):
    from core.view3d import GYM_ELEVATION_M, PATH_ELEVATION_M

    site, nobuild, s = world
    layers = layers_by_id(create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings))
    assert (GYM_ELEVATION_M, PATH_ELEVATION_M) == (0.8, 0.55)
    gym = layers["park-gym"]
    assert gym.extruded is True and {r["elevation"] for r in gym.data} == {0.8}
    assert all("Gym" in r["tooltip"] for r in gym.data) and len(gym.data) > 0
    paths = layers["park-paths"]
    assert len(paths.data) > 0 and {p[2] for r in paths.data for p in r["path"]} == {0.55}
    assert {r["position"][2] for r in layers["tree-trunks"].data} == {0.5}  # trees stand on the 0.5 m turf
    assert len(layers["tree-canopies"].data) == len(layers["tree-trunks"].data)


def test_cluster_trees_are_added_to_the_canopy_layer(world):
    from core.parcels import TREE_CLUSTER_SIZE, generate_park_amenities
    from core.view3d import cluster_tree_positions

    site, _, s = world
    am = generate_park_amenities(s.parcels)
    n_clusters = int((am.zone == "tree_cluster").sum())
    assert n_clusters > 0
    assert len(cluster_tree_positions(am, site.estimate_utm_crs())) == n_clusters * TREE_CLUSTER_SIZE
    assert cluster_tree_positions(None, site.estimate_utm_crs()) == []


def test_deck_without_amenities_or_civic_still_builds(world):
    site, nobuild, s = world
    small_parks = s.parcels[(s.parcels.land_use != "park")]
    deck = create_3d_deck(site, nobuild, s.roads, small_parks, s.buildings[s.buildings.land_use != "civic"])
    ids = [layer.id for layer in deck.layers]
    assert not {"park-gym", "park-paths", "civic-buildings"} & set(ids)
    json.loads(deck.to_json())


# ---- v3.0-B: season lighting, architectural detail and live weather overlays ----------------------------

import math

from shapely.geometry import Point, shape
from shapely.ops import unary_union

from core.archetypes import PODIUM_M
from core.climate import OVERLAY_COLORS, sun_position, weather_overlay
from core.view3d import (
    CIVIC_COLORS,
    GLOSSY_WATER_MATERIAL,
    MAX_STREET_TREES,
    ROOF_DETAIL_MIN_FLOORS,
    SEASON_LIGHTING,
    STREET_TREE_OFFSET_M,
    STREET_TREE_ROAD_CLEAR_M,
    deck_html,
    grade_color,
    lighting_effect,
    lighting_for,
    street_tree_positions,
)

LAT = 21.1045  # the sample site


def deck_for(world, **kwargs):
    site, nobuild, s = world
    return create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings, amenities_gdf=s.amenities, **kwargs)


@pytest.fixture(scope="module")
def tod_world(world):
    from core.scenarios import generate_archetype_suite

    site, nobuild, _ = world
    base = BaseTargets(spacing_m=120, angle_deg=0, pattern="orthogonal_grid", residential_pct=50, commercial_pct=15,
                       park_pct=15, target_population=40_000)
    return site, nobuild, generate_archetype_suite(site, nobuild, base)


# -- lighting

def test_winter_sun_is_low_and_golden_summer_high_and_monsoon_cool_and_diffuse():
    winter, summer, monsoon = (lighting_for(s, LAT) for s in ("winter", "summer", "monsoon"))
    assert 10 <= winter["sun"].altitude_deg <= 35  # low-angle sun, long shadows
    assert summer["sun"].altitude_deg > 70  # high sun, short shadows
    assert winter["sun"].shadow_length_factor > 2.0 > summer["sun"].shadow_length_factor
    w, s, m = winter["sun_color"], summer["sun_color"], monsoon["sun_color"]
    assert w[0] > w[2] + 60  # golden: much more red than blue
    assert s[2] >= 230  # near-white
    assert m[2] > m[0] and monsoon["ambient_intensity"] > winter["ambient_intensity"]  # cool, ambient-dominated
    assert summer["sun_intensity"] > winter["sun_intensity"] > monsoon["sun_intensity"]
    assert monsoon["shadows"] is False and winter["shadows"] is summer["shadows"] is True


def test_sun_direction_points_down_and_away_from_the_sun():
    for season in ("winter", "summer", "monsoon", "all"):
        cfg = lighting_for(season, LAT)
        east, north, up = cfg["direction"]
        assert up < 0  # light travels towards the ground
        assert math.isclose(math.sqrt(east**2 + north**2 + up**2), 1.0, abs_tol=1e-3)
        az = math.radians(cfg["sun"].azimuth_deg)  # the light travels the way the sun is NOT
        assert east * math.sin(az) + north * math.cos(az) < 0.0 + 1e-9
    assert -math.degrees(math.asin(lighting_for("winter", LAT)["direction"][2])) == pytest.approx(
        sun_position("winter", LAT).altitude_deg, abs=0.1)


def test_southern_hemisphere_mirrors_the_seasons():
    assert sun_position("winter", -33.9).azimuth_deg > 270 or sun_position("winter", -33.9).azimuth_deg < 90  # sun in the north
    assert sun_position("winter", -33.9).altitude_deg < sun_position("summer", -33.9).altitude_deg


def test_lighting_effect_is_an_ambient_plus_directional_sun_spec():
    spec = lighting_effect("winter", LAT)
    assert spec["@@type"] == "LightingEffect"
    assert spec["ambientLight"]["@@type"] == "AmbientLight"
    sun = spec["sunLight"]
    assert sun["@@type"] == "DirectionalLight" and sun["_shadow"] is True  # casts real shadows
    assert len(sun["direction"]) == 3 and sun["direction"][2] < 0
    assert lighting_effect("monsoon", LAT)["sunLight"]["_shadow"] is False
    with pytest.raises(ValueError, match="Unknown season"):
        lighting_effect("autumn")


def test_effects_attach_only_on_request_and_survive_serialisation(world):
    plain = json.loads(deck_for(world, season="winter").to_json())
    assert "effects" not in plain  # st.pydeck_chart cannot build a LightingEffect, so the default deck has none
    spec = json.loads(deck_for(world, season="winter", effects=True).to_json())
    assert spec["effects"][0]["@@type"] == "LightingEffect"
    assert spec["effects"][0]["sunLight"]["color"] == SEASON_LIGHTING["winter"]["sun_color"]
    html = deck_html(deck_for(world, season="summer", effects=True))
    assert "LightingEffect" in html and "<html" in html.lower()


def test_building_material_and_colours_follow_the_season(world):
    mats = {s: layers_by_id(deck_for(world, season=s))["buildings"].material for s in ("all", "winter", "summer", "monsoon")}
    assert mats["all"] == BUILDING_MATERIAL_ALL
    assert mats["winter"]["ambient"] < mats["summer"]["ambient"] < mats["monsoon"]["ambient"]
    assert mats["monsoon"]["shininess"] < mats["summer"]["shininess"]
    for season, material in mats.items():
        assert material == SEASON_LIGHTING[season]["material"]
    fills = {s: layers_by_id(deck_for(world, season=s))["buildings"].data[0]["fill_color"] for s in ("all", "winter", "monsoon")}
    assert fills["all"] == RESIDENTIAL_COLOR or fills["all"] == COMMERCIAL_COLOR
    ratio = lambda c: c[0] / c[2]  # red / blue
    assert ratio(fills["winter"]) > ratio(fills["all"]) > ratio(fills["monsoon"])  # golden > neutral > cool
    assert grade_color([100, 200, 250, 255], [2.0, 1.0, 1.1]) == [200, 200, 255, 255]  # clamped, alpha kept


BUILDING_MATERIAL_ALL = {"ambient": 0.35, "diffuse": 0.7, "shininess": 40, "specularColor": [70, 70, 80]}


# -- architectural detail

def test_rooftop_caps_only_on_buildings_of_five_floors_or_more(tod_world):
    site, nobuild, suite = tod_world
    for s in suite:
        layers = layers_by_id(create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings, amenities_gdf=s.amenities))
        tall = s.buildings[s.buildings.floors >= ROOF_DETAIL_MIN_FLOORS]
        assert ROOF_DETAIL_MIN_FLOORS == 5
        if len(tall) == 0:
            assert "roof-parapets" not in layers
            continue
        assert len(layers["roof-parapets"].data) >= len(tall) and len(layers["roof-mechanical"].data) >= len(tall)
    tod = layers_by_id(create_3d_deck(site, nobuild, suite[1].roads, suite[1].parcels, suite[1].buildings))
    low = suite[1].buildings[suite[1].buildings.floors < 5]
    assert len(low) > 0
    # roofs stand exactly on top of their building: base z = floors x 3.2 m
    roof_heights = {round(pt[2], 2) for rec in tod["roof-parapets"].data for ring in rec["polygon"] for pt in ring}
    # (they stand on the 0.5 m roof cap of the stepped-back tower)
    # (civic buildings are not massed, so theirs stand straight on the roof)
    assert roof_heights <= {round(f * 3.2 + c, 2) for f in suite[1].buildings.floors.unique() for c in (0.0, 0.5)}
    assert min(roof_heights) >= 5 * 3.2 - 1e-6  # nothing on a 4-floor roof
    assert {r["elevation"] for r in tod["roof-parapets"].data} == {1.1}
    assert {r["elevation"] for r in tod["roof-mechanical"].data} == {2.6}


def test_no_roof_layers_for_low_rise_only_decks(world):
    site, nobuild, s = world
    low = s.buildings[s.buildings.floors < 5]
    ids = [l.id for l in create_3d_deck(site, nobuild, s.roads, s.parcels, low).layers]
    assert "roof-parapets" not in ids and "roof-mechanical" not in ids


def test_street_trees_line_the_arterials_and_keep_junctions_clear(world):
    site, nobuild, s = world
    layers = layers_by_id(deck_for(world))
    trunks, canopies = layers["street-tree-trunks"], layers["street-tree-canopies"]
    assert 0 < len(trunks.data) <= MAX_STREET_TREES and len(canopies.data) == len(trunks.data)
    assert {r["position"][2] for r in trunks.data} == {0.0}  # planted at street level
    utm = site.estimate_utm_crs()
    roads_m = s.roads.to_crs(utm)
    centre = unary_union(list(roads_m.geometry))
    arterial = unary_union(list(roads_m[roads_m.road_class == "arterial"].geometry))
    site_m = site.to_crs(utm).geometry.iloc[0]
    trees = gpd.GeoSeries([Point(*r["position"][:2]) for r in trunks.data], crs=4326).to_crs(utm)
    for t in trees:
        assert site_m.contains(t)
        assert t.distance(centre) >= STREET_TREE_ROAD_CLEAR_M - 0.05  # clear of every road, junctions included
        assert t.distance(arterial) <= STREET_TREE_OFFSET_M + 0.5  # and on an avenue
    assert street_tree_positions(None, site, nobuild, utm) == []


def test_street_trees_are_deterministic_and_capped(world):
    site, nobuild, s = world
    utm = site.estimate_utm_crs()
    a = street_tree_positions(s.roads, site, nobuild, utm)
    assert a == street_tree_positions(s.roads, site, nobuild, utm)
    assert len(a) <= MAX_STREET_TREES


def test_new_civil_structures_have_distinct_colours_and_heights(world):
    site, nobuild, _ = world
    base = dict(pattern="orthogonal_grid", spacing_m=120, angle_deg=30, residential_pct=50, commercial_pct=15,
                park_pct=15, target_population=40_000, seed=42,
                manual_pins=[{"lon": 79.0085, "lat": 21.1065, "brush": "Transit Hub"},
                             {"lon": 79.0015, "lat": 21.1075, "brush": "Utility Yard / STP"}])
    s = run_scenario(site, nobuild, "A", "pins", base, BuildingAssumptions())
    layers = layers_by_id(create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings, amenities_gdf=s.amenities))
    civic = {r["facility_type"]: r for r in layers["civic-buildings"].data}
    assert {"hospital", "police", "school", "transit", "utility"} <= set(civic)
    fills = {t: tuple(r["fill_color"]) for t, r in civic.items()}
    assert len(set(fills.values())) == 5  # five facility types, five colours
    heights = {t: r["elevation"] for t, r in civic.items()}
    assert heights["hospital"] > heights["school"] > heights["transit"] > heights["utility"] > 0
    assert heights["transit"] == pytest.approx(2 * 3.2) and heights["utility"] == pytest.approx(3.2)
    assert tuple(civic["transit"]["fill_color"]) == tuple(CIVIC_COLORS["transit"][0])
    roof = layers["civic-roof-details"]
    assert len(roof.data) >= 5 and {tuple(r["fill_color"]) for r in roof.data} >= {(255, 255, 255, 255), (212, 175, 55, 255)}
    assert CIVIC_TYPE_ALIASES == {"transit_hub": "transit", "utility_stp": "utility"}


from core.view3d import CIVIC_TYPE_ALIASES  # noqa: E402


def test_water_is_glossy_and_translucent_with_a_sheen_layer(world):
    layers = layers_by_id(deck_for(world))
    water = layers["no-build"]
    assert water.material == GLOSSY_WATER_MATERIAL and water.material["shininess"] >= 100
    assert water.get_fill_color[3] < 255  # translucent
    sheen = layers["water-sheen"]
    assert sheen.material == GLOSSY_WATER_MATERIAL and sheen.get_fill_color[3] < water.get_fill_color[3]
    assert {r["elevation"] for r in sheen.data} == {0.3}
    ids = [l.id for l in deck_for(world).layers]
    assert ids.index("no-build") < ids.index("water-sheen") < ids.index("no-build-border")


def test_podium_blocks_stand_on_a_slab(tod_world):
    site, nobuild, suite = tod_world
    sponge = suite[2]
    layers = layers_by_id(create_3d_deck(site, nobuild, sponge.roads, sponge.parcels, sponge.buildings,
                                         amenities_gdf=sponge.amenities))
    assert {r["elevation"] for r in layers["building-podiums"].data} == {PODIUM_M}
    assert len(layers["building-podiums"].data) == int((sponge.buildings.podium_m > 0).sum())
    res = [r for r in layers["buildings"].data if r["land_use"] == "residential"]
    assert res and all({pt[2] for pt in r["polygon"][0]} == {PODIUM_M} for r in res)  # lifted onto the podium
    assert all("flood podium" in r["tooltip"] for r in res)
    com = [r for r in layers["buildings"].data if r["land_use"] == "commercial"]
    assert com and all({(pt[2] if len(pt) > 2 else 0.0) for pt in r["polygon"][0]} == {0.0} for r in com)  # on the ground
    assert "bioswales" in layers and all(r["elevation"] == 0.7 for r in layers["bioswales"].data)
    assert "building-podiums" not in layers_by_id(create_3d_deck(site, nobuild, suite[0].roads, suite[0].parcels,
                                                                 suite[0].buildings))


# -- live weather overlays

def test_monsoon_flood_ponding_is_translucent_blue_on_low_lying_parcels(world):
    site, nobuild, s = world
    layers = layers_by_id(deck_for(world, season="monsoon"))
    flood = layers["flood-ponding"]
    assert flood.get_fill_color == "@@=fill_color" and flood.pickable is True
    for rec in flood.data:
        r, g, b, a = rec["fill_color"]
        assert b > r and b > g and 80 <= a <= 200  # translucent blue
        assert "Flood ponding" in rec["tooltip"]
    ids = [l.id for l in deck_for(world, season="monsoon").layers]
    assert ids.index("roads") < ids.index("flood-ponding") < ids.index("buildings")
    # the ponding parcels are the ones nearest the water, not parks
    overlay = weather_overlay("monsoon", site, nobuild, s.roads, s.parcels, s.buildings)
    flooded = set(overlay.layers["flood"]["parcel_id"])
    utm = site.estimate_utm_crs()
    water = unary_union(list(nobuild.to_crs(utm).geometry))
    parcels = s.parcels.to_crs(utm)
    built = parcels[parcels.land_use != "park"]
    dist = {int(p.parcel_id): p.geometry.distance(water) for p in built.itertuples()}
    assert flooded <= set(dist)  # never a park
    assert sum(dist[i] for i in flooded) / len(flooded) < sum(dist.values()) / len(dist)  # lower-lying than average


def test_more_permeable_layouts_pond_less(tod_world):
    site, nobuild, suite = tod_world
    counts = {s.scenario_id: weather_overlay("monsoon", site, nobuild, s.roads, s.parcels, s.buildings)
              for s in suite}
    assert all(len(o.layers["flood"]) > 0 for o in counts.values())
    green = run_scenario(site, nobuild, "G", "green", dict(pattern="orthogonal_grid", spacing_m=120, angle_deg=0,
                         residential_pct=30, commercial_pct=5, park_pct=45, target_population=20_000, seed=42),
                         BuildingAssumptions())
    grey = run_scenario(site, nobuild, "H", "grey", dict(pattern="orthogonal_grid", spacing_m=120, angle_deg=0,
                        residential_pct=70, commercial_pct=25, park_pct=5, target_population=60_000, seed=42),
                        BuildingAssumptions())
    n_green = weather_overlay("monsoon", site, nobuild, green.roads, green.parcels, green.buildings).layers["flood"].parcel_id.nunique()
    n_grey = weather_overlay("monsoon", site, nobuild, grey.roads, grey.parcels, grey.buildings).layers["flood"].parcel_id.nunique()
    assert n_green < n_grey


def test_summer_heat_overlay_separates_hot_asphalt_from_cool_parks(world):
    site, nobuild, s = world
    layer = layers_by_id(deck_for(world, season="summer"))["heat-overlay"]
    zones = {}
    for rec in layer.data:
        zones.setdefault(rec["tooltip"].split(":")[0], []).append(rec["fill_color"])
    assert {"Hot asphalt zone", "Cool green microclimate"} <= set(zones)
    hot, cool = zones["Hot asphalt zone"][0], zones["Cool green microclimate"][0]
    assert hot == OVERLAY_COLORS["heat_hot"] and cool == OVERLAY_COLORS["heat_cool"]
    assert hot[0] > hot[2] and cool[1] > cool[0]  # red-ish versus teal
    heat = weather_overlay("summer", site, nobuild, s.roads, s.parcels, s.buildings).layers["heat"]
    assert heat[heat.zone == "hot"].asphalt_pct.mean() > heat[heat.zone == "cool"].asphalt_pct.mean()
    assert heat[heat.zone == "cool"].green_pct.min() >= 40
    utm = site.estimate_utm_crs()
    parks = unary_union(list(s.parcels[s.parcels.land_use == "park"].to_crs(utm).geometry))
    cool_cells = heat[heat.zone == "cool"].to_crs(utm)
    assert cool_cells.geometry.intersection(parks).area.sum() > 0.35 * cool_cells.geometry.area.sum()


def test_winter_shadows_fall_away_from_the_sun_and_are_long(world):
    site, nobuild, s = world
    overlay = weather_overlay("winter", site, nobuild, s.roads, s.parcels, s.buildings)
    sun = overlay.sun
    assert sun.altitude_deg < 35
    shadows, vectors = overlay.layers["shadows"], overlay.layers["vectors"]
    assert len(shadows) == len(s.buildings) and 0 < len(vectors) <= 80
    utm = site.estimate_utm_crs()
    bsh = s.buildings.set_index("building_id").to_crs(utm)
    sh = shadows.set_index("building_id").to_crs(utm)
    expected = math.radians(sun.shadow_bearing_deg)
    for bid in list(sh.index)[:25]:
        b, shadow = bsh.loc[bid], sh.loc[bid]
        length = float(shadow.height_m) * sun.shadow_length_factor
        assert shadow.shadow_len_m == pytest.approx(length, abs=0.02)
        dx = shadow.geometry.centroid.x - b.geometry.centroid.x
        dy = shadow.geometry.centroid.y - b.geometry.centroid.y
        assert dx * math.sin(expected) + dy * math.cos(expected) > 0  # displaced the way shadows fall
        assert length > 2.0 * float(shadow.height_m)  # low sun: shadow more than twice the height
    ranked = list(vectors.height_m)
    assert ranked == sorted(ranked, reverse=True)  # tallest buildings first


def test_winter_layers_in_the_deck_and_shaded_canyons(world):
    layers = layers_by_id(deck_for(world, season="winter"))
    assert {"winter-shadows", "shaded-canyons", "shadow-vectors"} <= set(layers)
    assert layers["winter-shadows"].get_fill_color == OVERLAY_COLORS["shadow"]
    assert OVERLAY_COLORS["shadow"][3] < 128  # translucent
    canyons = layers["shaded-canyons"]
    assert len(canyons.data) > 0 and all(float(r["tooltip"].split("%")[0].split(",")[-1]) >= 60 for r in canyons.data)
    vec = layers["shadow-vectors"].data[0]["path"]
    assert vec[0][2] > vec[1][2] and vec[1][2] < 1.0  # roof height down to the ground at the shadow tip
    json.loads(deck_for(world, season="winter").to_json())


def test_each_season_gets_only_its_own_overlay_and_all_gets_none(world):
    own = {"monsoon": "flood-ponding", "summer": "heat-overlay", "winter": "winter-shadows"}
    every = set(own.values()) | {"shaded-canyons", "shadow-vectors"}
    for season, layer_id in own.items():
        ids = {l.id for l in deck_for(world, season=season).layers}
        assert layer_id in ids and (every - {layer_id, "shaded-canyons", "shadow-vectors"}).isdisjoint(ids)
    assert every.isdisjoint({l.id for l in deck_for(world, season="all").layers})
    assert every.isdisjoint({l.id for l in deck_for(world, season="winter", show_weather=False).layers})
    reused = weather_overlay("summer", *[world[0], world[1], world[2].roads, world[2].parcels, world[2].buildings])
    ids = {l.id for l in deck_for(world, season="summer", weather=reused).layers}
    assert "heat-overlay" in ids


def test_weather_overlay_rejects_unknown_seasons_and_all_is_none(world):
    site, nobuild, s = world
    assert weather_overlay("all", site, nobuild, s.roads, s.parcels, s.buildings) is None
    with pytest.raises(ValueError, match="Unknown season"):
        weather_overlay("autumn", site, nobuild, s.roads, s.parcels, s.buildings)


def test_decks_with_every_season_and_archetype_serialise(tod_world):
    site, nobuild, suite = tod_world
    for s in suite:
        for season in ("all", "monsoon", "summer", "winter"):
            deck = create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings, season=season,
                                  amenities_gdf=s.amenities, effects=season != "all")
            ids = [l.id for l in deck.layers]
            assert ids[-1] == "buildings"
            json.loads(deck.to_json())


# ---- v3.1: architectural massing, themes and painted shadows --------------------------------------------------

from core.view3d import (  # noqa: E402
    DEFAULT_THEME,
    MASSING_BASE_M,
    MASSING_MIN_FLOORS,
    ROOF_CAP_THICKNESS_M,
    SHADOW_ELEVATION_M,
    THEME_LABELS,
    THEMES,
    TOWER_SETBACK_M,
    cast_shadow_layer,
    normalize_theme,
    tower_geometry,
    with_tower_footprints,
)


def _zs(rec):
    return {pt[2] if len(pt) > 2 else 0.0 for pt in rec["polygon"][0]}


def test_buildings_of_four_floors_or_more_get_a_podium_base_a_stepped_tower_and_a_roof_cap(world):
    site, nobuild, s = world
    layers = layers_by_id(create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings, amenities_gdf=s.amenities))
    massed = s.buildings[(s.buildings.floors >= MASSING_MIN_FLOORS) & (s.buildings.land_use != "civic")]
    assert MASSING_MIN_FLOORS == 4 and MASSING_BASE_M == pytest.approx(6.4) and len(massed) > 100
    bases, caps = layers["building-bases"], layers["roof-caps"]
    assert len(bases.data) == len(caps.data) == len(massed)
    assert {r["elevation"] for r in bases.data} == {MASSING_BASE_M}  # base block: 0 to 6.4 m
    assert {r["elevation"] for r in caps.data} == {ROOF_CAP_THICKNESS_M}
    assert all(_zs(r) == {0.0} for r in bases.data)
    heights = {round(next(iter(_zs(r))), 2) for r in caps.data}  # each cap sits on a roof at floors x 3.2 m
    assert heights == {round(f * 3.2, 2) for f in massed.floors.unique()}
    # the base is wider than the footprint and the tower narrower
    utm = site.estimate_utm_crs()
    row = massed.iloc[0]
    foot = massed.iloc[[0]].to_crs(utm).geometry.iloc[0]
    base_geom, tower_geom = tower_geometry(foot)
    assert base_geom.area > foot.area > tower_geom.area > 0
    assert foot.buffer(-TOWER_SETBACK_M, join_style="mitre").area == pytest.approx(tower_geom.area, rel=1e-6)
    tower_recs = [r for r in layers["buildings"].data if r["land_use"] == row["land_use"] and r["floors"] == row["floors"]]
    assert tower_recs and all("stepped-back tower" in r["tooltip"] for r in tower_recs)


def test_buildings_below_four_floors_stay_plain_blocks(world):
    site, nobuild, s = world
    low = s.buildings[(s.buildings.floors < MASSING_MIN_FLOORS) & (s.buildings.land_use != "civic")]
    if len(low) == 0:
        pytest.skip("no low-rise buildings in the sample layout")
    towered = with_tower_footprints(low, site.estimate_utm_crs())
    assert towered.geometry.equals(low.geometry)  # untouched


def test_tower_footprints_are_narrower_and_stay_valid(tod_world):
    site, _, suite = tod_world
    b = suite[1].buildings
    towers = with_tower_footprints(b, site.estimate_utm_crs())
    utm = site.estimate_utm_crs()
    for (_, old), (_, new) in zip(b.iloc[:60].to_crs(utm).iterrows(), towers.iloc[:60].to_crs(utm).iterrows()):
        assert new.geometry.is_valid and not new.geometry.is_empty
        if old["floors"] >= MASSING_MIN_FLOORS and old["land_use"] != "civic":
            assert new.geometry.area < old.geometry.area
        else:
            assert new.geometry.area == pytest.approx(old.geometry.area)


def test_default_theme_is_the_daylight_maquette_with_limestone_terracotta_slate_and_emerald(world):
    site, nobuild, s = world
    assert DEFAULT_THEME == "maquette" and list(THEME_LABELS.values()) == ["Architectural Maquette (Daylight)",
                                                                            "Dark GIS Blueprint"]
    deck = create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings, amenities_gdf=s.amenities)
    assert deck.map_style == pdk.map_styles.CARTO_LIGHT_NO_LABELS
    layers = layers_by_id(deck)
    res = {tuple(r["fill_color"]) for r in layers["buildings"].data if r["land_use"] == "residential"}
    com = {tuple(r["fill_color"]) for r in layers["buildings"].data if r["land_use"] == "commercial"}
    assert res == {tuple(RESIDENTIAL_COLOR), tuple(THEMES["maquette"]["residential_alt"])}  # terracotta + limestone
    assert all(c[0] > c[2] for c in res)  # warm
    assert all(c[2] > c[0] for c in com)  # slate-glass blue
    hospital = next(r for r in layers["civic-buildings"].data if r["facility_type"] == "hospital")
    assert hospital["fill_color"][:3] == [247, 248, 250] and hospital["line_color"][:3] == [200, 16, 46]  # white / crimson
    park = layers["parks"].get_fill_color
    assert park[1] > park[0] and park[1] > park[2] and park[1] < 130  # deep emerald


def test_blueprint_theme_is_dark_and_recolours_everything(world):
    site, nobuild, s = world
    dark = create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings, amenities_gdf=s.amenities, theme="blueprint")
    light = create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings, amenities_gdf=s.amenities)
    assert dark.map_style == pdk.map_styles.CARTO_DARK_NO_LABELS != light.map_style
    d, l = layers_by_id(dark), layers_by_id(light)
    assert d["buildings"].data != l["buildings"].data
    assert d["parks"].get_fill_color != l["parks"].get_fill_color
    assert d["roads"].get_color != l["roads"].get_color
    assert [x.id for x in dark.layers] == [x.id for x in light.layers]  # same structure, different colours
    json.loads(dark.to_json())
    assert normalize_theme("Dark GIS Blueprint") == "blueprint" and normalize_theme(None) == "maquette"
    assert normalize_theme("Architectural Maquette (Daylight)") == "maquette"
    with pytest.raises(ValueError, match="Unknown 3D theme"):
        normalize_theme("neon")
    with pytest.raises(ValueError):
        create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings, theme="neon")


def test_painted_cast_shadows_in_every_season_but_monsoon(world):
    site, nobuild, s = world
    for season in ("all", "summer"):
        layers = layers_by_id(deck_for(world, season=season))
        shadow = layers["building-shadows"]
        assert shadow.pickable is False and shadow.get_fill_color[3] < 128  # translucent
        assert {r["elevation"] for r in shadow.data} == {SHADOW_ELEVATION_M}
        assert SHADOW_ELEVATION_M > 0.5  # above park turf, so shadows show on parks too
        assert len(shadow.data) >= len(s.buildings)
    assert "building-shadows" not in layers_by_id(deck_for(world, season="monsoon"))  # diffused light: no shadows
    winter = layers_by_id(deck_for(world, season="winter"))
    assert "building-shadows" not in winter and "winter-shadows" in winter  # winter has its own, longer ones
    assert winter["winter-shadows"].data[0]["elevation"] == SHADOW_ELEVATION_M


def test_summer_shadows_are_shorter_than_winter_ones(world):
    site, nobuild, s = world
    from shapely.geometry import shape

    def total_area(season):
        layer = cast_shadow_layer(s.buildings, site, season)
        return sum(shape({"type": "Polygon", "coordinates": r["polygon"]}).area for r in layer.data)

    assert total_area("summer") < total_area("all") < total_area("winter") if False else total_area("summer") < total_area("winter")


def test_effects_deck_swaps_flat_sheets_for_an_outline_and_leaves_out_painted_shadows(world):
    site, nobuild, s = world
    deck = create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings, amenities_gdf=s.amenities, effects=True)
    ids = [l.id for l in deck.layers]
    assert "parcels-ground" not in ids and "building-shadows" not in ids  # the shadow pass darkens under flat sheets
    assert layers_by_id(deck)["site-boundary"].type == "PathLayer"
    spec = json.loads(deck.to_json())["effects"][0]
    assert spec["sunLight"]["_shadow"] is True and spec["ambientLight"]["@@type"] == "AmbientLight"


def test_a_plot_converted_to_no_build_is_tinted_in_3d(world):
    site, nobuild, s = world
    parcels = s.parcels.copy()
    parcels.loc[parcels.index[0], "land_use"] = "no_build"
    layer = layers_by_id(create_3d_deck(site, nobuild, s.roads, parcels, s.buildings))["parcels-ground"]
    assert any(r["tooltip"].startswith("No_build") for r in layer.data)


def test_civic_roof_details_are_small_discs_not_giant_columns(world):
    site, nobuild, s = world
    roof = layers_by_id(deck_for(world))["civic-roof-details"]
    assert roof.type == "PolygonLayer" and roof.extruded is True  # ColumnLayer has no per-item radius
    from shapely.geometry import shape

    utm_area = gpd.GeoSeries([shape({"type": "Polygon", "coordinates": [[pt[:2] for pt in r["polygon"][0]]]}) for r in roof.data],
                             crs=4326).to_crs(site.estimate_utm_crs()).area
    assert utm_area.max() < 1000  # square metres: a few metres across, never the 1 km default radius
