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
                   "no-build", "no-build-border", "roads", "road-centerlines", "tree-trunks", "tree-canopies",
                   "civic-buildings", "buildings"]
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
        assert rec["fill_color"] == BUILDING_COLORS[rec["land_use"]]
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
    assert PARK_COLOR == [46, 184, 92, 235]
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
    assert canopies.type == "ColumnLayer" and canopies.disk_resolution == 6  # hexagon
    assert len(canopies.data) == len(trunks.data) > 100
    assert len(canopies.data) <= 1500
    assert {round(r["position"][2] + r["height"], 6) for r in canopies.data} == {4.5}  # canopy tops at 4.5 m
    assert {r["top_m"] for r in canopies.data} == {4.5}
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
                assert value[3:] in {"polygon", "path", "fill_color", "line_color", "elevation", "width", "color", "position", "height"}, (
                    layer["id"], key, value)


# ---- civic buildings and park amenities ------------------------------------------------------------


def test_civic_buildings_have_distinct_colours_and_facility_tooltips(world):
    from core.view3d import CIVIC_COLORS

    site, nobuild, s = world
    layers = layers_by_id(create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings))
    civic = layers["civic-buildings"]
    assert civic.extruded is True and civic.get_line_color == "@@=line_color"
    assert len(civic.data) == int((s.buildings.land_use == "civic").sum()) > 0
    assert CIVIC_COLORS["hospital"] == ([200, 16, 46, 255], [255, 255, 255, 255])  # crimson / white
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
