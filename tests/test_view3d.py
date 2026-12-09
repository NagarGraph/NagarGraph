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
    assert ids == ["site-boundary", "parcels-ground", "parks", "no-build", "roads", "buildings"]
    assert ids[-1] == "buildings"  # extruded buildings are drawn last, on top
    json.loads(deck.to_json())  # the whole deck serialises


def test_buildings_are_extruded_with_correct_elevation_and_colour(world):
    site, nobuild, s = world
    layer = layers_by_id(create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings))["buildings"]
    assert layer.extruded is True
    assert layer.wireframe is True
    assert layer.material  # lighting enabled
    assert layer.get_elevation == "@@=elevation"
    assert len(layer.data) >= len(s.buildings) > 0
    assert BUILDING_COLORS["residential"] == RESIDENTIAL_COLOR
    assert BUILDING_COLORS["commercial"] == COMMERCIAL_COLOR
    uses = set()
    for rec in layer.data:
        assert rec["elevation"] == pytest.approx(rec["floors"] * 3.2)
        assert rec["fill_color"] == BUILDING_COLORS[rec["land_use"]]
        uses.add(rec["land_use"])
    assert uses == {"residential", "commercial"}
    expected = sorted(round(f * 3.2, 4) for f in s.buildings["floors"])
    assert sorted(round(r["elevation"], 4) for r in layer.data) == expected


def test_flat_layers_and_colours(world):
    site, nobuild, s = world
    layers = layers_by_id(create_3d_deck(site, nobuild, s.roads, s.parcels, s.buildings))
    for name in ("site-boundary", "parcels-ground", "parks", "no-build"):
        assert layers[name].extruded is False
    parks = layers["parks"]
    assert parks.get_fill_color == PARK_COLOR
    assert PARK_COLOR[1] > PARK_COLOR[0] and PARK_COLOR[1] > PARK_COLOR[2]  # green dominant
    assert len(parks.data) == int((s.parcels.land_use == "park").sum())
    roads = layers["roads"]
    assert roads.type == "PathLayer"
    assert len(roads.data) == len(s.roads)
    assert {r["width"] for r in roads.data} == {12.0, 8.0}
    no_build = layers["no-build"]
    assert len(no_build.data) == len(nobuild)
    assert no_build.get_fill_color[3] < 255  # translucent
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
