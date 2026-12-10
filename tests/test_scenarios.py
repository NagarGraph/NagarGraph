import json
from pathlib import Path

import geopandas as gpd
import pytest

from core.buildings import BuildingAssumptions

from core.scenarios import (
    BaseTargets,
    boost_park,
    generate_scenario_suite,
    scenario_from_dict,
    scenario_from_json,
    scenario_to_json,
    tradeoff_scores,
)
from core.validation import load_and_analyze

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample_site.geojson"
BASE = BaseTargets(
    spacing_m=120, angle_deg=0, pattern="orthogonal_grid",
    residential_pct=50, commercial_pct=15, park_pct=15, target_population=40_000,
)


@pytest.fixture(scope="module")
def world():
    a = load_and_analyze(SAMPLE)
    site = gpd.GeoDataFrame(geometry=[a.site], crs=4326)
    nobuild = gpd.GeoDataFrame(geometry=a.no_build, crs=4326)
    return site, nobuild, generate_scenario_suite(site, nobuild, BASE)


def test_three_distinct_scenarios(world):
    _, _, suite = world
    assert [s.scenario_id for s in suite] == ["A", "B", "C"]
    assert [s.name for s in suite] == ["Baseline Orthogonal", "Rotated Tight Grid", "Green-Priority Offset"]
    a, b, c = suite
    assert a.inputs["spacing_m"] == 120 and a.inputs["angle_deg"] == 0
    assert b.inputs["angle_deg"] == 30 and b.inputs["spacing_m"] == pytest.approx(96)  # 120 x 0.8
    assert c.inputs["pattern"] == "offset_grid" and c.inputs["spacing_m"] == pytest.approx(138)  # 120 x 1.15
    assert c.inputs["park_pct"] == pytest.approx(20)  # 15 + 5 pp
    assert c.inputs["residential_pct"] + c.inputs["commercial_pct"] + c.inputs["park_pct"] == pytest.approx(80)
    fingerprints = {tuple(s.roads.geometry.to_wkb()) for s in suite}
    assert len(fingerprints) == 3
    assert len({s.metrics["road_length_m"] for s in suite}) == 3
    assert b.metrics["road_intersection_nodes"] > a.metrics["road_intersection_nodes"]  # tighter grid
    assert c.metrics["landuse_park_actual_pct"] > a.metrics["landuse_park_actual_pct"]


def test_suite_is_reproducible(world):
    site, nobuild, suite = world
    again = generate_scenario_suite(site, nobuild, BASE)
    for x, y in zip(suite, again):
        assert x.metrics == y.metrics
        assert x.warnings == y.warnings
        assert x.roads.equals(y.roads)
        assert x.parcels.equals(y.parcels)
        assert x.buildings.equals(y.buildings)


def test_identical_metric_keys(world):
    _, _, suite = world
    keys = [set(s.metrics) for s in suite]
    assert keys[0] == keys[1] == keys[2]
    assert {"landuse_park_actual_pct", "violation_total_m2", "road_components", "population_delta_pct"} <= keys[0]
    json.dumps(suite[0].metrics)  # JSON-safe


@pytest.mark.parametrize("idx", [0, 1, 2])
def test_json_round_trip(world, idx):
    _, _, suite = world
    s = suite[idx]
    text = scenario_to_json(s)
    back = scenario_from_json(text)
    assert back.metrics == s.metrics
    assert back.inputs == s.inputs
    assert back.warnings == s.warnings
    assert back.assumptions == s.assumptions
    assert (back.scenario_id, back.name) == (s.scenario_id, s.name)
    for layer in ("roads", "parcels", "buildings"):
        a, b = getattr(s, layer), getattr(back, layer)
        assert len(a) == len(b) > 0
        assert b.crs.to_epsg() == 4326
        assert b.geometry.geom_equals_exact(a.geometry.reset_index(drop=True), 1e-9).all()
    assert list(back.parcels.land_use) == list(s.parcels.land_use)
    assert back.parcels.area_m2.sum() == pytest.approx(s.parcels.area_m2.sum())


def test_export_follows_contract_shape(world):
    d = json.loads(scenario_to_json(world[2][0]))
    assert {"scenario_id", "crs", "metrics", "warnings", "layout"} <= set(d)
    assert d["layout"]["type"] == "FeatureCollection"
    types = {f["properties"]["type"] for f in d["layout"]["features"]}
    assert {"roads".rstrip("s"), "building", "residential", "commercial", "park"} <= types


def test_import_rejects_bad_files():
    with pytest.raises(ValueError):
        scenario_from_json("not json")
    with pytest.raises(ValueError):
        scenario_from_dict({"format": "other"})
    with pytest.raises(ValueError):
        scenario_from_dict({"format": "nagargraph.scenario", "version": 99})
    with pytest.raises(ValueError):
        scenario_from_dict({"format": "nagargraph.scenario", "version": 1})


def test_boost_park():
    assert boost_park(50, 15, 15) == (pytest.approx(46.15), pytest.approx(13.85), 20)
    assert boost_park(2, 1, 10) == (0, 0, 13)  # cannot take more than residential + commercial


def test_tradeoff_weights(world):
    _, _, suite = world
    green_only = {r["scenario_id"]: r["weighted_score"] for r in
                  tradeoff_scores(suite, {"population_fit": 0, "green_space": 1, "connectivity": 0})}
    assert green_only["C"] >= green_only["A"]
    zero = tradeoff_scores(suite, {"population_fit": 0, "green_space": 0, "connectivity": 0})
    assert all(r["weighted_score"] == 0 for r in zero)
    equal = tradeoff_scores(suite, {"population_fit": 1, "green_space": 1, "connectivity": 1})
    assert all(0 <= r["weighted_score"] <= 1 for r in equal)
    with pytest.raises(ValueError):
        tradeoff_scores(suite, {"population_fit": -1})


def test_comparison_rows_and_csv(world):
    import csv
    import io

    from core.scenarios import comparison_csv, comparison_rows

    _, _, suite = world
    rows = comparison_rows(suite)
    assert all(len(values) == 3 for _, _, values in rows)
    sections = {section for section, _, _ in rows}
    assert {"Land-use shares", "Population capacity vs target", "Road connectivity"} <= sections
    parsed = list(csv.reader(io.StringIO(comparison_csv(suite))))
    assert parsed[0] == ["Section", "Metric", "A: Baseline Orthogonal", "B: Rotated Tight Grid", "C: Green-Priority Offset"]
    assert len(parsed) == len(rows) + 1
    assert all(len(r) == 5 for r in parsed)
    by_metric = {r[1]: r[2:] for r in parsed[1:]}
    assert by_metric["Connected components (ideal 1)"] == ["1", "2", "1"]  # matches Scenario metrics
    assert by_metric["Road spacing (m)"] == ["120", "96", "138"]


def test_layout_geojson_export(world):
    from core.scenarios import layout_geojson

    _, _, suite = world
    one = layout_geojson(suite[0])
    assert one["type"] == "FeatureCollection"
    expected = len(suite[0].roads) + len(suite[0].parcels) + len(suite[0].buildings)
    assert len(one["features"]) == expected
    allfc = layout_geojson(suite)
    assert len(allfc["features"]) == sum(len(s.roads) + len(s.parcels) + len(s.buildings) for s in suite)
    assert {f["properties"]["scenario_id"] for f in allfc["features"]} == {"A", "B", "C"}
    assert {f["properties"]["layer"] for f in allfc["features"]} == {"roads", "parcels", "buildings"}
    json.dumps(allfc)  # serialisable


def test_seasonal_metrics_in_every_scenario_and_round_trip(world):
    from core.climate import SEASONS

    _, _, suite = world
    seasonal_keys = [{k for k in s.metrics if k.startswith(SEASONS)} for s in suite]
    assert seasonal_keys[0] == seasonal_keys[1] == seasonal_keys[2]
    assert {"monsoon_impervious_ratio_pct", "monsoon_water_buffer_safety_pct", "monsoon_flood_resilience_score",
            "summer_green_cooling_coverage_pct", "summer_heat_island_index", "summer_thermal_comfort_score",
            "winter_aspect_ratio", "winter_open_space_exposure_score"} <= seasonal_keys[0]
    for s in suite:
        assert set(s.seasonal_warnings) == set(SEASONS)
        assert "conceptual" in s.seasonal_assumptions["status"]
        back = scenario_from_json(scenario_to_json(s))
        assert back.metrics == s.metrics
        assert back.seasonal_warnings == s.seasonal_warnings
        assert back.seasonal_assumptions == s.seasonal_assumptions
    # winter spacing comes from each scenario's own road spacing
    assert [s.metrics["winter_road_spacing_m"] for s in suite] == [120, 96, 138]


def test_old_files_without_seasonal_block_still_load(world):
    import json as _json

    from core.scenarios import scenario_to_dict

    d = scenario_to_dict(world[2][0])
    d.pop("seasonal")
    back = scenario_from_dict(_json.loads(_json.dumps(d)))
    assert back.seasonal_warnings == {} and back.seasonal_assumptions == {}


def test_comparison_rows_by_season(world):
    from core.scenarios import comparison_csv, comparison_rows

    _, _, suite = world
    sections = lambda season: {sec for sec, _, _ in comparison_rows(suite, season)}  # noqa: E731
    monsoon_only = {s for s in sections("monsoon") if s.startswith("Seasonal")}
    assert monsoon_only == {"Seasonal: Monsoon (Heavy Rain) (conceptual heuristics)"}
    assert len([s for s in sections("all") if s.startswith("Seasonal")]) == 3
    assert not [s for s in sections("winter") if "Monsoon" in s or "Summer" in s]
    assert "Flood resilience score" in comparison_csv(suite, "monsoon")
    assert "Flood resilience score" not in comparison_csv(suite, "winter")
    assert all(len(v) == 3 for _, _, v in comparison_rows(suite, "summer"))
    with pytest.raises(ValueError, match="Unknown season"):
        comparison_rows(suite, "autumn")


# ---- v3.0-B: masterplan archetypes ---------------------------------------------------------------------

from dataclasses import replace

from shapely.geometry import Point
from shapely.ops import unary_union

from core.archetypes import (
    ARCHETYPE_LABELS,
    ARCHETYPES,
    BIOSWALE_WIDTH_M,
    PODIUM_M,
    SPONGE_RIPARIAN_M,
    TOD_LOWRISE_FLOORS,
    TOD_TOWER_MAX_FLOORS,
    TOD_TOWER_MIN_FLOORS,
    normalize_archetype,
)
from core.scenarios import comparison_csv, comparison_rows, derive_inputs, generate_archetype_suite, run_scenario


@pytest.fixture(scope="module")
def archetypes(world):
    site, nobuild, _ = world
    return site, nobuild, generate_archetype_suite(site, nobuild, BASE)


def utm_of(site):
    return site.estimate_utm_crs()


def test_archetype_registry_and_validation():
    assert ARCHETYPES == ("balanced", "tod", "sponge")
    assert list(ARCHETYPE_LABELS.values()) == ["Balanced Grid", "Transit-Oriented Development (TOD)",
                                               "Sponge-City (Flood-Resilient)"]
    for code, label in ARCHETYPE_LABELS.items():  # codes and labels both work, None means balanced
        assert normalize_archetype(code) == code and normalize_archetype(label) == code
    assert normalize_archetype(None) == "balanced"
    with pytest.raises(ValueError, match="Unknown archetype"):
        normalize_archetype("garden city")
    with pytest.raises(ValueError, match="Unknown archetype"):
        replace(BASE, archetype="garden city")
    assert BASE.archetype == "balanced"


def test_archetype_suite_is_a_b_c_with_identical_roads_and_shares(archetypes):
    _, _, suite = archetypes
    assert [s.scenario_id for s in suite] == ["A", "B", "C"]
    assert [s.name for s in suite] == list(ARCHETYPE_LABELS.values())
    assert [s.inputs["archetype"] for s in suite] == list(ARCHETYPES)
    roads = {tuple(s.roads.geometry.to_wkb()) for s in suite}
    assert len(roads) == 1  # same grid for all three
    assert len({(s.inputs["residential_pct"], s.inputs["spacing_m"], s.inputs["target_population"]) for s in suite}) == 1
    keys = [set(s.metrics) for s in suite]
    assert keys[0] == keys[1] == keys[2]


def test_balanced_archetype_matches_the_plain_scenario(world, archetypes):
    _, _, plain = world
    balanced = archetypes[2][0]
    assert balanced.metrics["population_estimated"] == plain[0].metrics["population_estimated"]
    assert balanced.buildings.floors.tolist() == plain[0].buildings.floors.tolist()
    assert (balanced.buildings.podium_m == 0).all() and balanced.metrics["transit_hubs"] == 0


def test_derive_inputs_carries_the_archetype_to_every_variant():
    for sid, name, inputs in derive_inputs(replace(BASE, archetype="tod")):
        assert inputs["archetype"] == "tod"
    assert all(i["archetype"] == "balanced" for _, _, i in derive_inputs(BASE))


def test_grid_variant_suite_applies_the_selected_archetype(world):
    site, nobuild, _ = world
    suite = generate_scenario_suite(site, nobuild, replace(BASE, archetype="sponge"))
    assert all(s.inputs["archetype"] == "sponge" for s in suite)
    assert all(s.metrics["riparian_buffer_m"] == SPONGE_RIPARIAN_M for s in suite)


# -- TOD

def test_tod_builds_one_transit_hub_and_8_to_12_floor_towers(archetypes):
    _, _, suite = archetypes
    balanced, tod, _ = suite
    assert tod.metrics["transit_hubs"] == 1
    hub = tod.buildings[tod.buildings.facility_type == "transit"]
    assert len(hub) == 1 and int(hub.floors.iloc[0]) == 2
    built = tod.buildings[tod.buildings.land_use.isin(["residential", "commercial"])]
    towers = built[built.floors >= TOD_TOWER_MIN_FLOORS]
    assert len(towers) > 20 and towers.floors.max() <= TOD_TOWER_MAX_FLOORS
    assert towers.floors.min() >= TOD_TOWER_MIN_FLOORS
    assert tod.metrics["tower_buildings"] == len(towers) and tod.metrics["max_floors"] <= TOD_TOWER_MAX_FLOORS
    assert balanced.metrics["tower_buildings"] == 0  # the standard layout stays mid-rise
    assert tod.metrics["population_estimated"] > 1.2 * balanced.metrics["population_estimated"]  # high density
    assert tod.metrics["floor_area_ratio"] > balanced.metrics["floor_area_ratio"]


def test_tod_density_tapers_from_the_hub_outwards_and_to_low_rise_near_water(archetypes):
    site, nobuild, suite = archetypes
    tod = suite[1]
    utm = utm_of(site)
    b = tod.buildings.to_crs(utm)
    b = b[b.land_use.isin(["residential", "commercial"])]
    hub = tod.buildings[tod.buildings.facility_type == "transit"].to_crs(utm).geometry.iloc[0].centroid
    d_hub = b.geometry.centroid.distance(hub)
    near, mid, far = (b[d_hub <= 150].floors.mean(), b[(d_hub > 150) & (d_hub <= 300)].floors.mean(),
                      b[d_hub > 400].floors.mean())
    assert near > far and near >= TOD_TOWER_MIN_FLOORS - 1  # the core is high-rise, the edge is not
    water = unary_union(list(nobuild.to_crs(utm).geometry))
    d_water = b.geometry.distance(water)
    beside_water = b[d_water <= 25]
    assert len(beside_water) > 0
    assert beside_water.floors.max() < TOD_TOWER_MIN_FLOORS  # no towers at the pond
    assert beside_water.floors.mean() <= 3.5 and beside_water.floors.mean() < near  # low-rise there, towers in the core
    assert (b.floors <= TOD_LOWRISE_FLOORS).sum() == tod.metrics["lowrise_buildings"] > 0  # genuine 2-floor stock
    # tapering is gradual, not a cliff: every floor count from the lowest to 8 appears
    assert set(range(TOD_LOWRISE_FLOORS, TOD_TOWER_MIN_FLOORS + 1)) <= set(b.floors)


def test_tod_towers_line_the_main_arterial(archetypes):
    site, _, suite = archetypes
    tod = suite[1]
    utm = utm_of(site)
    roads = tod.roads.to_crs(utm)
    arterial = unary_union(list(roads[roads.road_class == "arterial"].geometry))
    b = tod.buildings.to_crs(utm)
    b = b[b.land_use.isin(["residential", "commercial"])]
    on_art = b[b.geometry.distance(arterial) <= 25]
    off = b[b.geometry.distance(arterial) > 25]
    assert on_art.floors.mean() > off.floors.mean()


def test_a_placed_transit_hub_replaces_the_automatic_one(world):
    site, nobuild, _ = world
    inputs = derive_inputs(replace(BASE, archetype="tod", pins=((79.0085, 21.1065, "Transit Hub"),)))[0][2]
    s = run_scenario(site, nobuild, "A", "tod pin", inputs, BuildingAssumptions())
    assert s.metrics["transit_hubs"] == 1
    hub = s.buildings[s.buildings.facility_type == "transit"]
    assert len(hub) == 1 and bool(hub.locked.iloc[0])  # the user's, not an extra automatic one
    utm = utm_of(site)
    tall = s.buildings[s.buildings.floors >= TOD_TOWER_MIN_FLOORS].to_crs(utm)
    pin = gpd.GeoSeries([Point(79.0085, 21.1065)], crs=4326).to_crs(utm).iloc[0]
    assert tall.geometry.distance(pin).min() < 150  # towers gather around the placed hub


def test_locked_pins_keep_their_floors_under_tod(world):
    site, nobuild, _ = world
    inputs = derive_inputs(replace(BASE, archetype="tod", pins=((79.0015, 21.1075, "Landmark Tower (12 floors)"),)))[0][2]
    s = run_scenario(site, nobuild, "A", "tod tower pin", inputs, BuildingAssumptions())
    locked = s.buildings[s.buildings.locked == True]  # noqa: E712
    assert len(locked) == 1 and int(locked.floors.iloc[0]) == 12 and float(locked.podium_m.iloc[0]) == 0.0


# -- Sponge-City

def test_sponge_keeps_a_40_m_green_buffer_along_water(archetypes):
    site, nobuild, suite = archetypes
    balanced, _, sponge = suite
    utm = utm_of(site)
    water = unary_union(list(nobuild.to_crs(utm).geometry))

    def built_near_water(s, metres):
        p = s.parcels.to_crs(utm)
        p = p[p.land_use.isin(["residential", "commercial", "civic"])]
        return int((p.geometry.distance(water) <= metres).sum())

    assert SPONGE_RIPARIAN_M == 40.0 and sponge.metrics["riparian_buffer_m"] == 40.0
    assert built_near_water(sponge, SPONGE_RIPARIAN_M) == 0  # nothing built inside the widened buffer
    assert built_near_water(balanced, SPONGE_RIPARIAN_M) > 0  # whereas the standard layout builds there
    parks = sponge.parcels.to_crs(utm)
    ring = parks[(parks.geometry.distance(water) <= SPONGE_RIPARIAN_M)]
    assert len(ring) > 0 and (ring.land_use == "park").all()
    assert sponge.metrics["monsoon_water_buffer_safety_pct"] == pytest.approx(100.0)
    assert sponge.metrics["monsoon_built_parcels_in_buffer"] == 0
    assert sponge.metrics["monsoon_flood_resilience_score"] >= balanced.metrics["monsoon_flood_resilience_score"]


def test_sponge_buffer_is_deliberate_green_not_a_land_use_deviation(archetypes):
    _, _, suite = archetypes
    sponge = suite[2]
    for use in ("residential", "commercial", "park"):
        assert abs(sponge.metrics[f"landuse_{use}_deviation_pp"]) < 5.0
    assert sponge.metrics["landuse_park_actual_pct"] >= suite[0].metrics["landuse_park_actual_pct"] - 0.5
    assert not any("deviat" in w.lower() for w in sponge.warnings)


def test_sponge_raises_residential_blocks_on_a_podium(archetypes):
    _, _, suite = archetypes
    balanced, _, sponge = suite
    b = sponge.buildings
    res = b[b.land_use == "residential"]
    assert len(res) > 100 and (res.podium_m == PODIUM_M).all() and PODIUM_M == pytest.approx(3.2)
    assert (b[b.land_use != "residential"].podium_m == 0).all()
    assert sponge.metrics["podium_buildings"] == len(res)
    # a podium raises the building without adding floor area or floors
    assert res.floors.mean() == pytest.approx(balanced.buildings[balanced.buildings.land_use == "residential"].floors.mean(), abs=0.05)
    assert ((b.floor_area_m2 - b.footprint_area_m2 * b.floors).abs() < 0.01).all()


def test_sponge_adds_bioswale_corridors_inside_the_riparian_parks(archetypes):
    site, nobuild, suite = archetypes
    balanced, _, sponge = suite
    swales = sponge.amenities[sponge.amenities.zone == "bioswale"]
    assert len(swales) > 0 and (swales.area_m2 > 10).all()
    assert (balanced.amenities.zone == "bioswale").sum() == 0
    utm = utm_of(site)
    parks = unary_union(list(sponge.parcels[sponge.parcels.land_use == "park"].to_crs(utm).geometry))
    inside = swales.to_crs(utm).geometry.intersection(parks).area.sum()
    assert inside == pytest.approx(swales.area_m2.sum(), rel=0.02)  # the swale lies within park land
    water = unary_union(list(nobuild.to_crs(utm).geometry))
    mid = swales.to_crs(utm).geometry.distance(water)
    assert mid.min() > 5 and mid.max() < SPONGE_RIPARIAN_M + BIOSWALE_WIDTH_M  # follows the middle of the buffer
    assert sponge.metrics["bioswale_length_m"] == pytest.approx(swales.area_m2.sum() / BIOSWALE_WIDTH_M, rel=0.01)
    assert sponge.metrics["bioswale_length_m"] > 300
    assert balanced.metrics["bioswale_length_m"] == 0.0
    # and the gym / path micro-zones keep working next to them
    assert (sponge.amenities.zone == "gym_court").sum() > 0


def test_sponge_without_water_falls_back_to_park_axis_corridors(world):
    site, _, _ = world
    inputs = derive_inputs(replace(BASE, archetype="sponge"))[0][2]
    s = run_scenario(site, None, "A", "no water", inputs, BuildingAssumptions())
    assert s.metrics["riparian_buffer_m"] == 40.0 and s.metrics["podium_buildings"] > 0
    swales = s.amenities[s.amenities.zone == "bioswale"]
    assert len(swales) > 0  # corridors through the larger parks instead
    assert s.metrics["monsoon_water_buffer_safety_pct"] == 100.0


# -- comparison, export and round trip

def test_comparison_table_shows_the_archetype_and_its_effects(archetypes):
    _, _, suite = archetypes
    rows = {(sec, label): values for sec, label, values in comparison_rows(suite)}
    assert rows[("Inputs", "Masterplan archetype")] == list(ARCHETYPE_LABELS.values())
    assert rows[("Masterplan archetype effects", "Transit hubs")] == ["0", "1", "0"]
    towers = [int(x) for x in rows[("Masterplan archetype effects", "Towers (8+ floors)")]]
    assert towers[0] == 0 < towers[1] and towers[2] == 0
    assert rows[("Masterplan archetype effects", "Riparian green buffer (m)")] == ["0", "0", "40"]
    podiums = [int(x) for x in rows[("Masterplan archetype effects", "Residential blocks on flood podium")]]
    assert podiums[0] == podiums[1] == 0 < podiums[2]
    assert [float(x.replace(",", "")) for x in rows[("Masterplan archetype effects", "Bioswale corridor length (m)")]][2] > 300
    assert "Transit-Oriented Development (TOD)" in comparison_csv(suite)


@pytest.mark.parametrize("idx", [1, 2])
def test_archetype_scenarios_survive_the_json_round_trip(archetypes, idx):
    _, _, suite = archetypes
    s = suite[idx]
    back = scenario_from_json(scenario_to_json(s))
    assert back.inputs["archetype"] == ARCHETYPES[idx] and back.metrics == s.metrics
    assert list(back.buildings.floors) == list(s.buildings.floors)
    assert list(back.buildings.podium_m) == list(s.buildings.podium_m)
    assert set(back.parcels.facility_type.dropna()) == set(s.parcels.facility_type.dropna())


def test_archetype_scenarios_are_reproducible(archetypes, world):
    site, nobuild, suite = archetypes
    again = generate_archetype_suite(site, nobuild, BASE)
    for x, y in zip(suite, again):
        assert x.metrics == y.metrics and x.buildings.equals(y.buildings) and x.parcels.equals(y.parcels)


def test_old_scenario_files_without_archetype_fields_still_load(world):
    _, _, suite = world
    import json as _json
    d = _json.loads(scenario_to_json(suite[0]))
    del d["inputs"]["archetype"]
    for f in d["layout"]["features"]:
        f["properties"].pop("podium_m", None)
    for k in ("max_floors", "podium_buildings", "riparian_buffer_m"):
        d["metrics"].pop(k)
    back = scenario_from_dict(d)
    rows = comparison_rows([back])  # missing fields fall back to neutral values
    assert dict(((a, b), v) for a, b, v in rows)[("Inputs", "Masterplan archetype")] == ["Balanced Grid"]
