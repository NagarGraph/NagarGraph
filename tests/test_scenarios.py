import json
from pathlib import Path

import geopandas as gpd
import pytest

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
