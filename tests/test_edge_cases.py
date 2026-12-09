"""Edge-case sites: narrow L shape, tiny site, constraint-heavy site, degenerate inputs.

Sites are defined in metres (UTM 44N, origin near Nagpur) and converted to
EPSG:4326 GeoJSON, so expected areas can be checked by hand.
"""

import json
import math

import geopandas as gpd
import pytest
from pyproj import CRS
from shapely.affinity import translate
from shapely.geometry import MultiPolygon, Polygon, box, mapping

from core.buildings import BuildingAssumptions
from core.metrics import compute_constraint_violation
from core.roads import estimate_utm_crs, generate_road_network
from core.scenarios import (
    BaseTargets,
    generate_scenario_suite,
    run_scenario,
    scenario_from_json,
    scenario_to_json,
)
from core.validation import ValidationError, analyze_site, load_geojson

UTM = CRS.from_epsg(32644)
X0, Y0 = 500_000.0, 2_330_000.0
BASE = BaseTargets(
    spacing_m=100, angle_deg=0, pattern="orthogonal_grid",
    residential_pct=50, commercial_pct=15, park_pct=15, target_population=5_000,
)


def to_wgs(geom):
    return gpd.GeoSeries([translate(geom, X0, Y0)], crs=UTM).to_crs(4326).iloc[0]


def feature(kind, geom):
    return {"type": "Feature", "properties": {"type": kind}, "geometry": mapping(to_wgs(geom))}


def collection(site, no_build=()):
    return {
        "type": "FeatureCollection",
        "features": [feature("site", site)] + [feature("no_build", z) for z in no_build],
    }


def prepare(site, no_build=()):
    analysis = analyze_site(collection(site, no_build))
    site_gdf = gpd.GeoDataFrame(geometry=[analysis.site], crs=4326)
    nobuild_gdf = gpd.GeoDataFrame(geometry=analysis.no_build, crs=4326)
    return analysis, site_gdf, nobuild_gdf


L_SHAPE = Polygon([(0, 0), (600, 0), (600, 60), (60, 60), (60, 600), (0, 600)])  # 68,400 m²
SMALL = box(0, 0, 300, 300)  # 90,000 m²
HEAVY_SITE = box(0, 0, 1000, 1000)
HEAVY_ZONES = [box(0, 0, 1000, 250), box(0, 250, 400, 750)]  # 250,000 + 200,000 = 45%
TWO_ISLANDS = MultiPolygon([box(0, 0, 300, 300), box(500, 0, 800, 300)])  # 180,000 m²
SITE_WITH_HOLE = Polygon(box(0, 0, 600, 600).exterior.coords, [box(200, 200, 400, 400).exterior.coords])

CASES = {
    "l_shape": (L_SHAPE, [], 68_400.0),
    "small_300m": (SMALL, [], 90_000.0),
    "constraint_heavy": (HEAVY_SITE, HEAVY_ZONES, 550_000.0),
    "two_islands": (TWO_ISLANDS, [], 180_000.0),
    "site_with_hole": (SITE_WITH_HOLE, [], 320_000.0),
}


def assert_finite(metrics: dict):
    for key, value in metrics.items():
        assert isinstance(value, (int, float)), key
        assert math.isfinite(value), f"{key} is {value}"


@pytest.mark.parametrize("name", CASES)
def test_net_area_hand_check(name):
    site, zones, expected = CASES[name]
    analysis, _, _ = prepare(site, zones)
    assert analysis.net_area_m2 == pytest.approx(expected, rel=0.005)


@pytest.mark.parametrize("name", CASES)
def test_full_pipeline_on_edge_site(name):
    site, zones, _ = CASES[name]
    analysis, site_gdf, nobuild_gdf = prepare(site, zones)
    suite = generate_scenario_suite(site_gdf, nobuild_gdf, BASE)
    assert [s.scenario_id for s in suite] == ["A", "B", "C"]
    utm = estimate_utm_crs(site_gdf)
    site_m = site_gdf.to_crs(utm).geometry.iloc[0]
    for s in suite:
        assert_finite(s.metrics)
        assert len(s.roads) > 0
        assert len(s.parcels) > 0
        assert not s.parcels.geometry.is_empty.any()
        assert s.parcels.geometry.is_valid.all()
        assert s.roads.geometry.is_valid.all()
        assert s.metrics["violation_total_m2"] < 0.01
        assert s.parcels.to_crs(utm).within(site_m.buffer(0.01)).all()
        assert s.parcels.area_m2.sum() <= analysis.net_area_m2 + 1.0
        back = scenario_from_json(scenario_to_json(s))
        assert back.metrics == s.metrics
        assert (len(back.roads), len(back.parcels), len(back.buildings)) == (
            len(s.roads), len(s.parcels), len(s.buildings),
        )


def test_l_shape_roads_follow_the_narrow_arms():
    _, site_gdf, nobuild_gdf = prepare(L_SHAPE)
    roads, _ = generate_road_network(site_gdf, nobuild_gdf, 100, 0)
    utm = estimate_utm_crs(site_gdf)
    inner = site_gdf.to_crs(utm).geometry.iloc[0].buffer(-0.5)
    assert roads.to_crs(utm).within(inner).all()


def test_constraint_heavy_has_no_violations_in_any_layer():
    _, site_gdf, nobuild_gdf = prepare(HEAVY_SITE, HEAVY_ZONES)
    s = run_scenario(site_gdf, nobuild_gdf, "A", "t", dict(
        pattern="orthogonal_grid", spacing_m=100, angle_deg=15, residential_pct=50,
        commercial_pct=15, park_pct=15, target_population=5_000, seed=42,
    ), BuildingAssumptions())
    report = compute_constraint_violation(
        nobuild_gdf, s.roads, s.parcels, s.buildings, estimate_utm_crs(site_gdf)
    )
    assert report.total_m2 < 0.01
    assert s.metrics["net_developable_area_m2"] == pytest.approx(550_000, rel=0.005)


@pytest.mark.parametrize("spacing", [20, 40, 300, 1000])
@pytest.mark.parametrize("pattern", ["orthogonal_grid", "offset_grid"])
def test_extreme_spacing_on_small_site(spacing, pattern):
    _, site_gdf, nobuild_gdf = prepare(SMALL)
    base = BaseTargets(spacing, 45, pattern, 50, 15, 15, 5_000)
    for s in generate_scenario_suite(site_gdf, nobuild_gdf, base):
        assert_finite(s.metrics)
        assert s.metrics["violation_total_m2"] < 0.01


def test_site_fully_covered_by_no_build_yields_empty_result_not_a_crash():
    _, site_gdf, nobuild_gdf = prepare(SMALL, [box(-10, -10, 310, 310)])
    s = run_scenario(site_gdf, nobuild_gdf, "A", "t", dict(
        pattern="orthogonal_grid", spacing_m=100, angle_deg=0, residential_pct=50,
        commercial_pct=15, park_pct=15, target_population=5_000, seed=42,
    ), BuildingAssumptions())
    assert len(s.parcels) == 0 and len(s.buildings) == 0
    assert s.metrics["population_estimated"] == 0
    assert s.metrics["net_developable_area_m2"] == pytest.approx(0, abs=0.01)
    assert_finite(s.metrics)
    assert any("infeasible" in w for w in s.warnings)
    back = scenario_from_json(scenario_to_json(s))
    assert len(back.parcels) == 0


def test_zero_park_and_zero_commercial_targets():
    _, site_gdf, nobuild_gdf = prepare(SMALL)
    base = BaseTargets(100, 0, "orthogonal_grid", 100, 0, 0, 5_000)
    for s in generate_scenario_suite(site_gdf, nobuild_gdf, base):
        assert_finite(s.metrics)
        assert s.metrics["landuse_commercial_actual_pct"] == pytest.approx(0, abs=0.5)


# ---- Malformed input ------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    ["", "   ", "not json", "[]", "{}", '{"type": "Feature"}', '{"type": "FeatureCollection"}',
     '{"type": "FeatureCollection", "features": "nope"}'],
)
def test_malformed_geojson_gives_validation_error(text):
    with pytest.raises(ValidationError):
        analyze_site(load_geojson(text))


def test_empty_feature_collection_and_wrong_geometry_types():
    with pytest.raises(ValidationError, match="No site boundary"):
        analyze_site({"type": "FeatureCollection", "features": []})
    point = {"type": "Feature", "properties": {"type": "site"}, "geometry": {"type": "Point", "coordinates": [79, 21]}}
    with pytest.raises(ValidationError, match="Polygon"):
        analyze_site({"type": "FeatureCollection", "features": [point]})
    bad = {"type": "Feature", "properties": {"type": "site"}, "geometry": {"type": "Polygon", "coordinates": "x"}}
    with pytest.raises(ValidationError):
        analyze_site({"type": "FeatureCollection", "features": [bad]})
    no_props = {"type": "Feature", "properties": None, "geometry": mapping(to_wgs(SMALL))}
    with pytest.raises(ValidationError, match="No site boundary"):
        analyze_site({"type": "FeatureCollection", "features": [no_props]})


def test_non_utf8_bytes_and_missing_file_are_friendly(tmp_path):
    with pytest.raises(ValidationError):
        load_geojson(b"\xff\xfe\x00bad")
    with pytest.raises(ValidationError):
        load_geojson(tmp_path / "missing.geojson")
    json.dumps(collection(SMALL))  # fixture itself is serialisable
