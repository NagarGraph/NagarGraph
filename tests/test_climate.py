"""Hand-verified tests for the seasonal indices.

Synthetic site (metres, UTM 44N, origin at the south-west corner)::

    site 200 x 200 = 40,000 m²;   no-build strip x 91..95, y 10..30 = 80 m²   -> net 39,920 m²
    road: one secondary street (0,100)-(200,100), half-width 4 m              -> right-of-way 1,600 m²
    buildings: three 20 x 20 m = 1,200 m², floors 4, 4, 3
    parcels (90 x 90): P0 residential, P1 residential, P2 commercial, P3 park
"""

import geopandas as gpd
import pytest
from pyproj import CRS
from shapely.affinity import translate
from shapely.geometry import LineString, box

from core.climate import (
    CLIMATE_DISCLAIMER,
    SEASONS,
    evaluate_all_seasons,
    evaluate_seasonal_performance,
    flatten_seasonal,
)

UTM = CRS.from_epsg(32644)
X0, Y0 = 500_000.0, 2_330_000.0


def gdf(geoms, **cols):
    return gpd.GeoDataFrame(cols, geometry=[translate(g, X0, Y0) for g in geoms], crs=UTM).to_crs(4326)


SITE = gdf([box(0, 0, 200, 200)])
STRIP = gdf([box(91, 10, 95, 30)])
ROAD = gdf([LineString([(0, 100), (200, 100)])], road_class=["secondary"])
PARCELS = gdf(
    [box(0, 0, 90, 90), box(110, 0, 200, 90), box(0, 110, 90, 200), box(110, 110, 200, 200)],
    parcel_id=[0, 1, 2, 3],
    land_use=["residential", "residential", "commercial", "park"],
)


def buildings(floors=(4, 4, 3)):
    geoms = [box(10, 10, 30, 30), box(130, 10, 150, 30), box(10, 130, 30, 150)]
    return gdf(geoms, land_use=["residential", "residential", "commercial"], floors=list(floors))


def run(season, nobuild=STRIP, roads=ROAD, parcels=PARCELS, blds=None, **kw):
    blds = buildings() if blds is None else blds
    return evaluate_seasonal_performance(SITE, nobuild, roads, parcels, blds, season, **kw)


# ---- Monsoon ----------------------------------------------------------------


def test_monsoon_imperviousness_hand_calc():
    r = run("monsoon")
    # (1,600 road right-of-way + 1,200 building footprints) / 39,920 net = 0.070140
    assert r.metrics["impervious_area_m2"] == pytest.approx(2800.0, abs=0.01)
    assert r.metrics["impervious_ratio_pct"] == pytest.approx(7.01, abs=0.01)
    assert not any("Runoff" in w for w in r.warnings)


def test_monsoon_water_buffer_hand_calc():
    r = run("monsoon")
    # P0 is 1 m and P1 is 15 m from the strip (both built, both < 20 m); P2 is 80 m away; P3 is a park.
    assert r.metrics["built_parcels_in_buffer"] == 2
    assert r.metrics["water_buffer_safety_pct"] == pytest.approx(50.0, abs=0.01)
    assert any("2 built parcel(s)" in w and "50.00%" in w for w in r.warnings)


def test_monsoon_flood_resilience_score_hand_calc():
    r = run("monsoon")
    # 100 x (0.6 x (1 - 0.070140) + 0.4 x 0.50) = 75.79
    assert r.metrics["flood_resilience_score"] == pytest.approx(75.79, abs=0.01)
    assert r.score == r.metrics["flood_resilience_score"]


def test_monsoon_runoff_warning_above_65_percent():
    one_parcel = gdf([box(0, 0, 200, 160)], parcel_id=[0], land_use=["residential"])
    big = gdf([box(0, 0, 200, 140)], land_use=["residential"], floors=[4])  # 28,000 m²
    road = gdf([LineString([(0, 170), (200, 170)])], road_class=["secondary"])  # 8 m x 200 m = 1,600 m²
    r = run("monsoon", nobuild=None, roads=road, parcels=one_parcel, blds=big)
    # (28,000 + 1,600) / 40,000 = 0.74
    assert r.metrics["impervious_ratio_pct"] == pytest.approx(74.0, abs=0.01)
    assert any("Runoff warning" in w and "74.00%" in w for w in r.warnings)
    assert r.metrics["water_buffer_safety_pct"] == pytest.approx(100.0)  # no water zones
    assert any("No no-build zones" in n for n in r.notes)
    # 100 x (0.6 x 0.26 + 0.4 x 1.0) = 55.60
    assert r.metrics["flood_resilience_score"] == pytest.approx(55.6, abs=0.01)


def test_monsoon_threshold_is_strictly_above_65_percent():
    one_parcel = gdf([box(0, 0, 200, 160)], parcel_id=[0], land_use=["residential"])
    # 26,000 m² building, no road: 26,000 / 40,000 = 0.65 exactly -> no warning
    exact = gdf([box(0, 0, 200, 130)], land_use=["residential"], floors=[4])
    r = run("monsoon", nobuild=None, roads=None, parcels=one_parcel, blds=exact)
    assert r.metrics["impervious_ratio_pct"] == pytest.approx(65.0, abs=0.01)
    assert r.warnings == []


# ---- Summer -----------------------------------------------------------------


def test_summer_green_cooling_hand_calc():
    r = run("summer")
    # (8,100 park + 200 m of road x 3 m trees = 600) / 39,920 = 0.217936
    assert r.metrics["park_area_m2"] == pytest.approx(8100.0, abs=0.01)
    assert r.metrics["street_tree_area_m2"] == pytest.approx(600.0, abs=0.01)
    assert r.metrics["green_cooling_coverage_pct"] == pytest.approx(21.79, abs=0.01)
    assert r.metrics["heat_island_index"] == pytest.approx(0.0, abs=0.01)  # 0.0701 - 0.5 x 0.2179 < 0
    # 100 x (0.6 x min(1, 0.217936 / 0.30) + 0.4 x 1.0) = 83.59
    assert r.metrics["thermal_comfort_score"] == pytest.approx(83.59, abs=0.01)
    assert r.warnings == []


def test_summer_low_green_share_warns():
    no_parks = gdf(
        [box(0, 0, 90, 90), box(110, 0, 200, 90)], parcel_id=[0, 1], land_use=["residential", "residential"]
    )
    r = run("summer", parcels=no_parks)
    # trees only: 600 / 39,920 = 0.015030
    assert r.metrics["green_cooling_coverage_pct"] == pytest.approx(1.50, abs=0.01)
    assert r.metrics["heat_island_index"] == pytest.approx(6.26, abs=0.01)  # 100 x (0.070140 - 0.007515)
    assert r.metrics["thermal_comfort_score"] == pytest.approx(40.50, abs=0.01)
    assert any("Heat warning" in w and "1.50%" in w for w in r.warnings)


# ---- Winter -----------------------------------------------------------------


def test_winter_aspect_ratio_hand_calc_no_warning():
    r = run("winter", road_spacing_m=100)
    # heights 12.8, 12.8, 9.6 -> mean 11.7333 m; 11.7333 / 100 = 0.117333; score 100 x (1 - 0.117333) = 88.27
    assert r.metrics["avg_building_height_m"] == pytest.approx(11.7333, abs=0.0001)
    assert r.metrics["aspect_ratio"] == pytest.approx(0.1173, abs=0.0001)
    assert r.metrics["open_space_exposure_score"] == pytest.approx(88.27, abs=0.01)
    assert r.warnings == []


def test_winter_tall_buildings_on_narrow_streets_warn():
    tall = buildings(floors=(12, 12, 12))  # 38.4 m each
    r = run("winter", blds=tall, road_spacing_m=60)
    assert r.metrics["avg_building_height_m"] == pytest.approx(38.4, abs=0.001)
    assert r.metrics["aspect_ratio"] == pytest.approx(0.64, abs=0.001)
    assert r.metrics["open_space_exposure_score"] == pytest.approx(36.0, abs=0.01)
    assert any("Low-sunlight warning" in w and "0.64" in w for w in r.warnings)


def test_winter_warning_threshold_is_aspect_ratio_half():
    six = buildings(floors=(6, 6, 6))  # 19.2 m
    assert run("winter", blds=six, road_spacing_m=40).warnings == []  # 0.48
    assert run("winter", blds=six, road_spacing_m=36).warnings != []  # 0.533


def test_winter_estimates_spacing_when_not_given():
    r = run("winter")
    # one 200 m road over 39,920 m² net: spacing ~ 2 x 39,920 / 200 = 399.2 m
    assert r.metrics["road_spacing_m"] == pytest.approx(399.2, abs=0.01)
    assert any("estimated" in n for n in r.notes)


def test_winter_without_buildings_is_fully_exposed():
    empty = gpd.GeoDataFrame(columns=["land_use", "floors"], geometry=[], crs=4326)
    r = run("winter", blds=empty, road_spacing_m=100)
    assert r.metrics["avg_building_height_m"] == 0
    assert r.metrics["open_space_exposure_score"] == pytest.approx(100.0)


# ---- Shared behaviour -------------------------------------------------------


def test_assumptions_are_marked_conceptual():
    for season in SEASONS:
        r = run(season, road_spacing_m=100)
        assert "conceptual" in r.assumptions_dict["status"]
        assert set(r.assumptions_dict) >= {"status", "monsoon", "summer", "winter"}
        assert r.disclaimer == CLIMATE_DISCLAIMER and "conceptual" in r.disclaimer
    assert run("monsoon").assumptions_dict["monsoon"]["water_buffer_m"] == 20.0


def test_all_seasons_and_flattened_keys():
    results = evaluate_all_seasons(SITE, STRIP, ROAD, PARCELS, buildings(), road_spacing_m=100)
    assert set(results) == set(SEASONS)
    assert results["monsoon"].metrics == run("monsoon").metrics
    flat = flatten_seasonal(results)
    assert flat["monsoon_impervious_ratio_pct"] == pytest.approx(7.01, abs=0.01)
    assert flat["winter_open_space_exposure_score"] == pytest.approx(88.27, abs=0.01)
    assert flat["seasonal_warning_count"] == 1  # the two built parcels near the water
    assert all(isinstance(v, float) for v in flat.values())


def test_degenerate_inputs_do_not_crash():
    nothing = evaluate_all_seasons(SITE, None, None, None, None)
    flat = flatten_seasonal(nothing)
    assert all(v == v and abs(v) != float("inf") for v in flat.values())  # finite, no NaN
    assert nothing["monsoon"].metrics["impervious_ratio_pct"] == 0
    blocked = evaluate_all_seasons(SITE, gdf([box(-10, -10, 210, 210)]), None, None, None)
    assert any("No developable area" in w for w in blocked["monsoon"].warnings)
    with pytest.raises(ValueError, match="Unknown season"):
        run("autumn")
    with pytest.raises(ValueError, match="empty"):
        evaluate_seasonal_performance(gpd.GeoDataFrame(geometry=[], crs=4326), None, None, None, None)
