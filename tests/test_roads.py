from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import box

from core.roads import PATTERNS, estimate_utm_crs, generate_road_network
from core.validation import load_and_analyze

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample_site.geojson"


@pytest.fixture(scope="module")
def sample():
    a = load_and_analyze(SAMPLE)
    site = gpd.GeoDataFrame(geometry=[a.site], crs=4326)
    nobuild = gpd.GeoDataFrame(geometry=a.no_build, crs=4326)
    return site, nobuild


def test_estimate_utm_crs(sample):
    assert estimate_utm_crs(sample[0]).to_epsg() == 32644


@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("angle", [0, 30, 77])
def test_roads_inside_site(sample, pattern, angle):
    site, nobuild = sample
    roads, _ = generate_road_network(site, nobuild, 120, angle, pattern)
    assert len(roads) > 0
    assert roads.crs.to_epsg() == 4326
    assert roads.within(site.geometry.iloc[0]).all()


@pytest.mark.parametrize("pattern", PATTERNS)
def test_no_roads_cross_no_build(sample, pattern):
    site, nobuild = sample
    roads, _ = generate_road_network(site, nobuild, 60, 15, pattern)
    assert len(roads) > 0
    zone = nobuild.geometry.union_all()
    assert not roads.intersects(zone).any()


def test_patterns_differ(sample):
    site, nobuild = sample
    a, _ = generate_road_network(site, nobuild, 120, 0, "orthogonal_grid")
    b, _ = generate_road_network(site, nobuild, 120, 0, "offset_grid")
    assert not a.geometry.equals(b.geometry) or len(a) != len(b)
    assert a.length_m.sum() != pytest.approx(b.length_m.sum())


def test_angle_changes_output(sample):
    site, nobuild = sample
    a, _ = generate_road_network(site, nobuild, 120, 0)
    b, _ = generate_road_network(site, nobuild, 120, 45)
    assert not a.geometry.equals(b.geometry)


@pytest.mark.parametrize("pattern", PATTERNS)
def test_repeatable(sample, pattern):
    site, nobuild = sample
    a, wa = generate_road_network(site, nobuild, 100, 20, pattern, seed=7)
    b, wb = generate_road_network(site, nobuild, 100, 20, pattern, seed=7)
    assert a.equals(b)
    assert a.geometry.to_wkb().tolist() == b.geometry.to_wkb().tolist()
    assert wa == wb


def test_seed_changes_phase(sample):
    site, nobuild = sample
    a, _ = generate_road_network(site, nobuild, 100, 0, seed=1)
    b, _ = generate_road_network(site, nobuild, 100, 0, seed=2)
    assert not a.geometry.equals(b.geometry)


def test_no_nobuild_and_connected(sample):
    site, _ = sample
    roads, warning = generate_road_network(site, None, 120, 0)
    assert len(roads) > 0
    assert warning == ""
    assert set(roads.road_class) == {"arterial", "secondary"}


def test_disconnected_components_warning():
    site = gpd.GeoDataFrame(geometry=[box(79.0, 21.1, 79.0096, 21.109)], crs=4326)
    strip = gpd.GeoDataFrame(geometry=[box(78.99, 21.1043, 79.02, 21.1047)], crs=4326)
    roads, warning = generate_road_network(site, strip, 100, 0)
    assert len(roads) > 0
    assert "disconnected" in warning
    assert not roads.intersects(strip.geometry.iloc[0]).any()


def test_invalid_arguments(sample):
    site, nobuild = sample
    with pytest.raises(ValueError):
        generate_road_network(site, nobuild, 100, 0, "spiral")
    with pytest.raises(ValueError):
        generate_road_network(site, nobuild, 0, 0)
