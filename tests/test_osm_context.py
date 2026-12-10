"""OSM auto-detection with mocked Overpass responses (no network)."""

import socket
import urllib.error

import geopandas as gpd
import pytest
from pyproj import CRS
from shapely.geometry import box
from shapely.ops import unary_union

import core.osm_context as osm
from core.validation import _to_crs, load_and_analyze, utm_crs_for

SITE = box(79.000, 21.100, 79.010, 21.109)  # ~1 km x 1 km near Nagpur
SITE_GDF = gpd.GeoDataFrame(geometry=[SITE], crs=4326)


def way(tags, coords):
    return {"type": "way", "id": 1, "tags": tags, "geometry": [{"lat": lat, "lon": lon} for lon, lat in coords]}


HIGHWAY = way({"highway": "primary"}, [(79.005, 21.099), (79.005, 21.110)])  # runs past both site edges
RIVER = way({"waterway": "river"}, [(78.999, 21.104), (79.011, 21.104)])
OUTSIDE = way({"highway": "motorway"}, [(79.100, 21.100), (79.100, 21.110)])
POND = way({"natural": "water"}, [(79.002, 21.102), (79.003, 21.102), (79.003, 21.103), (79.002, 21.103), (79.002, 21.102)])
TUNNEL = way({"highway": "primary", "tunnel": "yes"}, [(79.002, 21.100), (79.002, 21.109)])


def to_utm(gdf):
    return gdf.to_crs(utm_crs_for(SITE))


def short_side(geom):
    """Width of a (possibly slightly slanted) buffered line: the short side of its rotated rectangle."""
    xs, ys = geom.minimum_rotated_rectangle.exterior.coords.xy
    sides = sorted(((xs[i + 1] - xs[i]) ** 2 + (ys[i + 1] - ys[i]) ** 2) ** 0.5 for i in range(2))
    return sides[0]


def mock_overpass(monkeypatch, elements):
    calls = []

    def fake(url, query, timeout_sec):
        calls.append((url, query, timeout_sec))
        return {"elements": elements}

    monkeypatch.setattr(osm, "_query_endpoint", fake)
    return calls


def test_query_is_one_union_over_the_site_bbox(monkeypatch):
    calls = mock_overpass(monkeypatch, [])
    gdf, warning = osm.fetch_osm_no_build(SITE_GDF)
    assert len(calls) == 1 and warning == "" and gdf.empty
    q = calls[0][1]
    for part in ('way["highway"~"motorway|trunk|primary|secondary|bridge"]', 'way["railway"]', 'way["waterway"]',
                 'way["natural"="water"]', "(21.100000,79.000000,21.109000,79.010000)", "out geom"):
        assert part in q


def test_highway_is_buffered_clipped_and_labelled(monkeypatch):
    mock_overpass(monkeypatch, [HIGHWAY])
    gdf, warning = osm.fetch_osm_no_build(SITE_GDF, buffer_highway_m=15.0)
    assert warning == "" and len(gdf) == 1
    row = gdf.iloc[0]
    assert (row["type"], row["source"], row["name"]) == ("no_build", "osm_auto", "Existing Highway")
    assert gdf.crs == SITE_GDF.crs
    m = to_utm(gdf).geometry.iloc[0]
    site_m = to_utm(SITE_GDF).geometry.iloc[0]
    assert short_side(m) == pytest.approx(30.0, abs=0.5)  # 15 m each side of the centreline
    assert m.area == pytest.approx(30.0 * (site_m.bounds[3] - site_m.bounds[1]), rel=0.02)  # spans the full site
    assert site_m.buffer(0.05).contains(m)  # clipped strictly to the site (5 cm for CRS round-trip)


def test_river_uses_the_water_buffer_and_pond_polygon_is_kept(monkeypatch):
    mock_overpass(monkeypatch, [RIVER, POND])
    gdf, _ = osm.fetch_osm_no_build(SITE_GDF, buffer_water_m=12.0)
    names = set(gdf["name"])
    assert names == {"Existing Waterway", "Existing Water Body"}
    river = to_utm(gdf[gdf["name"] == "Existing Waterway"]).geometry.iloc[0]
    assert short_side(river) == pytest.approx(24.0, abs=0.5)
    pond = to_utm(gdf[gdf["name"] == "Existing Water Body"]).geometry.iloc[0]
    assert pond.area > to_utm(gpd.GeoDataFrame(geometry=[box(79.002, 21.102, 79.003, 21.103)], crs=4326)).area.iloc[0]


def test_features_outside_the_site_and_tunnels_are_dropped(monkeypatch):
    mock_overpass(monkeypatch, [OUTSIDE, TUNNEL])
    gdf, warning = osm.fetch_osm_no_build(SITE_GDF)
    assert gdf.empty and warning == ""
    assert list(gdf.columns) == ["type", "source", "name", "geometry"]


def test_result_never_leaves_the_site(monkeypatch):
    mock_overpass(monkeypatch, [HIGHWAY, RIVER, POND, OUTSIDE])
    gdf, _ = osm.fetch_osm_no_build(SITE_GDF)
    assert len(gdf) >= 3
    assert SITE.buffer(1e-6).contains(unary_union(list(gdf.geometry)))


@pytest.mark.parametrize(
    "error", [socket.timeout("timed out"), urllib.error.URLError("offline"),
              urllib.error.HTTPError("u", 429, "Too Many Requests", None, None), ValueError("bad json")],
)
def test_failures_fall_back_gracefully(monkeypatch, error):
    def boom(url, query, timeout_sec):
        raise error

    monkeypatch.setattr(osm, "_query_endpoint", boom)
    gdf, warning = osm.fetch_osm_no_build(SITE_GDF)
    assert gdf.empty and warning == "OSM auto-detection timed out or offline; using manual no-build zones only."
    assert list(gdf.columns) == ["type", "source", "name", "geometry"]


def test_falls_back_to_the_second_mirror(monkeypatch):
    urls = []

    def flaky(url, query, timeout_sec):
        urls.append(url)
        if url == osm.OVERPASS_URLS[0]:
            raise socket.timeout("timed out")
        return {"elements": [HIGHWAY]}

    monkeypatch.setattr(osm, "_query_endpoint", flaky)
    gdf, warning = osm.fetch_osm_no_build(SITE_GDF)
    assert urls == list(osm.OVERPASS_URLS) and warning == "" and len(gdf) == 1


def test_real_transport_errors_are_caught(monkeypatch):
    def offline(*args, **kwargs):
        raise urllib.error.URLError("no network")

    monkeypatch.setattr(osm.urllib.request, "urlopen", offline)
    gdf, warning = osm.fetch_osm_no_build(SITE_GDF)
    assert gdf.empty and warning == osm.OFFLINE_WARNING


def test_oversized_site_is_skipped_without_a_query(monkeypatch):
    calls = mock_overpass(monkeypatch, [HIGHWAY])
    big = gpd.GeoDataFrame(geometry=[box(78.0, 20.0, 79.0, 21.0)], crs=4326)
    gdf, warning = osm.fetch_osm_no_build(big)
    assert gdf.empty and warning == osm.TOO_LARGE_WARNING and calls == []


def test_merge_adds_auto_zones_and_recomputes_areas(monkeypatch):
    mock_overpass(monkeypatch, [HIGHWAY])
    gdf, _ = osm.fetch_osm_no_build(SITE_GDF)
    manual = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {"type": "site"}, "geometry": SITE.__geo_interface__},
            {"type": "Feature", "properties": {"type": "no_build"},
             "geometry": box(79.001, 21.101, 79.002, 21.102).__geo_interface__},
        ],
    }
    analysis = load_and_analyze(manual)
    merged = osm.merge_osm_into_analysis(analysis, gdf)
    assert len(merged.no_build) == len(analysis.no_build) + len(gdf)
    assert merged.no_build_area_m2 > analysis.no_build_area_m2
    assert merged.net_area_m2 == pytest.approx(merged.gross_area_m2 - merged.no_build_area_m2)
    assert len(analysis.no_build) == 1  # original untouched
    assert osm.merge_osm_into_analysis(analysis, gdf.iloc[0:0]) is analysis
