"""Open-Meteo terrain and climate context with mocked responses (no network)."""

import socket
import urllib.error

import geopandas as gpd
import pytest
from shapely.geometry import box

import core.env_api as env

SITE = gpd.GeoDataFrame(geometry=[box(79.000, 21.100, 79.010, 21.109)], crs=4326)
BOUNDS = (79.000, 21.100, 79.010, 21.109)


def grid(fn):
    """25 elevations laid out south to north, west to east, from fn(col, row)."""
    return [fn(c, r) for r in range(5) for c in range(5)]


def mock_get(monkeypatch, responder):
    calls = []

    def fake(url, params, timeout_s):
        calls.append((url, params, timeout_s))
        return responder(url, params)

    monkeypatch.setattr(env, "_get_json", fake)
    return calls


# ---- terrain ---------------------------------------------------------------------------------------


def test_sample_grid_is_5x5_inside_the_bounding_box():
    pts = env.sample_grid(BOUNDS)
    assert len(pts) == 25 and len(set(pts)) == 25
    assert all(79.0 <= lon <= 79.010 and 21.1 <= lat <= 21.109 for lon, lat in pts)
    assert pts[0] == (79.0, 21.1) and pts[-1] == (79.01, 21.109)  # corners are sampled
    assert [p[1] for p in pts[:5]] == [21.1] * 5  # rows run west to east, south to north


def test_terrain_request_is_one_call_with_25_points_and_a_5_second_timeout(monkeypatch):
    calls = mock_get(monkeypatch, lambda u, p: {"elevation": [300.0] * 25})
    t = env.fetch_terrain(SITE)
    assert len(calls) == 1 and calls[0][0] == "https://api.open-meteo.com/v1/elevation" and calls[0][2] == 5
    assert len(calls[0][1]["latitude"].split(",")) == len(calls[0][1]["longitude"].split(",")) == 25
    assert (t.range_m, t.classification, t.source) == (0.0, "flat", "open-meteo")


def test_flat_site_is_classified_flat(monkeypatch):
    mock_get(monkeypatch, lambda u, p: {"elevation": [300.0 + 0.1 * (i % 3) for i in range(25)]})
    t = env.fetch_terrain(SITE)
    assert t.classification == "flat" and t.avg_slope_pct < 2


def test_known_slope_gives_the_expected_percentage():
    # 1 km site: rises 20 m per grid column (about 260 m east-west per step) -> 7.7% east-west, 0% north-south
    elevations = grid(lambda c, r: 100.0 + 20.0 * c)
    t = env.terrain_from_grid(elevations, BOUNDS)
    dx = 0.010 / 4 * 111_320 * 0.9334  # cos(21.1045 degrees)
    dy = 0.009 / 4 * 111_320
    expected = (20 / dx * 20 + 0.0 * 20) / 40 * 100  # 20 east-west pairs of 20 m, 20 north-south pairs of 0 m
    assert t.avg_slope_pct == pytest.approx(expected, rel=0.01)
    assert (t.min_m, t.max_m, t.range_m) == (100.0, 180.0, 80.0)
    assert t.classification == "gentle"
    assert dy > 0


def test_steep_site_is_hilly(monkeypatch):
    mock_get(monkeypatch, lambda u, p: {"elevation": grid(lambda c, r: 200.0 + 40.0 * c + 30.0 * r)})
    t = env.fetch_terrain(SITE)
    assert t.classification == "hilly" and t.avg_slope_pct > 8 and t.range_m == 280.0
    assert "flat ground" in t.description


@pytest.mark.parametrize("pct, expected", [(0.0, "flat"), (1.99, "flat"), (2.0, "gentle"), (7.99, "gentle"),
                                           (8.0, "hilly"), (30.0, "hilly")])
def test_slope_classes(pct, expected):
    assert env.classify_slope(pct) == expected


@pytest.mark.parametrize(
    "error", [socket.timeout("timed out"), urllib.error.URLError("offline"),
              urllib.error.HTTPError("u", 429, "Too Many Requests", None, None), ValueError("bad json")],
)
def test_terrain_falls_back_to_flat_defaults(monkeypatch, error):
    def boom(url, params, timeout_s):
        raise error

    monkeypatch.setattr(env, "_get_json", boom)
    t = env.fetch_terrain(SITE)
    assert t is env.DEFAULT_TERRAIN
    assert (t.range_m, t.avg_slope_pct, t.classification, t.source) == (0.0, 0.0, "flat", "default")
    assert "offline" in t.note


@pytest.mark.parametrize("payload", [{}, {"elevation": [1, 2, 3]}, {"elevation": [None] * 25}, {"elevation": ["x"] * 25},
                                     {"elevation": [float("nan")] * 25}])
def test_malformed_terrain_replies_fall_back(monkeypatch, payload):
    mock_get(monkeypatch, lambda u, p: payload)
    assert env.fetch_terrain(SITE) is env.DEFAULT_TERRAIN


def test_real_transport_errors_are_caught(monkeypatch):
    def offline(*args, **kwargs):
        raise urllib.error.URLError("no network")

    monkeypatch.setattr(env.urllib.request, "urlopen", offline)
    assert env.fetch_terrain(SITE) is env.DEFAULT_TERRAIN
    assert env.fetch_climate(21.1, 79.0) is env.DEFAULT_CLIMATE


def test_terrain_handles_other_crs_and_empty_input():
    metric = SITE.to_crs(32644)
    assert env._bounds_wgs84(metric) == pytest.approx(BOUNDS, abs=1e-6)
    assert env.fetch_terrain(SITE.iloc[0:0]) is env.DEFAULT_TERRAIN


# ---- climate ---------------------------------------------------------------------------------------

DAILY = {
    "temperature_2m_max": [30.0, 34.0, 38.0, None],
    "temperature_2m_min": [18.0, 20.0, 12.0, None],
    "precipitation_sum": [0.0, 5.0, 12.0, 0.4],
}


def test_climate_request_targets_the_centroid_forecast_endpoint(monkeypatch):
    calls = mock_get(monkeypatch, lambda u, p: {"daily": DAILY})
    c = env.fetch_climate(21.1045, 79.005)
    url, params, timeout = calls[0]
    assert url == "https://api.open-meteo.com/v1/forecast" and timeout == 5
    assert params["latitude"] == "21.1045" and params["longitude"] == "79.0050"
    assert "temperature_2m_max" in params["daily"] and "precipitation_sum" in params["daily"]
    assert params["past_days"] == 92
    assert c.available and c.source == "open-meteo"


def test_climate_summary_numbers(monkeypatch):
    mock_get(monkeypatch, lambda u, p: {"daily": DAILY})
    c = env.fetch_climate(21.1, 79.0)
    assert c.avg_max_c == pytest.approx(34.0) and c.avg_min_c == pytest.approx(50 / 3)
    assert (c.hottest_c, c.coldest_c) == (38.0, 12.0)
    assert c.precip_total_mm == pytest.approx(17.4) and c.rainy_days == 2  # only days with 1 mm or more
    assert c.days == 3  # the null day is skipped


def test_season_context_ties_real_weather_to_each_season(monkeypatch):
    mock_get(monkeypatch, lambda u, p: {"daily": DAILY})
    ctx = env.season_context(env.fetch_climate(21.1, 79.0))
    assert set(ctx) == {"monsoon", "summer", "winter"}
    assert "17 mm" in ctx["monsoon"] and "2 rainy days" in ctx["monsoon"]
    assert "38.0 °C" in ctx["summer"] and "12.0 °C" in ctx["winter"]
    assert env.season_context(env.DEFAULT_CLIMATE) == {}


@pytest.mark.parametrize("payload", [{}, {"daily": {}}, {"daily": {"temperature_2m_max": [None], "temperature_2m_min": [None]}}])
def test_malformed_climate_replies_fall_back(monkeypatch, payload):
    mock_get(monkeypatch, lambda u, p: payload)
    c = env.fetch_climate(21.1, 79.0)
    assert c is env.DEFAULT_CLIMATE and not c.available and c.avg_max_c is None


def test_climate_without_rain_data_still_summarises(monkeypatch):
    daily = {"temperature_2m_max": [30.0], "temperature_2m_min": [20.0]}
    mock_get(monkeypatch, lambda u, p: {"daily": daily})
    c = env.fetch_climate(21.1, 79.0)
    assert c.available and c.precip_total_mm is None and env.season_context(c)["monsoon"] == ""
