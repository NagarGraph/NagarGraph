"""Real-world terrain and climate context from the free Open-Meteo APIs.

* ``fetch_terrain`` samples a 5x5 grid inside the site's bounding box from the Elevation API and
  reports the elevation range, average slope and a flat / gentle / hilly class.
* ``fetch_climate`` reads a recent-plus-forecast daily summary at the site centroid so the conceptual
  monsoon / summer / winter scores can be read next to real local rain and temperature.

Neither function raises. Offline, timeouts, rate limits and malformed replies return clearly marked
default values (flat terrain, no climate numbers) and a short status message. The Streamlit app wraps
both in ``st.cache_data`` so slider changes never re-query the network.
"""

from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
from dataclasses import dataclass

import geopandas as gpd
import numpy as np

ELEVATION_URL = "https://api.open-meteo.com/v1/elevation"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
GRID_N = 5
TIMEOUT_S = 5
PAST_DAYS, FORECAST_DAYS = 92, 7  # the forecast endpoint serves up to 92 past days
FLAT_SLOPE_PCT, GENTLE_SLOPE_PCT = 2.0, 8.0  # below 2% flat, below 8% gentle, otherwise hilly
M_PER_DEG_LAT = 111_320.0
OFFLINE_NOTE = "Terrain and climate lookup timed out or offline; assuming flat ground and showing no live climate data."

TERRAIN_NOTES = {
    "flat": "Flat terrain: the flat-ground assumption of this tool holds.",
    "gentle": "Gentle slopes: fine for a conceptual layout; drainage direction matters.",
    "hilly": "Hilly terrain: this tool assumes flat ground, so grading, drainage and road gradients are not modelled.",
}


@dataclass(frozen=True)
class TerrainSummary:
    min_m: float
    max_m: float
    range_m: float
    avg_slope_pct: float
    classification: str  # "flat", "gentle" or "hilly"
    source: str  # "open-meteo" or "default"
    note: str = ""

    @property
    def description(self) -> str:
        return TERRAIN_NOTES[self.classification]


@dataclass(frozen=True)
class ClimateSummary:
    available: bool
    source: str  # "open-meteo" or "default"
    avg_max_c: float | None = None
    avg_min_c: float | None = None
    hottest_c: float | None = None
    coldest_c: float | None = None
    precip_total_mm: float | None = None
    rainy_days: int | None = None
    days: int = 0
    note: str = ""


DEFAULT_TERRAIN = TerrainSummary(0.0, 0.0, 0.0, 0.0, "flat", "default", OFFLINE_NOTE)
DEFAULT_CLIMATE = ClimateSummary(False, "default", note=OFFLINE_NOTE)


def _get_json(url: str, params: dict, timeout_s: float) -> dict:
    """GET ``url`` with query ``params`` and return parsed JSON (raises on any failure)."""
    full = url + "?" + urllib.parse.urlencode(params, safe=",")
    request = urllib.request.Request(full, headers={"User-Agent": "nagargraph-env-context/1.0"})
    with urllib.request.urlopen(request, timeout=timeout_s) as response:  # noqa: S310 (fixed https URLs)
        data = json.loads(response.read().decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("unexpected Open-Meteo response")
    return data


def _bounds_wgs84(site_gdf: gpd.GeoDataFrame) -> tuple[float, float, float, float]:
    site = site_gdf.set_crs(4326) if site_gdf.crs is None else site_gdf.to_crs(4326)
    return tuple(float(v) for v in site.total_bounds)  # west, south, east, north


def sample_grid(bounds: tuple[float, float, float, float], n: int = GRID_N) -> list[tuple[float, float]]:
    """``n`` x ``n`` (lon, lat) points spread evenly over the bounding box, row by row from the south."""
    west, south, east, north = bounds
    lons, lats = np.linspace(west, east, n), np.linspace(south, north, n)
    return [(float(lon), float(lat)) for lat in lats for lon in lons]


def classify_slope(avg_slope_pct: float) -> str:
    if avg_slope_pct < FLAT_SLOPE_PCT:
        return "flat"
    return "gentle" if avg_slope_pct < GENTLE_SLOPE_PCT else "hilly"


def terrain_from_grid(
    elevations: list[float], bounds: tuple[float, float, float, float], n: int = GRID_N
) -> TerrainSummary:
    """Range and average slope (%) from ``n`` x ``n`` elevations laid out like ``sample_grid``.

    Slope is the rise over the run between every pair of neighbouring samples (east-west and
    north-south), averaged. Coarse by design: it measures the site as a whole, not individual plots.
    """
    if len(elevations) != n * n or any(not math.isfinite(e) for e in elevations):
        raise ValueError("expected one finite elevation per grid point")
    west, south, east, north = bounds
    z = np.array(elevations, dtype=float).reshape(n, n)  # rows go south to north
    mid_lat = math.radians((south + north) / 2)
    dx = max((east - west) / (n - 1) * M_PER_DEG_LAT * math.cos(mid_lat), 1.0)
    dy = max((north - south) / (n - 1) * M_PER_DEG_LAT, 1.0)
    slopes = np.concatenate([(np.abs(np.diff(z, axis=1)) / dx).ravel(), (np.abs(np.diff(z, axis=0)) / dy).ravel()])
    avg = float(slopes.mean() * 100.0)
    return TerrainSummary(
        min_m=float(z.min()), max_m=float(z.max()), range_m=float(z.max() - z.min()),
        avg_slope_pct=avg, classification=classify_slope(avg), source="open-meteo",
    )


def fetch_terrain(site_gdf: gpd.GeoDataFrame, timeout_s: float = TIMEOUT_S) -> TerrainSummary:
    """Terrain summary for the site; ``DEFAULT_TERRAIN`` (flat) when the lookup fails."""
    try:
        bounds = _bounds_wgs84(site_gdf)
        pts = sample_grid(bounds)
        params = {
            "latitude": ",".join(f"{lat:.5f}" for _, lat in pts),
            "longitude": ",".join(f"{lon:.5f}" for lon, _ in pts),
        }
        data = _get_json(ELEVATION_URL, params, timeout_s)
        elevations = [float(v) for v in data["elevation"]]
        return terrain_from_grid(elevations, bounds)
    except Exception:  # offline, timeout, 429, malformed: never break the app
        return DEFAULT_TERRAIN


def climate_from_daily(daily: dict) -> ClimateSummary:
    """Summarise Open-Meteo ``daily`` arrays (``temperature_2m_max/min``, ``precipitation_sum``)."""
    def clean(key: str) -> list[float]:
        return [float(v) for v in (daily.get(key) or []) if v is not None and math.isfinite(float(v))]

    tmax, tmin, rain = clean("temperature_2m_max"), clean("temperature_2m_min"), clean("precipitation_sum")
    if not tmax or not tmin:
        raise ValueError("no temperature data")
    return ClimateSummary(
        available=True, source="open-meteo",
        avg_max_c=sum(tmax) / len(tmax), avg_min_c=sum(tmin) / len(tmin), hottest_c=max(tmax), coldest_c=min(tmin),
        precip_total_mm=sum(rain) if rain else None, rainy_days=sum(1 for r in rain if r >= 1.0) if rain else None,
        days=len(tmax),
    )


def fetch_climate(lat: float, lon: float, timeout_s: float = TIMEOUT_S) -> ClimateSummary:
    """Recent daily temperature and rain at a point; ``DEFAULT_CLIMATE`` (no numbers) when it fails."""
    try:
        params = {
            "latitude": f"{lat:.4f}", "longitude": f"{lon:.4f}",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
            "past_days": PAST_DAYS, "forecast_days": FORECAST_DAYS, "timezone": "auto",
        }
        data = _get_json(FORECAST_URL, params, timeout_s)
        return climate_from_daily(data["daily"])
    except Exception:
        return DEFAULT_CLIMATE


def season_context(climate: ClimateSummary) -> dict[str, str]:
    """One plain sentence per season tying real local weather to that season's stress score."""
    if not climate.available:
        return {}
    window = f"over the last {PAST_DAYS} days plus a {FORECAST_DAYS}-day forecast"
    return {
        "monsoon": (
            f"Local rain {window}: {climate.precip_total_mm:,.0f} mm on {climate.rainy_days} rainy {'day' if climate.rainy_days == 1 else 'days'}."
            if climate.precip_total_mm is not None else ""
        ),
        "summer": f"Local heat {window}: highs average {climate.avg_max_c:.1f} °C, hottest day {climate.hottest_c:.1f} °C.",
        "winter": f"Local cold {window}: lows average {climate.avg_min_c:.1f} °C, coldest night {climate.coldest_c:.1f} °C.",
    }
