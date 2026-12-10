"""Shared test setup: keep the Streamlit smoke tests off the real Overpass and Open-Meteo APIs."""

import geopandas as gpd
import pytest

import core.env_api as env_api
import core.osm_context as osm_context


@pytest.fixture(autouse=True)
def _no_real_overpass(monkeypatch, request):
    """The app fetches OSM data by default; tests must be offline-deterministic."""
    name = request.module.__name__
    if name.endswith(("test_osm_context", "test_env_api")):
        return  # those tests mock the transport themselves

    def fake_fetch(site_gdf, *args, **kwargs):
        return osm_context._empty(site_gdf.crs), ""

    monkeypatch.setattr(osm_context, "fetch_osm_no_build", fake_fetch)
    monkeypatch.setattr(env_api, "fetch_terrain", lambda site_gdf, *a, **k: env_api.DEFAULT_TERRAIN)
    monkeypatch.setattr(env_api, "fetch_climate", lambda lat, lon, *a, **k: env_api.DEFAULT_CLIMATE)
