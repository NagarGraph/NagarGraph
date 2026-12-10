"""Shared test setup: keep the Streamlit smoke tests off the real Overpass API."""

import geopandas as gpd
import pytest

import core.osm_context as osm_context


@pytest.fixture(autouse=True)
def _no_real_overpass(monkeypatch, request):
    """The app fetches OSM data by default; tests must be offline-deterministic."""
    if request.module.__name__.endswith("test_osm_context"):
        return  # those tests mock the transport themselves

    def fake_fetch(site_gdf, *args, **kwargs):
        return osm_context._empty(site_gdf.crs), ""

    monkeypatch.setattr(osm_context, "fetch_osm_no_build", fake_fetch)
