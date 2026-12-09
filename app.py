"""NagarGraph Streamlit app: load a site, set parameters, preview it on a map."""

from pathlib import Path

import folium
import geopandas as gpd
import streamlit as st
from shapely.geometry import mapping
from streamlit_folium import st_folium

from core.roads import PATTERNS, generate_road_network
from core.validation import ValidationError, load_and_analyze

SAMPLE_PATH = Path(__file__).parent / "data" / "sample_site.geojson"

st.set_page_config(page_title="NagarGraph", layout="wide")
st.title("NagarGraph")

# ---- Sidebar: site input -------------------------------------------------
st.sidebar.header("Site")
source = st.sidebar.radio("GeoJSON source", ["Sample site", "Upload GeoJSON"])
payload = None
if source == "Sample site":
    payload = SAMPLE_PATH
else:
    upload = st.sidebar.file_uploader("GeoJSON file", type=["geojson", "json"])
    if upload is not None:
        payload = upload.getvalue()

# ---- Sidebar: parameters -------------------------------------------------
st.sidebar.header("Road grid")
road_pattern = st.sidebar.selectbox("Road pattern", PATTERNS)
road_spacing = st.sidebar.slider("Road spacing (m)", 40, 300, 120, step=10)
road_angle = st.sidebar.slider("Road angle (degrees)", 0, 180, 0, step=5)

st.sidebar.header("Land use (%)")
residential = st.sidebar.slider("Residential", 0, 100, 50)
commercial = st.sidebar.slider("Commercial", 0, 100, 15)
green = st.sidebar.slider("Green / open space", 0, 100, 15)
roads_pct = st.sidebar.slider("Roads and utilities", 0, 100, 20)
total_pct = residential + commercial + green + roads_pct
shares_ok = total_pct == 100
if shares_ok:
    st.sidebar.success("Land-use shares sum to 100%")
else:
    st.sidebar.error(f"Land-use shares sum to {total_pct}%; they must sum to 100%.")

# ---- Main: validation and map -------------------------------------------
if payload is None:
    st.info("Upload a GeoJSON file in the sidebar to begin.")
    st.stop()

try:
    analysis = load_and_analyze(payload)
except ValidationError as exc:
    st.error(f"Invalid site: {exc}")
    st.stop()

for message in analysis.warnings:
    st.warning(message)

site_gdf = gpd.GeoDataFrame(geometry=[analysis.site], crs=4326)
nobuild_gdf = gpd.GeoDataFrame(geometry=analysis.no_build, crs=4326)
try:
    roads, road_warning = generate_road_network(
        site_gdf, nobuild_gdf, road_spacing, road_angle, road_pattern
    )
except ValueError as exc:
    st.error(f"Road generation failed: {exc}")
    st.stop()
if road_warning:
    st.warning(road_warning)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Gross site area", f"{analysis.gross_area_m2 / 10_000:,.2f} ha")
c2.metric("No-build area", f"{analysis.no_build_area_m2 / 10_000:,.2f} ha")
c3.metric("Net developable area", f"{analysis.net_area_m2 / 10_000:,.2f} ha")
c4.metric("Road length", f"{roads.length_m.sum() / 1000:,.2f} km")
st.caption(
    f"Area computed in EPSG:{analysis.utm_epsg}. "
    f"Roads: {road_pattern}, {road_spacing} m spacing at {road_angle}°."
)

minx, miny, maxx, maxy = analysis.site.bounds
fmap = folium.Map(location=[(miny + maxy) / 2, (minx + maxx) / 2], zoom_start=15)
folium.GeoJson(
    mapping(analysis.site),
    name="Site boundary",
    style_function=lambda _: {"color": "blue", "weight": 3, "fillColor": "blue", "fillOpacity": 0.1},
).add_to(fmap)
for zone in analysis.no_build:
    folium.GeoJson(
        mapping(zone),
        name="No-build zone",
        tooltip="No-build zone",
        style_function=lambda _: {"color": "red", "weight": 2, "fillColor": "red", "fillOpacity": 0.4},
    ).add_to(fmap)
for road_class, color, weight in (("secondary", "#666666", 2), ("arterial", "#222222", 4)):
    subset = roads[roads.road_class == road_class]
    if len(subset):
        folium.GeoJson(
            subset[["road_class", "geometry"]].__geo_interface__,
            name=f"{road_class} roads",
            style_function=lambda _, c=color, w=weight: {"color": c, "weight": w},
        ).add_to(fmap)
fmap.fit_bounds([[miny, minx], [maxy, maxx]], padding=(10, 10))
st_folium(fmap, height=600, use_container_width=True, returned_objects=[])
