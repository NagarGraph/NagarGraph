"""NagarGraph Streamlit app: load a site, set parameters, preview it on a map."""

from pathlib import Path

import folium
import geopandas as gpd
import streamlit as st
from shapely.geometry import mapping
from streamlit_folium import st_folium

from core.buildings import (
    CONCEPTUAL_DISCLAIMER,
    BuildingAssumptions,
    estimate_capacity,
    generate_buildings,
)
from core.parcels import generate_parcels, landuse_breakdown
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
green = st.sidebar.slider("Park / open space", 0, 100, 15)
roads_pct = st.sidebar.slider("Roads and utilities", 0, 100, 20)
total_pct = residential + commercial + green + roads_pct
shares_ok = total_pct == 100
if shares_ok:
    st.sidebar.success("Land-use shares sum to 100%")
else:
    st.sidebar.error(f"Land-use shares sum to {total_pct}%; they must sum to 100%.")

st.sidebar.caption(
    "Roads take the space their spacing implies. Residential, commercial and park "
    "shares are applied to the remaining parcel area in these proportions."
)

st.sidebar.header("Building assumptions")
setback = st.sidebar.slider("Setback (m)", 0.0, 12.0, 5.0, step=0.5)
res_floors = st.sidebar.slider("Residential floors", 1, 12, 4)
com_floors = st.sidebar.slider("Commercial floors", 1, 8, 3)
household_size = st.sidebar.slider("Household size (persons)", 2.0, 7.0, 4.0, step=0.1)
assumptions = BuildingAssumptions(
    setback_m=setback,
    residential_floors=res_floors,
    commercial_floors=com_floors,
    household_size=household_size,
)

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

parcels = buildings = capacity = None
if shares_ok:
    parcels = generate_parcels(site_gdf, nobuild_gdf, roads, residential, commercial, green)
    buildings = generate_buildings(parcels, assumptions)
    capacity = estimate_capacity(buildings, assumptions)
else:
    st.warning("Land-use shares must sum to 100% before parcels and buildings are generated.")

st.warning(f"**Conceptual and non-regulatory.** {CONCEPTUAL_DISCLAIMER}", icon="⚠️")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Gross site area", f"{analysis.gross_area_m2 / 10_000:,.2f} ha")
c2.metric("No-build area", f"{analysis.no_build_area_m2 / 10_000:,.2f} ha")
c3.metric("Net developable area", f"{analysis.net_area_m2 / 10_000:,.2f} ha")
c4.metric("Road length", f"{roads.length_m.sum() / 1000:,.2f} km")
if capacity is not None:
    d1, d2, d3 = st.columns(3)
    d1.metric("Est. population capacity (conceptual)", f"{capacity.population:,}")
    d2.metric("Est. households", f"{capacity.households:,}")
    d3.metric("Residential floor area", f"{capacity.residential_floor_area_m2 / 10_000:,.1f} ha")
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
for road_class, color, weight in (("secondary", "#666666", 2), ("arterial", "#222222", 4)):
    subset = roads[roads.road_class == road_class]
    if len(subset):
        folium.GeoJson(
            subset[["road_class", "geometry"]].__geo_interface__,
            name=f"{road_class} roads",
            style_function=lambda _, c=color, w=weight: {"color": c, "weight": w},
        ).add_to(fmap)
USE_STYLE = {
    "residential": ("#f4a261", "Residential"),
    "commercial": ("#9b59b6", "Commercial"),
    "park": ("#52b788", "Park / open space"),
}
if parcels is not None and len(parcels):
    for use, (color, label) in USE_STYLE.items():
        subset = parcels[parcels.land_use == use]
        if len(subset):
            folium.GeoJson(
                subset[["land_use", "area_m2", "geometry"]].__geo_interface__,
                name=label,
                tooltip=folium.GeoJsonTooltip(fields=["land_use", "area_m2"], aliases=["Use", "Area (m²)"]),
                style_function=lambda _, c=color: {
                    "color": c, "weight": 0.5, "fillColor": c, "fillOpacity": 0.65,
                },
            ).add_to(fmap)
if buildings is not None and len(buildings):
    folium.GeoJson(
        buildings[["land_use", "floors", "geometry"]].__geo_interface__,
        name="Buildings",
        style_function=lambda _: {"color": "#4a4a4a", "weight": 0.5, "fillColor": "#6c757d", "fillOpacity": 0.9},
    ).add_to(fmap)
# Roads and no-build zones drawn last so they stay visible over parcels.
for zone in analysis.no_build:
    folium.GeoJson(
        mapping(zone),
        tooltip="No-build zone",
        style_function=lambda _: {"color": "red", "weight": 2, "fillColor": "red", "fillOpacity": 0.4},
    ).add_to(fmap)

LEGEND = [
    ("Site boundary", "#1f4ed8"),
    ("No-build zone", "#e63946"),
    ("Residential", USE_STYLE["residential"][0]),
    ("Commercial", USE_STYLE["commercial"][0]),
    ("Park / open space", USE_STYLE["park"][0]),
    ("Buildings", "#6c757d"),
    ("Arterial road", "#222222"),
    ("Secondary road", "#666666"),
]
legend_html = (
    '<div style="position:fixed;bottom:20px;left:20px;z-index:9999;background:white;'
    'padding:8px 12px;border:1px solid #999;border-radius:4px;font:12px sans-serif;">'
    "<b>Legend</b><br>"
    + "".join(
        f'<span style="display:inline-block;width:12px;height:12px;background:{c};'
        f'margin-right:6px;vertical-align:middle;"></span>{name}<br>'
        for name, c in LEGEND
    )
    + "</div>"
)
fmap.get_root().html.add_child(folium.Element(legend_html))
fmap.fit_bounds([[miny, minx], [maxy, maxx]], padding=(10, 10))
st_folium(fmap, height=600, use_container_width=True, returned_objects=[])

if parcels is not None and len(parcels):
    st.subheader("Land-use breakdown")
    table = landuse_breakdown(parcels, residential, commercial, green)
    table["area_ha"] = (table["area_m2"] / 10_000).round(2)
    table["actual_%"] = (table["share_actual"] * 100).round(1)
    table["target_%"] = (table["share_target"] * 100).round(1)
    st.dataframe(
        table[["land_use", "parcels", "area_ha", "actual_%", "target_%"]],
        hide_index=True,
        width="stretch",
    )
    row_ha = (analysis.net_area_m2 - parcels["area_m2"].sum()) / 10_000
    st.caption(
        f"Parcel area {parcels['area_m2'].sum() / 10_000:,.2f} ha; roads, rights-of-way and "
        f"trimmed slivers account for the other {row_ha:,.2f} ha of net developable area."
    )
if capacity is not None:
    with st.expander("Capacity assumptions"):
        st.json(capacity.assumptions_dict)
        st.caption(capacity.disclaimer)
