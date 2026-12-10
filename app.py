"""NagarGraph Streamlit app: load a site, set parameters, evaluate and compare scenarios."""

import json
import math
from pathlib import Path

import folium
import folium.plugins
import geopandas as gpd
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from shapely.geometry import mapping
from streamlit_folium import st_folium

from core.archetypes import ARCHETYPE_LABELS, ARCHETYPE_SUMMARIES, ARCHETYPES, TOWER_FLOORS, normalize_archetype

from core.buildings import (
    CONCEPTUAL_DISCLAIMER,
    FLOOR_HEIGHT_M,
    BuildingAssumptions,
    estimate_capacity,
)
from core.climate import (
    ASPECT_WARN,
    CLIMATE_DISCLAIMER,
    GREEN_WARN,
    IMPERVIOUS_WARN,
    SEASON_LABELS,
    SEASON_TINTS,
    SEASONS,
    OVERLAY_COLORS,
    TREE_STRIP_WIDTH_M,
    WATER_BUFFER_M,
    evaluate_all_seasons,
    weather_overlay,
)
from core.env_api import fetch_climate, fetch_terrain, season_context
from core.manual_edits import (
    BRUSH_NAMES,
    BRUSHES,
    boundary_to_geojson,
    locked_footprints,
    merge_no_build,
    no_build_zones,
    normalize_pins,
    pins_summary,
    split_drawings,
    with_obstacles,
)
from core.metrics import evaluate_scenario, floor_area_ratio
from core.parcel_edits import CONVERT_OPTIONS, normalize_conversions, set_conversion
from core.plot_inspector import (
    STATUS_COLORS,
    density_indicator,
    find_parcel,
    nearest_pin,
    open_ground_indicator,
    plot_card,
    rain_absorption_indicator,
)
from core.osm_context import fetch_osm_no_build, merge_osm_into_analysis
from core.placement import resolve_placement
from core.prompt_parser import LLM_MODE, config_for_key, parse_planning_prompt_ex
from core.tour import make_tour, tour_available
from core.parcels import (
    FACILITY_LABELS,
    FACILITY_TYPES,
    civic_summary,
    gym_area_m2,
)
from core.roads import PATTERNS, generate_road_network
from core.scenarios import (
    BaseTargets,
    archetype_metrics,
    comparison_csv,
    comparison_rows,
    generate_archetype_suite,
    generate_layout,
    generate_scenario_suite,
    layout_geojson,
    scenario_from_json,
    scenario_to_json,
    tradeoff_scores,
)
from core.validation import ValidationError, load_and_analyze
from core.view3d import (
    DEFAULT_THEME,
    THEME_LABELS,
    THEMES,
    normalize_theme,
    AUTO_NOBUILD_FILL_COLOR,
    CIVIC_COLORS,
    COMMERCIAL_COLOR,
    GYM_COLOR,
    NOBUILD_LINE_COLOR,
    PARK_COLOR,
    PODIUM_COLOR,
    RESIDENTIAL_COLOR,
    ROAD_COLOR,
    SEASON_LIGHTING,
    SITE_LINE_COLOR,
    STREET_TREE_CANOPY_COLORS,
    BIOSWALE_COLOR,
    create_3d_deck,
    deck_html,
)

SAMPLE_PATH = Path(__file__).parent / "data" / "sample_site.geojson"

USE_STYLE = {
    "residential": ("#f4a261", "Residential"),
    "commercial": ("#9b59b6", "Commercial"),
    "park": ("#52b788", "Park / open space"),
    "civic": ("#cbd5e1", "Civic facility parcel"),
    "no_build": ("#ef4444", "No-Build plot (converted)"),
}
CIVIC_STYLE = {  # facility_type -> (fill, edge) for 2D buildings
    "hospital": ("#c8102e", "#ffffff"),
    "police": ("#14286e", "#d4af37"),
    "school": ("#0d9488", "#ccfbf1"),
    "transit": ("#7c3aed", "#ffffff"),
    "utility": ("#64748b", "#facc15"),
}
LEGEND = [
    ("Site boundary", "#1f4ed8"),
    ("No-build zone", "#e63946"),
    ("Existing highway / river (OSM)", "#f59e0b"),
    ("Residential", USE_STYLE["residential"][0]),
    ("Commercial", USE_STYLE["commercial"][0]),
    ("Park / open space", USE_STYLE["park"][0]),
    ("Buildings", "#6c757d"),
    ("Hospital / Health Center", CIVIC_STYLE["hospital"][0]),
    ("Police / Emergency Station", CIVIC_STYLE["police"][0]),
    ("Public School", CIVIC_STYLE["school"][0]),
    ("Park gym & sports court", "#2563a8"),
    ("Manual pin (architect brush)", "#f59e0b"),
    ("Transit hub", CIVIC_STYLE["transit"][0]),
    ("Utility yard / STP", CIVIC_STYLE["utility"][0]),
    ("Bioswale corridor", "#0d9488"),
    ("Arterial road", "#222222"),
    ("Secondary road", "#666666"),
]


def rgba_css(color) -> str:
    """``[r, g, b, a]`` (alpha 0-255) as a CSS colour."""
    r, g, b, *a = color
    return f"rgba({r},{g},{b},{(a[0] if a else 255) / 255:.2f})"


def add_weather_2d(fmap, weather) -> None:
    """Draw a season's weather overlay (see ``core.climate.weather_overlay``) on a folium map."""
    colors = OVERLAY_COLORS

    def area(gdf, name, color_for, tip):
        if gdf is None or not len(gdf):
            return
        folium.GeoJson(
            gdf.to_json(), name=name, tooltip=tip,
            style_function=lambda f: {"stroke": False, "fillColor": _hex(color_for(f["properties"])),
                                      "fillOpacity": color_for(f["properties"])[3] / 255},
        ).add_to(fmap)

    layers = weather.layers
    if weather.season == "monsoon":
        flood = layers.get("flood")
        area(flood, "Flood ponding", lambda p: colors["flood_deep"] if float(p["depth_cm"]) >= 20 else colors["flood"],
             folium.GeoJsonTooltip(fields=["depth_cm", "rank"], aliases=["Conceptual ponding depth (cm)", "Rank"])
             if flood is not None and len(flood) else None)
    elif weather.season == "summer":
        heat = layers.get("heat")
        area(heat, "Heat-island overlay", lambda p: colors[f"heat_{p['zone']}"],
             folium.GeoJsonTooltip(fields=["zone", "heat_index", "asphalt_pct", "green_pct"],
                                   aliases=["Zone", "Heat index", "Asphalt %", "Green %"])
             if heat is not None and len(heat) else None)
    elif weather.season == "winter":
        shadows, canyons, vectors = (layers.get(k) for k in ("shadows", "canyons", "vectors"))
        area(shadows, "Winter shadows", lambda p: colors["shadow"],
             folium.GeoJsonTooltip(fields=["height_m", "shadow_len_m"], aliases=["Building height (m)", "Shadow length (m)"])
             if shadows is not None and len(shadows) else None)
        if canyons is not None and len(canyons):
            folium.GeoJson(
                canyons.to_json(), name="Shaded street canyons",
                tooltip=folium.GeoJsonTooltip(fields=["shade_pct"], aliases=["Street in shadow (%)"]),
                style_function=lambda _: {"color": _hex(colors["canyon"]), "weight": 5, "opacity": 0.95},
            ).add_to(fmap)
        if vectors is not None and len(vectors):
            folium.GeoJson(
                vectors.to_json(), name="Sun rays (shadow vectors)",
                tooltip=folium.GeoJsonTooltip(fields=["height_m", "shadow_len_m"], aliases=["Roof height (m)", "Shadow reaches (m)"]),
                style_function=lambda _: {"color": _hex(colors["sun_vector"]), "weight": 1.5, "dashArray": "4 3"},
            ).add_to(fmap)


def build_map(site_geom, no_build_geoms, roads, parcels, buildings, legend=True, season="all", auto_nobuild=None,
              amenities=None, pins=None, pending_boundary=None, draw=None, weather=None):
    """Folium map with consistent land-use styling, framed on the site (or the layers)."""
    if site_geom is not None:
        minx, miny, maxx, maxy = site_geom.bounds
    else:
        layer = parcels if parcels is not None and len(parcels) else roads
        minx, miny, maxx, maxy = layer.total_bounds
    if not all(math.isfinite(v) for v in (minx, miny, maxx, maxy)):
        return folium.Map(location=[20.0, 78.0], zoom_start=4)  # nothing to frame
    fmap = folium.Map(location=[(miny + maxy) / 2, (minx + maxx) / 2], zoom_start=15)
    tint = SEASON_TINTS.get(season)
    if tint:  # subtle seasonal tint over the basemap, below every other layer
        folium.Rectangle(
            bounds=[[miny - 0.5, minx - 0.5], [maxy + 0.5, maxx + 0.5]],
            fill=True, fill_color=_hex(tint), fill_opacity=tint[3] / 255, stroke=False, interactive=False,
        ).add_to(fmap)
    if site_geom is not None:
        folium.GeoJson(
            mapping(site_geom),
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
    if amenities is not None and len(amenities):  # park micro-zones: tree clusters, paths, gym pads
        for zone, style in (
            ("tree_cluster", {"color": "#14532d", "weight": 0.5, "fillColor": "#15803d", "fillOpacity": 0.7}),
            ("path", {"color": "#d6be96", "weight": 2, "opacity": 0.95}),
            ("gym_court", {"color": "#ffffff", "weight": 1, "fillColor": "#2563a8", "fillOpacity": 0.95}),
            ("bioswale", {"color": "#0f766e", "weight": 1, "fillColor": "#0d9488", "fillOpacity": 0.9}),
        ):
            subset = amenities[amenities["zone"] == zone]
            if len(subset):
                folium.GeoJson(
                    subset[["zone", "geometry"]].__geo_interface__,
                    name={"tree_cluster": "Tree clusters", "path": "Walking paths", "gym_court": "Gym & sports court",
                          "bioswale": "Bioswale corridor"}[zone],
                    tooltip={"tree_cluster": "Tree cluster", "path": "Walking path",
                             "gym_court": "Open-Air Gym & Sports Court", "bioswale": "Bioswale park corridor"}[zone],
                    style_function=lambda _, st_=style: st_,
                ).add_to(fmap)
    if buildings is not None and len(buildings):
        has_civic = "facility_type" in buildings.columns
        plain = buildings[buildings["land_use"] != "civic"] if has_civic else buildings
        if len(plain):
            folium.GeoJson(
                plain[["land_use", "floors", "geometry"]].__geo_interface__,
                name="Buildings",
                style_function=lambda _: {"color": "#4a4a4a", "weight": 0.5, "fillColor": "#6c757d", "fillOpacity": 0.9},
            ).add_to(fmap)
        civic = buildings[buildings["land_use"] == "civic"] if has_civic else buildings.iloc[0:0]
        if len(civic):
            folium.GeoJson(
                civic[["facility_type", "facility_name", "floors", "geometry"]].__geo_interface__,
                name="Civic facilities",
                tooltip=folium.GeoJsonTooltip(fields=["facility_name", "floors"], aliases=["Facility", "Floors"]),
                style_function=lambda f: {
                    "color": CIVIC_STYLE[f["properties"]["facility_type"]][1], "weight": 2, "fillOpacity": 0.95,
                    "fillColor": CIVIC_STYLE[f["properties"]["facility_type"]][0],
                },
            ).add_to(fmap)
    if weather is not None:
        add_weather_2d(fmap, weather)
    # No-build zones drawn last so they stay visible over parcels.
    for zone in no_build_geoms:
        folium.GeoJson(
            mapping(zone),
            tooltip="No-build zone",
            style_function=lambda _: {"color": "red", "weight": 2, "fillColor": "red", "fillOpacity": 0.4},
        ).add_to(fmap)
    # Auto-detected OSM infrastructure: amber and dashed, so it reads differently from manual zones.
    if auto_nobuild is not None and len(auto_nobuild):
        folium.GeoJson(
            auto_nobuild[["name", "geometry"]].__geo_interface__,
            name="Existing infrastructure (OSM)",
            tooltip=folium.GeoJsonTooltip(fields=["name"], aliases=["Auto-protected (OSM)"]),
            style_function=lambda _: {
                "color": "#b45309", "weight": 2, "dashArray": "6 4", "fillColor": "#f59e0b", "fillOpacity": 0.5,
            },
        ).add_to(fmap)
    for pin in pins or []:  # manual architect pins, drawn on top as small coloured dots
        brush = BRUSHES[pin["brush"]]
        folium.CircleMarker(
            location=[pin["lat"], pin["lon"]], radius=6, color="#ffffff", weight=2, fill=True,
            fill_color=brush.color, fill_opacity=1.0, tooltip=f"{brush.label} (manual pin)",
        ).add_to(fmap)
    if pending_boundary:
        folium.GeoJson(
            pending_boundary, name="Drawn boundary (pending)", tooltip="Drawn boundary (not used yet)",
            style_function=lambda _: {"color": "#38bdf8", "weight": 3, "dashArray": "8 6", "fillColor": "#38bdf8",
                                      "fillOpacity": 0.08},
        ).add_to(fmap)
    if draw:  # polygon: a new site boundary; marker: a pin with the selected architect brush
        folium.plugins.Draw(
            export=False, position="topleft", show_geometry_on_click=False,
            draw_options={"polyline": False, "rectangle": False, "circle": False, "circlemarker": False,
                          "polygon": {"allowIntersection": False, "shapeOptions": {"color": "#38bdf8"}},
                          "marker": draw == "full"},
            edit_options={"edit": False, "remove": True},
        ).add_to(fmap)
    if legend:
        entries = list(LEGEND) + ([(f"Weather: {n}", rgba_css(c)) for n, c in weather.legend] if weather else [])
        legend_html = (
            '<div style="position:fixed;bottom:20px;left:20px;z-index:9999;'
            "background-color:rgba(255,255,255,0.95);color:#111111;"
            "padding:8px 12px;border:1px solid #666;border-radius:4px;font:12px sans-serif;\">"
            "<b>Legend</b><br>"
            + "".join(
                f'<span style="display:inline-block;width:12px;height:12px;background:{c};'
                f'margin-right:6px;vertical-align:middle;"></span>{name}<br>'
                for name, c in entries
            )
            + "</div>"
        )
        fmap.get_root().html.add_child(folium.Element(legend_html))
    fmap.fit_bounds([[miny, minx], [maxy, maxx]], padding=(10, 10))
    return fmap



st.set_page_config(page_title="NagarGraph", page_icon="🏙️", layout="wide", initial_sidebar_state="expanded")

STUDIO_CSS = """
<style>
html, body, [class*="css"], .stApp { font-family: Inter, "Segoe UI", system-ui, -apple-system, sans-serif; }
.stApp { background: #0b1220; }
.block-container { padding: 1.1rem 1.6rem 1.2rem 1.6rem; max-width: 100%; }
header[data-testid="stHeader"] { background: transparent; height: 2.2rem; }
h1, h2, h3, h4 { letter-spacing: -0.01em; font-weight: 650; }
h2 { font-size: 1.35rem; } h3 { font-size: 1.1rem; }
/* top bar */
.ng-bar { display: flex; align-items: baseline; gap: 0.75rem; margin: 0 0 0.5rem 0; }
.ng-title { font-size: 1.55rem; font-weight: 750; letter-spacing: -0.02em; color: #f1f5f9; }
.ng-sub { font-size: 0.82rem; color: #94a3b8; letter-spacing: 0.04em; text-transform: uppercase; }
.ng-badge { margin-left: auto; font-size: 0.72rem; color: #fbbf24; border: 1px solid #5b4a1b; background: #2a2210;
            padding: 0.12rem 0.6rem; border-radius: 999px; white-space: nowrap; }
/* sidebar */
section[data-testid="stSidebar"] { background: #0f172a; border-right: 1px solid #1e293b; }
section[data-testid="stSidebar"] .block-container, section[data-testid="stSidebar"] > div { padding-top: 0.8rem; }
.ng-side-title { font-size: 0.72rem; letter-spacing: 0.12em; text-transform: uppercase; color: #64748b; margin: 0 0 0.4rem 0.1rem; }
section[data-testid="stSidebar"] [data-testid="stExpander"] { border: 1px solid #1e293b; border-radius: 12px; background: #111a2e;
            margin-bottom: 0.55rem; }
section[data-testid="stSidebar"] [data-testid="stExpander"] summary { font-weight: 600; color: #e2e8f0; }
/* cards: KPIs, metrics */
div[data-testid="stMetric"] { background: linear-gradient(160deg, #131d33 0%, #0f1728 100%); border: 1px solid #1e293b;
            border-radius: 14px; padding: 0.7rem 0.95rem; }
div[data-testid="stMetricLabel"] { color: #94a3b8; }
div[data-testid="stMetricValue"] { font-size: 1.55rem; font-weight: 700; color: #f8fafc; }
/* tabs */
.stTabs [data-baseweb="tab-list"] { gap: 0.3rem; border-bottom: 1px solid #1e293b; }
.stTabs [data-baseweb="tab"] { border-radius: 10px 10px 0 0; padding: 0.45rem 1.1rem; color: #94a3b8; }
.stTabs [aria-selected="true"] { color: #f8fafc; background: #111a2e; }
/* controls */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button { border-radius: 10px; font-weight: 600; }
div[data-testid="stForm"] { border: none; padding: 0; }
div[data-testid="stAlert"] { border-radius: 12px; }
div[data-testid="stExpander"] { border-radius: 12px; }
iframe { border-radius: 14px; border: 1px solid #1e293b; }
/* live weather: the marker element sits just before a map and flags it; the map's container gets an overlay */
[data-testid="stElementContainer"]:has(.ng-weather-marker) { display: none; }
[data-testid="stElementContainer"]:has(.ng-weather-marker) + [data-testid="stElementContainer"] { position: relative; }
[data-testid="stElementContainer"]:has(.ng-weather-marker) + [data-testid="stElementContainer"]::after {
  content: ""; position: absolute; inset: 0; z-index: 5; pointer-events: none; border-radius: 14px; }
[data-testid="stElementContainer"]:has(.ng-w-monsoon) + [data-testid="stElementContainer"]::after {
  opacity: 0.5;
  background-image:
    repeating-linear-gradient(104deg, rgba(190,214,255,0) 0, rgba(190,214,255,0) 9px, rgba(190,214,255,.75) 10px, rgba(190,214,255,0) 11px),
    repeating-linear-gradient(104deg, rgba(150,184,240,0) 0, rgba(150,184,240,0) 17px, rgba(150,184,240,.6) 18px, rgba(150,184,240,0) 19px),
    linear-gradient(180deg, rgba(71,85,105,.35), rgba(71,85,105,0) 55%);
  background-size: 90px 160px, 140px 210px, 100% 100%;
  animation: ng-rain 0.55s linear infinite; }
[data-testid="stElementContainer"]:has(.ng-w-summer) + [data-testid="stElementContainer"]::after {
  background: radial-gradient(ellipse at 80% 0%, rgba(255,214,120,.28), rgba(255,160,60,0) 60%);
  animation: ng-haze 5s ease-in-out infinite alternate; }
[data-testid="stElementContainer"]:has(.ng-w-winter) + [data-testid="stElementContainer"]::after {
  background: linear-gradient(105deg, rgba(255,190,112,.22), rgba(255,190,112,0) 55%); }
@keyframes ng-rain { from { background-position: 0 0, 0 0, 0 0; } to { background-position: -36px 160px, -52px 210px, 0 0; } }
@keyframes ng-haze { from { opacity: .45; } to { opacity: 1; } }
@media (prefers-reduced-motion: reduce) { [data-testid="stElementContainer"]::after { animation: none !important; } }
/* weather banner above the map */
.ng-weather-banner { display: flex; align-items: center; gap: .7rem; margin: 0 0 .45rem 0; padding: .5rem .85rem;
  border-radius: 12px; border: 1px solid #1e293b; font-size: .85rem; color: #e2e8f0; position: relative; overflow: hidden; }
.ng-weather-banner b { color: #f8fafc; }
.ng-weather-banner.ng-w-monsoon { background-color: #12203a; background-image:
  repeating-linear-gradient(104deg, rgba(190,214,255,0) 0, rgba(190,214,255,0) 9px, rgba(190,214,255,.45) 10px, rgba(190,214,255,0) 11px);
  background-size: 90px 160px; animation: ng-rain 0.55s linear infinite; }
.ng-weather-banner.ng-w-summer { background: linear-gradient(90deg, #3b2a0f, #1f2a44); }
.ng-weather-banner.ng-w-winter { background: linear-gradient(90deg, #2a2438, #1a2540); }
@media (prefers-reduced-motion: reduce) { .ng-weather-banner { animation: none !important; } }
.ng-pillbox { margin: .2rem 0 .8rem 0; padding: .65rem .8rem; border: 1px solid #e2e8f0; border-radius: 12px; background: #f8fafc; }
.ng-pillbox .ng-pill-title { font-size: .78rem; font-weight: 600; color: #475569; letter-spacing: .02em; margin-bottom: .35rem; }
.ng-pill { display: inline-block; margin: 0 .35rem .35rem 0; padding: .22rem .65rem; border-radius: 999px; font-size: .82rem; line-height: 1.3; }
.ng-pill.ng-mode-rule { background: #e0e7ff; color: #3730a3; font-weight: 600; }
.ng-pill.ng-mode-llm { background: #f3e8ff; color: #6b21a8; font-weight: 600; }
.ng-pill.ng-change { background: #dcfce7; color: #166534; }
.ng-pill.ng-note { background: #fef3c7; color: #92400e; border-radius: 10px; }
.ng-pill.ng-same { background: #e2e8f0; color: #334155; }
.ng-card { border: 1px solid #e2e8f0; border-radius: 14px; padding: .8rem .95rem; background: #ffffff; height: 100%; }
.ng-card .ng-card-label { font-size: .78rem; color: #64748b; font-weight: 600; }
.ng-card .ng-card-value { font-size: 1.35rem; font-weight: 700; color: #0f172a; margin: .1rem 0; }
.ng-card .ng-card-meaning { font-size: .85rem; color: #334155; margin-top: .25rem; }
.ng-badge { display: inline-block; padding: .12rem .55rem; border-radius: 999px; font-size: .72rem; font-weight: 700; vertical-align: middle; }
.ng-bar { display: flex; height: 10px; border-radius: 6px; overflow: hidden; background: #e2e8f0; margin: .4rem 0 .15rem 0; }
.ng-bar span { display: block; height: 100%; }
.ng-plot { border: 2px solid #1f4ed8; border-radius: 14px; padding: .8rem 1rem; background: #f8fbff; margin-top: .6rem; }
.ng-insight { margin: .35rem 0 .2rem; padding: .45rem .7rem; border-left: 3px solid #0ea5e9; background: #f0f9ff; border-radius: 4px; color: #0c4a6e; font-size: .88rem; }
.ng-plot h4 { margin: 0 0 .5rem 0; font-size: 1rem; color: #0f172a; }
</style>
"""
st.markdown(STUDIO_CSS, unsafe_allow_html=True)


def replay_tour() -> None:
    """Button callback: a new tour key makes the browser treat the walkthrough as unseen, so it plays in full."""
    st.session_state["tour_run"] = int(st.session_state.get("tour_run", 0)) + 1
    st.session_state["tour_replay"] = True


_c_bar, _c_tour = st.columns([6, 1.3], vertical_alignment="center")
_c_bar.markdown(
    '<div class="ng-bar"><span class="ng-title">NagarGraph</span>'
    '<span class="ng-sub">Architect &amp; Civil Engineering Studio</span>'
    '<span class="ng-badge" title="Capacity, climate and FAR figures are simplified planning heuristics, '
    'not regulatory or engineering results.">Conceptual &middot; non-regulatory</span></div>',
    unsafe_allow_html=True,
)
_c_tour.button("🧭 Guided Tour", key="tour_button", on_click=replay_tour, type="primary", width="stretch",
               help="Replay the spotlight walkthrough of the studio.")

# ---- Describe your layout (plain-English prompt) --------------------------
PROMPT_CHIPS = [  # (short label, full prompt applied when clicked)
    ("Monsoon eco-town", "Monsoon-resilient eco-town for 30,000 people with 30% parks"),
    ("High-density hub", "High-density commercial hub for 60,000 people with rotated grid"),
    ("Low-rise suburb", "Low-rise suburban neighborhood with wide 150m blocks"),
]
PROMPT_EXAMPLES = [full for _, full in PROMPT_CHIPS]
SITE_SOURCES = ["Sample site", "Upload GeoJSON", "Draw on map"]
SAMPLE_CENTRE = (21.1045, 79.005)
PUBLIC_MAP_HEIGHT = 650
# prompt setting -> widget key
_WIDGETS = {
    "target_population": "w_target_population", "residential_pct": "w_residential", "commercial_pct": "w_commercial",
    "park_pct": "w_green", "roads_pct": "w_roads_pct", "road_pattern": "w_road_pattern",
    "road_spacing_m": "w_road_spacing", "road_angle_deg": "w_road_angle",
    "residential_floors": "w_res_floors", "commercial_floors": "w_com_floors",
    "hospitals": "w_civic_hospitals", "police": "w_civic_police", "schools": "w_civic_schools",
    "gym_parks": "w_gym_parks", "avoid_highways": "w_osm_auto",
}


def _current_targets() -> dict:
    ss = st.session_state
    targets = {name: ss.get(widget) for name, widget in _WIDGETS.items()}
    label = ss.get("w_season", SEASON_LABELS["all"])
    targets["season"] = next((k for k, v in SEASON_LABELS.items() if v == label), "all")
    return targets


def _llm_config():
    """Optional AI parsing. The sidebar key wins; otherwise GEMINI_API_KEY, OPENAI_API_KEY or llm_api_key in st.secrets.

    Gemini keys use Google's structured-JSON endpoint, anything else an OpenAI-compatible one. With no key the
    built-in parser alone is used.
    """
    key = (st.session_state.get("llm_api_key_input") or "").strip()
    if key:
        try:
            secrets = st.secrets
            return config_for_key(key, secrets.get("llm_base_url"), secrets.get("llm_model")) if not key.startswith("AIza") \
                else config_for_key(key, model=secrets.get("GEMINI_MODEL"))
        except Exception:  # no secrets file configured
            return config_for_key(key)
    try:
        secrets = st.secrets
        if str(secrets.get("GEMINI_API_KEY", "")).strip():
            return config_for_key(str(secrets["GEMINI_API_KEY"]).strip(), model=secrets.get("GEMINI_MODEL"), provider="gemini")
        if str(secrets.get("OPENAI_API_KEY", "")).strip():
            return config_for_key(str(secrets["OPENAI_API_KEY"]).strip(), secrets.get("llm_base_url"),
                                  secrets.get("llm_model"), provider="openai")
        legacy = str(secrets.get("llm_api_key", "")).strip()
        if legacy:
            return config_for_key(legacy, secrets.get("llm_base_url"), secrets.get("llm_model"))
    except Exception:  # no secrets file configured
        pass
    return None


PROMPT_HISTORY_KEPT = 3


def apply_prompt(text=None):
    """Button callback: parse the prompt and write the result into the sidebar widgets."""
    ss = st.session_state
    if text is not None:
        ss["prompt_text"] = text
    history = list(ss.get("prompt_history") or [])[-PROMPT_HISTORY_KEPT:]  # the last 3 interactions refine this one
    result = parse_planning_prompt_ex(ss.get("prompt_text", ""), _current_targets(), llm_config=_llm_config(),
                                      history=history)
    for name, widget in _WIDGETS.items():
        ss[widget] = result.targets[name]
    ss["w_season"] = SEASON_LABELS[result.targets["season"]]  # (follow-ups start from the current widget values)
    ss["prompt_feedback"] = {"changes": result.changes, "recognized": result.recognized, "llm_used": result.llm_used,
                             "llm_error": result.llm_error, "toast": True, "mode": result.mode,
                             "before_after": result.before_after, "unrecognized": result.unrecognized,
                             "placements": result.placements, "placed": [], "insight": result.insight}
    ss["pending_placements"] = list(result.placements)  # resolved to pins once the site is loaded
    summary = "; ".join(list(result.changes) + [p["label"] for p in result.placements]) or "nothing changed"
    ss["prompt_history"] = (history + [{"prompt": ss.get("prompt_text", ""), "summary": summary}])[-PROMPT_HISTORY_KEPT:]


# manual architect pins and drawn boundaries live in session state
ss = st.session_state
ss.setdefault("manual_pins", [])
ss.setdefault("parcel_conversions", [])
ss.setdefault("selected_plot", None)
ss.setdefault("convert_epoch", 0)
ss.setdefault("map_epoch", 0)


def _bump_map() -> None:
    """A new map key remounts the map component, which clears the shapes drawn on it."""
    ss["map_epoch"] = ss.get("map_epoch", 0) + 1


def clear_pins() -> None:
    ss["manual_pins"] = []
    _bump_map()


def undo_pin() -> None:
    ss["manual_pins"] = list(ss.get("manual_pins") or [])[:-1]
    _bump_map()


def add_coord_pin() -> None:
    ss["manual_pins"] = list(ss.get("manual_pins") or []) + [
        {"lon": float(ss.get("w_pin_lon", 0.0)), "lat": float(ss.get("w_pin_lat", 0.0)),
         "brush": ss.get("w_brush") or BRUSH_NAMES[0]}
    ]
    _bump_map()


def use_drawn_boundary() -> None:
    drawn = ss.pop("pending_boundary", None)
    if drawn:
        ss["drawn_site"] = drawn
        ss["w_site_source"] = "Draw on map"
    _bump_map()


def discard_pending_boundary() -> None:
    ss.pop("pending_boundary", None)
    _bump_map()


def clear_drawn_boundary() -> None:
    ss.pop("drawn_site", None)
    ss.pop("pending_boundary", None)
    _bump_map()


def handle_drawings(result, allow_pins: bool = True) -> None:
    """React to what the user drew: remember a polygon as the pending boundary, turn markers into pins."""
    polygon, new_pins = split_drawings((result or {}).get("all_drawings"), ss.get("w_brush") or BRUSH_NAMES[0], allow_pins)
    if new_pins:  # commit the markers, then remount the map so the pins show as styled dots
        ss["manual_pins"] = list(ss.get("manual_pins") or []) + new_pins
        if polygon is not None:
            ss["pending_boundary"] = polygon
        _bump_map()
        st.rerun()
    if polygon is not None and polygon != ss.get("pending_boundary"):
        ss["pending_boundary"] = polygon
        st.rerun()  # shows the "Use Drawn Boundary" button; the drawn shape stays on the map


def handle_map_click(result) -> None:
    """Remember which plot or pin the user clicked on the 2D map (shown as the Selected Plot Card)."""
    click = (result or {}).get("last_object_clicked")
    if not isinstance(click, dict) or click.get("lat") is None or click.get("lng") is None:
        return
    lat, lon = float(click["lat"]), float(click["lng"])
    key = (round(lat, 7), round(lon, 7))
    if ss.get("last_click_key") == key:
        return  # the same click is reported again on later reruns
    ss["last_click_key"] = key
    idx = nearest_pin(ss.get("manual_pins") or [], lon, lat)
    ss["selected_plot"] = {"kind": "pin", "index": idx, "lon": lon, "lat": lat} if idx is not None \
        else {"kind": "parcel", "lon": lon, "lat": lat}


def render_pending_boundary_bar() -> None:
    if ss.get("pending_boundary"):
        c1, c2, c3 = st.columns([2, 2, 5], vertical_alignment="center")
        c1.button("Use Drawn Boundary", type="primary", on_click=use_drawn_boundary, key="use_drawn_boundary",
                  width="stretch")
        c2.button("Discard drawn shape", on_click=discard_pending_boundary, key="discard_drawn", width="stretch")
        c3.caption("A polygon is drawn on the map. Use it as the site boundary instead of the current one.")


def prompt_bar() -> None:
    """One row: the prompt box with Apply, then three quick presets."""
    c_form, *c_chips = st.columns([7, 1.5, 1.5, 1.5], vertical_alignment="bottom")
    with c_form, st.container(key="prompt_box"):
        with st.form("prompt_form", border=False):
            c_in, c_go = st.columns([6, 1], vertical_alignment="bottom")
            c_in.text_input(
                "Describe your layout", key="prompt_text", label_visibility="collapsed",
                placeholder="Describe your layout: 50k people, 30% parks, 2 hospitals, grid rotated 45 degrees, monsoon...",
            )
            c_go.form_submit_button("Apply", type="primary", on_click=apply_prompt, width="stretch")
    for i, (col, (label, full)) in enumerate(zip(c_chips, PROMPT_CHIPS)):
        col.button(label, key=f"chip_{i}", on_click=apply_prompt, args=(full,), help=full, width="stretch")


prompt_bar()

def _esc(text) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_interpretation(fb: dict) -> None:
    """The "AI Interpretation" pill box under the prompt bar: mode, exact before -> after changes, ignored words."""
    llm = fb.get("mode") == LLM_MODE
    pills = [f'<span class="ng-pill {"ng-mode-llm" if llm else "ng-mode-rule"}">Mode: {_esc(fb.get("mode"))}</span>']
    for label, before, after in fb.get("before_after") or []:
        pills.append(f'<span class="ng-pill ng-change">{_esc(label)}: {_esc(before)} &rarr; {_esc(after)}</span>')
    for label in fb.get("placed") or []:
        pills.append(f'<span class="ng-pill ng-change">&#128205; {_esc(label)}</span>')
    if not fb.get("before_after") and not fb.get("placements"):
        pills.append('<span class="ng-pill ng-same">No setting changed'
                     + (" (those values were already in place)" if fb.get("recognized") else "") + "</span>")
    for note in fb.get("unrecognized") or []:
        pills.append(f'<span class="ng-pill ng-note">{_esc(note)}</span>')
    st.markdown(
        '<div class="ng-pillbox"><div class="ng-pill-title">AI INTERPRETATION: what your prompt changed</div>'
        + "".join(pills) + "</div>",
        unsafe_allow_html=True,
    )
    if fb.get("insight"):
        st.markdown(f'<div class="ng-insight"><b>Trade-off insight:</b> {_esc(fb["insight"])}</div>', unsafe_allow_html=True)
    if llm:
        st.caption("The AI model filled in details the built-in rules did not catch; rule-based values always win. "
                   "Words listed as not recognized may still have been used by the model.")
    if fb.get("llm_error"):
        st.caption(fb["llm_error"])
    if not fb.get("before_after") and not fb.get("recognized") and not fb.get("placements"):
        st.caption("Try a population (\"50k people\"), land-use shares (\"30% parks\"), a grid (\"rotated 45 degrees\", "
                   "\"spacing 150m\"), building height (\"high-rise\") or a season (\"monsoon\").")


_fb = st.session_state.get("prompt_feedback")
if _fb:
    if _fb["changes"] and _fb.pop("toast", False):
        st.toast("Layout updated:\n" + "\n".join(f"- {c}" for c in _fb["changes"]), icon="✅")
    render_interpretation(_fb)

# ---- Sidebar: three accordions --------------------------------------------
st.sidebar.markdown('<div class="ng-side-title">Studio controls</div>', unsafe_allow_html=True)
upload = None

with st.sidebar.expander("1. Site & Draw Boundary", expanded=True):
    with st.container(key="site_source"):
        source = st.radio("Site source", SITE_SOURCES, key="w_site_source",
                          help="Use the sample, upload a GeoJSON file, or draw the boundary on the map.")
    if source == "Upload GeoJSON":
        upload = st.file_uploader("GeoJSON file", type=["geojson", "json"])
    elif source == "Draw on map":
        if ss.get("drawn_site"):
            st.success("Using your drawn boundary.")
            st.button("Clear drawn boundary", on_click=clear_drawn_boundary, key="clear_drawn", width="stretch")
        else:
            st.info("Use the polygon tool on the map, then press Use Drawn Boundary.")
    osm_auto = st.checkbox(
        "Auto-protect existing highways & rivers (OSM)", value=True, key="w_osm_auto",
        help="Looks up major roads, railways, rivers and lakes inside the site on OpenStreetMap and keeps "
             "them clear as no-build zones. Needs an internet connection; results are cached for an hour.",
    )
    use_env = st.checkbox(
        "Show live terrain & local climate (Open-Meteo)", value=True, key="w_env_api",
        help="Looks up elevation on a 5 x 5 grid over the site and recent local temperature and rain. Context only: "
             "it does not change the layout. Needs an internet connection.",
    )

with st.sidebar.container(key="zoning_accordion"):
    with st.sidebar.expander("2. Road Grid & Zoning", expanded=True):
        road_pattern = st.selectbox("Road pattern", PATTERNS, key="w_road_pattern")
        road_spacing = st.slider("Road spacing (m)", 40, 300, 120, step=10, key="w_road_spacing")
        road_angle = st.slider("Road angle (degrees)", 0, 180, 0, step=5, key="w_road_angle")
        st.markdown("**Land use (%)**")
        residential = st.slider("Residential", 0, 100, 50, key="w_residential")
        commercial = st.slider("Commercial", 0, 100, 15, key="w_commercial")
        green = st.slider("Park / open space", 0, 100, 15, key="w_green")
        roads_pct = st.slider("Roads and utilities", 0, 100, 20, key="w_roads_pct")
        total_pct = residential + commercial + green + roads_pct
        shares_ok = total_pct == 100
        if shares_ok:
            st.success("Land-use shares sum to 100%")
        else:
            st.error(f"Land-use shares sum to {total_pct}%; they must sum to 100%.")
        st.caption(
            "Roads take the space their spacing implies. Residential, commercial and park "
            "shares are applied to the remaining parcel area in these proportions."
        )
        target_population = st.number_input(
            "Target population", min_value=1000, max_value=1_000_000, value=40_000, step=1000,
            key="w_target_population",
        )

with st.sidebar.expander("3. Civic & Engineering Scenarios", expanded=False):
    st.markdown("**Masterplan archetype**")
    archetype_label = st.selectbox(
        "Masterplan archetype", [ARCHETYPE_LABELS[a] for a in ARCHETYPES], key="w_archetype",
        label_visibility="collapsed",
        help="Balanced Grid is the standard layout. TOD builds 8-12 floor mixed-use towers around a transit hub. "
             "Sponge-City widens the riparian green buffer, adds bioswales and raises residential blocks on a podium. "
             "Compare all three in the Scenario Comparison tab.",
    )
    archetype = normalize_archetype(archetype_label)
    st.caption(ARCHETYPE_SUMMARIES[archetype])
    st.markdown("**Civic facilities**")
    st.caption("0 means automatic: 1 hospital per 25,000, 1 police station per 30,000 and 1 school per 12,000 people.")
    civic_hospitals = st.number_input("Hospitals / health centers", 0, 50, 0, key="w_civic_hospitals")
    civic_police = st.number_input("Police / emergency stations", 0, 50, 0, key="w_civic_police")
    civic_schools = st.number_input("Public schools", 0, 50, 0, key="w_civic_schools")
    gym_parks = st.checkbox("Gym & sports courts in larger parks", value=True, key="w_gym_parks")
    civic_counts = {"hospital": int(civic_hospitals), "police": int(civic_police), "school": int(civic_schools)}

    st.markdown("**Architect brush (manual pins)**")
    brush_name = st.selectbox("Architect Brush", BRUSH_NAMES, key="w_brush")
    st.caption(f"{BRUSHES[brush_name].help}. Use the marker tool on the 2D map: the structure is placed exactly where "
               "you click, and roads and blocks adapt around it.")
    _summary = pins_summary(ss.get("manual_pins"))
    st.caption("Pins: " + (", ".join(f"{name} x {n}" for name, n in _summary.items()) or "none yet"))
    _b1, _b2 = st.columns(2)
    _b1.button("Undo last pin", on_click=undo_pin, key="undo_pin", disabled=not ss.get("manual_pins"), width="stretch")
    _b2.button("Clear Manual Pins", on_click=clear_pins, key="clear_pins", disabled=not ss.get("manual_pins"),
               width="stretch")
    if st.checkbox("Place a pin by coordinates", key="w_pin_by_coords"):
        _lat0, _lon0 = ss.get("site_centre", SAMPLE_CENTRE)
        st.number_input("Latitude", value=float(_lat0), format="%.6f", key="w_pin_lat")
        st.number_input("Longitude", value=float(_lon0), format="%.6f", key="w_pin_lon")
        st.button("Add pin", on_click=add_coord_pin, key="add_coord_pin", width="stretch")

    st.markdown("**Weather / season**")
    with st.container(key="season_selector"):
        season_label = st.selectbox("Weather / Season Condition", list(SEASON_LABELS.values()), key="w_season")
    season = next(key for key, label in SEASON_LABELS.items() if label == season_label)
    st.caption("Seasonal indices are conceptual heuristics. Wind is not modelled.")

    st.markdown("**Building assumptions**")
    setback = st.slider("Setback (m)", 0.0, 12.0, 5.0, step=0.5)
    res_floors = st.slider("Residential floors", 1, 12, 4, key="w_res_floors")
    com_floors = st.slider("Commercial floors", 1, 8, 3, key="w_com_floors")
    household_size = st.slider("Household size (persons)", 2.0, 7.0, 4.0, step=0.1)

    st.markdown("**AI-assisted prompt parsing (optional)**")
    st.text_input("Gemini or OpenAI API key", type="password", key="llm_api_key_input",
                  help="Optional. Leave blank to use the built-in parser only. You can also set GEMINI_API_KEY or "
                       "OPENAI_API_KEY in st.secrets.")
    st.caption(
        "With a key, only your prompt text and the current numeric settings (never the site or results) are sent: to "
        "Google Gemini for keys starting with AIza, otherwise to an OpenAI-compatible service (set llm_base_url and "
        "llm_model in st.secrets to change it). If the service fails, the built-in parser answers instead. "
        "Without a key everything stays on this machine."
    )

assumptions = BuildingAssumptions(
    setback_m=setback,
    residential_floors=res_floors,
    commercial_floors=com_floors,
    household_size=household_size,
)

@st.cache_data(ttl=3600, show_spinner=False)
def cached_osm_no_build(site_wkt: str):
    """OSM no-build zones for a site, keyed by its geometry WKT so slider changes never re-query the network."""
    from shapely import wkt

    site = gpd.GeoDataFrame(geometry=[wkt.loads(site_wkt)], crs=4326)
    return fetch_osm_no_build(site)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_terrain(site_wkt: str):
    """Terrain summary keyed by the site geometry, so slider changes never re-query the network."""
    from shapely import wkt

    return fetch_terrain(gpd.GeoDataFrame(geometry=[wkt.loads(site_wkt)], crs=4326))


@st.cache_data(ttl=3600, show_spinner=False)
def cached_climate(lat: float, lon: float):
    return fetch_climate(round(lat, 3), round(lon, 3))


@st.cache_data(show_spinner=False)
def cached_suite(site_json, nobuild_json, base_args, assumption_args, civic_args=(0, 0, 0, True), pins=(),
                 archetype="balanced", mode="grid"):
    site = gpd.GeoDataFrame.from_features(json.loads(site_json)["features"], crs=4326)
    nobuild = (
        gpd.GeoDataFrame.from_features(json.loads(nobuild_json)["features"], crs=4326)
        if nobuild_json
        else None
    )
    base = BaseTargets(*base_args, assumptions=BuildingAssumptions(*assumption_args),
                       hospitals=civic_args[0], police=civic_args[1], schools=civic_args[2], gym_parks=civic_args[3],
                       pins=tuple(pins), archetype=archetype)
    return generate_archetype_suite(site, nobuild, base) if mode == "archetypes" else generate_scenario_suite(site, nobuild, base)


EXAMPLE_GEOJSON = """{
  "type": "FeatureCollection",
  "features": [
    {"type": "Feature", "properties": {"type": "site"},
     "geometry": {"type": "Polygon", "coordinates": [[[79.000, 21.100], [79.010, 21.100],
                  [79.010, 21.109], [79.000, 21.109], [79.000, 21.100]]]}},
    {"type": "Feature", "properties": {"type": "no_build", "name": "Pond"},
     "geometry": {"type": "Polygon", "coordinates": [[[79.003, 21.103], [79.006, 21.103],
                  [79.006, 21.105], [79.003, 21.105], [79.003, 21.103]]]}}
  ]
}"""


def show_input_error(message: str) -> None:
    """Friendly explanation of a bad site file, with a minimal valid example."""
    st.error(f"**This file can't be used as a site.** {message}")
    with st.expander("What a site GeoJSON should look like", expanded=True):
        st.markdown(
            "- A `FeatureCollection` in **EPSG:4326** (longitude, latitude in degrees).\n"
            "- Exactly **one** feature with `\"properties\": {\"type\": \"site\"}` and a "
            "`Polygon` or `MultiPolygon` geometry.\n"
            "- Optional features with `\"type\": \"no_build\"` for protected areas "
            "(water bodies, heritage zones). They are clipped to the site.\n"
            "- Polygons must be closed, non-empty and must not cross themselves.\n"
            "- Coordinates in metres (for example UTM) are not accepted: reproject to lon/lat first."
        )
        st.code(EXAMPLE_GEOJSON, language="json")


def comparison_display(suite, season="all"):
    """Comparison table for the screen: section headings as their own rows."""
    index, data, last = [], [], None
    for section, label, values in comparison_rows(suite, season):
        if section != last:
            index.append(section.upper())
            data.append([""] * len(suite))
            last = section
        index.append(label)
        data.append(values)
    return pd.DataFrame(data, index=index, columns=[f"{s.scenario_id}: {s.name}" for s in suite])


CAMERA_BUTTONS = [
    ("birdseye", "Bird's-Eye"),
    ("oblique", "45° City Model"),
    ("street_level", "Street-Level View"),
]
CAMERA_HELP = {
    "birdseye": "Straight-down view of the whole site.",
    "oblique": "Tilted city-model view.",
    "street_level": "Low eye-level view looking down the main avenue between the buildings.",
}


def _hex(rgba):
    return "#{:02x}{:02x}{:02x}".format(*rgba[:3])


SEASON_HEADLINES = {
    "monsoon": ("🌧️", "Monsoon: heavy rain"),
    "summer": ("☀️", "Summer: peak heat"),
    "winter": ("❄️", "Winter: low sun"),
}


def compute_weather(site_gdf, nobuild_gdf, roads, parcels, buildings, season):
    """The season's weather overlay, or ``None`` for All Seasons, no parcels, or if it cannot be built."""
    if season == "all" or parcels is None or not len(parcels):
        return None
    try:
        return weather_overlay(season, site_gdf, nobuild_gdf, roads, parcels, buildings)
    except Exception:  # an overlay is decoration: never let it take the map down
        return None


def show_html_frame(html: str, height: int) -> None:
    """Embed generated HTML (our own pydeck page) in a frame: ``st.iframe`` where available, else the older helper."""
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:
        components.html(html, height=height, scrolling=False)


def render_weather_banner(season, weather) -> None:
    """Banner above the map plus the marker that makes the map frame carry the animated weather overlay."""
    if weather is None:
        return
    icon, title = SEASON_HEADLINES[season]
    mood = SEASON_LIGHTING[season]["mood"]
    st.markdown(
        f'<div class="ng-weather-banner ng-w-{season}"><span style="font-size:1.25rem">{icon}</span>'
        f"<span><b>{title}.</b> {weather.summary} Lighting: {mood.lower()}.</span></div>",
        unsafe_allow_html=True,
    )
    st.markdown(f'<div class="ng-weather-marker ng-w-{season}"></div>', unsafe_allow_html=True)


def render_map_view(prefix, site_gdf, nobuild_gdf, analysis, roads, parcels, buildings, height=PUBLIC_MAP_HEIGHT, suffix="",
                    season="all", amenities=None, pins=None, editable=False):
    """2D / 3D toggle above the map, plus camera presets for the 3D view.

    With ``editable`` the 2D map carries the draw tools (polygon: new site boundary, marker: architect pin).
    With a season selected, the map carries that season's live weather overlay (flood ponding, heat zones or winter
    shadows) and a banner; monsoon also gets an animated rain overlay on the map frame.
    """
    cam_key = f"{prefix}_camera"
    st.session_state.setdefault(cam_key, "oblique")
    with st.container(key="view_mode_toggle" if prefix == "single" else f"view_mode_toggle_{prefix}"):
        view = st.radio("Map view", ["2D Map", "3D City & Street View"], horizontal=True, key=f"{prefix}_view_mode")
    weather = compute_weather(site_gdf, nobuild_gdf, roads, parcels, buildings, season)
    realistic = False
    theme = DEFAULT_THEME
    if view != "2D Map":
        theme = normalize_theme(st.radio(
            "3D Visual Theme", list(THEME_LABELS.values()), horizontal=True, key=f"{prefix}_theme",
            help="Architectural Maquette: a clean daylight scale model on a light basemap. Dark GIS Blueprint: cool "
                 "blue line-work on a dark basemap.",
        ))
        realistic = st.checkbox(
            "Realistic sun & shadows (beta)", key=f"{prefix}_realistic",
            help="Adds a deck.gl LightingEffect (a directional sun at the season's angle that casts real shadows, plus an "
                 "ambient fill). Streamlit's built-in 3D chart cannot draw it, so this renders in pydeck's own viewer, "
                 "which loads its scripts from the internet, and it is experimental. The default view already paints "
                 "each building's shadow on the ground.",
        )
    render_weather_banner(season, weather)
    if view == "2D Map":
        fmap = build_map(manual_analysis.site, manual_analysis.no_build, roads, parcels, buildings, season=season,
                         auto_nobuild=auto_gdf, amenities=amenities, pins=pins,
                         pending_boundary=ss.get("pending_boundary") if editable else None,
                         draw="full" if editable else None, weather=weather)
        if season != "all":
            st.caption(f"Season view: {SEASON_LABELS[season]}. The basemap is lightly tinted to match.")
        out = st_folium(
            fmap, height=height, use_container_width=True,
            returned_objects=["all_drawings", "last_object_clicked"] if editable else [],
            key=f"{prefix}_map_2d{suffix}_{ss.get('map_epoch', 0) if editable else 0}",
        )
        if editable:
            handle_map_click(out)
            handle_drawings(out)
            st.caption("Click any plot or pin on the map to open its Selected Plot Card below.")
        return

    def choose(preset):
        st.session_state[cam_key] = preset

    for col, (preset, label) in zip(st.columns(len(CAMERA_BUTTONS)), CAMERA_BUTTONS):
        col.button(
            label,
            key=f"{prefix}_cam_{preset}",
            on_click=choose,
            args=(preset,),
            type="primary" if st.session_state[cam_key] == preset else "secondary",
            width="stretch",
        )
    preset = st.session_state[cam_key]
    try:
        deck = create_3d_deck(
            site_gdf, manual_nobuild_gdf, roads, parcels, buildings, camera_preset=preset, season=season,
            auto_nobuild_gdf=auto_gdf, amenities_gdf=amenities, weather=weather, show_weather=weather is not None,
            effects=realistic, theme=theme,
        )
    except Exception as exc:  # shown as guidance, not a stack trace
        st.error(f"The 3D view could not be built ({type(exc).__name__}: {exc}). The 2D map is still available.")
        return
    if realistic:
        show_html_frame(deck_html(deck), height)
    else:
        st.pydeck_chart(deck, height=height, key=f"{prefix}_deck_{preset}{suffix}")
    pal = THEMES[theme]
    chips = [
        ("Residential (terracotta / limestone)" if theme == DEFAULT_THEME else "Residential", _hex(pal["residential"])),
        ("Commercial (slate glass)" if theme == DEFAULT_THEME else "Commercial", _hex(pal["commercial"])),
        ("Park / open space", _hex(pal["park"])),
        ("Roads", _hex(pal["road"])),
        ("Street trees", _hex(STREET_TREE_CANOPY_COLORS[1])),
        ("Hospital", _hex(pal["civic"]["hospital"][0] if theme != DEFAULT_THEME else pal["civic"]["hospital"][1])),
        ("Police station", _hex(pal["civic"]["police"][0])),
        ("School", _hex(pal["civic"]["school"][0])),
        ("Transit hub", _hex(pal["civic"]["transit"][0])),
        ("Utility yard / STP", _hex(pal["civic"]["utility"][0])),
        ("Flood podium", _hex(PODIUM_COLOR)),
        ("Bioswale corridor", _hex(BIOSWALE_COLOR)),
        ("Park gym & court", _hex(GYM_COLOR)),
        ("No-build zone", _hex(NOBUILD_LINE_COLOR)),
        ("Existing highway / river (OSM)", _hex(AUTO_NOBUILD_FILL_COLOR)),
        ("Site boundary", _hex(pal["site_line"])),
    ] + ([(name, _hex(color)) for name, color in weather.legend] if weather else [])
    st.markdown(
        " &nbsp; ".join(
            f'<span style="display:inline-block;width:12px;height:12px;background:{c};'
            f'margin-right:4px;vertical-align:middle;border:1px solid #888;"></span>{name}'
            for name, c in chips
        ),
        unsafe_allow_html=True,
    )
    if season != "all":
        st.caption(f"Season view: {SEASON_LABELS[season]}. The basemap is lightly tinted to match. "
                   f"Lighting: {SEASON_LIGHTING[season]['mood'].lower()}.")
    st.caption(
        f"{CAMERA_HELP[preset]} Drag to pan, right-drag (or Ctrl + drag) to rotate and tilt, scroll to zoom. "
        f"Building height = floors × {FLOOR_HEIGHT_M:g} m. Buildings of 4+ floors stand on a 2-storey podium base with a "
        "stepped-back tower and a roof cap; 5+ floors add rooftop parapets and plant boxes. Hover for details. Trees are illustrative, not a planting plan. "
        "Basemap tiles need an internet connection."
    )


SEASON_ICONS = {"monsoon": "🌧️", "summer": "☀️", "winter": "❄️"}


def render_seasonal_panel(results, season):
    """Seasonal resilience metrics and weather-specific warnings for the selected season(s)."""
    st.header("Seasonal Resilience (conceptual)")
    st.caption(CLIMATE_DISCLAIMER)
    for name in SEASONS if season == "all" else (season,):
        r = results[name]
        m = r.metrics
        st.subheader(f"{SEASON_ICONS[name]} {r.title}")
        if climate_ctx.get(name):
            st.caption(f"{climate_ctx[name]} (Open-Meteo; real weather beside the conceptual score below)")
        if name == "monsoon":
            c = st.columns(4)
            c[0].metric("Impervious surface ratio", f"{m['impervious_ratio_pct']:.2f}%",
                        help="(road right-of-way + building footprints) / net site area. Warning above 65%.")
            c[1].metric("Water-buffer safety", f"{m['water_buffer_safety_pct']:.2f}%",
                        help="% of parcels that are not built within 20 m of a no-build water zone.")
            c[2].metric("Built parcels within 20 m of water", f"{m['built_parcels_in_buffer']:.0f}")
            c[3].metric("Flood resilience score", f"{m['flood_resilience_score']:.1f} / 100")
        elif name == "summer":
            c = st.columns(4)
            c[0].metric("Green cooling coverage", f"{m['green_cooling_coverage_pct']:.2f}%",
                        help="(park area + street-tree corridor proxy) / net site area. Warning below 18%.")
            c[1].metric("Street-tree corridor proxy", f"{m['street_tree_area_m2'] / 10_000:.2f} ha",
                        help="Road length x 3 m of tree strip.")
            c[2].metric("Built-up heat island index", f"{m['heat_island_index']:.1f} / 100", help="Lower is cooler.")
            c[3].metric("Thermal comfort score", f"{m['thermal_comfort_score']:.1f} / 100")
        else:
            c = st.columns(4)
            c[0].metric("Average building height", f"{m['avg_building_height_m']:.1f} m")
            c[1].metric("Road spacing", f"{m['road_spacing_m']:.0f} m")
            c[2].metric("Aspect ratio (height / spacing)", f"{m['aspect_ratio']:.3f}",
                        help="Low-sunlight warning above 0.5.")
            c[3].metric("Open-space exposure score", f"{m['open_space_exposure_score']:.1f} / 100")
        for w in r.warnings:
            st.warning(w, icon=SEASON_ICONS[name])
        if not r.warnings:
            st.success(f"No {name} warnings for this scenario.")
        for note in r.notes:
            st.caption(note)
        if name == "winter":
            st.caption("Wind is not modelled: this index covers solar access only.")
    with st.expander("Seasonal assumptions (conceptual heuristics)"):
        st.json(next(iter(results.values())).assumptions_dict)


def render_assumptions_panel():
    """Exact metric definitions, capacity formula and limitations."""
    a = assumptions
    with st.expander("Assumptions, Formulas & Limitations"):
        st.warning(CONCEPTUAL_DISCLAIMER, icon="⚠️")
        st.markdown(
            f"""
#### Land-use deviation
- Parcel areas are measured in the site's local UTM CRS (m²).
- **Actual %** = 100 × area of that land use ÷ total parcel area.
- **Target %** = 100 × slider value ÷ (residential + commercial + park sliders). Road space is not a
  target: it follows from the road spacing, so the "Roads and utilities" slider only has to make the
  sliders add up to 100.
- **Deviation (pp)** = |Actual % − Target %|, in percentage points. An alert appears above 5 pp.

#### Road connectivity (NetworkX)
- Every road segment is an edge; its two end points (rounded to 1 mm) are nodes. Segments are cut at
  every junction, so each junction is a node.
- **Connected components**: 1 is ideal. More than 1 means disconnected road islands.
- **Intersection nodes**: nodes where 3 or more segments meet (degree ≥ 3).
- **Average node degree** = 2 × edges ÷ nodes.
- **Dead-end ratio** = nodes of degree 1 ÷ all nodes. Streets that end at the site boundary or at a
  no-build clearance also count as dead ends.

#### Constraint violations
- Overlap area (m²) of **road rights-of-way** (centreline buffered by 6 m for arterials and 4 m for
  secondary streets), **parcels** and **buildings** with the `no_build` polygons.
- Roads keep 7 m clear of no-build zones and parcels keep 0.5 m clear, so the expected value is 0 m².
  An alert appears above 0.01 m² (projection round-off).

#### Conceptual population capacity
- **Footprint**: one rectangle per residential or commercial parcel, inset by the setback
  (**{a.setback_m:g} m**) and scaled down if it would cover more than **{a.max_coverage:.0%}** of the parcel.
- **Floor area** = footprint × floors (residential **{a.residential_floors}**, commercial **{a.commercial_floors}**).
- **Households** = residential floor area × efficiency (**{a.efficiency:g}**) ÷ net area per household
  (**{a.net_area_per_household_m2:g} m²**).
- **Population** = households × household size (**{a.household_size:g}**).
- **Difference** = estimate − target, also shown as a % of the target. An alert appears when capacity is
  more than 5% below target.
- **Infeasible target**: the upper bound is net developable area × coverage × residential floors ×
  efficiency ÷ net area per household × household size. A target above it triggers an "infeasible" alert.

#### Masterplan archetypes
- **Balanced Grid** is the standard layout. **Transit-Oriented Development**: a transit hub (yours, or the arterial parcel
  nearest the centre) anchors the plan. A parcel's closeness to the core is 1 at the hub falling to 0 at 300 m (at least 0.5
  on the main arterial); from 0.35 it gets an 8 to 12 floor mixed-use tower. Near green space the height is capped: where
  10% or less of the 60 m around a parcel is park or water nothing changes, at 25% or more it is 2-floor low-rise, and
  the cap falls evenly in between.
- **Sponge-City**: every parcel within 40 m of water is kept as park (the park target rises to cover it, so it is not
  a land-use deviation), a 4 m bioswale corridor follows the middle of that buffer (or the long axis of large parks when
  there is no water), and residential buildings stand on a 3.2 m flood podium (it raises the roof, not the floor area).

#### Live weather and lighting
- Monsoon shows the lowest-lying parcels as flood ponding. Without elevation data "low-lying" is a ranking: nearness to
  the water (or site edge) plus paved share; the share that ponds is 0.4 x impervious ratio, between 5% and 30%.
- Summer shows a local heat map (40 m cells, same formula as the heat-island index) with hot asphalt cells against cool park cells.
- Winter shows each building's shadow (its footprint swept along the shadow direction, length = height / tan(sun altitude)),
  street segments with at least 60% of their right-of-way in shadow as shaded canyons, and sun rays from the tallest roofs.
  The sun is a textbook solar-angle formula for 15:30 solar time at the winter solstice (about 22 degrees high at 21 N).
- These are visual aids, not hydrology, thermal or solar simulations. Lighting changes the 3D material and colour grade per
  season; the optional *Realistic sun & shadows (beta)* view adds a deck.gl directional sun with shadows.

#### Building Density (FSI) / FAR
- **Building Density (FSI)** (Net FSI / FAR) = total gross floor area of every building (residential, commercial and civic) ÷ net
  developable area. It is a conceptual density figure, not a bylaw FAR (which is usually per plot).
- **Green coverage** = park parcel area ÷ net developable area. **Climate score** = the mean of the
  conceptual flood-resilience, thermal-comfort and open-space-exposure scores (or the selected season's own score).

#### Manual architect pins
- A pin becomes a rectangle centred where you clicked: hospital 40 x 30 m (5 floors), police / fire station
  30 x 25 m (2), school 50 x 40 m (3), transit hub 40 x 25 m (2), utility yard / STP 40 x 40 m (1),
  landmark tower 25 x 25 m (12 floors), park pocket 30 x 30 m and no-build zone 40 x 40 m.
- Placed structures are **locked**: their position, land use and floors are never changed. Roads keep clear of them and
  the surrounding blocks are cut around them. Placed hospitals, police stations and schools count towards the civic
  requirements. A pin is skipped, with a note, if it is outside the site, in a no-build zone or on another pin.

#### Civic facilities and park amenities
- **Civic parcels** are taken from non-park parcels, preferably on arterials: at least 1 hospital / primary health
  center per 25,000 target population, 1 police / emergency station per 30,000 and 1 public school per 12,000
  (rounded up, never fewer than one of each). Civic never takes more than 15% of the non-park parcels; a shortfall raises an alert.
- Civic buildings are 5 floors (hospital), 2 (police) and 3 (school). They are **not** counted in the population
  capacity, and civic area is left out of the land-use share check.
- **Park micro-zones** (parks over 1,500 m² only): an open-air gym and sports court pad, walking paths and four
  tree-canopy clusters, placed by a fixed rule so results repeat. They are illustrative and do not change any metric except the
  reported gym area.

#### Seasonal indices (conceptual planning heuristics)
- **Monsoon.** Impervious surface ratio = (road right-of-way area + building footprint area) ÷ net site area;
  a runoff warning appears above **{IMPERVIOUS_WARN:.0%}**. Water-buffer safety = share of parcels that are not
  built (residential or commercial) within **{WATER_BUFFER_M:g} m** of a no-build zone (all no-build zones are
  treated as water). Flood resilience score = 100 × (0.6 × (1 − impervious ratio) + 0.4 × buffer safety).
- **Summer.** Green cooling coverage = (park parcel area + road length × **{TREE_STRIP_WIDTH_M:g} m** street-tree strip)
  ÷ net site area; a heat warning appears below **{GREEN_WARN:.0%}**. Heat island index = 100 × clamp(impervious
  ratio − 0.5 × green coverage, 0, 1). Thermal comfort score = 100 × (0.6 × min(1, green coverage ÷ 0.30) +
  0.4 × (1 − heat island index ÷ 100)).
- **Winter.** Aspect ratio = average building height ÷ road spacing; exposure score = 100 × max(0, 1 − aspect ratio);
  a low-sunlight warning appears above **{ASPECT_WARN:g}**. Wind, sun angle and shading by individual buildings
  are **not** modelled.
- These are simple formulas, not hydrological, thermal or solar simulations, and are not suitable for drainage
  design or comfort certification.

#### Limitations
- Greenfield sites only: no existing roads, buildings, terrain, slope, flooding or soil.
- Roads are generated as one of two regular grids with two classes (arterial, secondary). There is no
  hierarchy optimisation, traffic model or utility network.
- Parcels come from recursive bounding-box splitting, so shapes can be irregular and are not checked
  against minimum frontage or plot-size by-laws.
- Buildings are single rectangles per parcel. There is no FAR, zoning, parking or fire-code check.
  The 3D view extrudes them to floors × {FLOOR_HEIGHT_M:g} m on flat ground; street level is a camera angle, not a
  walkable model.
- Seasonal indices ignore terrain, rainfall data, soil, climate files and wind; they only compare layouts against each other.
- Capacity numbers depend entirely on the assumptions above and are **conceptual and non-regulatory**.
  They must not be used for approvals, design or investment decisions.
- Land use is allocated greedily to the nearest achievable area, so actual shares differ slightly from targets.
- Scenarios B and C are fixed variations of your baseline (rotation, spacing, park boost). They are
  examples, not an optimisation, and the Trade-Off Explorer weights reflect planner priorities rather
  than one universally best design.
"""
        )


def render_env_context():
    """Real terrain (elevation, slope) and a note when it is unavailable; the flat-ground model is unchanged."""
    if terrain is None:
        return
    st.subheader("Terrain context (Open-Meteo)")
    if terrain.source == "default":
        st.info(terrain.note + " Layouts always assume flat ground.")
        return
    t1, t2, t3 = st.columns(3)
    t1.metric("Elevation range", f"{terrain.range_m:,.0f} m", help=f"{terrain.min_m:,.0f} to {terrain.max_m:,.0f} m above sea level")
    t2.metric("Average slope", f"{terrain.avg_slope_pct:.1f}%", help="From a 5 x 5 elevation grid over the site's bounding box.")
    t3.metric("Terrain class", terrain.classification.capitalize())
    (st.warning if terrain.classification == "hilly" else st.caption)(terrain.description)


def render_comparison(analysis, site_gdf, nobuild_gdf):
    st.subheader("Scenario Comparison")
    compare_mode = st.radio(
        "Compare", ["Road-grid variants (A / B / C)", "Masterplan archetypes"], horizontal=True, key="w_compare_mode",
        help="Grid variants change the road grid of the archetype picked in the sidebar. Masterplan archetypes keep "
             "your grid and shares and compare Balanced Grid, TOD and Sponge-City side by side.",
    )
    by_archetype = compare_mode == "Masterplan archetypes"
    if by_archetype:
        st.caption(
            "A is the Balanced Grid, B is Transit-Oriented Development (8-12 floor towers around a transit hub, "
            "tapering to 2-floor low-rise near parks and water) and C is Sponge-City (40 m riparian green buffer, "
            "bioswale corridors and raised residential podiums). All three use your sidebar road grid, land-use "
            "shares and target population."
        )
    else:
        st.caption(
            f"A uses your sidebar settings ({ARCHETYPE_LABELS[archetype]}). B rotates the grid by +30° and tightens "
            "spacing by 20%. C switches to the offset grid, widens spacing by 15% and adds 5 points to park "
            "(trimming residential and commercial proportionally)."
        )
    base_args = (
        float(road_spacing), float(road_angle), road_pattern,
        float(residential), float(commercial), float(green), int(target_population),
    )
    assumption_args = (
        assumptions.setback_m, assumptions.max_coverage, assumptions.residential_floors,
        assumptions.commercial_floors, assumptions.efficiency,
        assumptions.net_area_per_household_m2, assumptions.household_size, assumptions.min_footprint_m2,
    )
    try:
        with st.spinner("Generating scenarios A, B and C (roads, parcels, buildings, metrics)..."):
            suite = cached_suite(
                site_gdf.to_json(), nobuild_gdf.to_json() if len(nobuild_gdf) else None,
                base_args, assumption_args,
                (int(civic_hospitals), int(civic_police), int(civic_schools), bool(gym_parks)),
                tuple((p["lon"], p["lat"], p["brush"]) for p in pins),
                archetype, "archetypes" if by_archetype else "grid",
            )
    except Exception as exc:  # shown as guidance, not a stack trace
        st.error(
            f"**Scenario generation failed** ({type(exc).__name__}: {exc}). Try a larger road spacing, "
            "a different angle, or check that the site is not almost entirely covered by no-build zones."
        )
        return

    for s in suite:
        for alert in s.warnings:
            st.warning(f"**Scenario {s.scenario_id}:** {alert}", icon="🚨")

    # -- maps
    st.subheader("Maps")
    view = st.radio("Scenarios on map", ["Side by side"] + [f"{s.scenario_id}: {s.name}" for s in suite], horizontal=True)
    st.markdown(
        " &nbsp; ".join(
            f'<span style="display:inline-block;width:12px;height:12px;background:{c};'
            f'margin-right:4px;vertical-align:middle;border:1px solid #888;"></span>{name}'
            for name, c in LEGEND
        ),
        unsafe_allow_html=True,
    )
    if view == "Side by side":
        for col, s in zip(st.columns(len(suite)), suite):
            with col:
                st.markdown(f"**{s.scenario_id}: {s.name}**")
                fmap = build_map(manual_analysis.site, manual_analysis.no_build, s.roads, s.parcels, s.buildings, legend=False,
                                season=season, auto_nobuild=auto_gdf, amenities=s.amenities,
                                weather=compute_weather(site_gdf, nobuild_gdf, s.roads, s.parcels, s.buildings, season))
                st_folium(fmap, height=420, use_container_width=True, returned_objects=[], key=f"cmp_map_{s.scenario_id}")
        st.caption("Select a single scenario above to explore it in 3D.")
    else:
        s = next(x for x in suite if view.startswith(x.scenario_id + ":"))
        render_map_view(
            "cmp", site_gdf, nobuild_gdf, analysis, s.roads, s.parcels, s.buildings,
            suffix=f"_{s.scenario_id}", season=season, amenities=s.amenities,
        )

    # -- metrics table
    st.subheader("All metrics side by side")
    st.dataframe(comparison_display(suite, season), width="stretch")
    st.download_button(
        "Download comparison table (.csv)",
        data=comparison_csv(suite, season),
        file_name="nagargraph_comparison.csv",
        mime="text/csv",
        key="dl_csv",
    )

    # -- seasonal alerts
    st.subheader(f"Seasonal alerts: {SEASON_LABELS[season]}")
    st.caption(CLIMATE_DISCLAIMER)
    for name in SEASONS if season == "all" else (season,):
        if climate_ctx.get(name):
            st.caption(f"{SEASON_ICONS[name]} {climate_ctx[name]}")
    shown_alerts = 0
    for s in suite:
        for name in SEASONS if season == "all" else (season,):
            for w in s.seasonal_warnings.get(name, []):
                st.warning(f"**Scenario {s.scenario_id}, {SEASON_LABELS[name]}:** {w}", icon=SEASON_ICONS[name])
                shown_alerts += 1
    if not shown_alerts:
        st.success("No seasonal warnings for any scenario.")

    # -- trade-off explorer
    st.subheader("Trade-Off Explorer")
    st.info(
        "These weights express planner priorities. There is no single universally optimal "
        "design: change the weights and the ranking changes. Scores are on a 0 to 1 scale."
    )
    w1, w2, w3 = st.columns(3)
    weights = {
        "population_fit": w1.slider("Population fit", 0, 10, 5),
        "green_space": w2.slider("Green space", 0, 10, 5),
        "connectivity": w3.slider("Connectivity", 0, 10, 5),
    }
    if sum(weights.values()) == 0:
        st.warning("All weights are zero, so no scenario can be scored. Raise at least one weight.")
    scores = pd.DataFrame(tradeoff_scores(suite, weights))
    shown = scores.rename(
        columns={
            "population_fit": "Population fit",
            "green_space": "Green space",
            "connectivity": "Connectivity",
            "weighted_score": "Weighted score",
            "violates_constraints": "Violates constraints?",
            "scenario_id": "ID",
            "name": "Scenario",
        }
    )
    st.dataframe(
        shown.style.format({c: "{:.2f}" for c in ["Population fit", "Green space", "Connectivity", "Weighted score"]}),
        hide_index=True,
        width="stretch",
    )
    st.bar_chart(scores.set_index("scenario_id")["weighted_score"])
    with st.expander("How the criteria are scored"):
        st.markdown(
            "- **Population fit** = 1 − |capacity vs target %| ÷ 50, floored at 0.\n"
            "- **Green space** = park share of parcel area ÷ 30%, capped at 1.\n"
            "- **Connectivity** = (1 ÷ connected road components) × (1 − dead-end ratio).\n"
            "- **Weighted score** = weighted average of the three using the sliders above."
        )

    # -- downloads
    st.subheader("Download scenarios and layers")
    st.caption("Scenario .json files include inputs, metrics, warnings and layers and can be re-imported below.")
    for col, s in zip(st.columns(len(suite)), suite):
        col.download_button(
            f"Scenario {s.scenario_id} (.json)",
            data=scenario_to_json(s),
            file_name=f"nagargraph_scenario_{s.scenario_id}.json",
            mime="application/json",
            key=f"dl_{s.scenario_id}",
        )
        col.download_button(
            f"Scenario {s.scenario_id} layers (.geojson)",
            data=json.dumps(layout_geojson(s)),
            file_name=f"nagargraph_layers_{s.scenario_id}.geojson",
            mime="application/geo+json",
            key=f"dl_geo_{s.scenario_id}",
        )
    st.download_button(
        "All scenarios, all layers (.geojson)",
        data=json.dumps(layout_geojson(suite)),
        file_name="nagargraph_layers_all.geojson",
        mime="application/geo+json",
        key="dl_geo_all",
    )

    # -- re-import
    with st.expander("Load a saved scenario file"):
        saved = st.file_uploader("Scenario .json", type=["json"], key="scenario_upload")
        if saved is not None:
            try:
                loaded = scenario_from_json(saved.getvalue())
            except ValueError as exc:
                st.error(
                    f"Could not load this scenario file: {exc}. Use a .json file downloaded from "
                    "this app's Scenario Comparison mode."
                )
            else:
                m = loaded.metrics
                st.write(
                    f"**{loaded.scenario_id}: {loaded.name}**: {len(loaded.roads)} road segments, "
                    f"{len(loaded.parcels)} parcels, {len(loaded.buildings)} buildings. "
                    f"Capacity {m['population_estimated']:,} vs target {m['population_target']:,}; "
                    f"{m['warning_count']} warning(s)."
                )
                for alert in loaded.warnings:
                    st.warning(alert, icon="🚨")
                st.caption(loaded.disclaimer)
                fmap = build_map(None, [], loaded.roads, loaded.parcels, loaded.buildings, legend=False)
                st_folium(fmap, height=420, use_container_width=True, returned_objects=[], key="loaded_map")


# ---- Main: resolve the site -----------------------------------------------


def render_draw_canvas() -> None:
    """Blank hero map for drawing a brand-new site boundary (no GeoJSON needed)."""
    st.info("**Draw your site.** Pan and zoom to your plot (the search box finds places), choose the polygon tool, "
            "click each corner and close the shape, then press **Use Drawn Boundary**.")
    render_pending_boundary_bar()
    fmap = folium.Map(location=list(ss.get("site_centre", SAMPLE_CENTRE)), zoom_start=15)
    folium.plugins.Geocoder(collapsed=True, position="topright").add_to(fmap)
    if ss.get("pending_boundary"):
        folium.GeoJson(
            ss["pending_boundary"], name="Drawn boundary (pending)",
            style_function=lambda _: {"color": "#38bdf8", "weight": 3, "dashArray": "8 6", "fillOpacity": 0.08},
        ).add_to(fmap)
    folium.plugins.Draw(
        export=False, position="topleft", show_geometry_on_click=False,
        draw_options={"polyline": False, "rectangle": False, "circle": False, "circlemarker": False, "marker": False,
                      "polygon": {"allowIntersection": False, "shapeOptions": {"color": "#38bdf8"}}},
        edit_options={"edit": False, "remove": True},
    ).add_to(fmap)
    out = st_folium(fmap, height=PUBLIC_MAP_HEIGHT, use_container_width=True, returned_objects=["all_drawings"],
                    key=f"draw_site_{ss.get('map_epoch', 0)}")
    handle_drawings(out, allow_pins=False)


def run_guided_tour() -> None:
    """Show the spotlight tour once to a first-time visitor (the browser remembers it) and again on every replay."""
    if not tour_available():
        return
    try:
        tour = make_tour(int(ss.get("tour_run", 0)))
        if tour is None:
            return
        if ss.pop("tour_replay", False) or not ss.get("tour_auto_started"):
            ss["tour_auto_started"] = True
            tour.start()
    except Exception:  # noqa: BLE001 - the walkthrough is a nicety: never let it take the studio down
        return


run_guided_tour()

if source == "Draw on map" and not ss.get("drawn_site"):
    render_draw_canvas()
    st.stop()

payload = None
if source == "Sample site":
    payload = SAMPLE_PATH
elif source == "Upload GeoJSON":
    if upload is not None:
        payload = upload.getvalue()
else:
    payload = boundary_to_geojson(ss["drawn_site"])

if payload is None:
    st.info("Upload a GeoJSON file in the sidebar to begin.")
    st.stop()

try:
    analysis = load_and_analyze(payload)
except ValidationError as exc:
    show_input_error(str(exc))
    st.stop()
except Exception as exc:  # anything unexpected: guidance instead of a stack trace
    show_input_error(f"The file could not be processed ({type(exc).__name__}).")
    st.stop()

for message in analysis.warnings:
    st.warning(message)

site_gdf = gpd.GeoDataFrame(geometry=[analysis.site], crs=4326)
_centre = analysis.site.centroid
ss["site_centre"] = (_centre.y, _centre.x)

# Manual pins: "No-Build Zone" pins join the file's own no-build zones (drawn red) before anything else runs.
pins, pin_messages = normalize_pins(ss.get("manual_pins"))
manual_analysis = merge_no_build(analysis, no_build_zones(pins, site_gdf))  # the file's zones plus no-build pins
analysis = manual_analysis
manual_nobuild_gdf = gpd.GeoDataFrame(geometry=manual_analysis.no_build, crs=4326)
auto_gdf = None
if osm_auto:
    with st.spinner("Checking OpenStreetMap for existing highways and rivers..."):
        auto_gdf, osm_warning = cached_osm_no_build(analysis.site.wkt)
    if osm_warning:
        st.warning(osm_warning)
    elif len(auto_gdf):
        names = ", ".join(sorted(set(auto_gdf["name"])))
        st.info(f"Auto-protected from OpenStreetMap: {names}. Uncheck the sidebar option to ignore them.")
    if not len(auto_gdf):
        auto_gdf = None
    else:
        analysis = merge_osm_into_analysis(analysis, auto_gdf)  # engine sees manual + auto zones
nobuild_gdf = gpd.GeoDataFrame(geometry=analysis.no_build, crs=4326)


def place_prompt_pins() -> bool:
    """Turn the prompt's spatial intents ("hospital near center") into architect pins inside the site."""
    todo = ss.pop("pending_placements", None) or []
    if not todo:
        return False
    placed_pins, report, existing = [], [], list(pins)
    for item in todo:
        pin = resolve_placement(site_gdf, manual_nobuild_gdf, item["brush"], item["relation"], auto_gdf=auto_gdf,
                                existing_pins=existing)
        if pin is None:
            report.append(f"{item['label']}: no free spot found, so nothing was placed")
        else:
            placed_pins.append(pin)
            existing.append(pin)
            report.append(f"{item['label']}: pin placed")
    if placed_pins:
        ss["manual_pins"] = list(ss.get("manual_pins") or []) + placed_pins
    if ss.get("prompt_feedback") is not None:
        ss["prompt_feedback"]["placed"] = report
    return bool(placed_pins)


if place_prompt_pins():
    st.rerun()  # redraw with the new pins in place
terrain, climate_ctx = None, {}
if use_env:
    with st.spinner("Looking up terrain and local climate (Open-Meteo)..."):
        terrain = cached_terrain(manual_analysis.site.wkt)
        _c = manual_analysis.site.centroid
        _climate = cached_climate(_c.y, _c.x)
    climate_ctx = season_context(_climate)

# ---- Generate the single scenario ----------------------------------------------------------------------
locked_result = locked_footprints(pins, site_gdf, nobuild_gdf)  # user-placed structures, fixed before anything else
pin_messages = pin_messages + locked_result.warnings
parcels = buildings = capacity = metrics = seasonal = amenities = layout = None
try:
    with st.spinner("Generating road network..."):
        roads, road_warning = generate_road_network(
            site_gdf, with_obstacles(nobuild_gdf, locked_result.gdf), road_spacing, road_angle, road_pattern
        )
    if shares_ok:
        with st.spinner("Generating parcels, buildings and metrics..."):
            layout = generate_layout(
                site_gdf, nobuild_gdf, roads,
                {"residential_pct": residential, "commercial_pct": commercial, "park_pct": green,
                 "target_population": int(target_population), "archetype": archetype, "gym_parks": gym_parks,
                 "civic_hospitals": civic_counts["hospital"], "civic_police": civic_counts["police"],
                 "civic_schools": civic_counts["school"],
                 "parcel_conversions": normalize_conversions(ss.get("parcel_conversions"))},
                assumptions, locked_result.gdf,
            )
            pin_messages = pin_messages + list(layout.notes)
            parcels, amenities, buildings = layout.parcels, layout.amenities, layout.buildings
            capacity = estimate_capacity(buildings, assumptions)
            metrics = evaluate_scenario(
                site_gdf, nobuild_gdf, roads, parcels, buildings, layout.targets,
                int(target_population), capacity, assumptions, civic_counts=civic_counts,
            )
            seasonal = evaluate_all_seasons(
                site_gdf, nobuild_gdf, roads, parcels, buildings, road_spacing_m=road_spacing
            )
except Exception as exc:  # shown as guidance, not a stack trace
    st.error(
        f"**Generation failed** ({type(exc).__name__}: {exc}). Try a larger road spacing, a different "
        "angle, or check that the site is not almost entirely covered by no-build zones."
    )
    st.stop()


# ---- KPIs --------------------------------------------------------------------------------------------------


def climate_score(results, season_key):
    """Mean of the three conceptual season scores (0-100), or the selected season's own score."""
    scores = {
        "monsoon": results["monsoon"].metrics["flood_resilience_score"],
        "summer": results["summer"].metrics["thermal_comfort_score"],
        "winter": results["winter"].metrics["open_space_exposure_score"],
    }
    return scores[season_key] if season_key in scores else sum(scores.values()) / len(scores)


def render_kpis() -> None:
    """Four-number summary strip under the map."""
    with st.container(key="kpi_strip"):
        _render_kpi_columns()


def _render_kpi_columns() -> None:
    k1, k2, k3, k4 = st.columns(4)
    if metrics is None:
        for col, label in zip((k1, k2, k3, k4), ("Est. Population", "Building Density (FSI)", "Green Coverage", "Climate Score")):
            col.metric(label, "–", help="Shown once the land-use shares add up to 100%.")
        return
    net = analysis.net_area_m2
    green_pct = 100.0 * float(parcels.loc[parcels["land_use"] == "park", "area_m2"].sum()) / net if net > 0 else 0.0
    k1.metric("Est. Population", f"{capacity.population:,}", delta=f"{metrics.population.delta_pct:+.1f}% vs target",
              help="Conceptual capacity from residential floor area and household size.")
    k2.metric("Building Density (FSI)", f"{floor_area_ratio(buildings, net):.2f}×",
              help="Floor Space Index (also called FAR): the floor area of every building, civic included, divided by "
                   "the buildable land. 1.0× means the floors add up to the same area as the land.")
    k3.metric("Green Coverage", f"{green_pct:.1f}%", help="Park parcels / net developable area.")
    k4.metric("Climate Score", f"{climate_score(seasonal, season):.0f} / 100",
              help="Conceptual: the mean of the flood-resilience, thermal-comfort and open-space-exposure scores, "
                   "or the selected season's own score.")


def render_far_breakdown() -> None:
    """Floor area and coverage per use, against the net developable area."""
    st.subheader("Floor area ratio (FAR) breakdown")
    net = analysis.net_area_m2
    rows = []
    for label, mask in (
        ("Residential", buildings["land_use"] == "residential"),
        ("Commercial", buildings["land_use"] == "commercial"),
        ("Civic & placed facilities", buildings["land_use"] == "civic"),
    ):
        sub = buildings[mask]
        footprint, gfa = float(sub["footprint_area_m2"].sum()), float(sub["floor_area_m2"].sum())
        rows.append({"Use": label, "Buildings": len(sub), "Footprint (ha)": round(footprint / 10_000, 2),
                     "Gross floor area (ha)": round(gfa / 10_000, 2), "FAR contribution": round(gfa / net, 3) if net else 0.0,
                     "Site coverage (%)": round(100 * footprint / net, 2) if net else 0.0})
    total = {k: (round(sum(r[k] for r in rows), 3) if k != "Use" else "Total") for k in rows[0]}
    st.dataframe(pd.DataFrame(rows + [total]), hide_index=True, width="stretch")
    st.caption(f"Net developable area {net / 10_000:,.2f} ha. Net FSI / FAR = total gross floor area / net developable area.")
    if layout is not None:
        st.subheader(f"Masterplan archetype: {ARCHETYPE_LABELS[archetype]}")
        st.caption(ARCHETYPE_SUMMARIES[archetype])
        am = archetype_metrics(buildings, parcels, amenities, layout.riparian_m)
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Tallest building", f"{am['max_floors']} floors", help=f"{am['max_floors'] * FLOOR_HEIGHT_M:.1f} m at {FLOOR_HEIGHT_M:g} m per floor")
        a2.metric(f"Towers ({TOWER_FLOORS}+ floors)", am["tower_buildings"])
        a3.metric("Low-rise (2 floors or fewer)", am["lowrise_buildings"])
        a4.metric("Transit hubs", am["transit_hubs"])
        b1, b2, b3 = st.columns(3)
        b1.metric("Riparian green buffer", f"{am['riparian_buffer_m']:g} m", help="Parcels this close to water are kept as park (Sponge-City).")
        b2.metric("Bioswale corridor", f"{am['bioswale_length_m']:,.0f} m")
        b3.metric("Residential blocks on flood podium", am["podium_buildings"])


# ---- Plot & Parcel Inspector -----------------------------------------------------------------------------
def _badge(status: str, label: str) -> str:
    fg, bg = STATUS_COLORS[status]
    return f'<span class="ng-badge" style="color:{fg};background:{bg}">{_esc(label)}</span>'


def _indicator_card(ind, second_color: str) -> str:
    bar = ""
    if ind.bar is not None:
        first, second = ind.bar
        bar = (f'<div class="ng-bar"><span style="width:{max(0.0, min(100.0, first)):.1f}%;background:#94a3b8"></span>'
               f'<span style="width:{max(0.0, min(100.0, second)):.1f}%;background:{second_color}"></span></div>')
    return (f'<div class="ng-card" title="{_esc(ind.help)}"><div class="ng-card-label">{_esc(ind.label)}</div>'
            f'<div class="ng-card-value">{_esc(ind.value)}</div>{_badge(ind.status, ind.status_label)}{bar}'
            f'<div class="ng-card-meaning">{_esc(ind.meaning)}</div></div>')


def render_inspector() -> None:
    """Three plain-English indicators with status badges: density, open ground vs built, rainwater absorption."""
    st.subheader("Plot & Parcel Inspector")
    if metrics is None or buildings is None or seasonal is None:
        st.caption("Shown once the land-use shares add up to 100%.")
        return
    net = analysis.net_area_m2
    cards = [
        (density_indicator(floor_area_ratio(buildings, net)), "#16a34a"),
        (open_ground_indicator(buildings, net), "#22c55e"),
        (rain_absorption_indicator(seasonal["monsoon"].metrics["impervious_ratio_pct"]), "#22c55e"),
    ]
    for col, (ind, color) in zip(st.columns(3), cards):
        col.markdown(_indicator_card(ind, color), unsafe_allow_html=True)
    st.caption("Hover a card for a plain-language explanation. Badges are conceptual rules of thumb: Good, Moderate or "
               "High Risk. In the open-ground and rainwater bars, grey is built or paved and green is open or permeable.")


PIN_FROM_CONVERT = {"Hospital": "Hospital", "Police Station": "Police/Fire Station", "School": "School",
                    "Commercial": "Landmark Tower (12 floors)", "Park + Gym": "Park Pocket", "No-Build": "No-Build Zone"}
CONVERT_PLACEHOLDER = "Convert Plot To..."


def _convert_box(help_text: str):
    return st.selectbox(CONVERT_PLACEHOLDER, [CONVERT_PLACEHOLDER, *CONVERT_OPTIONS],
                        key=f"plot_convert_{ss.get('convert_epoch', 0)}", help=help_text)


def render_plot_card() -> None:
    """The Selected Plot Card for the plot or pin last clicked on the 2D map, with the Convert Plot To... dropdown."""
    sel = ss.get("selected_plot")
    if not sel:
        st.caption("Click any plot or pin on the 2D map to see its details here and convert it.")
        return
    if sel["kind"] == "pin":
        pins_now = ss.get("manual_pins") or []
        if sel.get("index") is None or sel["index"] >= len(pins_now):
            ss["selected_plot"] = None
            return
        pin = pins_now[sel["index"]]
        brush = BRUSHES[pin["brush"]]
        st.markdown('<div class="ng-plot"><h4>Selected Plot Card: placed structure</h4></div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("Structure", brush.label)
        c2.metric("Footprint", f"{brush.width_m:g} × {brush.depth_m:g} m")
        c3.metric("Floors", brush.floors if brush.floors else "–")
        choice = _convert_box("Switches this placed structure to another type. Residential removes the pin and "
                              "returns the spot to the generated layout.")
        if st.button("Remove this pin", key="plot_remove_pin"):
            ss["manual_pins"] = [p for i, p in enumerate(pins_now) if i != sel["index"]]
            ss["selected_plot"] = None
            _bump_map()
            st.rerun()
        if choice != CONVERT_PLACEHOLDER:
            if choice == "Residential":
                ss["manual_pins"] = [p for i, p in enumerate(pins_now) if i != sel["index"]]
                ss["selected_plot"] = None
            else:
                pins_now[sel["index"]] = {**pin, "brush": PIN_FROM_CONVERT[choice]}
                ss["manual_pins"] = list(pins_now)
            ss["convert_epoch"] = ss.get("convert_epoch", 0) + 1
            _bump_map()
            st.rerun()
        return
    row = find_parcel(parcels, sel["lon"], sel["lat"]) if parcels is not None else None
    if row is None:
        st.info("That spot is a road or lies outside the plots. Click inside a plot to select it.")
        return
    card = plot_card(row, buildings, assumptions)
    st.markdown(f'<div class="ng-plot"><h4>Selected Plot Card: plot {card.parcel_id}</h4></div>', unsafe_allow_html=True)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Area", f"{card.area_m2:,.0f} m²")
    c2.metric("Zone type", card.zone)
    c3.metric("Allowed floors", card.allowed_floors)
    c4.metric("Est. residents", f"{card.residents:,}" if card.land_use == "residential" else "–",
              help="Conceptual: floor area × efficiency ÷ area per household × household size.")
    c5.metric("Est. jobs", f"{card.jobs:,}" if card.land_use in ("commercial", "civic") else "–",
              help="Conceptual: floor area × efficiency ÷ 20 m² per job.")
    if card.note:
        st.caption(card.note)
    locked = row.get("locked") if hasattr(row, "get") else False
    if locked is True or (locked == 1 and locked == locked):
        st.caption("This plot is a placed structure: remove or change its pin instead.")
        return
    choice = _convert_box("Changes just this plot and rebuilds the layout around it. Park + Gym gets paths and a gym "
                          "court when the plot is large enough. Hospital, Police Station and School use the standard "
                          "civic building for that facility.")
    n_conv = len(normalize_conversions(ss.get("parcel_conversions")))
    if choice != CONVERT_PLACEHOLDER:
        ss["parcel_conversions"] = set_conversion(ss.get("parcel_conversions"), sel["lon"], sel["lat"], choice, parcels)
        ss["convert_epoch"] = ss.get("convert_epoch", 0) + 1
        st.rerun()
    if n_conv:
        if st.button(f"Undo all {n_conv} plot conversion{'s' if n_conv != 1 else ''}", key="plot_undo_conversions"):
            ss["parcel_conversions"] = []
            st.rerun()


# ---- The three tabs --------------------------------------------------------------------------------------
tab_canvas, tab_compare, tab_civil = st.tabs(["Live Canvas & KPIs", "Scenario Comparison", "Civil & FAR Breakdown"])

with tab_canvas:
    render_pending_boundary_bar()
    _alerts = ([road_warning] if road_warning else []) + (list(metrics.warnings) if metrics is not None else [])
    if metrics is None:
        st.warning("Land-use shares must sum to 100% before parcels and buildings are generated.")
    if _alerts:
        with st.expander(f"{len(_alerts)} alert{'s' if len(_alerts) != 1 else ''}", expanded=False):
            for alert in _alerts:
                st.warning(alert, icon="🚨")
    if pin_messages:
        with st.expander(f"{len(pin_messages)} pin note{'s' if len(pin_messages) != 1 else ''}", expanded=False):
            for note in pin_messages:
                st.warning(note, icon="📍")
    render_map_view("single", site_gdf, nobuild_gdf, analysis, roads, parcels, buildings, season=season,
                    amenities=amenities, pins=pins, editable=True)
    render_plot_card()
    render_kpis()
    render_inspector()
    st.caption(
        f"Area computed in EPSG:{analysis.utm_epsg}. Roads: {road_pattern}, {road_spacing} m spacing at {road_angle}°. "
        "Pick an architect brush in the sidebar, then use the marker tool on the 2D map to place a structure."
    )

with tab_compare:
    st.toggle("Generate scenarios A, B and C", key="w_compare",
              help="Runs three variations of your settings (about a minute the first time, then cached).")
    if not st.session_state.get("w_compare"):
        st.caption("Switch the toggle on to compare your baseline with a rotated, tighter grid (B) and a "
                   "green-priority offset grid (C).")
    elif not shares_ok:
        st.warning("Land-use shares must sum to 100% before scenarios are generated.")
    else:
        render_comparison(analysis, site_gdf, nobuild_gdf)

with tab_civil:
    st.warning(f"**Conceptual and non-regulatory.** {CONCEPTUAL_DISCLAIMER}", icon="⚠️")
    render_env_context()
    if buildings is not None:
        render_far_breakdown()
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

    if seasonal is not None:
        render_seasonal_panel(seasonal, season)

    if metrics is not None:
        st.header("Scenario Evaluation Metrics")
        if not metrics.warnings:
            st.success("No constraint violations or target alerts for this scenario.")

        st.subheader("Land use: target vs actual")
        lu = pd.DataFrame(
            [
                {
                    "Land use": d.land_use,
                    "Area (ha)": round(d.area_m2 / 10_000, 2),
                    "Target %": round(d.target_pct, 2),
                    "Actual %": round(d.actual_pct, 2),
                    "Deviation (pp)": round(d.deviation_pp, 2),
                }
                for d in metrics.landuse
            ]
        )
        st.dataframe(lu, hide_index=True, width="stretch")
        st.caption(
            f"Parcel area {parcels['area_m2'].sum() / 10_000:,.2f} ha of "
            f"{metrics.net_developable_area_m2 / 10_000:,.2f} ha net developable; the rest is "
            "road rights-of-way and trimmed slivers. Deviation is in percentage points."
        )

        st.subheader("Constraint violations (overlap with no-build zones)")
        cv = metrics.constraints
        v1, v2, v3, v4 = st.columns(4)
        v1.metric("Roads (with right-of-way)", f"{cv.by_layer['roads']:,.2f} m²")
        v2.metric("Parcels", f"{cv.by_layer['parcels']:,.2f} m²")
        v3.metric("Buildings", f"{cv.by_layer['buildings']:,.2f} m²")
        v4.metric("Total", f"{cv.total_m2:,.2f} m²")

        st.subheader("Road connectivity")
        rc = metrics.connectivity
        r1, r2, r3, r4, r5 = st.columns(5)
        r1.metric("Connected components", rc.components, help="Ideal is 1")
        r2.metric("Intersection nodes", rc.intersection_nodes, help="Nodes where 3+ segments meet")
        r3.metric("Total nodes", rc.nodes)
        r4.metric("Avg node degree", f"{rc.avg_degree:.2f}")
        r5.metric("Dead-end ratio", f"{rc.dead_end_ratio:.1%}", help="Degree-1 nodes / all nodes")

        st.subheader("Civic facilities & park amenities")
        civic = civic_summary(parcels, int(target_population), civic_counts)
        f1, f2, f3, f4 = st.columns(4)
        for col, t, label in zip((f1, f2, f3), FACILITY_TYPES, ("Hospitals / Health Centers", "Police Stations", "Public Schools")):
            col.metric(label, civic["present"][t], help=f"Required: {civic['required'][t]} ({FACILITY_LABELS[t]}, "
                       "at least 1 per 25,000 / 30,000 / 12,000 people)")
        f4.metric("Park gym & court area", f"{gym_area_m2(amenities):,.0f} m²",
                  help="Open-air gym and sports court pads in parks larger than 1,500 m².")

        st.subheader("Population capacity vs target")
        pc = metrics.population
        p1, p2, p3 = st.columns(3)
        p1.metric("Estimated capacity (conceptual)", f"{pc.estimated:,}")
        p2.metric("Target population", f"{pc.target:,}")
        p3.metric("Difference", f"{pc.delta:+,}", delta=f"{pc.delta_pct:+.2f}%")
    if capacity is not None:
        with st.expander("Capacity assumptions"):
            st.json(capacity.assumptions_dict)
            st.caption(capacity.disclaimer)

    render_assumptions_panel()
