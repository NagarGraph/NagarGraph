"""NagarGraph Streamlit app: load a site, set parameters, evaluate and compare scenarios."""

import json
import math
from pathlib import Path

import folium
import geopandas as gpd
import pandas as pd
import streamlit as st
from shapely.geometry import mapping
from streamlit_folium import st_folium

from core.buildings import (
    CONCEPTUAL_DISCLAIMER,
    FLOOR_HEIGHT_M,
    BuildingAssumptions,
    estimate_capacity,
    generate_buildings,
)
from core.climate import (
    ASPECT_WARN,
    CLIMATE_DISCLAIMER,
    GREEN_WARN,
    IMPERVIOUS_WARN,
    SEASON_LABELS,
    SEASON_TINTS,
    SEASONS,
    TREE_STRIP_WIDTH_M,
    WATER_BUFFER_M,
    evaluate_all_seasons,
)
from core.env_api import fetch_climate, fetch_terrain, season_context
from core.metrics import evaluate_scenario
from core.osm_context import fetch_osm_no_build, merge_osm_into_analysis
from core.prompt_parser import config_for_key, parse_planning_prompt_ex
from core.parcels import (
    FACILITY_LABELS,
    FACILITY_TYPES,
    civic_summary,
    generate_park_amenities,
    generate_parcels,
    gym_area_m2,
)
from core.roads import PATTERNS, generate_road_network
from core.scenarios import (
    BaseTargets,
    comparison_csv,
    comparison_rows,
    generate_scenario_suite,
    layout_geojson,
    scenario_from_json,
    scenario_to_json,
    tradeoff_scores,
)
from core.validation import ValidationError, load_and_analyze
from core.view3d import (
    AUTO_NOBUILD_FILL_COLOR,
    CIVIC_COLORS,
    COMMERCIAL_COLOR,
    GYM_COLOR,
    NOBUILD_LINE_COLOR,
    PARK_COLOR,
    RESIDENTIAL_COLOR,
    ROAD_COLOR,
    SITE_LINE_COLOR,
    create_3d_deck,
)

SAMPLE_PATH = Path(__file__).parent / "data" / "sample_site.geojson"

USE_STYLE = {
    "residential": ("#f4a261", "Residential"),
    "commercial": ("#9b59b6", "Commercial"),
    "park": ("#52b788", "Park / open space"),
    "civic": ("#cbd5e1", "Civic facility parcel"),
}
CIVIC_STYLE = {  # facility_type -> (fill, edge) for 2D buildings
    "hospital": ("#c8102e", "#ffffff"),
    "police": ("#14286e", "#d4af37"),
    "school": ("#0d9488", "#ccfbf1"),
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
    ("Arterial road", "#222222"),
    ("Secondary road", "#666666"),
]


def build_map(site_geom, no_build_geoms, roads, parcels, buildings, legend=True, season="all", auto_nobuild=None,
              amenities=None):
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
        ):
            subset = amenities[amenities["zone"] == zone]
            if len(subset):
                folium.GeoJson(
                    subset[["zone", "geometry"]].__geo_interface__,
                    name={"tree_cluster": "Tree clusters", "path": "Walking paths", "gym_court": "Gym & sports court"}[zone],
                    tooltip={"tree_cluster": "Tree cluster", "path": "Walking path",
                             "gym_court": "Open-Air Gym & Sports Court"}[zone],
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
    if legend:
        legend_html = (
            '<div style="position:fixed;bottom:20px;left:20px;z-index:9999;'
            "background-color:rgba(255,255,255,0.95);color:#111111;"
            "padding:8px 12px;border:1px solid #666;border-radius:4px;font:12px sans-serif;\">"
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
    return fmap



st.set_page_config(page_title="NagarGraph", layout="wide")
st.title("NagarGraph")

# ---- Describe your layout (plain-English prompt) --------------------------
PROMPT_EXAMPLES = [
    "Monsoon-resilient eco-town for 30,000 people with 30% parks",
    "High-density commercial hub for 60,000 people with rotated grid",
    "Low-rise suburban neighborhood with wide 150m blocks",
]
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


def apply_prompt(text=None):
    """Button callback: parse the prompt and write the result into the sidebar widgets."""
    ss = st.session_state
    if text is not None:
        ss["prompt_text"] = text
    result = parse_planning_prompt_ex(ss.get("prompt_text", ""), _current_targets(), llm_config=_llm_config())
    for name, widget in _WIDGETS.items():
        ss[widget] = result.targets[name]
    ss["w_season"] = SEASON_LABELS[result.targets["season"]]  # (follow-ups start from the current widget values)
    ss["prompt_feedback"] = {"changes": result.changes, "recognized": result.recognized, "llm_used": result.llm_used,
                             "llm_error": result.llm_error, "toast": True}


st.markdown("#### Describe Your Layout (Prompt)")
st.text_area(
    "Describe Your Layout (Prompt)",
    key="prompt_text",
    height=90,
    label_visibility="collapsed",
    placeholder="e.g. Eco-town for 50k people, 30% parks, 60% residential, tight grid rotated 45 degrees, mid-rise, monsoon",
)
st.button("Apply Prompt", type="primary", on_click=apply_prompt)
chip_cols = st.columns(len(PROMPT_EXAMPLES))
for i, (col, example) in enumerate(zip(chip_cols, PROMPT_EXAMPLES)):
    col.button(example, key=f"chip_{i}", on_click=apply_prompt, args=(example,), use_container_width=True)

_fb = st.session_state.get("prompt_feedback")
if _fb:
    if _fb["changes"]:
        _lines = "\n".join(f"- {c}" for c in _fb["changes"])
        if _fb.pop("toast", False):
            st.toast("Layout updated:\n" + _lines, icon="✅")
        st.success("Prompt applied. The sidebar now shows:\n" + _lines)
    elif _fb["recognized"]:
        st.info("Those settings were already in place, so nothing changed.")
    else:
        st.warning(
            "I could not find any layout settings in that text. Try a population (\"50k people\"), land-use shares "
            "(\"30% parks\"), a grid (\"rotated 45 degrees\", \"spacing 150m\"), building height (\"high-rise\") "
            "or a season (\"monsoon\")."
        )
    if _fb.get("llm_error"):
        st.caption(_fb["llm_error"])
    elif _fb.get("llm_used"):
        st.caption("AI parsing filled in details the built-in rules did not catch.")

# ---- Sidebar: mode and site input ----------------------------------------
mode = st.sidebar.radio("Mode", ["Single scenario", "Scenario comparison"])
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
road_pattern = st.sidebar.selectbox("Road pattern", PATTERNS, key="w_road_pattern")
road_spacing = st.sidebar.slider("Road spacing (m)", 40, 300, 120, step=10, key="w_road_spacing")
road_angle = st.sidebar.slider("Road angle (degrees)", 0, 180, 0, step=5, key="w_road_angle")

st.sidebar.header("Land use (%)")
residential = st.sidebar.slider("Residential", 0, 100, 50, key="w_residential")
commercial = st.sidebar.slider("Commercial", 0, 100, 15, key="w_commercial")
green = st.sidebar.slider("Park / open space", 0, 100, 15, key="w_green")
roads_pct = st.sidebar.slider("Roads and utilities", 0, 100, 20, key="w_roads_pct")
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

st.sidebar.header("Targets")
target_population = st.sidebar.number_input(
    "Target population", min_value=1000, max_value=1_000_000, value=40_000, step=1000,
    key="w_target_population",
)

st.sidebar.header("Civic facilities & parks")
st.sidebar.caption("Counts of 0 are automatic: 1 hospital per 25,000, 1 police station per 30,000 and 1 school per 12,000 people.")
civic_hospitals = st.sidebar.number_input("Hospitals / health centers", 0, 50, 0, key="w_civic_hospitals")
civic_police = st.sidebar.number_input("Police / emergency stations", 0, 50, 0, key="w_civic_police")
civic_schools = st.sidebar.number_input("Public schools", 0, 50, 0, key="w_civic_schools")
gym_parks = st.sidebar.checkbox("Gym & sports courts in larger parks", value=True, key="w_gym_parks")
civic_counts = {"hospital": int(civic_hospitals), "police": int(civic_police), "school": int(civic_schools)}

st.sidebar.header("Weather / Season")
season_label = st.sidebar.selectbox("Weather / Season Condition", list(SEASON_LABELS.values()), key="w_season")
season = next(key for key, label in SEASON_LABELS.items() if label == season_label)
st.sidebar.caption("Seasonal indices are conceptual heuristics. Wind is not modelled.")

st.sidebar.header("Existing infrastructure")
use_env = st.sidebar.checkbox(
    "Show live terrain & local climate (Open-Meteo)", value=True, key="w_env_api",
    help="Looks up elevation on a 5 x 5 grid over the site and recent local temperature and rain. Context only: "
         "it does not change the layout. Needs an internet connection.",
)
osm_auto = st.sidebar.checkbox(
    "Auto-protect existing highways & rivers (OSM)", value=True, key="w_osm_auto",
    help="Looks up major roads, railways, rivers and lakes inside the site on OpenStreetMap and keeps "
         "them clear as no-build zones. Needs an internet connection; results are cached for an hour.",
)

st.sidebar.header("Building assumptions")
setback = st.sidebar.slider("Setback (m)", 0.0, 12.0, 5.0, step=0.5)
res_floors = st.sidebar.slider("Residential floors", 1, 12, 4, key="w_res_floors")
com_floors = st.sidebar.slider("Commercial floors", 1, 8, 3, key="w_com_floors")
household_size = st.sidebar.slider("Household size (persons)", 2.0, 7.0, 4.0, step=0.1)

st.sidebar.header("Prompt parsing")
with st.sidebar.expander("AI-assisted parsing (optional)"):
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
def cached_suite(site_json, nobuild_json, base_args, assumption_args, civic_args=(0, 0, 0, True)):
    site = gpd.GeoDataFrame.from_features(json.loads(site_json)["features"], crs=4326)
    nobuild = (
        gpd.GeoDataFrame.from_features(json.loads(nobuild_json)["features"], crs=4326)
        if nobuild_json
        else None
    )
    base = BaseTargets(*base_args, assumptions=BuildingAssumptions(*assumption_args),
                       hospitals=civic_args[0], police=civic_args[1], schools=civic_args[2], gym_parks=civic_args[3])
    return generate_scenario_suite(site, nobuild, base)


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


def render_map_view(prefix, site_gdf, nobuild_gdf, analysis, roads, parcels, buildings, height=600, suffix="", season="all",
                    amenities=None):
    """2D / 3D toggle above the map, plus camera presets for the 3D view."""
    cam_key = f"{prefix}_camera"
    st.session_state.setdefault(cam_key, "oblique")
    view = st.radio("Map view", ["2D Map", "3D City & Street View"], horizontal=True, key=f"{prefix}_view_mode")
    if view == "2D Map":
        fmap = build_map(manual_analysis.site, manual_analysis.no_build, roads, parcels, buildings, season=season,
                         auto_nobuild=auto_gdf, amenities=amenities)
        if season != "all":
            st.caption(f"Season view: {SEASON_LABELS[season]}. The basemap is lightly tinted to match.")
        st_folium(fmap, height=height, use_container_width=True, returned_objects=[], key=f"{prefix}_map_2d{suffix}")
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
            auto_nobuild_gdf=auto_gdf, amenities_gdf=amenities,
        )
    except Exception as exc:  # shown as guidance, not a stack trace
        st.error(f"The 3D view could not be built ({type(exc).__name__}: {exc}). The 2D map is still available.")
        return
    st.pydeck_chart(deck, height=height, key=f"{prefix}_deck_{preset}{suffix}")
    chips = [
        ("Residential", _hex(RESIDENTIAL_COLOR)),
        ("Commercial", _hex(COMMERCIAL_COLOR)),
        ("Park / open space", _hex(PARK_COLOR)),
        ("Roads", _hex(ROAD_COLOR)),
        ("Hospital", _hex(CIVIC_COLORS["hospital"][0])),
        ("Police station", _hex(CIVIC_COLORS["police"][0])),
        ("School", _hex(CIVIC_COLORS["school"][0])),
        ("Park gym & court", _hex(GYM_COLOR)),
        ("No-build zone", _hex(NOBUILD_LINE_COLOR)),
        ("Existing highway / river (OSM)", _hex(AUTO_NOBUILD_FILL_COLOR)),
        ("Site boundary", _hex(SITE_LINE_COLOR)),
    ]
    st.markdown(
        " &nbsp; ".join(
            f'<span style="display:inline-block;width:12px;height:12px;background:{c};'
            f'margin-right:4px;vertical-align:middle;border:1px solid #888;"></span>{name}'
            for name, c in chips
        ),
        unsafe_allow_html=True,
    )
    if season != "all":
        st.caption(f"Season view: {SEASON_LABELS[season]}. The basemap is lightly tinted to match.")
    st.caption(
        f"{CAMERA_HELP[preset]} Drag to pan, right-drag (or Ctrl + drag) to rotate and tilt, scroll to zoom. "
        f"Building height = floors × {FLOOR_HEIGHT_M:g} m. Hover for details. Trees in parks are illustrative, not a planting plan. "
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
    st.warning(f"**Conceptual and non-regulatory.** {CONCEPTUAL_DISCLAIMER}", icon="⚠️")
    st.header("Scenario Comparison")
    render_env_context()
    st.caption(
        "A uses your sidebar settings. B rotates the grid by +30° and tightens spacing by 20%. "
        "C switches to the offset grid, widens spacing by 15% and adds 5 points to park "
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
            )
    except Exception as exc:  # shown as guidance, not a stack trace
        st.error(
            f"**Scenario generation failed** ({type(exc).__name__}: {exc}). Try a larger road spacing, "
            "a different angle, or check that the site is not almost entirely covered by no-build zones."
        )
        st.stop()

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
                                season=season, auto_nobuild=auto_gdf, amenities=s.amenities)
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

    render_assumptions_panel()


# ---- Main: validation and map -------------------------------------------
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
manual_analysis = analysis  # the file's own no-build zones, drawn in red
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
terrain, climate_ctx = None, {}
if use_env:
    with st.spinner("Looking up terrain and local climate (Open-Meteo)..."):
        terrain = cached_terrain(manual_analysis.site.wkt)
        _c = manual_analysis.site.centroid
        _climate = cached_climate(_c.y, _c.x)
    climate_ctx = season_context(_climate)
if mode == "Scenario comparison":
    if not shares_ok:
        st.warning("Land-use shares must sum to 100% before scenarios are generated.")
        st.stop()
    render_comparison(analysis, site_gdf, nobuild_gdf)
    st.stop()

parcels = buildings = capacity = metrics = seasonal = amenities = None
try:
    with st.spinner("Generating road network..."):
        roads, road_warning = generate_road_network(
            site_gdf, nobuild_gdf, road_spacing, road_angle, road_pattern
        )
    if shares_ok:
        with st.spinner("Generating parcels, buildings and metrics..."):
            parcels = generate_parcels(
                site_gdf, nobuild_gdf, roads, residential, commercial, green, target_population=int(target_population),
                civic_counts=civic_counts,
            )
            amenities = generate_park_amenities(parcels if gym_parks else None)
            buildings = generate_buildings(parcels, assumptions)
            capacity = estimate_capacity(buildings, assumptions)
            metrics = evaluate_scenario(
                site_gdf, nobuild_gdf, roads, parcels, buildings,
                {"residential": residential, "commercial": commercial, "park": green},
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

if road_warning:
    st.warning(road_warning)
if metrics is not None:
    for alert in metrics.warnings:
        st.warning(alert, icon="🚨")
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

render_env_context()

render_map_view("single", site_gdf, nobuild_gdf, analysis, roads, parcels, buildings, season=season, amenities=amenities)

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
