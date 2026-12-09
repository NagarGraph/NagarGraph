"""NagarGraph Streamlit app: load a site, set parameters, evaluate and compare scenarios."""

import json
from pathlib import Path

import folium
import geopandas as gpd
import pandas as pd
import streamlit as st
from shapely.geometry import mapping
from streamlit_folium import st_folium

from core.buildings import (
    CONCEPTUAL_DISCLAIMER,
    BuildingAssumptions,
    estimate_capacity,
    generate_buildings,
)
from core.metrics import evaluate_scenario
from core.parcels import generate_parcels
from core.roads import PATTERNS, generate_road_network
from core.scenarios import (
    CRITERIA,
    BaseTargets,
    generate_scenario_suite,
    scenario_from_json,
    scenario_to_json,
    tradeoff_scores,
)
from core.validation import ValidationError, load_and_analyze

SAMPLE_PATH = Path(__file__).parent / "data" / "sample_site.geojson"

USE_STYLE = {
    "residential": ("#f4a261", "Residential"),
    "commercial": ("#9b59b6", "Commercial"),
    "park": ("#52b788", "Park / open space"),
}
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


def build_map(site_geom, no_build_geoms, roads, parcels, buildings, legend=True):
    """Folium map with consistent land-use styling, framed on the site (or the layers)."""
    if site_geom is not None:
        minx, miny, maxx, maxy = site_geom.bounds
    else:
        layer = parcels if parcels is not None and len(parcels) else roads
        minx, miny, maxx, maxy = layer.total_bounds
    fmap = folium.Map(location=[(miny + maxy) / 2, (minx + maxx) / 2], zoom_start=15)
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
    if buildings is not None and len(buildings):
        folium.GeoJson(
            buildings[["land_use", "floors", "geometry"]].__geo_interface__,
            name="Buildings",
            style_function=lambda _: {"color": "#4a4a4a", "weight": 0.5, "fillColor": "#6c757d", "fillOpacity": 0.9},
        ).add_to(fmap)
    # No-build zones drawn last so they stay visible over parcels.
    for zone in no_build_geoms:
        folium.GeoJson(
            mapping(zone),
            tooltip="No-build zone",
            style_function=lambda _: {"color": "red", "weight": 2, "fillColor": "red", "fillOpacity": 0.4},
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

st.sidebar.header("Targets")
target_population = st.sidebar.number_input(
    "Target population", min_value=1000, max_value=1_000_000, value=40_000, step=1000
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

@st.cache_data(show_spinner="Generating scenarios A, B and C...")
def cached_suite(site_json, nobuild_json, base_args, assumption_args):
    site = gpd.GeoDataFrame.from_features(json.loads(site_json)["features"], crs=4326)
    nobuild = (
        gpd.GeoDataFrame.from_features(json.loads(nobuild_json)["features"], crs=4326)
        if nobuild_json
        else None
    )
    base = BaseTargets(*base_args, assumptions=BuildingAssumptions(*assumption_args))
    return generate_scenario_suite(site, nobuild, base)


def comparison_table(suite):
    """All metrics side by side, one column per scenario (values as display strings)."""
    def row(label, fn):
        return label, [fn(s.metrics, s.inputs) for s in suite]

    use_rows = [
        row(
            f"{use.capitalize()}: actual % / target %",
            lambda m, i, u=use: f"{m[f'landuse_{u}_actual_pct']:.2f} / {m[f'landuse_{u}_target_pct']:.2f}",
        )
        for use in ("residential", "commercial", "park")
    ]
    rows = [
        ("**Inputs**", [""] * len(suite)),
        row("Road pattern", lambda m, i: i["pattern"]),
        row("Road spacing (m)", lambda m, i: f"{i['spacing_m']:g}"),
        row("Road angle (°)", lambda m, i: f"{i['angle_deg']:g}"),
        row(
            "Residential / commercial / park input (%)",
            lambda m, i: f"{i['residential_pct']:g} / {i['commercial_pct']:g} / {i['park_pct']:g}",
        ),
        ("**Land-use shares**", [""] * len(suite)),
        *use_rows,
        row(
            "Max deviation (pp)",
            lambda m, i: f"{max(m[f'landuse_{u}_deviation_pp'] for u in ('residential', 'commercial', 'park')):.2f}",
        ),
        ("**Population capacity vs target**", [""] * len(suite)),
        row("Estimated capacity (conceptual)", lambda m, i: f"{m['population_estimated']:,}"),
        row("Target population", lambda m, i: f"{m['population_target']:,}"),
        row("Difference", lambda m, i: f"{m['population_delta']:+,} ({m['population_delta_pct']:+.2f}%)"),
        ("**Road connectivity**", [""] * len(suite)),
        row("Connected components (ideal 1)", lambda m, i: str(m["road_components"])),
        row("Intersection nodes", lambda m, i: str(m["road_intersection_nodes"])),
        row("Total nodes", lambda m, i: str(m["road_nodes"])),
        row("Average node degree", lambda m, i: f"{m['road_avg_degree']:.2f}"),
        row("Dead-end ratio", lambda m, i: f"{m['road_dead_end_ratio']:.1%}"),
        row("Road length (km)", lambda m, i: f"{m['road_length_m'] / 1000:.2f}"),
        ("**Constraint violations (m² in no-build zones)**", [""] * len(suite)),
        row("Roads (with right-of-way)", lambda m, i: f"{m['violation_roads_m2']:.2f}"),
        row("Parcels", lambda m, i: f"{m['violation_parcels_m2']:.2f}"),
        row("Buildings", lambda m, i: f"{m['violation_buildings_m2']:.2f}"),
        row("Total", lambda m, i: f"{m['violation_total_m2']:.2f}"),
        ("**Alerts**", [""] * len(suite)),
        row("Warnings raised", lambda m, i: str(m["warning_count"])),
    ]
    return pd.DataFrame(
        {f"{s.scenario_id}: {s.name}": [r[1][k] for r in rows] for k, s in enumerate(suite)},
        index=[r[0] for r in rows],
    )


def render_comparison(analysis, site_gdf, nobuild_gdf):
    st.warning(f"**Conceptual and non-regulatory.** {CONCEPTUAL_DISCLAIMER}", icon="⚠️")
    for message in analysis.warnings:
        st.warning(message)
    st.header("Scenario Comparison")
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
    suite = cached_suite(
        site_gdf.to_json(), nobuild_gdf.to_json() if len(nobuild_gdf) else None, base_args, assumption_args
    )

    for s in suite:
        for alert in s.warnings:
            st.warning(f"**Scenario {s.scenario_id}:** {alert}", icon="🚨")

    # -- maps
    st.subheader("Maps")
    view = st.radio("Map view", ["Side by side"] + [f"{s.scenario_id}: {s.name}" for s in suite], horizontal=True)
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
                fmap = build_map(analysis.site, analysis.no_build, s.roads, s.parcels, s.buildings, legend=False)
                st_folium(fmap, height=420, use_container_width=True, returned_objects=[], key=f"cmp_map_{s.scenario_id}")
    else:
        s = next(x for x in suite if view.startswith(x.scenario_id + ":"))
        fmap = build_map(analysis.site, analysis.no_build, s.roads, s.parcels, s.buildings, legend=False)
        st_folium(fmap, height=600, use_container_width=True, returned_objects=[], key=f"cmp_map_sel_{s.scenario_id}")

    # -- metrics table
    st.subheader("All metrics side by side")
    st.dataframe(comparison_table(suite), width="stretch")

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
            "- **Population fit** = 1 − |capacity vs target %| ÷ 50, floored at 0.\\n"
            "- **Green space** = park share of parcel area ÷ 30%, capped at 1.\\n"
            "- **Connectivity** = (1 ÷ connected road components) × (1 − dead-end ratio).\\n"
            "- **Weighted score** = weighted average of the three using the sliders above."
        )

    # -- downloads
    st.subheader("Download scenarios")
    for col, s in zip(st.columns(len(suite)), suite):
        col.download_button(
            f"Download scenario {s.scenario_id} (.json)",
            data=scenario_to_json(s),
            file_name=f"nagargraph_scenario_{s.scenario_id}.json",
            mime="application/json",
            key=f"dl_{s.scenario_id}",
        )

    # -- re-import
    with st.expander("Load a saved scenario file"):
        saved = st.file_uploader("Scenario .json", type=["json"], key="scenario_upload")
        if saved is not None:
            try:
                loaded = scenario_from_json(saved.getvalue())
            except ValueError as exc:
                st.error(f"Could not load scenario: {exc}")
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
if mode == "Scenario comparison":
    if not shares_ok:
        st.warning("Land-use shares must sum to 100% before scenarios are generated.")
        st.stop()
    render_comparison(analysis, site_gdf, nobuild_gdf)
    st.stop()

try:
    roads, road_warning = generate_road_network(
        site_gdf, nobuild_gdf, road_spacing, road_angle, road_pattern
    )
except ValueError as exc:
    st.error(f"Road generation failed: {exc}")
    st.stop()
if road_warning:
    st.warning(road_warning)

parcels = buildings = capacity = metrics = None
if shares_ok:
    parcels = generate_parcels(site_gdf, nobuild_gdf, roads, residential, commercial, green)
    buildings = generate_buildings(parcels, assumptions)
    capacity = estimate_capacity(buildings, assumptions)
    metrics = evaluate_scenario(
        site_gdf, nobuild_gdf, roads, parcels, buildings,
        {"residential": residential, "commercial": commercial, "park": green},
        int(target_population), capacity, assumptions,
    )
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

fmap = build_map(analysis.site, analysis.no_build, roads, parcels, buildings)
st_folium(fmap, height=600, use_container_width=True, returned_objects=[], key="map_single")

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
