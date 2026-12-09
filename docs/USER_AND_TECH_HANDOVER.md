# NagarGraph: User and Technical Handover

This guide has two audiences. Part A is for planners and analysts who use the app. Part B is for
the developer who maintains it. Everything here describes the code as it stands in this repository.

> **Conceptual and non-regulatory.** All capacity and population figures are estimates from
> simplified massing and stated assumptions. They are not zoning, regulatory or engineering
> figures and must not be used for approvals, design or investment decisions.

---

# Part A: User guide

## A1. What the app answers

"Given this greenfield site and these protected areas, what could a layout look like, how well does it
meet my land-use and population targets, and how do a few alternatives compare?"

## A2. Opening the app

- **Live:** Streamlit Community Cloud URL: _add the URL here once deployed_
  (deployment steps are in [Deploying to Streamlit Community Cloud](#deploying-to-streamlit-community-cloud)).
- **Local:** `streamlit run app.py` (see [Setup and run](#setup-and-run)).

## A3. Preparing a site file

A GeoJSON `FeatureCollection` in EPSG:4326 (longitude, latitude in degrees):

- exactly **one** feature with `"properties": {"type": "site"}` (`Polygon` or `MultiPolygon`);
- any number of features with `"properties": {"type": "no_build"}` for protected areas such as water
  bodies; they are clipped to the site, and zones fully outside the site are ignored with a warning;
- polygons must be closed, non-empty and must not cross themselves. Minor self-intersections are
  repaired automatically when that loses less than 1% of the area; a bowtie-style crossing is rejected;
- coordinates in metres (UTM, Web Mercator) are rejected with a message asking for lon/lat.

If a file cannot be used, the app shows what is wrong and a minimal valid example. It never shows a stack trace.

## A3b. Describing a layout in plain English

At the top of the page, type a request into **Describe Your Layout (Prompt)** and press **Apply Prompt**, or
click one of the three example chips (a chip fills the box and applies it). The sidebar widgets update straight
away, a toast and a green box list every setting that changed, and you can keep adjusting by hand afterwards.

| You can say | Understood as |
|---|---|
| `50k people`, `50,000 residents`, `population 35000`, `1.5 lakh people`, `2 million` | Target population (1,000 to 1,000,000; larger values are clamped and the message says so) |
| `30% parks`, `60% residential`, `15% commercial`, `20% roads` (also housing, retail, green space) | Land-use shares. The ones you state are kept; the others are scaled in proportion to their current values so the total is exactly 100% |
| `rotated 45 degrees`, `diagonal`, `angled` | Road angle (nearest 5 degrees, 0 to 180; no number means 45) |
| `offset`, `staggered`, `orthogonal` | Road pattern |
| `spacing 150m`, `wide 150m blocks`, `tight grid`, `wide blocks` | Road spacing (nearest 10 m, 40 to 300; tight = 80 m, wide = 180 m) |
| `high-rise` or `tall` (8), `mid-rise` (4), `low-rise` or `villas` (2), `6 floors` | Residential and commercial floors (commercial is capped at 8) |
| `monsoon`, `rain`, `flood`; `summer`, `heat`; `winter` | Weather / Season Condition (several different seasons means All Seasons Overview) |

Anything you do not mention stays as it is. If the stated shares add up to more than 100% they are scaled down
and the message says so. If nothing is recognised you get a hint and no settings change.

**Optional AI-assisted parsing.** Open *Prompt parsing* in the sidebar and paste an API key, or set
`llm_api_key` (and optionally `llm_base_url`, `llm_model`) in `.streamlit/secrets.toml` or the Cloud secrets
panel. The built-in rules always run first; the model only fills in settings the rules missed, and its answer is
range-checked like typed input. Only the prompt text is sent (never the site or results), over https to an
OpenAI-compatible endpoint. With no key, or if the call fails, the built-in parser is used with no interruption.

## A4. Sidebar controls

| Control | Range / default | Effect |
|---|---|---|
| Mode | Single scenario / Scenario comparison | One detailed run, or three scenarios side by side |
| GeoJSON source | Sample site / Upload | Which site to use |
| Road pattern | `orthogonal_grid`, `offset_grid` | Street layout (see A6) |
| Road spacing | 40 to 300 m, default 120 | Distance between streets |
| Road angle | 0 to 180 degrees, default 0 | Rotation of the grid |
| Land use (%) | Residential 50, Commercial 15, Park 15, Roads and utilities 20 | Must add to 100. Residential, commercial and park are applied to parcel area in those proportions; road space comes from the spacing, not from this slider |
| Target population | 1,000 to 1,000,000, default 40,000 | What capacity is compared against |
| Weather / Season Condition | All Seasons Overview (default), Monsoon (Heavy Rain), Summer (Peak Heat), Winter (Solar & Wind) | Which seasonal indices and warnings are shown, and the basemap tint (see A5b). Metrics for all seasons are always computed |
| Building assumptions | Setback 5 m, 4 residential floors, 3 commercial floors, household size 4.0 | Drive footprints and capacity |

If the land-use sliders do not add to 100, parcels and buildings are not generated and a message says so.

## A5. Single scenario view

Top to bottom:

1. **Alerts** (yellow callouts): see A7.
2. **Conceptual banner**: capacity numbers are not regulatory.
3. **Site and capacity figures**: gross, no-build and net developable area; road length; estimated
   population, households and residential floor area.
4. **Map**: a **2D Map / 3D City & Street View** toggle sits above it.
   - *2D Map*: site boundary (blue), no-build zones (red), parcels (orange residential, purple
     commercial, green park), buildings (grey), roads (dark arterials, grey secondary streets), with a legend.
   - *3D City & Street View*: buildings extruded to floors x 3.2 m, terracotta for residential and
     blue-purple for commercial, over emerald park turf (0.5 m) dotted with low-poly tree canopies (4.5 m),
     charcoal roads (0.15 m) with yellow (arterial) and white (secondary) centre-line dashes, the site
     outline and translucent teal no-build water (0.2 m) with a red hazard border, on a light daylight
     basemap. The trees are decoration only: they are scattered on a jittered grid inside park parcels,
     are not counted in any metric (the summer street-tree figure is a separate formula) and are not a
     planting plan. Pick a camera with the buttons: **Bird's-Eye** (straight down),
     **45° City Model** (tilted overview) or **Street-Level View** (low eye-level view down the main
     avenue). In every view, drag to pan, right-drag or Ctrl + drag to rotate and tilt, scroll to zoom,
     and hover for details.
5. **Seasonal Resilience (conceptual)**: metrics and weather-specific warnings for the selected season
   (see A5b).
6. **Scenario Evaluation Metrics**: land use target vs actual, constraint violations, road
   connectivity, population vs target.
7. **Assumptions, Formulas & Limitations**: the exact definitions (also in Part B).

## A5b. Seasonal / weather conditions

The **Weather / Season Condition** selector changes what you see, not the layout itself:

| Selection | Map tint | What is shown |
|---|---|---|
| All Seasons Overview | none | All three panels |
| Monsoon (Heavy Rain) | cool slate | Impervious surface ratio, water-buffer safety, flood resilience score |
| Summer (Peak Heat) | warm daylight | Green cooling coverage, heat island index, thermal comfort score |
| Winter (Solar & Wind) | pale cool light | Average building height, road spacing, aspect ratio, open-space exposure score |

Each panel lists weather-specific warnings (below). All seasonal indices are **conceptual planning
heuristics**: simple formulas over the generated layout, useful for comparing options against each other,
not simulations. The winter index covers solar access only; **wind is not modelled**.

| Warning | Triggered when | What to try |
|---|---|---|
| Runoff warning | Impervious surfaces exceed 65% of net site area | More open space or park share, wider setbacks, fewer or narrower roads |
| Water-buffer warning | Built (residential or commercial) parcels lie within 20 m of a no-build zone | Raise the park share so the water edge stays green; the zone is treated as water |
| Heat warning | Green cooling coverage (parks plus street-tree proxy) is below 18% | More park share, tighter road grid with tree strips |
| Heat-island warning | Heat island index above 60 | Less built-up area or more green |
| Low-sunlight warning | Average building height is more than half the road spacing (aspect ratio above 0.5) | Wider spacing or fewer floors |

## A6. Scenario comparison view

Scenario A uses your sidebar settings. The others are fixed variations of it:

| Scenario | Name | What changes |
|---|---|---|
| A | Baseline Orthogonal | Your pattern, spacing and angle |
| B | Rotated Tight Grid | Angle +30 degrees (mod 180), spacing x 0.8 |
| C | Green-Priority Offset | `offset_grid`, spacing x 1.15, park +5 points (residential and commercial trimmed proportionally) |

You get side-by-side maps (2D) or one scenario at a time with the same 2D / 3D toggle and camera
buttons, one table with every metric, the **Trade-Off Explorer**, and downloads (A8). The season selector also adds matching rows to the comparison table and CSV
(all three seasons for the overview), lists seasonal alerts per scenario under the table, and tints the maps.

**Trade-Off Explorer.** Three sliders (population fit, green space, connectivity; 0 to 10) weight three
0-to-1 scores. The result is a planner-priority ranking, **not** a claim that one design is best: change
the weights and the ranking changes. Scenarios that overlap no-build zones are flagged.

## A7. Reading the alerts

| Alert | Meaning | What to try |
|---|---|---|
| Constraint violation: N m² of roads/parcels/buildings overlaps no-build zones | Geometry intrudes into a protected area. Expected to be 0 | Report it; it indicates a defect |
| Road network is split into N disconnected islands | Clipping to the site and no-build clearance cut the network apart | Change spacing, angle or pattern |
| X share is N percentage points off target | Discrete parcels could not match the target within 5 pp | Adjust the mix, or accept it: whole parcels limit how precisely a share can be hit |
| Target population is infeasible | Even the whole net area built as residential tops out below the target | Lower the target, raise floors, or use a larger site |
| Estimated capacity is N% below the target | More than 5% short | Raise residential share or floors, or lower the target |
| Site-level warnings (zone clipped, repaired self-intersection) | Input was adjusted | Check the input if unexpected |

## A8. Downloads (comparison mode)

| File | Contents |
|---|---|
| `nagargraph_comparison.csv` | Every metric for A, B and C (columns: Section, Metric, one per scenario) |
| `nagargraph_scenario_<A/B/C>.json` | Inputs, metrics, warnings, assumptions, disclaimer and layers; re-import under "Load a saved scenario file" |
| `nagargraph_layers_<A/B/C>.geojson` | Roads, parcels and buildings of one scenario |
| `nagargraph_layers_all.geojson` | All three scenarios in one file (`scenario_id` property separates them) |

## A9. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| "This file can't be used as a site" | Follow the message and the example under it |
| Spinner for several seconds | Scenario generation is running. Large sites or very small spacings take longer; results are cached for identical settings |
| Very few or no roads | Spacing larger than the site, or the site is almost entirely no-build. Lower the spacing |
| Capacity looks high | Defaults are 4 floors at up to 50% coverage; change the building assumptions |
| 3D view shows buildings on a blank grey background | The basemap tiles need an internet connection; the 3D layers still draw. The browser must also support WebGL |
| 3D view is slow | Large scenarios have thousands of polygons; use a larger road spacing or the 2D map |

---

# Part B: Technical handover

## Setup and run

Requirements are in `requirements.txt` (minimum versions). Developed and tested on **Python 3.14.0**
with: geopandas 1.2.1, shapely 2.2.0, networkx 3.6.1, streamlit 1.68.0, folium 1.0.0,
streamlit-folium 0.28.1, pydeck 0.9.3, pytest 9.2.0 (numpy, pandas and pyproj arrive with geopandas). Other Python
versions were not tested here.

```bash
git clone https://github.com/NagarGraph/NagarGraph
cd NagarGraph
python -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1
# macOS / Linux:       source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py          # http://localhost:8501
python -m pytest              # whole suite, about 2 minutes
python -m pytest --ignore=tests/test_app_smoke.py   # faster loop, about 1 minute
```

`pytest.ini` puts the repository root on the import path, so plain `pytest` also works.

### Deploying to Streamlit Community Cloud

1. Make sure the code is on the `main` branch of the GitHub repository (`NagarGraph/NagarGraph`).
2. Sign in at <https://share.streamlit.io> with a GitHub account that can read the repository.
3. Choose **Create app**, select the repository, branch `main`, and main file path `app.py`.
4. Under **Advanced settings**, pick a Python version offered by the platform (this project was only
   tested on 3.14.0, so if the build fails on a package, try the newest version offered).
5. Deploy. Dependencies install from `requirements.txt`. Every push to `main` redeploys.
6. Copy the app URL into the "Live app" lines of `README.md` and this guide.

The app keeps no server-side state; uploaded files live only in the session. The only optional secret is an
AI-parsing key (`llm_api_key` in Streamlit secrets); the app works fully without it.

## Architecture

```
GeoJSON --> validation.py --> roads.py --> parcels.py --> buildings.py --> metrics.py
                (site,           (road         (blocks,       (footprints,     (evaluation,
              no-build,        centrelines)     parcels,       capacity)        warnings)
              net area)                         land use)
                                       \_________________ scenarios.py _________________/
                                          (A/B/C suite, export, trade-off)      |
                                                                              app.py (Streamlit + Folium)
```

| Module | Responsibility |
|---|---|
| `core/validation.py` | `load_geojson`, `analyze_site`: parse, validate, repair, clip no-build zones, area in UTM. Raises `ValidationError` with plain-language messages |
| `core/roads.py` | `estimate_utm_crs`, `generate_road_network`: raw grid lines, clip to inset site, node, drop segments near no-build zones, classify arterial/secondary |
| `core/parcels.py` | `extract_blocks_metric`, `subdivide_block`, `allocate_land_use`, `generate_parcels`, `landuse_breakdown` |
| `core/buildings.py` | `BuildingAssumptions`, `generate_buildings`, `estimate_capacity` (returns number, `assumptions_dict`, disclaimer) |
| `core/view3d.py` | `create_3d_deck` (returns a `pydeck.Deck`, optional season tint), `view_state_for`, `CAMERA_PRESETS`, `building_elevation` |
| `core/prompt_parser.py` | `parse_planning_prompt(text, current_targets) -> (targets, changes)`, `parse_planning_prompt_ex` (also reports AI use), `rebalance_shares`, `DEFAULTS`; `app.py` applies the result to widget keys `w_*` inside button callbacks |
| `core/climate.py` | `evaluate_seasonal_performance` (one season), `evaluate_all_seasons`, `flatten_seasonal`; every result carries `assumptions_dict` and a conceptual disclaimer |
| `core/metrics.py` | `compute_*` functions and `evaluate_scenario` (metrics plus warning strings) |
| `core/scenarios.py` | `generate_scenario_suite`, JSON round trip, `comparison_rows`/`comparison_csv`, `layout_geojson`, `tradeoff_scores` |
| `core/schemas.py` | `PlanningTargets`, `ScenarioResult` dataclasses from the first iteration; not used by the pipeline now |
| `app.py` | UI only; all logic lives in `core` |

**CRS handling.** Everything public is EPSG:4326 (GeoDataFrames in, GeoDataFrames out). All areas and
lengths are computed after projecting to the WGS84 UTM zone of the site centroid
(`32600 + zone` north, `32700 + zone` south). Sites spanning several UTM zones lose accuracy toward the edges.

**Determinism.** Same inputs and seed give identical output. The seed (default 42) sets the grid phase
through `numpy.random.default_rng(seed)`; geometry lists are sorted before use. Tests assert this.

**Streamlit specifics.** `cached_suite` (`st.cache_data`) caches the A/B/C suite keyed on the site
GeoJSON text and parameter tuples. Maps are rebuilt on every rerun with `returned_objects=[]`
so map interaction does not trigger reruns.

## Input and output contracts

Input and the scenario `.json` format are specified in [SCOPE_AND_CONTRACT.md](SCOPE_AND_CONTRACT.md).
Summary of `layout` features in scenario files and layer GeoJSON:

| `properties.layer` | `properties.type` | Geometry | Other properties |
|---|---|---|---|
| `roads` | `road` | LineString | `road_id`, `road_class`, `length_m` |
| `parcels` | `residential` / `commercial` / `park` | Polygon | `parcel_id`, `block_id`, `land_use`, `area_m2` |
| `buildings` | `building` | Polygon | `building_id`, `parcel_id`, `land_use`, `floors`, `footprint_area_m2`, `floor_area_m2` |

Scenario files carry `"format": "nagargraph.scenario"` and `"version": 1`; import rejects other
formats or versions with a clear error.

## Metric formulas

All areas in m² after projection to UTM.

**Land-use deviation**
`actual_pct(use) = 100 * area(use) / total parcel area`
`target_pct(use) = 100 * slider(use) / (residential + commercial + park sliders)`
`deviation_pp = abs(actual_pct - target_pct)`. Warn when `round(deviation_pp, 2) > 5`.

**Constraint violation**
`overlap(layer) = area( layer ∩ union(no_build) )` for road rights-of-way (centreline buffered 6 m
arterial, 4 m secondary, flat caps), parcels and buildings. Warn when a layer exceeds 0.01 m².
Prevention: roads stay 7 m from no-build zones (6 m widest half-width + 1 m), parcels 0.5 m.

**Road connectivity** (NetworkX `Graph`)
Nodes are segment end points rounded to 1 mm; edges are segments (road segments are cut at every junction).
`components = connected components` (ideal 1; warn if > 1; 0 means no roads)
`intersection_nodes = count(degree >= 3)`
`avg_degree = sum(degree) / nodes = 2 * edges / nodes`
`dead_end_ratio = count(degree == 1) / nodes` (includes streets that end at the site boundary or a clearance)

**Population capacity**
`footprint`: parcel inset by setback, fitted rectangle, scaled so footprint <= coverage x parcel area
`floor_area = footprint * floors` (residential 4, commercial 3 by default)
`households = residential_floor_area * efficiency / net_area_per_household`
`population = households * household_size`
`delta = estimate - target`, `delta_pct = 100 * delta / target`. Warn when `delta_pct < -5`.
`max_feasible = net_area * coverage * residential_floors * efficiency / net_area_per_household * household_size`;
a target above it is reported as infeasible instead of as a shortfall.

**Seasonal indices** (conceptual planning heuristics, `core/climate.py`; areas in UTM m², net area = site minus no-build)

Monsoon:
`impervious_ratio = area(road right-of-way ∪ building footprints) / net area` (right-of-way: centreline buffered 6 m / 4 m, clipped to the site). Runoff warning when `> 0.65`.
`water_buffer_safety_pct = 100 * (1 - built parcels within 20 m of a no-build zone / all parcels)`; park parcels are never counted as unsafe; all `no_build` zones are treated as water; 100 when there are none.
`flood_resilience = 100 * (0.6 * (1 - impervious_ratio) + 0.4 * water_buffer_safety_pct / 100)`.

Summer:
`green_cooling_coverage = (park parcel area + road length * 3 m tree strip) / net area` (the street-tree corridor proxy). Heat warning when `< 0.18`.
`heat_island_index = 100 * clamp(impervious_ratio - 0.5 * green_cooling_coverage, 0, 1)`. Warning when `> 60`.
`thermal_comfort = 100 * (0.6 * min(1, green_cooling_coverage / 0.30) + 0.4 * (1 - heat_island_index / 100))`.

Winter:
`aspect_ratio = avg_building_height / road_spacing_m` with `avg_building_height = mean(floors) * 3.2 m`; the spacing is the scenario's road spacing (estimated as `2 * net area / road length` if not supplied).
`open_space_exposure = 100 * max(0, 1 - aspect_ratio)`. Low-sunlight warning when `aspect_ratio > 0.5`.

**Trade-off scores** (0 to 1)
`population_fit = max(0, 1 - abs(delta_pct) / 50)`
`green_space = min(1, park_actual_pct / 30)`
`connectivity = (1 / components) * (1 - dead_end_ratio)` (0 when there are no roads)
`weighted = sum(w_i * score_i) / sum(w_i)`; 0 when all weights are 0.

## Constants and where to change them

| Constant | Value | File |
|---|---|---|
| Site setback for roads | 1 m | `roads.SETBACK_M` |
| Road clearance from no-build | 7 m | `roads.CLEARANCE_M` |
| Minimum road segment | 1 m | `roads.MIN_SEGMENT_M` |
| Every Nth line is an arterial | 3 | `roads.ARTERIAL_EVERY` |
| Road half-widths | 6 m / 4 m | `parcels.DEFAULT_HALF_WIDTHS_M` |
| Parcel margin from no-build | 0.5 m | `parcels.NOBUILD_MARGIN_M` |
| Parcel size limits | 250 to 1,600 m² | `generate_parcels` arguments |
| Minimum block area | 250 m² | `parcels.MIN_BLOCK_AREA_M2` |
| Building assumptions | see A4 plus coverage 0.5, efficiency 0.8, 75 m² per household | `buildings.BuildingAssumptions` |
| Deviation / violation / population tolerances | 5 pp / 0.01 m² / 5% | `metrics.py` |
| Scenario B / C factors | +30 deg, x0.8 / x1.15, +5 pp | `scenarios.py` |
| Floor height (3D and winter aspect ratio) | 3.2 m per floor | `buildings.FLOOR_HEIGHT_M` |
| Seasonal thresholds and weights | runoff 65%, water buffer 20 m, green 18% (full score at 30%), tree strip 3 m, heat island 60, aspect ratio 0.5, weights 0.6/0.4 | `climate.py` |
| Season tints (RGBA) | slate, warm daylight, pale cool | `climate.SEASON_TINTS` |
| 3D camera presets | birdseye (pitch 0, zoom 14.5), oblique (pitch 55, bearing 30, zoom 15.2), street level (pitch 80, bearing 45, zoom 17.5) | `view3d.CAMERA_PRESETS` |
| 3D road widths / colours | 12 m arterial, 8 m secondary; colour constants | `view3d.py` |
| 3D heights | park turf 0.5 m, water 0.2 m, roads 0.15 m, dashes 0.25 m, tree canopy top 4.5 m | `view3d.py` (`*_ELEVATION_M`, `TREE_*`) |
| 3D tree scatter / dashes | about every 12 m, at most 1,500 trees; 3 m dashes every 9 m, at most 12,000 | `view3d.py` (`TREE_SPACING_M`, `MAX_TREES`, `DASH_*`, `MAX_DASHES`) |
| 3D basemap | Carto light, no labels | `view3d.BASEMAP_STYLE` |

Raising a half-width above 6 m also requires raising `roads.CLEARANCE_M`, otherwise rights-of-way can
reach no-build zones (the violation metric will show it).

## Testing

`python -m pytest` runs 256 tests (about 2 to 3 minutes; the parser tests alone take a fraction of a second):

| File | Covers |
|---|---|
| `test_validation.py` | Valid site, empty/null/bowtie geometry, bounds, clipped and outside no-build zones |
| `test_roads.py` | Containment, zero no-build crossing, pattern/angle/seed differences, repeatability, disconnected-network warning |
| `test_parcels.py` | Parcel validity, no overlap with roads, no-build zones or each other, land-use areas vs targets, buildings and capacity |
| `test_metrics.py` | A hand-calculated 200 m x 200 m site: exact areas, shares, 0.00 m² violation, node degrees (asserted to 2 decimals) |
| `test_scenarios.py` | Three distinct reproducible scenarios, identical metric keys, JSON/CSV/GeoJSON export and round trip, trade-off scoring |
| `test_edge_cases.py` | Narrow L-shaped site, 300 m x 300 m site, constraint-heavy site (45% no-build), MultiPolygon site, site with a hole, extreme spacings, fully blocked site, malformed GeoJSON |
| `test_view3d.py` | 3D deck layers and draw order, extrusion heights (floors x 3.2), land-use colours, camera presets, street-level alignment, missing layers, other CRS, season tint layer, turf/water/road heights and colours, dashes lying on the roads, trees inside parks only (hand-checked clearances), deterministic and capped scatter, literal unit strings, light basemap |
| `test_climate.py` | Hand-verified seasonal maths on the 200 m x 200 m site: monsoon imperviousness (7.01%) and water-buffer safety (50%), runoff warning above 65%, summer green coverage, winter aspect ratio and low-sunlight warnings, degenerate inputs |
| `test_prompt_parser.py` | Population formats (k, lakh, commas), share phrasings and re-balancing to exactly 100% (hand-checked 41/12/30/17 and 60/15/11/14), over-100% scaling, angle, spacing, pattern, floors, season, fallbacks to defaults, no mutation of inputs, AI path with a fake transport (rules win, failures fall back, key never leaked, http refused) |
| `test_app_smoke.py` | Headless Streamlit runs of both modes, download buttons, friendly errors for bad site files, 2D/3D toggle and camera buttons, season selector, tints and seasonal alerts, prompt box, Apply button and example chips updating the sidebar |

Edge-case outcome: the edge-site fixtures and extra probes (40 m site, 20 m strip, 99% blocked,
sliver zones, run with warnings promoted to errors) found no Shapely empty-geometry, `MultiPolygon`
or zero-parcel division failures; those paths were already guarded. The empty-layer map
framing and the clearer file-error messages were added in this pass.

Findings fixed earlier and worth remembering: the violation metric exposed that a 1 m road clearance
let 12 m arterial rights-of-way reach no-build zones (up to about 390 m² across a parameter sweep); the
clearance is now 7 m and a sweep of both patterns, spacings 40 to 300 m and angles 0 to 165 degrees shows 0 m².

## Known limitations

- **Greenfield only.** No existing roads, buildings, terrain, slope, flooding, soil or utilities.
- **Regular road grids.** Two patterns, two road classes; no hierarchy optimisation, traffic or transit
  model. Scenario B can split the network on some sites; this is reported, not prevented.
- **Parcels.** Recursive bounding-box splitting can give irregular shapes; there are no frontage or
  minimum plot-size by-law checks. Land use is assigned greedily, so shares differ slightly from targets.
- **Buildings.** One rectangle per residential or commercial parcel; no FAR, parking, fire or height rules.
- **Capacity.** Entirely assumption-driven (floors, efficiency, area per household, household size).
  With defaults the sample site gives roughly 42,000 people on about 94 net ha, which is dense.
- **Scenarios.** B and C are fixed variations, not an optimiser. Park boost is in slider points, so
  with the default sliders (80% of the scale) it is a larger share of the normalised parcel area.
- **3D view.** Heights are `floors x 3.2 m` on flat ground (no terrain). Raised turf, water, road and dash
  layers use fixed heights of a fraction of a metre so they never sink into the ground; they are visual only. The
  basemap has no labels, so use the 2D map for place names; building shadows are not rendered, only
  shaded faces. "Street level" is a low
  camera angle you can drag around in, not a walkable first-person view. Basemap tiles are fetched
  from the internet at view time. The street-level preset keeps pitch 80 and zoom 17.5 but turns its
  bearing to look down the avenue nearest the site centre (45 degrees only when no roads exist).
- **Seasonal indices are heuristics.** No rainfall, soil, terrain, climate files, sun angle or wind; the
  winter label says "Solar & Wind" but only solar access (aspect ratio) is scored. Water-buffer safety treats
  every no-build zone as water. The tree-strip proxy assumes trees along every road. Scores compare
  layouts with each other and are not calibrated to any standard.
- **Prompt parser is rule-based.** It understands the phrasings in A3b, not arbitrary language: it has no notion
  of negation ("not high-rise") or relative changes ("a bit more parks"), and it reads the first number it
  recognises for each setting. Always check the confirmation list. AI assistance (optional) helps with unusual
  wording but the app never depends on it; the API call has not been exercised against every provider.
- **Single no-build type.** All `no_build` zones are treated identically; no buffers by zone class.
- **Projection.** Local UTM zone of the centroid; very large or multi-zone sites lose accuracy.
- **Performance.** Cost grows as spacing shrinks and as the site grows; generating A/B/C for the sample
  site takes a few seconds, more for large sites.

## Maintenance notes

- Add a road pattern: extend `PATTERNS` and `_raw_lines` in `core/roads.py`; add a case to
  `test_roads.py`. Everything downstream is pattern-agnostic.
- Add a prompt phrase: add a pattern to `core/prompt_parser.py` and a case to `tests/test_prompt_parser.py`; a new
  sidebar setting also needs a `w_*` key in `app.py` and an entry in `_WIDGETS`.
- Add a seasonal index: compute it in `core/climate.py` (it is included automatically by `flatten_seasonal`),
  add a row to `SEASON_ROWS` in `core/scenarios.py`, a display in `render_seasonal_panel` in `app.py`, and
  document it above.
- Add a metric: compute it in `core/metrics.py`, add it to `flatten_metrics` and `comparison_rows` in
  `core/scenarios.py`, document it here and in `render_assumptions_panel` in `app.py`. The flat metric
  keys must stay identical across scenarios (a test enforces this). Bump the scenario file `VERSION`
  if the format changes incompatibly.
- Keep the in-app panel (`render_assumptions_panel`) and this document in step.

## Stretch goals (deferred)

Brownfield and existing-city sites; terrain, slope and flood modelling; phased or multi-site
development; optimisation over layouts; cost and infrastructure sizing; non-WGS84 input and
in-app polygon drawing.
