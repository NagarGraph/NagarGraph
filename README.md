# NagarGraph

Conceptual layout planning for **greenfield sites**. Give it a site boundary (and any protected
"no-build" areas) and it generates road networks, parcels, land-use allocation and simple building
footprints, then scores each scenario against your targets and lets you compare alternatives side by side.

> **Conceptual and non-regulatory.** Capacity and population figures come from simplified massing and
> stated assumptions. They are not zoning, regulatory or engineering figures and must not be used for
> approvals, design or investment decisions.

## Try it

**Live app (Streamlit Community Cloud):** _add the URL here once the app is deployed_
(see [Deploying to Streamlit Community Cloud](docs/USER_AND_TECH_HANDOVER.md#deploying-to-streamlit-community-cloud)).

**Run locally**

```bash
git clone https://github.com/NagarGraph/NagarGraph
cd NagarGraph
python -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1
# macOS / Linux:       source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at <http://localhost:8501> with the bundled sample site (`data/sample_site.geojson`,
about 1 km x 1 km with a protected water body). Choose "Upload GeoJSON" in the sidebar to use your own.

Run the tests (about 2 minutes; add `--ignore=tests/test_app_smoke.py` for a faster loop):

```bash
python -m pytest
```

Developed and tested on Python 3.14.0 with the package versions listed in
[the handover guide](docs/USER_AND_TECH_HANDOVER.md#setup-and-run).

## What it does

1. **Validates the site**: checks the polygon, repairs minor self-intersections, clips no-build zones
   to the site, and computes net developable area in the local UTM zone.
2. **Generates roads**: `orthogonal_grid` (rotated arterials plus secondary streets) or `offset_grid`
   (staggered T-junction blocks), clipped to the site and kept clear of no-build zones.
3. **Cuts parcels**: subtracts road rights-of-way and no-build zones, then splits blocks by recursive
   oriented-bounding-box cuts.
4. **Allocates land use**: park first (next to no-build zones, then spread across blocks), then
   commercial (along arterials), then residential, to match your percentages as closely as discrete
   parcels allow.
5. **Places conceptual buildings** and estimates population capacity from floors, efficiency and household size.
6. **Evaluates** every scenario: land-use deviation, constraint violations, road connectivity
   (NetworkX), and population vs target, with plain-language warnings.
7. **Compares** three scenarios side by side, offers a weighted Trade-Off Explorer, and exports
   JSON, GeoJSON and CSV.
8. **Shows it in 3D**: a "2D Map" / "3D City & Street View" toggle with three camera presets
   (Bird's-Eye, 45° City Model, Street-Level View). Buildings are extruded to `floors x 3.2 m` and
   coloured by land use; parks are raised emerald turf with illustrative tree canopies, roads are charcoal
   with centre-line dashes, and no-build water has a red border; drag, rotate and zoom with the mouse.
9. **Seasonal scenarios**: a *Weather / Season Condition* selector (All Seasons Overview, Monsoon, Summer,
   Winter) adds conceptual resilience indices (flood resilience, thermal comfort, open-space exposure),
   weather-specific warnings, a subtly tinted basemap, and matching rows in the comparison table.
10. **Plain-English prompts**: type "eco-town for 50k people, 30% parks, rotated 45 degrees, mid-rise, monsoon"
    (or click an example) and the sidebar settings update, with a list of what changed. The built-in parser
    needs no network; an optional API key can add AI-assisted parsing.

## Input contract (site GeoJSON)

A `FeatureCollection` in EPSG:4326 (longitude, latitude):

| `properties.type` | Geometry | Count | Meaning |
|---|---|---|---|
| `site` | `Polygon` or `MultiPolygon` | exactly 1 | Site boundary |
| `no_build` | `Polygon` or `MultiPolygon` | 0 or more | Protected area; clipped to the site |

```json
{
  "type": "FeatureCollection",
  "features": [
    {"type": "Feature", "properties": {"type": "site"},
     "geometry": {"type": "Polygon", "coordinates": [[[79.000, 21.100], [79.010, 21.100],
                  [79.010, 21.109], [79.000, 21.109], [79.000, 21.100]]]}},
    {"type": "Feature", "properties": {"type": "no_build", "name": "Pond"},
     "geometry": {"type": "Polygon", "coordinates": [[[79.003, 21.103], [79.006, 21.103],
                  [79.006, 21.105], [79.003, 21.105], [79.003, 21.103]]]}}
  ]
}
```

Malformed files produce a plain-language message in the app rather than a stack trace.

## Output

- **Scenario `.json`**: inputs, metrics, warnings, assumptions and all layers; re-importable in the app.
- **Layers `.geojson`**: roads, parcels and buildings with `layer`, `type`, `scenario_id` properties.
- **Comparison `.csv`**: every metric for scenarios A, B and C.

Full field-by-field format: [docs/SCOPE_AND_CONTRACT.md](docs/SCOPE_AND_CONTRACT.md).

## Studio layout and manual placement (v3.0)

The app is a map-first studio: a prompt bar and three quick presets on top, three sidebar accordions
(**1. Site & Draw Boundary**, **2. Road Grid & Zoning**, **3. Civic & Engineering Scenarios**), a 650 px 2D / 3D map
with a four-number KPI strip (Est. Population, Net FSI / FAR, Green Coverage, Climate Score), and three tabs
(**Live Canvas & KPIs**, **Scenario Comparison**, **Civil & FAR Breakdown**).

- **Draw a site:** choose *Draw on map* as the site source, use the polygon tool, then press **Use Drawn Boundary**.
- **Place structures:** pick an *Architect Brush* (Hospital, Police/Fire Station, School, Transit Hub, Utility Yard / STP,
  Landmark Tower (12 floors), Park Pocket, No-Build Zone) and click the marker tool on the 2D map. Pins are kept in
  `st.session_state["manual_pins"]`; **Clear Manual Pins** and **Undo last pin** remove them. A coordinate fallback is in
  the same accordion.
- Each pin is a **locked** footprint centred on the click. Roads and blocks are generated around it, its land use and
  floors are never changed, and no procedural building overlaps it (`core/manual_edits.py`).

## Masterplan archetypes, season lighting and live weather (v3.0-B)

- **Archetypes** (sidebar accordion 3, or compared side by side in the Scenario Comparison tab):
  *Balanced Grid* (standard), *Transit-Oriented Development* (8-12 floor mixed-use towers around a transit hub, tapering to
  2-floor low-rise beside parks and water) and *Sponge-City (Flood-Resilient)* (40 m riparian green buffer, bioswale
  corridors, residential blocks raised on a 3.2 m podium). Code: `core/archetypes.py`, wired in `core/scenarios.py`.
- **3D detail** (`core/view3d.py`): rooftop parapets and plant boxes on buildings of 5+ floors, civic roof features, street
  trees along the arterials, glossy translucent water, flood podiums and bioswales.
- **Season lighting:** winter is a low golden sun with long shadows, summer a high bright sun, monsoon a diffused cool light.
  Material and colour grading work in every renderer. A deck.gl `LightingEffect` (ambient light plus a directional sun with
  shadows) is attached with `create_3d_deck(..., effects=True)`; Streamlit's built-in chart cannot draw it, so the app
  offers it as *Realistic sun & shadows (beta)* in pydeck's own viewer (needs internet).
- **Live weather overlays** (2D and 3D, `core/climate.py`): monsoon flood ponding on the lowest-lying parcels plus an animated
  rain banner, summer heat-island cells (hot asphalt vs cool parks), winter shadows, shaded street canyons and sun rays.
  All are conceptual visual aids, not simulations.

## Metrics at a glance

| Metric | Definition |
|---|---|
| Land-use deviation | abs(actual % - target %) in percentage points; targets are the residential, commercial and park sliders normalised to 100; alert above 5 pp |
| Constraint violation | m² of road rights-of-way, parcels and buildings overlapping no-build zones; expected 0 |
| Road connectivity | NetworkX graph of segment end points: connected components (ideal 1), intersection nodes (degree 3+), average degree, dead-end ratio (degree-1 nodes / all nodes) |
| Population capacity | residential floor area x 0.8 efficiency / 75 m² per household x household size (4.0), against your target |
| Seasonal indices | Conceptual heuristics: impervious ratio, water-buffer safety, flood resilience (monsoon); green cooling coverage, heat island index, thermal comfort (summer); building-height-to-spacing aspect ratio, exposure score (winter) |

Exact formulas, constants and limitations: [docs/USER_AND_TECH_HANDOVER.md](docs/USER_AND_TECH_HANDOVER.md).
The same text is available inside the app under **Assumptions, Formulas & Limitations**.

## Project layout

```
app.py                      Streamlit app (single scenario and scenario comparison)
core/archetypes.py          Balanced / TOD / Sponge-City masterplan archetypes
core/manual_edits.py        Architect brushes, locked pin footprints, drawn-boundary helpers
core/validation.py          GeoJSON loading, validation, clipping, net area
core/roads.py               Road network patterns and clipping
core/parcels.py             Blocks, parcel subdivision, land-use allocation
core/buildings.py           Footprints and conceptual population capacity
core/view3d.py              Interactive 3D / street-level view (pydeck)
core/climate.py             Seasonal indices: monsoon, summer, winter (conceptual heuristics)
core/prompt_parser.py       Plain-English prompt -> planning settings (rules first, optional AI assist)
core/metrics.py             Evaluation metrics and warnings
core/scenarios.py           Scenario suite, JSON/CSV/GeoJSON export, trade-off scoring
core/schemas.py             PlanningTargets / ScenarioResult dataclasses
data/sample_site.geojson    Sample greenfield site with a protected water body
tests/                      pytest suite (unit, hand-calculated fixtures, edge cases, app smoke)
docs/                       Scope and contract, user and technical handover
```

## Limitations

Greenfield only; no terrain, hydrology or utilities; regular grid road patterns; one rectangular
building per parcel; no zoning or by-law checks. See the handover guide for the full list.
