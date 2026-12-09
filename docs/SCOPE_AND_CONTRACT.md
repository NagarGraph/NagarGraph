# NagarGraph: Scope and Contract

## Must-have scope (greenfield)

- Load a single greenfield site boundary from GeoJSON (EPSG:4326).
- Respect `no_build` exclusion zones (e.g. protected water bodies) inside the site.
- Generate a road network (graph) and subdivide the buildable area into blocks.
- Assign land use to blocks (residential, commercial, green) against `PlanningTargets`.
- Report metrics per scenario (area shares, population capacity, road length, connectivity).
- Compare several scenarios side by side.
- Interactive map view (Streamlit + Folium) and GeoJSON export.

## Deferred stretch goals

- Brownfield / existing-city sites with existing roads and buildings.
- Terrain, slope and flood modelling.
- Multi-site or phased development.
- Optimization or search over layouts (beyond seeded generation).
- Cost estimation and infrastructure sizing.
- Non-WGS84 input CRS handling and user-drawn polygons in the UI.

## Input format

A GeoJSON `FeatureCollection` in EPSG:4326 (lon, lat). See `data/sample_site.geojson`.

| Feature `properties.type` | Geometry | Count | Meaning |
|---|---|---|---|
| `site` | Polygon | exactly 1 | Site boundary |
| `no_build` | Polygon | 0 or more | Excluded area; must lie within the site |

Rules: polygons are valid, closed, and non-self-intersecting. Optional properties
`name` and `reason` are informational.

Planning targets are set in the app sidebar (or passed as `core.scenarios.BaseTargets`):
road pattern, spacing and angle, residential / commercial / park percentages, target population,
building assumptions and an optional seed. `core.schemas.PlanningTargets` is an earlier, currently
unused schema kept for reference.

## Output format

Each scenario is exported by `core.scenarios.scenario_to_json` and re-imported with
`scenario_from_json` (`.json`, EPSG:4326):

```json
{
  "format": "nagargraph.scenario",
  "version": 1,
  "scenario_id": "A",
  "name": "Baseline Orthogonal",
  "crs": "EPSG:4326",
  "inputs": { "pattern": "orthogonal_grid", "spacing_m": 120, "angle_deg": 0,
              "residential_pct": 50, "commercial_pct": 15, "park_pct": 15,
              "target_population": 40000, "seed": 42 },
  "assumptions": { "setback_m": 5.0, "residential_floors": 4, "household_size": 4.0 },
  "disclaimer": "Conceptual estimate only. ...",
  "metrics": { "landuse_park_actual_pct": 18.8, "violation_total_m2": 0.0,
               "road_components": 1, "population_delta_pct": 5.27 },
  "warnings": ["string"],
  "road_warning": "",
  "layout": { "type": "FeatureCollection", "features": [] }
}
```

Every scenario has the same `metrics` keys: `landuse_{residential|commercial|park}_{area_m2,target_pct,actual_pct,deviation_pp}`,
`violation_{roads|parcels|buildings|total}_m2`, `road_{components,nodes,edges,intersection_nodes,avg_degree,dead_end_ratio,length_m}`,
`population_{estimated,target,delta,delta_pct}`, `households`, `residential_floor_area_m2`,
`net_developable_area_m2`, `max_feasible_population` and `warning_count`.

Seasonal indices (conceptual planning heuristics) add, for each of `monsoon`, `summer` and `winter`, a
`{season}_{metric}` key plus `{season}_warning_count`, and a total `seasonal_warning_count`:
`monsoon_{impervious_ratio_pct,impervious_area_m2,water_buffer_safety_pct,built_parcels_in_buffer,flood_resilience_score}`,
`summer_{green_cooling_coverage_pct,park_area_m2,street_tree_area_m2,heat_island_index,thermal_comfort_score}`,
`winter_{avg_building_height_m,road_spacing_m,aspect_ratio,open_space_exposure_score}`.
The export also carries `"seasonal": {"warnings": {season: [...]}, "assumptions": {...}}`; files saved before
this block existed still import (the block is optional).

`layout` features carry `properties.layer` (`roads`, `parcels` or `buildings`) and `properties.type`:

| `type` | Geometry | Meaning |
|---|---|---|
| `road` | LineString | Road centreline; `road_class` is `arterial` or `secondary` |
| `residential` / `commercial` / `park` | Polygon | Land-use parcel; `area_m2` in UTM |
| `building` | Polygon | Conceptual footprint; `floors`, `floor_area_m2` |

Generated geometry must not overlap `no_build` zones and must stay within the site.
Capacity figures are conceptual and non-regulatory.
