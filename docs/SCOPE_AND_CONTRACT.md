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

Planning targets are passed as `core.schemas.PlanningTargets`
(population, land-use shares, max block size, minimum road width, optional seed).

## Output format

Each scenario is a `core.schemas.ScenarioResult`, serialised via `to_dict()`:

```json
{
  "scenario_id": "string",
  "crs": "EPSG:4326",
  "targets": { "...": "PlanningTargets fields" },
  "metrics": { "residential_area_m2": 0.0, "road_length_m": 0.0 },
  "warnings": ["string"],
  "layout": { "type": "FeatureCollection", "features": [] }
}
```

`layout` features carry `properties.type` as one of:

| `type` | Geometry | Meaning |
|---|---|---|
| `road` | LineString | Road centreline; optional `width_m` |
| `block` | Polygon | Subdivided block; optional `land_use` |
| `residential` / `commercial` / `green` | Polygon | Land-use parcel |
| `no_build` | Polygon | Echoed exclusion zone |

Generated geometry must not overlap `no_build` zones and must stay within the site.
