"""Interactive 3D and street-level view of a scenario, built with pydeck.

Layers are drawn bottom to top: site boundary, ground tint for built parcels
(both flat, with depth testing off so they stack in draw order), then thin
raised layers that read clearly at street level: park turf (0.5 m), no-build
water (0.2 m) with a red hazard border, road surfaces (0.15 m) with centre-line
dashes (0.25 m), illustrative tree canopies (4.5 m) inside parks, and finally
the extruded buildings. The raised layers use depth testing so they never sink
into the ground plane. Trees are decoration only: they are not part of any
metric and are not a planting plan.

v3.0-B adds architectural detail (rooftop parapets and mechanical boxes on buildings of five floors or more,
civic roof features, street-tree rows along the arterials, flood podiums, bioswales, glossy water), season-specific
lighting (see ``SEASON_LIGHTING``) and live weather overlays (flood ponding, heat zones, winter shadows). Lighting
has two forms: per-layer material and colour grading, which every renderer including ``st.pydeck_chart`` shows, and a
deck.gl ``LightingEffect`` (ambient light plus a directional sun with shadows) attached with ``effects=True``.
Streamlit's bundled deck.gl cannot build ``LightingEffect`` from JSON, so that form is for pydeck's own HTML renderer.

v3.1 turns the model into an architectural scale model: buildings of four floors or more get a wider podium base
(0 to 6.4 m), a stepped-back upper tower and a roof cap, parks get multi-tiered tree crowns, the sun is a directional
light with shadows, and two visual themes
(``THEMES``): *Architectural Maquette (Daylight)*, a light physical-model look (the default), and *Dark GIS Blueprint*.
"""

from __future__ import annotations

import math

import geopandas as gpd
import numpy as np
import pydeck as pdk
import shapely
from pyproj import Transformer
from shapely.affinity import scale as affine_scale
from shapely.geometry import MultiLineString, MultiPolygon, Point, Polygon
from shapely.ops import substring, unary_union

from core.buildings import FLOOR_HEIGHT_M  # building elevation = floors * FLOOR_HEIGHT_M
from core.climate import (
    OVERLAY_COLORS, SEASON_TINTS, SEASONS, WeatherOverlay, sun_position, weather_overlay, winter_shadows,
)
from core.parcels import AMENITY_MIN_PARK_M2, PATH_WIDTH_M, cluster_tree_points, generate_park_amenities
from core.roads import estimate_utm_crs


CAMERA_PRESETS: dict[str, dict[str, float]] = {
    "birdseye": {"pitch": 0, "bearing": 0, "zoom": 14.5},
    "oblique": {"pitch": 55, "bearing": 30, "zoom": 15.2},
    "street_level": {"pitch": 80, "bearing": 45, "zoom": 17.5},
}

# RGBA colours
RESIDENTIAL_COLOR = [194, 108, 74, 255]  # terracotta
LIMESTONE_COLOR = [228, 212, 180, 255]  # warm limestone (alternates with terracotta across residential blocks)
COMMERCIAL_COLOR = [88, 122, 158, 255]  # slate-glass blue
GLASS_COLOR = [112, 148, 184, 255]  # a lighter glass tone alternating with the slate
PARK_COLOR = [16, 112, 72, 240]  # deep emerald turf
PARK_EDGE_COLOR = [6, 78, 59, 255]
ROAD_COLOR = [75, 82, 92, 240]  # medium charcoal
CENTERLINE_COLORS = {"arterial": [250, 204, 21, 255], "secondary": [255, 255, 255, 245]}  # yellow / white dashes
CENTERLINE_WIDTH_M = {"arterial": 0.45, "secondary": 0.3}
SITE_LINE_COLOR = [31, 78, 216, 255]
SITE_FILL_COLOR = [31, 78, 216, 22]
NOBUILD_FILL_COLOR = [30, 144, 220, 190]  # translucent teal-blue (water)
NOBUILD_LINE_COLOR = [220, 38, 38, 255]  # red hazard border
AUTO_NOBUILD_FILL_COLOR = [245, 158, 11, 200]  # amber: infrastructure auto-detected from OpenStreetMap
AUTO_NOBUILD_LINE_COLOR = [180, 83, 9, 255]
TREE_TRUNK_COLOR = [110, 78, 52, 255]
TREE_CANOPY_COLORS = ([34, 139, 74, 245], [52, 168, 83, 245], [27, 120, 66, 245])  # three greens
GROUND_TINTS = {
    "residential": [240, 226, 204, 120],
    "commercial": [204, 214, 228, 120],
    "civic": [226, 229, 235, 140],
    "no_build": [239, 68, 68, 110],  # a plot converted to No-Build
}
# Civic buildings: (fill, edge) per facility type. Hospital crimson/white, police navy/gold, school teal.
CIVIC_COLORS = {
    "hospital": ([247, 248, 250, 255], [200, 16, 46, 255]),  # crisp white body, crimson edges and roof marks
    "police": ([20, 40, 110, 255], [212, 175, 55, 255]),
    "school": ([13, 148, 136, 255], [204, 251, 241, 255]),
    "transit": ([124, 58, 237, 255], [255, 255, 255, 255]),  # user-placed transit hub: violet / white
    "utility": ([100, 116, 139, 255], [250, 204, 21, 255]),  # utility yard / STP: slate / yellow
}
GYM_COLOR = [37, 99, 168, 255]  # court-blue pad
GYM_LINE_COLOR = [255, 255, 255, 255]  # white court markings
PATH_COLOR = [214, 190, 150, 255]  # packed-gravel walking paths
BUILDING_COLORS = {"residential": RESIDENTIAL_COLOR, "commercial": COMMERCIAL_COLOR}
ALT_BUILDING_COLORS = {"residential": LIMESTONE_COLOR, "commercial": GLASS_COLOR}  # every other building
ROAD_WIDTH_M = {"arterial": 12.0, "secondary": 8.0}  # matches the right-of-way widths
BUILDING_MATERIAL = {
    "ambient": 0.35,
    "diffuse": 0.7,
    "shininess": 40,
    "specularColor": [70, 70, 80],
}
_FLAT = {"depthTest": False}
_LITERAL = pdk.types.String  # pydeck would otherwise send plain strings as expressions ("@@=meters")

# ---- Visual themes ------------------------------------------------------------------------------------------
# The default palette above is the daylight "maquette". THEMES overrides it for the dark GIS blueprint; every key a
# theme leaves out falls back to the maquette value.
THEME_LABELS = {"maquette": "Architectural Maquette (Daylight)", "blueprint": "Dark GIS Blueprint"}
DEFAULT_THEME = "maquette"
_BASE_THEME = {
    "basemap": pdk.map_styles.LIGHT_NO_LABELS,
    "residential": RESIDENTIAL_COLOR, "residential_alt": LIMESTONE_COLOR,
    "commercial": COMMERCIAL_COLOR, "commercial_alt": GLASS_COLOR,
    "plinth": {"residential": [238, 229, 210, 255], "commercial": [126, 142, 164, 255]},
    "roof_cap": [236, 236, 230, 255],
    "park": PARK_COLOR, "ground": GROUND_TINTS, "road": ROAD_COLOR,
    "site_fill": SITE_FILL_COLOR, "site_line": SITE_LINE_COLOR,
    "civic": CIVIC_COLORS,
    "canopy": ([20, 120, 72, 245], [30, 140, 82, 245], [14, 98, 62, 245]),
}
THEMES: dict[str, dict] = {
    "maquette": _BASE_THEME,
    "blueprint": {
        **_BASE_THEME,
        "basemap": pdk.map_styles.DARK_NO_LABELS,
        "residential": [59, 150, 235, 255], "residential_alt": [96, 176, 247, 255],
        "commercial": [150, 124, 240, 255], "commercial_alt": [176, 152, 250, 255],
        "plinth": {"residential": [30, 64, 110, 255], "commercial": [58, 48, 112, 255]},
        "roof_cap": [180, 205, 235, 255],
        "park": [14, 138, 96, 235],
        "ground": {"residential": [40, 92, 160, 70], "commercial": [100, 80, 190, 70], "civic": [120, 140, 170, 80],
                   "no_build": [239, 68, 68, 100]},
        "road": [148, 163, 184, 235],
        "site_fill": [34, 211, 238, 18], "site_line": [34, 211, 238, 255],
        "civic": {
            "hospital": ([230, 52, 70, 255], [255, 255, 255, 255]),
            "police": ([48, 84, 190, 255], [250, 204, 21, 255]),
            "school": ([20, 184, 166, 255], [204, 251, 241, 255]),
            "transit": ([167, 112, 250, 255], [255, 255, 255, 255]),
            "utility": ([120, 134, 156, 255], [250, 204, 21, 255]),
        },
        "canopy": ([52, 200, 120, 245], [74, 222, 128, 245], [34, 170, 100, 245]),
    },
}


def normalize_theme(theme: str | None) -> str:
    """``"maquette"`` / ``"blueprint"`` from a code or a display label (``None`` and ``""`` give the default)."""
    if theme is None or theme == "":
        return DEFAULT_THEME
    if theme in THEMES:
        return theme
    for code, label in THEME_LABELS.items():
        if theme == label:
            return code
    raise ValueError(f"Unknown 3D theme {theme!r}; choose one of {list(THEME_LABELS.values())}")


# ---- Season lighting ----------------------------------------------------------------------------------
# sun/ambient: colour (RGB) and intensity of the directional sun and the ambient fill used by the LightingEffect;
# material: per-layer shading every renderer honours; grade: RGB multiplier applied to building colours so the
# mood (golden winter light, bright summer, cool overcast monsoon) also shows where effects are unavailable.
SEASON_LIGHTING: dict[str, dict] = {
    "all": {
        "mood": "Neutral daylight", "sun_color": [255, 247, 232], "sun_intensity": 1.6,
        "ambient_color": [255, 255, 255], "ambient_intensity": 0.9, "shadows": True,
        "material": {"ambient": 0.35, "diffuse": 0.7, "shininess": 40, "specularColor": [70, 70, 80]},
        "grade": [1.0, 1.0, 1.0],
    },
    "winter": {
        "mood": "Low golden sun, long shadows", "sun_color": [255, 190, 112], "sun_intensity": 2.3,
        "ambient_color": [176, 196, 232], "ambient_intensity": 0.5, "shadows": True,
        "material": {"ambient": 0.26, "diffuse": 0.95, "shininess": 22, "specularColor": [255, 214, 150]},
        "grade": [1.07, 0.98, 0.86],
    },
    "summer": {
        "mood": "High bright sun, short shadows", "sun_color": [255, 253, 240], "sun_intensity": 3.0,
        "ambient_color": [255, 255, 248], "ambient_intensity": 1.0, "shadows": True,
        "material": {"ambient": 0.46, "diffuse": 0.85, "shininess": 60, "specularColor": [255, 255, 255]},
        "grade": [1.05, 1.04, 1.0],
    },
    "monsoon": {
        "mood": "Diffused cool overcast light", "sun_color": [186, 202, 224], "sun_intensity": 0.7,
        "ambient_color": [168, 184, 206], "ambient_intensity": 1.3, "shadows": False,
        "material": {"ambient": 0.62, "diffuse": 0.38, "shininess": 6, "specularColor": [90, 100, 120]},
        "grade": [0.85, 0.92, 1.0],
    },
}
GLOSSY_WATER_MATERIAL = {"ambient": 0.55, "diffuse": 0.35, "shininess": 140, "specularColor": [225, 238, 255]}
WATER_SHEEN_COLOR = [190, 232, 255, 95]  # lighter reflective sheen laid over the water
WATER_SHEEN_INSET_M = 2.5
WATER_SHEEN_ELEVATION_M = 0.3

# ---- Architectural detail -----------------------------------------------------------------------------
ROOF_DETAIL_MIN_FLOORS = 5  # rooftop parapet and mechanical box from this many floors
PARAPET_HEIGHT_M = 1.1
PARAPET_THICKNESS_M = 0.8
PARAPET_COLOR = [226, 232, 240, 255]
MECHANICAL_HEIGHT_M = 2.6
MECHANICAL_SCALE = 0.34  # side of the plant box relative to the footprint
MECHANICAL_COLOR = [71, 85, 105, 255]
PODIUM_COLOR = [148, 163, 184, 255]  # flood podium concrete
PODIUM_OUTSET_M = 0.8
MASSING_MIN_FLOORS = 4  # podium base + stepped-back tower + roof cap from this many floors
MASSING_BASE_M = 6.4  # podium base height: two storeys
MASSING_BASE_OUTSET_M = 0.7  # the base is this much wider than the original footprint
TOWER_SETBACK_M = 1.2  # the upper tower is this much narrower than the original footprint
MASSING_MIN_TOWER_SHARE = 0.4  # a tower smaller than this share of the footprint is not stepped back as far
ROOF_CAP_THICKNESS_M = 0.5
ROOF_CAP_OUTSET_M = 0.3  # the cap overhangs the tower by this much
BIOSWALE_COLOR = [13, 148, 136, 240]
BIOSWALE_ELEVATION_M = 0.7  # just above the park turf
STREET_TREE_SPACING_M = 14.0
STREET_TREE_OFFSET_M = 7.5  # from the road centre-line: 1.5 m outside the arterial's 6 m half-width
STREET_TREE_ROAD_CLEAR_M = 6.0  # a tree must be this far from every road centre-line (keeps junctions clear)
MAX_STREET_TREES = 2500
STREET_TREE_CANOPY_COLORS = ([22, 101, 52, 250], [21, 128, 61, 250], [34, 120, 70, 250])  # deeper green than parks
STREET_TREE_CANOPY_TOP_M = 6.0
STREET_TREE_CANOPY_BASE_M = 2.2
STREET_TREE_TRUNK_TOP_M = 2.6
STREET_TREE_CANOPY_RADIUS_M = 2.6
# Civic type aliases: the structures are called transit_hub / utility_stp in the brief, transit / utility in the data
CIVIC_TYPE_ALIASES = {"transit_hub": "transit", "utility_stp": "utility"}
# Roof features per civic type: (dx_frac, dy_frac, radius_m or None = from the footprint, height_m, colour).
# dx/dy are fractions of the footprint's half-extent; a radius of None uses 30% of the short side.
CIVIC_ROOF_FEATURES: dict[str, list[tuple[float, float, float | None, float, list[int]]]] = {
    "hospital": [(0.0, 0.0, None, 0.45, [200, 16, 46, 255]), (0.0, 0.0, 2.2, 0.7, [255, 255, 255, 255])],  # helipad
    "police": [(0.0, 0.0, 0.45, 8.0, [212, 175, 55, 255]), (0.0, 0.0, 1.3, 1.2, [250, 204, 21, 255])],  # mast, beacon
    "school": [(0.0, 0.0, 2.2, 4.5, [204, 251, 241, 255])],  # bell / clock turret
    "transit": [(0.0, 0.0, None, 2.8, [196, 181, 253, 255])],  # glazed canopy dome
    "utility": [(-0.45, 0.0, 1.2, 7.0, [250, 204, 21, 255]), (0.45, 0.0, 1.2, 7.0, [250, 204, 21, 255]),
                (0.0, 0.0, None, 2.2, [71, 85, 105, 255])],  # stacks and a settling tank
}
MAX_ROOF_DETAILS = 4000

# Heights above the ground plane, in metres
PARK_ELEVATION_M = 0.5  # turf slab
SHADOW_ELEVATION_M = 0.62  # painted cast shadows lie just above park turf (0.5 m), paths and bioswales
SHADOW_COLORS = {"maquette": [38, 50, 74, 82], "blueprint": [0, 0, 0, 120]}  # translucent: the ground shows through
GYM_ELEVATION_M = 0.8  # open-air gym & court pad
PATH_ELEVATION_M = 0.55  # walking paths, just above the turf
NOBUILD_ELEVATION_M = 0.2  # water surface
NOBUILD_BORDER_ELEVATION_M = 0.25
ROAD_ELEVATION_M = 0.15  # road surface
CENTERLINE_ELEVATION_M = 0.25  # dashes sit just above the road surface
TREE_CANOPY_TOP_M = 3.0  # top of the lowest (widest) crown tier
TREE_CANOPY_BASE_M = 1.5
# Park trees have three stacked crown tiers, like a conifer: (base_m, top_m, radius_m)
TREE_TIERS = ((TREE_CANOPY_BASE_M, TREE_CANOPY_TOP_M, 2.4), (TREE_CANOPY_TOP_M, 4.5, 1.7), (4.5, 5.8, 1.0))
TREE_TRUNK_TOP_M = 2.0
TREE_CANOPY_RADIUS_M = 2.4
TREE_TIER_IDS = ("tree-canopies", "tree-crowns-mid", "tree-crowns-top")
TREE_TRUNK_RADIUS_M = 0.35

# Illustrative tree scatter (deterministic, capped so large parks stay light)
TREE_SPACING_M = 12.0
TREE_EDGE_INSET_M = 2.5  # canopy centres stay this far inside the park edge
TREE_JITTER_M = 3.0
MAX_TREES = 1500
TREE_SEED = 20240

# Centre-line dashes
DASH_LENGTH_M = 3.0
DASH_PERIOD_M = 9.0
MAX_DASHES = 12_000

# Clean daylight basemap (light, no labels): strong contrast for green parks and dark roads
BASEMAP_STYLE = pdk.map_styles.LIGHT_NO_LABELS


def building_elevation(floors: float) -> float:
    """Extrusion height in metres for a building with ``floors`` storeys."""
    return float(floors) * FLOOR_HEIGHT_M


def _plain(text) -> str:
    """Tooltip text with angle brackets neutralised (names come from OpenStreetMap or uploaded files)."""
    return str(text).replace("<", "(").replace(">", ")")


def _nonempty(gdf: gpd.GeoDataFrame | None) -> bool:
    return gdf is not None and len(gdf) > 0


def _wgs84(gdf: gpd.GeoDataFrame | None) -> gpd.GeoDataFrame | None:
    if not _nonempty(gdf):
        return None
    return gdf.set_crs(4326) if gdf.crs is None else gdf.to_crs(4326)


def _rings(poly: Polygon) -> list[list[list[float]]]:
    """Exterior ring first, then holes, as [lon, lat] pairs (about 11 cm precision)."""
    rings = [poly.exterior] + list(poly.interiors)
    return [[[round(x, 6), round(y, 6)] for x, y, *_ in r.coords] for r in rings]


def _polygon_records(gdf: gpd.GeoDataFrame | None, make_props) -> list[dict]:
    """One record per polygon part (MultiPolygons are split); ``make_props(row)`` adds fields.

    A ``base_z`` entry in the returned fields lifts the polygon: its rings get that height as z (so an extruded
    building stands on a podium) and the entry itself is not kept.
    """
    records: list[dict] = []
    if gdf is None:
        return records
    for _, row in gdf.iterrows():
        geom = row.geometry
        props = dict(make_props(row))
        base_z = props.pop("base_z", 0.0)
        parts = geom.geoms if isinstance(geom, MultiPolygon) else [geom]
        for part in parts:
            if isinstance(part, Polygon) and not part.is_empty:
                records.append({"polygon": _rings_z(part, base_z) if base_z else _rings(part), **props})
    return records


def _outline_records(gdf: gpd.GeoDataFrame | None, z: float, tooltip: str) -> list[dict]:
    """Closed [lon, lat, z] paths along every ring of every polygon part."""
    records: list[dict] = []
    if gdf is None:
        return records
    for geom in gdf.geometry:
        for part in geom.geoms if isinstance(geom, MultiPolygon) else [geom]:
            if isinstance(part, Polygon) and not part.is_empty:
                for ring in _rings(part):
                    records.append({"path": [[x, y, z] for x, y in ring], "tooltip": tooltip})
    return records


def _lines(geom):
    return list(geom.geoms) if isinstance(geom, MultiLineString) else [geom]


def _dash_records(roads_wgs: gpd.GeoDataFrame, utm) -> list[dict]:
    """Short centre-line dashes (real segments, so no deck.gl extension is needed), yellow on arterials."""
    roads_m = roads_wgs.to_crs(utm)
    has_class = "road_class" in roads_m.columns
    lines = []
    for _, row in roads_m.iterrows():
        cls = row["road_class"] if has_class else "secondary"
        for line in _lines(row.geometry):
            if line is not None and not line.is_empty and line.length > 1.0:
                lines.append((cls, line))
    total = sum(line.length for _, line in lines)
    period = max(DASH_PERIOD_M, total / MAX_DASHES * 1.01) if total else DASH_PERIOD_M
    dash = period * DASH_LENGTH_M / DASH_PERIOD_M
    segments: list[tuple[str, list[tuple[float, float]]]] = []
    for cls, line in lines:
        d = (period - dash) / 2  # start with a gap so dashes do not pile up at junctions
        while d + dash <= line.length:
            seg = substring(line, d, d + dash)
            segments.append((cls, list(seg.coords)))
            d += period
    if not segments:
        return []
    xs = np.array([x for _, pts in segments for x, _ in pts])
    ys = np.array([y for _, pts in segments for _, y in pts])
    lon, lat = Transformer.from_crs(utm, 4326, always_xy=True).transform(xs, ys)
    records, i = [], 0
    for cls, pts in segments:
        n = len(pts)
        path = [[round(float(lon[i + k]), 6), round(float(lat[i + k]), 6), CENTERLINE_ELEVATION_M] for k in range(n)]
        i += n
        records.append({
            "path": path, "road_class": cls,
            "width": CENTERLINE_WIDTH_M.get(cls, CENTERLINE_WIDTH_M["secondary"]),
            "color": CENTERLINE_COLORS.get(cls, CENTERLINE_COLORS["secondary"]),
        })
    return records


def tree_positions(parks_wgs: gpd.GeoDataFrame | None, utm) -> list[tuple[float, float, int]]:
    """Deterministic tree scatter inside park parcels: ``(lon, lat, colour_index)``.

    A jittered grid (about every 12 m, wider for very large parks so the total
    stays under ``MAX_TREES``) restricted to the park interior, inset 2.5 m from
    its edge so canopies never overhang a neighbouring parcel or road.
    """
    if parks_wgs is None or len(parks_wgs) == 0:
        return []
    polys: list[Polygon] = []
    for geom in parks_wgs.to_crs(utm).geometry:
        for part in geom.geoms if isinstance(geom, MultiPolygon) else [geom]:
            if isinstance(part, Polygon) and not part.is_empty:
                inner = part.buffer(-TREE_EDGE_INSET_M)
                polys.extend(g for g in (inner.geoms if hasattr(inner, "geoms") else [inner])
                             if isinstance(g, Polygon) and not g.is_empty)
    if not polys:
        return []
    polys.sort(key=lambda g: (round(g.bounds[0], 3), round(g.bounds[1], 3), round(g.area, 3)))
    spacing = max(TREE_SPACING_M, math.sqrt(sum(g.area for g in polys) / MAX_TREES))
    jitter = min(TREE_JITTER_M, spacing * 0.25)
    rng = np.random.default_rng(TREE_SEED)
    chunks = []
    for g in polys:
        minx, miny, maxx, maxy = g.bounds
        xs = np.arange(math.ceil(minx / spacing) * spacing, maxx, spacing)
        ys = np.arange(math.ceil(miny / spacing) * spacing, maxy, spacing)
        if len(xs) == 0 or len(ys) == 0:
            continue
        gx, gy = (a.ravel() for a in np.meshgrid(xs, ys))
        gx = gx + rng.uniform(-jitter, jitter, len(gx))
        gy = gy + rng.uniform(-jitter, jitter, len(gy))
        keep = shapely.contains_xy(g, gx, gy)
        chunks.append(np.column_stack([gx[keep], gy[keep]]))
    pts = np.vstack(chunks) if chunks else np.empty((0, 2))
    if len(pts) == 0:
        return []
    shades = rng.integers(0, len(TREE_CANOPY_COLORS), len(pts))
    lon, lat = Transformer.from_crs(utm, 4326, always_xy=True).transform(pts[:, 0], pts[:, 1])
    return [(round(float(a), 6), round(float(b), 6), int(c)) for a, b, c in zip(lon, lat, shades)]


def cluster_tree_positions(amenities: gpd.GeoDataFrame | None, utm) -> list[tuple[float, float, int]]:
    """Trees of the park canopy clusters: ``(lon, lat, colour_index)``, five per cluster."""
    if amenities is None or len(amenities) == 0:
        return []
    clusters = amenities[amenities["zone"] == "tree_cluster"].to_crs(utm)
    pts = [p for geom in clusters.geometry for p in cluster_tree_points(geom.centroid.x, geom.centroid.y)]
    if not pts:
        return []
    xs, ys = zip(*pts)
    lon, lat = Transformer.from_crs(utm, 4326, always_xy=True).transform(np.array(xs), np.array(ys))
    return [(round(float(a), 6), round(float(b), 6), k % len(TREE_CANOPY_COLORS)) for k, (a, b) in enumerate(zip(lon, lat))]


def _path_records(roads: gpd.GeoDataFrame | None) -> list[dict]:
    records: list[dict] = []
    if roads is None:
        return records
    has_class = "road_class" in roads.columns
    for _, row in roads.iterrows():
        cls = row["road_class"] if has_class else "secondary"
        records.append(
            {
                "path": [[round(x, 6), round(y, 6), ROAD_ELEVATION_M] for x, y, *_ in row.geometry.coords],
                "road_class": cls,
                "width": ROAD_WIDTH_M.get(cls, ROAD_WIDTH_M["secondary"]),
                "tooltip": f"{str(cls).capitalize()} road",
            }
        )
    return records


def _angle_diff(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _main_avenue(site_gdf: gpd.GeoDataFrame, roads_gdf: gpd.GeoDataFrame | None):
    """(lon, lat, bearing) on the arterial nearest the site centre, or None.

    ``bearing`` is the compass direction of that road, in whichever of its two
    directions is closest to the street-level preset's bearing.
    """
    if not _nonempty(roads_gdf):
        return None
    utm = estimate_utm_crs(site_gdf)
    roads_m = roads_gdf.to_crs(utm)
    if "road_class" in roads_m.columns and (roads_m["road_class"] == "arterial").any():
        roads_m = roads_m[roads_m["road_class"] == "arterial"]
    centre = unary_union(list(site_gdf.to_crs(utm).geometry)).centroid
    best = min(roads_m.geometry, key=lambda g: (round(g.distance(centre), 3), -g.length, g.wkt))
    (x0, y0), (x1, y1) = best.coords[0][:2], best.coords[-1][:2]
    if x0 == x1 and y0 == y1:
        return None
    azimuth = math.degrees(math.atan2(x1 - x0, y1 - y0)) % 360.0
    target = CAMERA_PRESETS["street_level"]["bearing"]
    bearing = round(min((azimuth, (azimuth + 180.0) % 360.0), key=lambda a: _angle_diff(a, target)), 2) % 360.0
    p = best.interpolate(best.project(centre))
    lon, lat = Transformer.from_crs(utm, 4326, always_xy=True).transform(p.x, p.y)
    return lon, lat, bearing


def view_state_for(
    site_gdf: gpd.GeoDataFrame,
    roads_gdf: gpd.GeoDataFrame | None = None,
    camera_preset: str = "oblique",
    align_street_view: bool = True,
) -> pdk.ViewState:
    """Camera for a preset, centred on the site.

    The street-level preset keeps its pitch and zoom, moves the view onto the
    main avenue and, when ``align_street_view`` is true, turns the bearing to
    look down that avenue (choosing the direction nearest the preset's 45
    degrees). With ``align_street_view=False`` the preset bearing is used as is.
    """
    if camera_preset not in CAMERA_PRESETS:
        raise ValueError(f"Unknown camera preset {camera_preset!r}; choose from {tuple(CAMERA_PRESETS)}")
    site = _wgs84(site_gdf)
    if site is None:
        raise ValueError("site_gdf is empty")
    centre = unary_union(list(site.geometry)).centroid
    lon, lat = centre.x, centre.y
    cam = dict(CAMERA_PRESETS[camera_preset])
    if camera_preset == "street_level":
        avenue = _main_avenue(site, _wgs84(roads_gdf))
        if avenue is not None:
            lon, lat, bearing = avenue
            if align_street_view:
                cam["bearing"] = bearing
    return pdk.ViewState(
        latitude=lat, longitude=lon, zoom=cam["zoom"], pitch=cam["pitch"], bearing=cam["bearing"],
        min_zoom=10, max_zoom=20, max_pitch=85,
    )


# ---- Lighting ---------------------------------------------------------------------------------------------


def _check_season(season: str) -> None:
    if season != "all" and season not in SEASON_TINTS:
        raise ValueError(f"Unknown season {season!r}; choose 'all' or one of {tuple(SEASON_TINTS)}")


def lighting_for(season: str, latitude: float = 21.0) -> dict:
    """Lighting set-up for ``season``: the ``SEASON_LIGHTING`` entry plus the sun's position at ``latitude``.

    ``direction`` is the unit vector the light travels along (east, north, up), pointing from the sun to the ground.
    """
    _check_season(season)
    cfg = dict(SEASON_LIGHTING[season])
    sun = sun_position(season, latitude)
    az, alt = math.radians(sun.azimuth_deg), math.radians(sun.altitude_deg)
    toward_sun = (math.sin(az) * math.cos(alt), math.cos(az) * math.cos(alt), math.sin(alt))
    cfg["sun"] = sun
    cfg["direction"] = [round(-c, 5) for c in toward_sun]
    return cfg


def lighting_effect(season: str, latitude: float = 21.0, longitude: float = 79.0) -> dict:
    """The deck.gl ``LightingEffect`` for ``season`` as a JSON spec: an ambient fill plus a directional sun with shadows.

    The sun is a ``DirectionalLight`` whose direction is computed from the solar angle (``lighting_for``) and
    ``_shadow`` makes it cast shadows, so buildings throw crisp shadows across streets and parks. deck.gl's
    ``_SunLight`` (position from a date and the viewport) was tried first, but the bundled shadow pass builds its
    shadow matrix from the light's static direction before ``_SunLight`` has projected it, so the shadows do not match
    the lighting; an explicit direction does. Winter is a low golden sun (about 22 degrees), summer a high bright
    near-white sun, monsoon a dim cool diffused light with no shadows. ``longitude`` is kept for callers that pass the
    site's position; the direction depends on latitude and season only.
    """
    cfg = lighting_for(season, latitude)
    shadows = bool(cfg["shadows"])
    return {
        "@@type": "LightingEffect",
        "ambientLight": {"@@type": "AmbientLight", "color": cfg["ambient_color"], "intensity": cfg["ambient_intensity"]},
        "sunLight": {
            "@@type": "DirectionalLight", "color": cfg["sun_color"], "intensity": cfg["sun_intensity"],
            "direction": cfg["direction"], "_shadow": shadows,
        },
    }


def grade_color(color: list[int], grade: list[float]) -> list[int]:
    """Multiply the RGB of ``color`` by ``grade`` (alpha untouched), clamped to 0-255."""
    return [min(255, max(0, int(round(c * g)))) for c, g in zip(color[:3], grade)] + list(color[3:])


def _civic_key(ftype) -> str | None:
    key = CIVIC_TYPE_ALIASES.get(ftype, ftype)
    return key if key in CIVIC_COLORS else None


# ---- 3D helpers for architectural detail --------------------------------------------------------------------


def _rings_z(poly: Polygon, z: float) -> list[list[list[float]]]:
    """Like ``_rings`` but with a base height: every vertex is ``[lon, lat, z]`` (extrusion starts at ``z``)."""
    return [[[x, y, round(z, 3)] for x, y in ring] for ring in _rings(poly)]


def _base_height(row) -> float:
    return float(row["podium_m"]) if "podium_m" in row.index and row["podium_m"] == row["podium_m"] else 0.0


def tower_geometry(footprint):
    """``(base, tower)`` for a building footprint in metres: a base slightly wider than the footprint and an upper
    tower stepped back inside it. Very small footprints are stepped back less so the tower never vanishes."""
    base = footprint.buffer(MASSING_BASE_OUTSET_M, join_style="mitre")
    tower = footprint.buffer(-TOWER_SETBACK_M, join_style="mitre")
    if tower.is_empty or tower.area < MASSING_MIN_TOWER_SHARE * footprint.area:
        tower = footprint.buffer(-0.4, join_style="mitre")
    return base, (footprint if tower.is_empty else tower)


def _has_massing(row) -> bool:
    return int(row["floors"]) >= MASSING_MIN_FLOORS and row["land_use"] != "civic"


def _roof_footprint(geom, row):
    """The footprint a roof sits on: the stepped-back tower for massed buildings, the plain footprint otherwise."""
    return tower_geometry(geom)[1] if _has_massing(row) else geom


def with_tower_footprints(buildings: gpd.GeoDataFrame | None, utm) -> gpd.GeoDataFrame | None:
    """Copy of ``buildings`` (EPSG:4326) whose geometry is the stepped-back tower for every massed building."""
    if buildings is None or len(buildings) == 0:
        return buildings
    mask = [_has_massing(r) for _, r in buildings.iterrows()]
    if not any(mask):
        return buildings
    metric = buildings.to_crs(utm)
    towers = [tower_geometry(g)[1] if m else g for g, m in zip(metric.geometry, mask)]
    geoms = gpd.GeoSeries(towers, index=buildings.index, crs=utm).to_crs(4326)
    return buildings.set_geometry(geoms)


def _fill_for(row, palette: dict, grade) -> list[int]:
    """Building colour: land-use colour from the theme, alternating with a second tone block by block."""
    use = row["land_use"]
    if use not in ("residential", "commercial"):
        use = "residential"
    alt = int(row["building_id"]) % 2 == 1 if "building_id" in row.index else False
    return grade_color(palette[f"{use}_alt"] if alt else palette[use], grade)


def massing_records(buildings: gpd.GeoDataFrame | None, utm, palette: dict, grade) -> tuple[list[dict], list[dict]]:
    """Podium bases and roof caps for buildings of ``MASSING_MIN_FLOORS`` floors or more.

    ``bases`` are ``MASSING_BASE_M`` (6.4 m, two storeys) high blocks slightly wider than the footprint; ``caps`` are
    thin slabs on the roof of the stepped-back tower. Both start at the building's own base height (flood podium).
    """
    if buildings is None or len(buildings) == 0:
        return [], []
    sel = [i for i, (_, r) in enumerate(buildings.iterrows()) if _has_massing(r)]
    if not sel:
        return [], []
    sub = buildings.iloc[sel]
    if "building_id" in sub.columns:
        sub = sub.sort_values("building_id")
    sub = sub.iloc[:MAX_ROOF_DETAILS]
    metric = sub.to_crs(utm)
    pieces = []
    for (_, row), geom in zip(sub.iterrows(), metric.geometry):
        base, tower = tower_geometry(geom)
        pieces.append((base, tower.buffer(ROOF_CAP_OUTSET_M, join_style="mitre"), row))
    bases_wgs = gpd.GeoSeries([p[0] for p in pieces], crs=utm).to_crs(4326)
    caps_wgs = gpd.GeoSeries([p[1] for p in pieces], crs=utm).to_crs(4326)
    bases, caps = [], []
    for base, cap, (_, _, row) in zip(bases_wgs, caps_wgs, pieces):
        z0 = _base_height(row)
        roof = building_elevation(row["floors"]) + z0
        plinth = grade_color(palette["plinth"][row["land_use"]], grade)
        for part in base.geoms if isinstance(base, MultiPolygon) else [base]:
            if isinstance(part, Polygon) and not part.is_empty:
                bases.append({"polygon": _rings_z(part, z0) if z0 else _rings(part), "elevation": MASSING_BASE_M,
                              "fill_color": plinth,
                              "tooltip": f"{str(row['land_use']).capitalize()} podium base, 2 storeys ({MASSING_BASE_M:.1f} m)"})
        for part in cap.geoms if isinstance(cap, MultiPolygon) else [cap]:
            if isinstance(part, Polygon) and not part.is_empty:
                caps.append({"polygon": _rings_z(part, roof), "elevation": ROOF_CAP_THICKNESS_M,
                             "fill_color": palette["roof_cap"], "tooltip": f"Roof cap, roof at {roof:.1f} m"})
    return bases, caps


def roof_detail_records(buildings: gpd.GeoDataFrame | None, utm) -> tuple[list[dict], list[dict]]:
    """Parapet rings and mechanical boxes for buildings of ``ROOF_DETAIL_MIN_FLOORS`` floors or more.

    Returns ``(parapets, mechanicals)`` as polygon records whose rings carry the roof height as their base z.
    """
    if buildings is None or len(buildings) == 0:
        return [], []
    tall = buildings[buildings["floors"] >= ROOF_DETAIL_MIN_FLOORS]
    if len(tall) == 0:
        return [], []
    tall = tall.sort_values("building_id") if "building_id" in tall.columns else tall
    tall = tall.iloc[:MAX_ROOF_DETAILS]
    metric = tall.to_crs(utm)
    parapets, boxes = [], []
    for (_, row), geom in zip(tall.iterrows(), metric.geometry):
        roof = building_elevation(row["floors"]) + _base_height(row)
        if _has_massing(row):
            roof += ROOF_CAP_THICKNESS_M  # parapet and plant stand on the roof cap
        geom = _roof_footprint(geom, row)
        inner = geom.buffer(-PARAPET_THICKNESS_M, join_style="mitre")
        ring = geom.difference(inner) if not inner.is_empty else geom
        box_geom = affine_scale(geom, MECHANICAL_SCALE, MECHANICAL_SCALE, origin="centroid")
        parapets.append((ring, roof, row))
        boxes.append((box_geom, roof, row))
    out = []
    for group, height in ((parapets, PARAPET_HEIGHT_M), (boxes, MECHANICAL_HEIGHT_M)):
        series = gpd.GeoSeries([g for g, _, _ in group], crs=utm).to_crs(4326)
        recs = []
        for geom, (_, roof, row) in zip(series, group):
            for part in geom.geoms if isinstance(geom, MultiPolygon) else [geom]:
                if isinstance(part, Polygon) and not part.is_empty:
                    recs.append({
                        "polygon": _rings_z(part, roof), "elevation": height,
                        "tooltip": ("Roof parapet" if height == PARAPET_HEIGHT_M else "Rooftop mechanical plant")
                                   + f", roof at {roof:.1f} m",
                    })
        out.append(recs)
    return out[0], out[1]


def podium_records(buildings: gpd.GeoDataFrame | None, utm) -> list[dict]:
    """Concrete flood-podium slabs under buildings that stand on a raised base (``podium_m`` > 0)."""
    if buildings is None or len(buildings) == 0 or "podium_m" not in buildings.columns:
        return []
    raised = buildings[buildings["podium_m"].fillna(0) > 0]
    if len(raised) == 0:
        return []
    slabs = raised.to_crs(utm).geometry.buffer(PODIUM_OUTSET_M, join_style="mitre")
    wgs = gpd.GeoSeries(slabs.values, crs=utm).to_crs(4326)
    recs = []
    for (_, row), geom in zip(raised.iterrows(), wgs):
        for part in geom.geoms if isinstance(geom, MultiPolygon) else [geom]:
            if isinstance(part, Polygon) and not part.is_empty:
                recs.append({"polygon": _rings(part), "elevation": float(row["podium_m"]),
                             "tooltip": f"Flood podium, raised {float(row['podium_m']):.1f} m"})
    return recs


def civic_roof_records(civic: gpd.GeoDataFrame | None, utm) -> list[dict]:
    """Roof features per civic type (helipad, police mast and beacon, school turret, transit dome, STP stacks).

    Each feature is a small extruded disc as a polygon record (``ColumnLayer`` has no per-item radius), standing on the
    building's roof (the ring's base z) with ``elevation`` as its height and ``fill_color`` as its colour.
    """
    if civic is None or len(civic) == 0:
        return []
    metric = civic.to_crs(utm)
    discs = []
    for (_, row), geom in zip(civic.iterrows(), metric.geometry):
        key = _civic_key(row["facility_type"])
        if key is None or key not in CIVIC_ROOF_FEATURES:
            continue
        minx, miny, maxx, maxy = geom.bounds
        short = min(maxx - minx, maxy - miny)
        cx, cy = geom.centroid.x, geom.centroid.y
        roof = building_elevation(row["floors"]) + _base_height(row)
        for dx, dy, radius, height, color in CIVIC_ROOF_FEATURES[key]:
            r = radius if radius is not None else 0.3 * short
            discs.append((Point(cx + dx * (maxx - minx) / 2, cy + dy * (maxy - miny) / 2).buffer(r, quad_segs=6),
                          roof, height, color, key))
    if not discs:
        return []
    wgs = gpd.GeoSeries([d[0] for d in discs], crs=utm).to_crs(4326)
    return [
        {"polygon": _rings_z(part, roof), "elevation": height, "fill_color": color,
         "tooltip": f"{key.replace('_', ' ').capitalize()} roof feature"}
        for part, (_, roof, height, color, key) in zip(wgs, discs)
        if isinstance(part, Polygon) and not part.is_empty
    ]


def street_tree_positions(
    roads_wgs: gpd.GeoDataFrame | None, site_wgs: gpd.GeoDataFrame, nobuild_wgs: gpd.GeoDataFrame | None, utm
) -> list[tuple[float, float, int]]:
    """Tree rows on both sides of the arterials: ``(lon, lat, colour_index)``, one tree every 14 m.

    Trees stand 7.5 m from the road centre-line, only inside the site and clear of no-build zones, and are dropped
    within 6 m of any road centre-line so that junctions stay open. Roads with no ``road_class`` count as arterials;
    when there are no arterials the secondary roads are planted instead. The total is capped at 2,500.
    """
    if roads_wgs is None or len(roads_wgs) == 0:
        return []
    roads_m = roads_wgs.to_crs(utm)
    if "road_class" in roads_m.columns and (roads_m["road_class"] == "arterial").any():
        avenues = roads_m[roads_m["road_class"] == "arterial"]
    else:
        avenues = roads_m
    site_m = unary_union(list(site_wgs.to_crs(utm).geometry))
    water = unary_union(list(nobuild_wgs.to_crs(utm).geometry)) if _nonempty(nobuild_wgs) else None
    all_roads = unary_union(list(roads_m.geometry))
    total = float(avenues.length.sum())
    spacing = max(STREET_TREE_SPACING_M, 2.0 * total / MAX_STREET_TREES * 1.02)
    pts = []
    for line in avenues.geometry:
        for part in _lines(line):
            if part is None or part.is_empty or part.length < spacing:
                continue
            d = spacing / 2
            while d < part.length:
                a, b = part.interpolate(max(0.0, d - 0.5)), part.interpolate(min(part.length, d + 0.5))
                dx, dy = b.x - a.x, b.y - a.y
                n = math.hypot(dx, dy)
                if n > 0:
                    c = part.interpolate(d)
                    nx, ny = -dy / n, dx / n  # left-hand normal
                    for side in (1, -1):
                        pts.append((c.x + side * nx * STREET_TREE_OFFSET_M, c.y + side * ny * STREET_TREE_OFFSET_M))
                d += spacing
    if not pts:
        return []
    arr = np.array(pts)
    keep = shapely.contains_xy(site_m, arr[:, 0], arr[:, 1])
    points = shapely.points(arr[:, 0], arr[:, 1])
    keep &= ~shapely.dwithin(points, all_roads, STREET_TREE_ROAD_CLEAR_M)
    if water is not None:
        keep &= ~shapely.dwithin(points, water, 2.0)
    arr = arr[keep]
    if len(arr) == 0:
        return []
    arr = arr[: MAX_STREET_TREES]
    lon, lat = Transformer.from_crs(utm, 4326, always_xy=True).transform(arr[:, 0], arr[:, 1])
    return [(round(float(a), 6), round(float(b), 6), k % len(STREET_TREE_CANOPY_COLORS))
            for k, (a, b) in enumerate(zip(lon, lat))]


def water_sheen_records(nobuild_wgs: gpd.GeoDataFrame | None, utm) -> list[dict]:
    """A lighter reflective sheen inset 2.5 m inside every water polygon (the glossy look)."""
    if not _nonempty(nobuild_wgs):
        return []
    inner = nobuild_wgs.to_crs(utm).geometry.buffer(-WATER_SHEEN_INSET_M)
    wgs = gpd.GeoSeries(inner.values, crs=utm).to_crs(4326)
    recs = []
    for geom in wgs:
        if geom.is_empty:
            continue
        for part in geom.geoms if isinstance(geom, MultiPolygon) else [geom]:
            if isinstance(part, Polygon) and not part.is_empty:
                recs.append({"polygon": _rings(part), "elevation": WATER_SHEEN_ELEVATION_M, "tooltip": "Water surface"})
    return recs


def weather_layers(weather: WeatherOverlay | None) -> list[pdk.Layer]:
    """Deck layers for a season's weather overlay (flood ponding, heat zones or winter shadows)."""
    if weather is None:
        return []
    layers: list[pdk.Layer] = []
    colors = OVERLAY_COLORS
    if weather.season == "monsoon":
        flood = weather.layers.get("flood")
        if _nonempty(flood):
            layers.append(_polygon_layer(
                "flood-ponding",
                _polygon_records(flood, lambda r: {
                    "elevation": 0.35,
                    "fill_color": colors["flood_deep"] if float(r["depth_cm"]) >= 20 else colors["flood"],
                    "tooltip": f"Flood ponding, about {float(r['depth_cm']):.0f} cm (conceptual, rank {int(r['rank'])})",
                }),
                filled=True, stroked=False, extruded=True, wireframe=False, pickable=True,
                get_elevation="elevation", get_fill_color="fill_color", material=False,
            ))
    elif weather.season == "summer":
        heat = weather.layers.get("heat")
        if _nonempty(heat):
            palette = {"hot": colors["heat_hot"], "warm": colors["heat_warm"], "cool": colors["heat_cool"]}
            names = {"hot": "Hot asphalt zone", "warm": "Warm zone", "cool": "Cool green microclimate"}
            layers.append(_polygon_layer(
                "heat-overlay",
                _polygon_records(heat, lambda r: {
                    "elevation": 0.3, "fill_color": palette[r["zone"]],
                    "tooltip": f"{names[r['zone']]}: heat index {float(r['heat_index']):.0f}, "
                               f"asphalt {float(r['asphalt_pct']):.0f}%, green {float(r['green_pct']):.0f}%",
                }),
                filled=True, stroked=False, extruded=True, wireframe=False, pickable=True,
                get_elevation="elevation", get_fill_color="fill_color", material=False,
            ))
    elif weather.season == "winter":
        shadows, canyons, vectors = (weather.layers.get(k) for k in ("shadows", "canyons", "vectors"))
        if _nonempty(shadows):
            layers.append(_polygon_layer(
                "winter-shadows",
                _polygon_records(shadows, lambda r: {
                    "elevation": SHADOW_ELEVATION_M,
                    "tooltip": f"Shadow of a {float(r['height_m']):.0f} m building, {float(r['shadow_len_m']):.0f} m long",
                }),
                filled=True, stroked=False, extruded=True, wireframe=False, pickable=True,
                get_elevation="elevation", get_fill_color=colors["shadow"], material=False,
            ))
        if _nonempty(canyons):
            layers.append(pdk.Layer(
                "PathLayer",
                data=[{"path": [[round(x, 6), round(y, 6), SHADOW_ELEVATION_M + 0.1] for x, y, *_ in line.coords],
                       "tooltip": f"Shaded street canyon, {float(r.shade_pct):.0f}% of the street in shadow"}
                      for r, line in zip(canyons.itertuples(), canyons.geometry)],
                id="shaded-canyons", get_path="path", get_width=4.0, width_units=_LITERAL("meters"),
                width_min_pixels=2, get_color=colors["canyon"], cap_rounded=True, joint_rounded=True, pickable=True,
            ))
        if _nonempty(vectors):
            recs = []
            for r, line in zip(vectors.itertuples(), vectors.geometry):
                (x0, y0), (x1, y1) = line.coords[0][:2], line.coords[-1][:2]
                recs.append({"path": [[round(x0, 6), round(y0, 6), round(float(r.height_m), 2)],
                                      [round(x1, 6), round(y1, 6), 0.4]],
                             "tooltip": f"Sun ray over a {float(r.height_m):.0f} m roof: shadow reaches {float(r.shadow_len_m):.0f} m"})
            layers.append(pdk.Layer(
                "PathLayer", data=recs, id="shadow-vectors", get_path="path", get_width=2, width_units=_LITERAL("pixels"),
                width_min_pixels=1, get_color=colors["sun_vector"], pickable=True,
            ))
    return layers


def cast_shadow_layer(buildings, site, season: str, theme: str = DEFAULT_THEME) -> pdk.Layer | None:
    """Painted sun shadows of every building for ``season`` (``None`` in the diffused monsoon light).

    The shadow of a building is the hull of its footprint and the footprint moved away from the sun by
    ``height / tan(sun altitude)`` (``core.climate.winter_shadows`` with that season's sun), drawn as a flat translucent
    slab above the park turf. Unlike deck.gl's own shadow pass this works in every renderer, ``st.pydeck_chart`` included.
    """
    if season == "monsoon" or buildings is None or len(buildings) == 0:
        return None
    latitude = float(unary_union(list(site.geometry)).centroid.y)
    shadows = winter_shadows(site, None, buildings, sun=sun_position(season, latitude)).shadows
    if not _nonempty(shadows):
        return None
    colour = SHADOW_COLORS[normalize_theme(theme)]
    return _polygon_layer(
        "building-shadows",
        _polygon_records(shadows, lambda r: {"elevation": SHADOW_ELEVATION_M,
                                              "tooltip": f"Shadow of a {float(r['height_m']):.0f} m building"}),
        filled=True, stroked=False, extruded=True, wireframe=False, pickable=False,
        get_elevation="elevation", get_fill_color=colour, material=False,
    )


def _polygon_layer(layer_id, data, **kwargs) -> pdk.Layer:
    return pdk.Layer(
        "PolygonLayer", data=data, id=layer_id, get_polygon="polygon", pickable=bool(kwargs.pop("pickable", False)),
        **kwargs,
    )


def create_3d_deck(
    site_gdf: gpd.GeoDataFrame,
    nobuild_gdf: gpd.GeoDataFrame | None,
    roads_gdf: gpd.GeoDataFrame | None,
    parcels_gdf: gpd.GeoDataFrame | None,
    buildings_gdf: gpd.GeoDataFrame | None,
    camera_preset: str = "oblique",
    align_street_view: bool = True,
    season: str = "all",
    auto_nobuild_gdf: gpd.GeoDataFrame | None = None,
    amenities_gdf: gpd.GeoDataFrame | None = None,
    weather: WeatherOverlay | None = None,
    effects: bool = False,
    show_weather: bool = True,
    theme: str = DEFAULT_THEME,
) -> pdk.Deck:
    """Build the interactive 3D deck (EPSG:4326 inputs; missing layers are skipped).

    Buildings are extruded to ``floors * FLOOR_HEIGHT_M`` m and coloured by land use; parks
    are raised turf with illustrative tree canopies; roads carry centre-line dashes. The
    map supports mouse drag, rotate and zoom in every preset. ``season``
    (``"monsoon"``, ``"summer"``, ``"winter"``; ``"all"`` for none) lays a subtle
    translucent tint over the basemap: cool slate, warm daylight or pale cool light, grades the building colours and
    sets the building material to the season's lighting (``SEASON_LIGHTING``).

    With a season selected the deck also carries that season's live weather overlay: flood ponding on the lowest-lying
    parcels (monsoon), hot asphalt zones against cool park microclimates (summer) or low-angle shadows, shaded street
    canyons and sun rays (winter). Pass a precomputed ``weather`` (``core.climate.weather_overlay``) to reuse it for a
    2D map, or ``show_weather=False`` to leave it out.

    ``theme`` is ``"maquette"`` (the default: light basemap, limestone / terracotta homes, slate-glass offices, white and
    crimson hospitals, emerald parks) or ``"blueprint"`` (dark basemap, cool blue line-work); labels also work.
    Buildings of four floors or more are drawn as architectural massing: a podium base up to 6.4 m, a stepped-back
    upper tower and a roof cap.

    ``effects=True`` attaches the deck.gl ``LightingEffect`` (ambient light plus a directional sun with shadows, see
    ``lighting_effect``). Leave it off for ``st.pydeck_chart``, whose bundled deck.gl cannot build that effect; use it
    with ``deck.to_html()`` or any other full pydeck renderer.
    """
    _check_season(season)
    palette = THEMES[normalize_theme(theme)]
    view_state = view_state_for(site_gdf, roads_gdf, camera_preset, align_street_view)
    site = _wgs84(site_gdf)
    nobuild = _wgs84(nobuild_gdf)
    auto_nobuild = _wgs84(auto_nobuild_gdf)
    roads = _wgs84(roads_gdf)
    parcels = _wgs84(parcels_gdf)
    buildings = _wgs84(buildings_gdf)

    layers: list[pdk.Layer] = []
    utm = estimate_utm_crs(site)
    centre = unary_union(list(site.geometry)).centroid
    latitude, longitude = float(centre.y), float(centre.x)
    lighting = lighting_for(season, latitude)
    grade = lighting["grade"]
    if weather is None and show_weather and season in SEASONS and parcels is not None:
        weather = weather_overlay(season, site, nobuild, roads, parcels, buildings)
    if not show_weather or season not in SEASONS:
        weather = None
    parks_gdf = None
    amenities = _wgs84(amenities_gdf if amenities_gdf is not None else generate_park_amenities(parcels))

    if season in SEASON_TINTS:
        minx, miny, maxx, maxy = site.total_bounds
        pad = 0.5  # degrees: far beyond the visible area, so the whole basemap is tinted
        ring = [[minx - pad, miny - pad], [maxx + pad, miny - pad], [maxx + pad, maxy + pad],
                [minx - pad, maxy + pad], [minx - pad, miny - pad]]
        layers.append(
            _polygon_layer(
                "season-tint", [{"polygon": [ring]}],
                filled=True, stroked=False, extruded=False,
                get_fill_color=SEASON_TINTS[season], parameters=_FLAT,
            )
        )

    if effects:
        # deck.gl's shadow pass darkens the whole scene when large flat sheets lie under it, so with the lighting
        # effect the site is an outline only and the ground tint is left out (parks, roads and water carry the colour).
        layers.append(
            pdk.Layer(
                "PathLayer", data=_outline_records(site, 0.1, "Site boundary"), id="site-boundary", get_path="path",
                get_width=3, width_units=_LITERAL("pixels"), width_min_pixels=3, get_color=palette["site_line"],
                cap_rounded=True, joint_rounded=True, pickable=False, shadow_enabled=False,
            )
        )
    else:
        layers.append(
            _polygon_layer(
                "site-boundary",
                _polygon_records(site, lambda r: {"tooltip": "Site boundary"}),
                filled=True, stroked=True, extruded=False,
                get_fill_color=palette["site_fill"], get_line_color=palette["site_line"],
                line_width_min_pixels=3, parameters=_FLAT,
            )
        )

    if parcels is not None:
        parks_gdf = parcels[parcels["land_use"] == "park"]
        ground = parcels[parcels["land_use"].isin(palette["ground"])]
        if not effects:
            layers.append(
                _polygon_layer(
                    "parcels-ground",
                    _polygon_records(
                        ground,
                        lambda r: {
                            "tooltip": f"{str(r['land_use']).capitalize()} parcel, {float(r['area_m2']):,.0f} m²",
                            "fill_color": palette["ground"][r["land_use"]],
                        },
                    ),
                    filled=True, stroked=False, extruded=False, pickable=True,
                    get_fill_color="fill_color", parameters=_FLAT,
                )
            )
        layers.append(
            _polygon_layer(
                "parks",
                _polygon_records(
                    parks_gdf,
                    lambda r: {
                        "elevation": PARK_ELEVATION_M,
                        "tooltip": f"Park / open space, {float(r['area_m2']):,.0f} m²",
                    },
                ),
                filled=True, stroked=False, extruded=True, wireframe=False, pickable=True,
                get_elevation="elevation", get_fill_color=palette["park"], material=False,
            )
        )

    if amenities is not None:
        paths = amenities[amenities["zone"] == "path"]
        gyms = amenities[amenities["zone"] == "gym_court"]
        if len(paths):
            layers.append(
                pdk.Layer(
                    "PathLayer",
                    data=[
                        {"path": [[round(x, 6), round(y, 6), PATH_ELEVATION_M] for x, y in line.coords],
                         "tooltip": "Walking path"}
                        for line in paths.geometry
                    ],
                    id="park-paths", get_path="path", get_width=PATH_WIDTH_M, width_units=_LITERAL("meters"),
                    width_min_pixels=1, get_color=PATH_COLOR, cap_rounded=True, joint_rounded=True, pickable=True,
                )
            )
        if len(gyms):
            layers.append(
                _polygon_layer(
                    "park-gym",
                    _polygon_records(
                        gyms,
                        lambda r: {"elevation": GYM_ELEVATION_M,
                                   "tooltip": f"Open-Air Gym & Sports Court, {float(r['area_m2']):,.0f} m²"},
                    ),
                    filled=True, stroked=False, extruded=True, wireframe=False, pickable=True,
                    get_elevation="elevation", get_fill_color=GYM_COLOR, material=False,
                )
            )
            layers.append(
                pdk.Layer(
                    "PathLayer", data=_outline_records(gyms, GYM_ELEVATION_M + 0.05, "Open-Air Gym & Sports Court"),
                    id="park-gym-lines", get_path="path", get_width=0.25, width_units=_LITERAL("meters"),
                    width_min_pixels=1, get_color=GYM_LINE_COLOR, pickable=False,
                )
            )

    if amenities is not None and "zone" in amenities.columns and (amenities["zone"] == "bioswale").any():
        layers.append(
            _polygon_layer(
                "bioswales",
                _polygon_records(
                    amenities[amenities["zone"] == "bioswale"],
                    lambda r: {"elevation": BIOSWALE_ELEVATION_M,
                               "tooltip": f"Bioswale park corridor, {float(r['area_m2']):,.0f} m²"},
                ),
                filled=True, stroked=False, extruded=True, wireframe=False, pickable=True,
                get_elevation="elevation", get_fill_color=BIOSWALE_COLOR, material=False,
            )
        )

    if nobuild is not None:
        layers.append(
            _polygon_layer(
                "no-build",
                _polygon_records(
                    nobuild, lambda r: {"elevation": NOBUILD_ELEVATION_M, "tooltip": "No-build zone (protected)"}
                ),
                filled=True, stroked=False, extruded=True, wireframe=False, pickable=True,
                get_elevation="elevation", get_fill_color=NOBUILD_FILL_COLOR, material=GLOSSY_WATER_MATERIAL,
            )
        )
        sheen = water_sheen_records(nobuild, utm)
        if sheen:  # a lighter reflective film: glossy, translucent water
            layers.append(
                _polygon_layer(
                    "water-sheen", sheen, filled=True, stroked=False, extruded=True, wireframe=False,
                    get_elevation="elevation", get_fill_color=WATER_SHEEN_COLOR, material=GLOSSY_WATER_MATERIAL,
                )
            )
        layers.append(
            pdk.Layer(
                "PathLayer", data=_outline_records(nobuild, NOBUILD_BORDER_ELEVATION_M, "No-build zone (protected)"),
                id="no-build-border", get_path="path", get_width=3, width_units=_LITERAL("pixels"), width_min_pixels=2,
                get_color=NOBUILD_LINE_COLOR, cap_rounded=True, joint_rounded=True, pickable=False,
            )
        )

    if auto_nobuild is not None:  # existing highways / rivers from OSM, amber to stand apart from manual zones
        layers.append(
            _polygon_layer(
                "no-build-auto",
                _polygon_records(
                    auto_nobuild,
                    lambda r: {
                        "elevation": NOBUILD_ELEVATION_M + 0.05,
                        "tooltip": f"{_plain(r['name']) if 'name' in r.index else 'Existing infrastructure'} (OSM, protected)",
                    },
                ),
                filled=True, stroked=False, extruded=True, wireframe=False, pickable=True,
                get_elevation="elevation", get_fill_color=AUTO_NOBUILD_FILL_COLOR, material=False,
            )
        )
        layers.append(
            pdk.Layer(
                "PathLayer",
                data=_outline_records(auto_nobuild, NOBUILD_BORDER_ELEVATION_M, "Existing infrastructure (OSM, protected)"),
                id="no-build-auto-border", get_path="path", get_width=2, width_units=_LITERAL("pixels"),
                width_min_pixels=2, get_color=AUTO_NOBUILD_LINE_COLOR, cap_rounded=True, joint_rounded=True,
                pickable=False,
            )
        )

    if roads is not None:
        layers.append(
            pdk.Layer(
                "PathLayer", data=_path_records(roads), id="roads", get_path="path",
                get_width="width", width_units=_LITERAL("meters"), width_min_pixels=2,
                get_color=palette["road"], cap_rounded=True, joint_rounded=True,
                pickable=True,
            )
        )
        dashes = _dash_records(roads, utm)
        if dashes:
            layers.append(
                pdk.Layer(
                    "PathLayer", data=dashes, id="road-centerlines", get_path="path", get_width="width",
                    width_units=_LITERAL("meters"), width_min_pixels=1, get_color="color", pickable=False,
                )
            )

    layers.extend(weather_layers(weather))
    # Painted shadows in the default renderer (the lighting effect, when on, casts real ones; winter has its own).
    if not effects and not (weather is not None and weather.season == "winter"):
        shadow_layer = cast_shadow_layer(buildings, site, season, theme)
        if shadow_layer is not None:
            layers.append(shadow_layer)

    trees = []
    if parks_gdf is not None:
        planned = set(amenities["parcel_id"]) if amenities is not None else set()
        # Parks with micro-zones get hand-placed tree clusters instead of the random scatter.
        scatter = parks_gdf[~parks_gdf["parcel_id"].isin(planned)] if "parcel_id" in parks_gdf.columns else parks_gdf
        trees = tree_positions(scatter, utm) + cluster_tree_positions(amenities, utm)
    if trees:
        layers.append(
            pdk.Layer(
                "ColumnLayer", data=[{"position": [lo, la, PARK_ELEVATION_M], "height": TREE_TRUNK_TOP_M - PARK_ELEVATION_M}
                                     for lo, la, _ in trees],
                id="tree-trunks", get_position="position", get_elevation="height", get_fill_color=TREE_TRUNK_COLOR,
                radius=TREE_TRUNK_RADIUS_M, disk_resolution=6, extruded=True, pickable=False, material=False,
            )
        )
        for tier, (base_m, top_m, radius) in enumerate(TREE_TIERS):  # stacked crowns: wide, middle, narrow
            lift = 14 * tier  # upper tiers a little lighter, like new growth
            layers.append(
                pdk.Layer(
                    "ColumnLayer",
                    data=[{"position": [lo, la, base_m], "height": top_m - base_m, "top_m": top_m,
                           "color": [min(255, v + lift) for v in palette["canopy"][c][:3]] + [palette["canopy"][c][3]]}
                          for lo, la, c in trees],
                    id=TREE_TIER_IDS[tier], get_position="position", get_elevation="height", get_fill_color="color",
                    radius=radius, disk_resolution=7, extruded=True, pickable=False,
                    material={"ambient": 0.6, "diffuse": 0.6, "shininess": 8, "specularColor": [20, 40, 20]},
                )
            )

    street_trees = street_tree_positions(roads, site, nobuild, utm)
    if street_trees:
        layers.append(
            pdk.Layer(
                "ColumnLayer",
                data=[{"position": [lo, la, 0.0], "height": STREET_TREE_TRUNK_TOP_M, "tooltip": "Street tree"}
                      for lo, la, _ in street_trees],
                id="street-tree-trunks", get_position="position", get_elevation="height",
                get_fill_color=TREE_TRUNK_COLOR, radius=TREE_TRUNK_RADIUS_M, disk_resolution=6, extruded=True,
                pickable=False, material=False,
            )
        )
        layers.append(
            pdk.Layer(
                "ColumnLayer",
                data=[{"position": [lo, la, STREET_TREE_CANOPY_BASE_M],
                       "height": STREET_TREE_CANOPY_TOP_M - STREET_TREE_CANOPY_BASE_M,
                       "color": STREET_TREE_CANOPY_COLORS[c], "tooltip": "Street tree (avenue row)"}
                      for lo, la, c in street_trees],
                id="street-tree-canopies", get_position="position", get_elevation="height", get_fill_color="color",
                radius=STREET_TREE_CANOPY_RADIUS_M, disk_resolution=6, extruded=True, pickable=True,
                material={"ambient": 0.6, "diffuse": 0.6, "shininess": 8, "specularColor": [20, 40, 20]},
            )
        )

    podiums = podium_records(buildings, utm)
    if podiums:
        layers.append(
            _polygon_layer(
                "building-podiums", podiums, filled=True, stroked=False, extruded=True, wireframe=False, pickable=True,
                get_elevation="elevation", get_fill_color=PODIUM_COLOR, material=lighting["material"],
            )
        )
    bases, caps = massing_records(buildings, utm, palette, grade)
    if bases:
        layers.append(
            _polygon_layer(
                "building-bases", bases, filled=True, stroked=False, extruded=True, wireframe=False, pickable=True,
                get_elevation="elevation", get_fill_color="fill_color", material=lighting["material"],
            )
        )
    if caps:
        layers.append(
            _polygon_layer(
                "roof-caps", caps, filled=True, stroked=False, extruded=True, wireframe=False, pickable=True,
                get_elevation="elevation", get_fill_color="fill_color", material=lighting["material"],
            )
        )
    parapets, mechanicals = roof_detail_records(buildings, utm)
    if parapets:
        layers.append(
            _polygon_layer(
                "roof-parapets", parapets, filled=True, stroked=False, extruded=True, wireframe=False, pickable=True,
                get_elevation="elevation", get_fill_color=PARAPET_COLOR, material=lighting["material"],
            )
        )
    if mechanicals:
        layers.append(
            _polygon_layer(
                "roof-mechanical", mechanicals, filled=True, stroked=False, extruded=True, wireframe=False,
                pickable=True, get_elevation="elevation", get_fill_color=MECHANICAL_COLOR, material=lighting["material"],
            )
        )

    if buildings is not None and "facility_type" in buildings.columns:
        civic = buildings[buildings["land_use"] == "civic"]
        buildings = buildings[buildings["land_use"] != "civic"]
        civic_features = civic_roof_records(civic, utm)
        if civic_features:
            layers.append(
                _polygon_layer(
                    "civic-roof-details", civic_features, filled=True, stroked=False, extruded=True, wireframe=False,
                    pickable=True, get_elevation="elevation", get_fill_color="fill_color", material=lighting["material"],
                )
            )
        if len(civic):
            layers.append(
                _polygon_layer(
                    "civic-buildings",
                    _polygon_records(
                        civic,
                        lambda r: {
                            "facility_type": r["facility_type"],
                            "floors": int(r["floors"]),
                            "elevation": building_elevation(r["floors"]),
                            "fill_color": grade_color(palette["civic"][_civic_key(r["facility_type"])][0], grade),
                            "line_color": palette["civic"][_civic_key(r["facility_type"])][1],
                            "tooltip": f"{r['facility_name']}, {int(r['floors'])} floors "
                                       f"({building_elevation(r['floors']):.1f} m)",
                        },
                    ),
                    filled=True, stroked=False, extruded=True, wireframe=True, pickable=True,
                    get_elevation="elevation", get_fill_color="fill_color", get_line_color="line_color",
                    material=lighting["material"],
                )
            )

    if buildings is not None:
        buildings = with_tower_footprints(buildings, utm)  # the stepped-back tower stands on the podium base
        layers.append(
            _polygon_layer(
                "buildings",
                _polygon_records(
                    buildings,
                    lambda r: {
                        "land_use": r["land_use"],
                        "floors": int(r["floors"]),
                        "elevation": building_elevation(r["floors"]),
                        "fill_color": _fill_for(r, palette, grade),
                        "base_z": _base_height(r),
                        "tooltip": (
                            f"{str(r['land_use']).capitalize()} building, {int(r['floors'])} floors "
                            f"({building_elevation(r['floors']):.1f} m)"
                            + (f", on a {_base_height(r):.1f} m flood podium" if _base_height(r) > 0 else "")
                            + (", mixed-use tower" if int(r["floors"]) >= 8 and r["land_use"] != "civic" else "")
                            + (", stepped-back tower on a 2-storey podium base" if _has_massing(r) else "")
                        ),
                    },
                ),
                filled=True, stroked=False, extruded=True, wireframe=True, pickable=True,
                get_elevation="elevation", get_fill_color="fill_color",
                get_line_color=[40, 36, 34, 180], material=lighting["material"],
            )
        )

    return pdk.Deck(
        layers=layers,
        initial_view_state=view_state,
        map_style=palette["basemap"],
        map_provider="carto",
        tooltip={"text": "{tooltip}"},
        effects=[lighting_effect(season, latitude, longitude)] if effects else None,
    )


def deck_html(deck: pdk.Deck) -> str:
    """Standalone HTML for ``deck`` (pydeck's own renderer, which supports ``LightingEffect``; needs internet)."""
    return deck.to_html(as_string=True, notebook_display=False)
