"""Interactive 3D and street-level view of a scenario, built with pydeck.

Layers are drawn bottom to top: site boundary, ground tint for built parcels
(both flat, with depth testing off so they stack in draw order), then thin
raised layers that read clearly at street level: park turf (0.5 m), no-build
water (0.2 m) with a red hazard border, road surfaces (0.15 m) with centre-line
dashes (0.25 m), illustrative tree canopies (4.5 m) inside parks, and finally
the extruded buildings. The raised layers use depth testing so they never sink
into the ground plane. Trees are decoration only: they are not part of any
metric and are not a planting plan.
"""

from __future__ import annotations

import math

import geopandas as gpd
import numpy as np
import pydeck as pdk
import shapely
from pyproj import Transformer
from shapely.geometry import MultiLineString, MultiPolygon, Polygon
from shapely.ops import substring, unary_union

from core.buildings import FLOOR_HEIGHT_M  # building elevation = floors * FLOOR_HEIGHT_M
from core.climate import SEASON_TINTS
from core.parcels import AMENITY_MIN_PARK_M2, PATH_WIDTH_M, cluster_tree_points, generate_park_amenities
from core.roads import estimate_utm_crs


CAMERA_PRESETS: dict[str, dict[str, float]] = {
    "birdseye": {"pitch": 0, "bearing": 0, "zoom": 14.5},
    "oblique": {"pitch": 55, "bearing": 30, "zoom": 15.2},
    "street_level": {"pitch": 80, "bearing": 45, "zoom": 17.5},
}

# RGBA colours
RESIDENTIAL_COLOR = [214, 124, 72, 255]  # warm amber / terracotta
COMMERCIAL_COLOR = [88, 80, 214, 255]  # royal blue / purple
PARK_COLOR = [46, 184, 92, 235]  # vibrant emerald turf
PARK_EDGE_COLOR = [6, 120, 85, 255]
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
    "residential": [244, 214, 178, 110],
    "commercial": [196, 188, 240, 110],
    "civic": [203, 213, 225, 130],
}
# Civic buildings: (fill, edge) per facility type. Hospital crimson/white, police navy/gold, school teal.
CIVIC_COLORS = {
    "hospital": ([200, 16, 46, 255], [255, 255, 255, 255]),
    "police": ([20, 40, 110, 255], [212, 175, 55, 255]),
    "school": ([13, 148, 136, 255], [204, 251, 241, 255]),
    "transit": ([124, 58, 237, 255], [255, 255, 255, 255]),  # user-placed transit hub: violet / white
    "utility": ([100, 116, 139, 255], [250, 204, 21, 255]),  # utility yard / STP: slate / yellow
}
GYM_COLOR = [37, 99, 168, 255]  # court-blue pad
GYM_LINE_COLOR = [255, 255, 255, 255]  # white court markings
PATH_COLOR = [214, 190, 150, 255]  # packed-gravel walking paths
BUILDING_COLORS = {"residential": RESIDENTIAL_COLOR, "commercial": COMMERCIAL_COLOR}
ROAD_WIDTH_M = {"arterial": 12.0, "secondary": 8.0}  # matches the right-of-way widths
BUILDING_MATERIAL = {
    "ambient": 0.35,
    "diffuse": 0.7,
    "shininess": 40,
    "specularColor": [70, 70, 80],
}
_FLAT = {"depthTest": False}
_LITERAL = pdk.types.String  # pydeck would otherwise send plain strings as expressions ("@@=meters")

# Heights above the ground plane, in metres
PARK_ELEVATION_M = 0.5  # turf slab
GYM_ELEVATION_M = 0.8  # open-air gym & court pad
PATH_ELEVATION_M = 0.55  # walking paths, just above the turf
NOBUILD_ELEVATION_M = 0.2  # water surface
NOBUILD_BORDER_ELEVATION_M = 0.25
ROAD_ELEVATION_M = 0.15  # road surface
CENTERLINE_ELEVATION_M = 0.25  # dashes sit just above the road surface
TREE_CANOPY_TOP_M = 4.5  # top of every canopy
TREE_CANOPY_BASE_M = 1.5
TREE_TRUNK_TOP_M = 2.0
TREE_CANOPY_RADIUS_M = 2.4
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
    """One record per polygon part (MultiPolygons are split); ``make_props(row)`` adds fields."""
    records: list[dict] = []
    if gdf is None:
        return records
    for _, row in gdf.iterrows():
        geom = row.geometry
        parts = geom.geoms if isinstance(geom, MultiPolygon) else [geom]
        for part in parts:
            if isinstance(part, Polygon) and not part.is_empty:
                records.append({"polygon": _rings(part), **make_props(row)})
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
) -> pdk.Deck:
    """Build the interactive 3D deck (EPSG:4326 inputs; missing layers are skipped).

    Buildings are extruded to ``floors * FLOOR_HEIGHT_M`` m and coloured by land use; parks
    are raised turf with illustrative tree canopies; roads carry centre-line dashes. The
    map supports mouse drag, rotate and zoom in every preset. ``season``
    (``"monsoon"``, ``"summer"``, ``"winter"``; ``"all"`` for none) lays a subtle
    translucent tint over the basemap: cool slate, warm daylight or pale cool light.
    """
    if season != "all" and season not in SEASON_TINTS:
        raise ValueError(f"Unknown season {season!r}; choose 'all' or one of {tuple(SEASON_TINTS)}")
    view_state = view_state_for(site_gdf, roads_gdf, camera_preset, align_street_view)
    site = _wgs84(site_gdf)
    nobuild = _wgs84(nobuild_gdf)
    auto_nobuild = _wgs84(auto_nobuild_gdf)
    roads = _wgs84(roads_gdf)
    parcels = _wgs84(parcels_gdf)
    buildings = _wgs84(buildings_gdf)

    layers: list[pdk.Layer] = []
    utm = estimate_utm_crs(site)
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

    layers.append(
        _polygon_layer(
            "site-boundary",
            _polygon_records(site, lambda r: {"tooltip": "Site boundary"}),
            filled=True, stroked=True, extruded=False,
            get_fill_color=SITE_FILL_COLOR, get_line_color=SITE_LINE_COLOR,
            line_width_min_pixels=3, parameters=_FLAT,
        )
    )

    if parcels is not None:
        parks_gdf = parcels[parcels["land_use"] == "park"]
        ground = parcels[parcels["land_use"].isin(GROUND_TINTS)]
        layers.append(
            _polygon_layer(
                "parcels-ground",
                _polygon_records(
                    ground,
                    lambda r: {
                        "tooltip": f"{str(r['land_use']).capitalize()} parcel, {float(r['area_m2']):,.0f} m²",
                        "fill_color": GROUND_TINTS[r["land_use"]],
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
                get_elevation="elevation", get_fill_color=PARK_COLOR, material=False,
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

    if nobuild is not None:
        layers.append(
            _polygon_layer(
                "no-build",
                _polygon_records(
                    nobuild, lambda r: {"elevation": NOBUILD_ELEVATION_M, "tooltip": "No-build zone (protected)"}
                ),
                filled=True, stroked=False, extruded=True, wireframe=False, pickable=True,
                get_elevation="elevation", get_fill_color=NOBUILD_FILL_COLOR, material=False,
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
                        "tooltip": f"{r['name'] if 'name' in r.index else 'Existing infrastructure'} (OSM, protected)",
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
                get_color=ROAD_COLOR, cap_rounded=True, joint_rounded=True,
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
        layers.append(
            pdk.Layer(
                "ColumnLayer",
                data=[{"position": [lo, la, TREE_CANOPY_BASE_M], "height": TREE_CANOPY_TOP_M - TREE_CANOPY_BASE_M,
                       "top_m": TREE_CANOPY_TOP_M, "color": TREE_CANOPY_COLORS[c]} for lo, la, c in trees],
                id="tree-canopies", get_position="position", get_elevation="height", get_fill_color="color",
                radius=TREE_CANOPY_RADIUS_M, disk_resolution=6, extruded=True, pickable=False,
                material={"ambient": 0.6, "diffuse": 0.6, "shininess": 8, "specularColor": [20, 40, 20]},
            )
        )

    if buildings is not None and "facility_type" in buildings.columns:
        civic = buildings[buildings["land_use"] == "civic"]
        buildings = buildings[buildings["land_use"] != "civic"]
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
                            "fill_color": CIVIC_COLORS[r["facility_type"]][0],
                            "line_color": CIVIC_COLORS[r["facility_type"]][1],
                            "tooltip": f"{r['facility_name']}, {int(r['floors'])} floors "
                                       f"({building_elevation(r['floors']):.1f} m)",
                        },
                    ),
                    filled=True, stroked=False, extruded=True, wireframe=True, pickable=True,
                    get_elevation="elevation", get_fill_color="fill_color", get_line_color="line_color",
                    material=BUILDING_MATERIAL,
                )
            )

    if buildings is not None:
        layers.append(
            _polygon_layer(
                "buildings",
                _polygon_records(
                    buildings,
                    lambda r: {
                        "land_use": r["land_use"],
                        "floors": int(r["floors"]),
                        "elevation": building_elevation(r["floors"]),
                        "fill_color": BUILDING_COLORS.get(r["land_use"], RESIDENTIAL_COLOR),
                        "tooltip": (
                            f"{str(r['land_use']).capitalize()} building, {int(r['floors'])} floors "
                            f"({building_elevation(r['floors']):.1f} m)"
                        ),
                    },
                ),
                filled=True, stroked=False, extruded=True, wireframe=True, pickable=True,
                get_elevation="elevation", get_fill_color="fill_color",
                get_line_color=[40, 36, 34, 180], material=BUILDING_MATERIAL,
            )
        )

    return pdk.Deck(
        layers=layers,
        initial_view_state=view_state,
        map_style=BASEMAP_STYLE,
        map_provider="carto",
        tooltip={"text": "{tooltip}"},
    )
