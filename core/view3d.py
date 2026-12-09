"""Interactive 3D and street-level view of a scenario, built with pydeck.

Layers are drawn bottom to top: site boundary, ground tint for built parcels,
parks, no-build zones, roads, then extruded buildings. The flat layers disable
depth testing so they stack in draw order instead of flickering where they
share the ground plane.
"""

from __future__ import annotations

import math

import geopandas as gpd
import pydeck as pdk
from pyproj import Transformer
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union

from core.buildings import FLOOR_HEIGHT_M  # building elevation = floors * FLOOR_HEIGHT_M
from core.climate import SEASON_TINTS
from core.roads import estimate_utm_crs


CAMERA_PRESETS: dict[str, dict[str, float]] = {
    "birdseye": {"pitch": 0, "bearing": 0, "zoom": 14.5},
    "oblique": {"pitch": 55, "bearing": 30, "zoom": 15.2},
    "street_level": {"pitch": 80, "bearing": 45, "zoom": 17.5},
}

# RGBA colours
RESIDENTIAL_COLOR = [214, 124, 72, 255]  # warm amber / terracotta
COMMERCIAL_COLOR = [88, 80, 214, 255]  # royal blue / purple
PARK_COLOR = [16, 185, 129, 230]  # emerald green
ROAD_COLOR = [48, 52, 58, 255]  # dark charcoal
SITE_LINE_COLOR = [31, 78, 216, 255]
SITE_FILL_COLOR = [31, 78, 216, 22]
NOBUILD_FILL_COLOR = [37, 99, 235, 120]  # translucent blue (water)
NOBUILD_LINE_COLOR = [220, 38, 38, 255]  # red outline
GROUND_TINTS = {
    "residential": [244, 214, 178, 110],
    "commercial": [196, 188, 240, 110],
}
BUILDING_COLORS = {"residential": RESIDENTIAL_COLOR, "commercial": COMMERCIAL_COLOR}
ROAD_WIDTH_M = {"arterial": 12.0, "secondary": 8.0}  # matches the right-of-way widths
BUILDING_MATERIAL = {
    "ambient": 0.35,
    "diffuse": 0.7,
    "shininess": 40,
    "specularColor": [70, 70, 80],
}
_FLAT = {"depthTest": False}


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


def _path_records(roads: gpd.GeoDataFrame | None) -> list[dict]:
    records: list[dict] = []
    if roads is None:
        return records
    has_class = "road_class" in roads.columns
    for _, row in roads.iterrows():
        cls = row["road_class"] if has_class else "secondary"
        records.append(
            {
                "path": [[round(x, 6), round(y, 6)] for x, y, *_ in row.geometry.coords],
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
) -> pdk.Deck:
    """Build the interactive 3D deck (EPSG:4326 inputs; missing layers are skipped).

    Buildings are extruded to ``floors * FLOOR_HEIGHT_M`` m and coloured by land use. The
    map supports mouse drag, rotate and zoom in every preset. ``season``
    (``"monsoon"``, ``"summer"``, ``"winter"``; ``"all"`` for none) lays a subtle
    translucent tint over the basemap: cool slate, warm daylight or pale cool light.
    """
    if season != "all" and season not in SEASON_TINTS:
        raise ValueError(f"Unknown season {season!r}; choose 'all' or one of {tuple(SEASON_TINTS)}")
    view_state = view_state_for(site_gdf, roads_gdf, camera_preset, align_street_view)
    site = _wgs84(site_gdf)
    nobuild = _wgs84(nobuild_gdf)
    roads = _wgs84(roads_gdf)
    parcels = _wgs84(parcels_gdf)
    buildings = _wgs84(buildings_gdf)

    layers: list[pdk.Layer] = []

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
                    parcels[parcels["land_use"] == "park"],
                    lambda r: {"tooltip": f"Park / open space, {float(r['area_m2']):,.0f} m²"},
                ),
                filled=True, stroked=True, extruded=False, pickable=True,
                get_fill_color=PARK_COLOR, get_line_color=[6, 120, 85, 255],
                line_width_min_pixels=1, parameters=_FLAT,
            )
        )

    if nobuild is not None:
        layers.append(
            _polygon_layer(
                "no-build",
                _polygon_records(nobuild, lambda r: {"tooltip": "No-build zone (protected)"}),
                filled=True, stroked=True, extruded=False, pickable=True,
                get_fill_color=NOBUILD_FILL_COLOR, get_line_color=NOBUILD_LINE_COLOR,
                line_width_min_pixels=2, parameters=_FLAT,
            )
        )

    if roads is not None:
        layers.append(
            pdk.Layer(
                "PathLayer", data=_path_records(roads), id="roads", get_path="path",
                get_width="width", width_units="meters", width_min_pixels=2,
                get_color=ROAD_COLOR, cap_rounded=True, joint_rounded=True,
                pickable=True, parameters=_FLAT,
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
        map_style="light",
        tooltip={"text": "{tooltip}"},
    )
