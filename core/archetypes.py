"""Masterplan archetypes: Balanced Grid, Transit-Oriented Development and Sponge-City.

An archetype changes three things on top of the normal road / parcel / building pipeline, all deterministic:

* ``balanced``: nothing (the standard layout).
* ``tod``: a transit hub anchors the plan. Residential and commercial parcels near the hub or on the main arterial
  become 8-12 floor mixed-use towers, and the height tapers down to 2-floor low-rise next to parks and water.
* ``sponge``: a widened riparian green buffer along water (parks, 40 m instead of the usual 20 m check), bioswale
  corridors that run through that buffer, and residential blocks raised on a one-storey flood podium.

Every figure is a conceptual planning heuristic, not an engineering design. Geometry is processed in the site's UTM
CRS; inputs and outputs are EPSG:4326 GeoDataFrames.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import geopandas as gpd
import numpy as np
import shapely
from shapely.geometry import LineString, Point
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from core.buildings import BuildingAssumptions, FLOOR_HEIGHT_M, _is_locked
from core.parcels import DEFAULT_HALF_WIDTHS_M, road_right_of_way
from core.roads import _as_wgs84, estimate_utm_crs

ARCHETYPES = ("balanced", "tod", "sponge")
ARCHETYPE_LABELS = {
    "balanced": "Balanced Grid",
    "tod": "Transit-Oriented Development (TOD)",
    "sponge": "Sponge-City (Flood-Resilient)",
}
ARCHETYPE_SUMMARIES = {
    "balanced": "The standard layout: your road grid, land-use shares and floor counts as set in the sidebar.",
    "tod": "A transit hub anchors the plan. 8-12 floor mixed-use towers stand near the hub and the main road and "
           "taper to 2-floor low-rise beside parks and water.",
    "sponge": "A 40 m green buffer along water, bioswale corridors through it, and residential blocks raised on a "
              "one-storey flood podium.",
}
_ARCHETYPE_ALIASES = {"balanced": "balanced", "balanced grid": "balanced", "transit-oriented development (tod)": "tod", "tod": "tod",
                      "sponge-city (flood-resilient)": "sponge", "sponge-city": "sponge", "sponge": "sponge"}

# TOD
TOD_RADIUS_M = 300.0  # walkable catchment of the transit hub
TOD_TOWER_MIN_FLOORS, TOD_TOWER_MAX_FLOORS = 8, 12
TOD_TOWER_MIN_T = 0.35  # catchment closeness (0 at the edge, 1 at the hub) from which a parcel gets a tower
TOD_ARTERIAL_T = 0.5  # parcels on the main arterial count as at least this close to the core
TOD_GREEN_RADIUS_M = 60.0  # "near parks and water" = how much of the 60 m around a parcel is park or water
TOD_GREEN_LOW = 0.10  # at or below this green share the height is not capped
TOD_GREEN_HIGH = 0.25  # at or above it the parcel is 2-floor low-rise; in between the cap falls evenly
TOD_LOWRISE_FLOORS = 2
TOD_HUB_MIN_AREA_M2 = 400.0
TOWER_FLOORS = TOD_TOWER_MIN_FLOORS  # what the app and metrics call a "tower"
# Sponge-City
SPONGE_RIPARIAN_M = 40.0  # parcels this close to water are kept green
PODIUM_M = FLOOR_HEIGHT_M  # one raised storey (flood-proof parking / plant level)
BIOSWALE_WIDTH_M = 4.0
BIOSWALE_OFFSET_M = SPONGE_RIPARIAN_M / 2.0  # the swale follows the middle of the riparian buffer
BIOSWALE_MIN_PARK_M2 = 1500.0  # fallback corridors (no water on site) in parks at least this big

_ABUT_TOL_M = 0.5


def normalize_archetype(value: str | None) -> str:
    """Accepts a code (``tod``), a label (``Balanced Grid``) or ``None`` (balanced); raises on anything else."""
    if value is None or value == "":
        return "balanced"
    key = _ARCHETYPE_ALIASES.get(str(value).strip().lower())
    if key is None:
        raise ValueError(f"Unknown archetype {value!r}; choose from {tuple(ARCHETYPE_LABELS.values())}")
    return key


@dataclass
class BuildingRules:
    """Per-parcel overrides handed to ``generate_buildings``."""

    floors: dict[int, int] = field(default_factory=dict)  # parcel_id -> storeys
    podium_m: dict[int, float] = field(default_factory=dict)  # parcel_id -> raised base height in metres


def _utm_inputs(site_gdf, nobuild_gdf, roads_gdf, parcels_gdf):
    site_wgs = _as_wgs84(site_gdf)
    utm = estimate_utm_crs(site_wgs)
    site_m = unary_union(list(site_wgs.to_crs(utm).geometry))
    nb = _as_wgs84(nobuild_gdf)
    water = unary_union(list(nb.to_crs(utm).geometry)) if nb is not None else None
    roads_m = roads_gdf.to_crs(utm) if roads_gdf is not None and len(roads_gdf) else None
    parcels_m = parcels_gdf.to_crs(utm)
    return utm, site_m, water, roads_m, parcels_m


def _arterial_row(roads_m) -> BaseGeometry | None:
    if roads_m is None or "road_class" not in roads_m.columns:
        return None
    art = roads_m[roads_m["road_class"] == "arterial"]
    return road_right_of_way(art, DEFAULT_HALF_WIDTHS_M) if len(art) else None


def ensure_transit_hub(parcels_gdf, roads_gdf, site_gdf, nobuild_gdf=None) -> gpd.GeoDataFrame:
    """TOD: make sure one transit hub exists, turning an arterial parcel nearest the site centre into one.

    A hub the user already placed (a ``transit`` pin) is kept as it is. Returns the parcels unchanged when no
    suitable parcel exists.
    """
    if parcels_gdf is None or len(parcels_gdf) == 0:
        return parcels_gdf
    if "facility_type" in parcels_gdf.columns and (parcels_gdf["facility_type"] == "transit").any():
        return parcels_gdf
    utm, site_m, _, roads_m, parcels_m = _utm_inputs(site_gdf, nobuild_gdf, roads_gdf, parcels_gdf)
    artrow = _arterial_row(roads_m)
    centre = site_m.centroid
    locked = parcels_m["locked"].fillna(False).astype(bool) if "locked" in parcels_m.columns else False
    ok = parcels_m[(parcels_m["land_use"].isin(["residential", "commercial"])) & (~locked)
                   & (parcels_m.geometry.area >= TOD_HUB_MIN_AREA_M2)]
    if len(ok) == 0:
        return parcels_gdf
    if artrow is not None:
        on_art = ok[ok.geometry.distance(artrow) <= _ABUT_TOL_M]
        ok = on_art if len(on_art) else ok
    pick = min(ok.itertuples(), key=lambda r: (round(r.geometry.centroid.distance(centre), 3), r.parcel_id))
    out = parcels_gdf.copy()
    mask = out["parcel_id"] == pick.parcel_id
    out.loc[mask, "land_use"] = "civic"
    out.loc[mask, "facility_type"] = "transit"
    out.loc[mask, "facility_name"] = "Transit hub (TOD core)"
    return out


def tod_floors(
    parcels_gdf, roads_gdf, site_gdf, nobuild_gdf, assumptions: BuildingAssumptions
) -> dict[int, int]:
    """Floors per residential / commercial parcel under TOD (locked pins and civic parcels are left alone).

    ``t`` measures how central a parcel is: 1 at a transit hub falling to 0 at 300 m, and at least 0.5 on the main
    arterial. From ``t = 0.35`` a parcel gets a tower of 8 to 12 floors; elsewhere it keeps the sidebar floor count.
    Near green space the height is then capped. A parcel's *green share* is the part of the 60 m around it that is
    park or water: up to 10% leaves the height alone, 25% or more forces 2-floor low-rise, and the cap falls evenly in
    between. Parcels beside the pond or a cluster of parks therefore step down, while a lone pocket park does not.
    """
    utm, site_m, water, roads_m, parcels_m = _utm_inputs(site_gdf, nobuild_gdf, roads_gdf, parcels_gdf)
    hubs = parcels_m[parcels_m["facility_type"] == "transit"] if "facility_type" in parcels_m.columns else parcels_m.iloc[0:0]
    hub_points = [g.centroid for g in hubs.geometry]
    artrow = _arterial_row(roads_m)
    green_parts = list(parcels_m.loc[parcels_m["land_use"] == "park"].geometry)
    if water is not None and not water.is_empty:
        green_parts += list(getattr(water, "geoms", [water]))
    green_tree = shapely.STRtree(green_parts) if green_parts else None
    locked = parcels_m["locked"].fillna(False).astype(bool) if "locked" in parcels_m.columns else None
    base = {"residential": assumptions.residential_floors, "commercial": assumptions.commercial_floors}
    out: dict[int, int] = {}
    for i, p in enumerate(parcels_m.itertuples()):
        if p.land_use not in base or (locked is not None and bool(locked.iloc[i])):
            continue
        geom = p.geometry
        t = 0.0
        if hub_points:
            t = max(0.0, 1.0 - min(geom.centroid.distance(h) for h in hub_points) / TOD_RADIUS_M)
        if artrow is not None and geom.distance(artrow) <= _ABUT_TOL_M:
            t = max(t, TOD_ARTERIAL_T)
        floors = float(base[p.land_use])
        if t >= TOD_TOWER_MIN_T:
            span = TOD_TOWER_MAX_FLOORS - TOD_TOWER_MIN_FLOORS
            floors = TOD_TOWER_MIN_FLOORS + round(span * (t - TOD_TOWER_MIN_T) / (1.0 - TOD_TOWER_MIN_T))
        if green_tree is not None:
            disc = geom.centroid.buffer(TOD_GREEN_RADIUS_M)
            share = sum(green_parts[k].intersection(disc).area for k in green_tree.query(disc, predicate="intersects"))
            pull = min(1.0, max(0.0, (share / disc.area - TOD_GREEN_LOW) / (TOD_GREEN_HIGH - TOD_GREEN_LOW)))
            cap = TOD_TOWER_MAX_FLOORS - (TOD_TOWER_MAX_FLOORS - TOD_LOWRISE_FLOORS) * pull
            floors = min(floors, round(cap))
        out[int(p.parcel_id)] = int(max(1, round(floors)))
    return out


def sponge_podiums(parcels_gdf) -> dict[int, float]:
    """Sponge-City: every procedural residential parcel sits on a one-storey raised podium."""
    out: dict[int, float] = {}
    for p in parcels_gdf.itertuples():
        if p.land_use == "residential" and not _is_locked(getattr(p, "locked", False)):
            out[int(p.parcel_id)] = PODIUM_M
    return out


def building_rules(archetype: str, parcels_gdf, roads_gdf, site_gdf, nobuild_gdf, assumptions) -> BuildingRules:
    key = normalize_archetype(archetype)
    if parcels_gdf is None or len(parcels_gdf) == 0:
        return BuildingRules()
    if key == "tod":
        return BuildingRules(floors=tod_floors(parcels_gdf, roads_gdf, site_gdf, nobuild_gdf, assumptions))
    if key == "sponge":
        return BuildingRules(podium_m=sponge_podiums(parcels_gdf))
    return BuildingRules()


def riparian_buffer_m(archetype: str) -> float:
    """Width of the green buffer kept along water for this archetype (0 = none beyond the standard rules)."""
    return SPONGE_RIPARIAN_M if normalize_archetype(archetype) == "sponge" else 0.0


def bioswale_corridors(parcels_gdf, site_gdf, nobuild_gdf) -> gpd.GeoDataFrame:
    """Bioswale park corridors for Sponge-City (EPSG:4326, ``zone`` = ``bioswale``).

    With water on the site the corridor follows a contour half-way through the riparian buffer, 4 m wide and
    clipped to the park parcels there. Without water, the long axis of each large park becomes the corridor.
    Columns: ``parcel_id`` (-1 for a corridor spanning parcels), ``zone``, ``area_m2``, ``tree_count``, ``geometry``.
    """
    cols = ["parcel_id", "zone", "area_m2", "tree_count"]
    empty = gpd.GeoDataFrame({c: [] for c in cols}, geometry=[], crs=4326)
    if parcels_gdf is None or len(parcels_gdf) == 0:
        return empty
    utm, site_m, water, _, parcels_m = _utm_inputs(site_gdf, nobuild_gdf, None, parcels_gdf)
    parks = parcels_m[parcels_m["land_use"] == "park"]
    if len(parks) == 0:
        return empty
    park_union = unary_union(list(parks.geometry))
    rows, geoms = [], []
    if water is not None and not water.is_empty:
        contour = water.buffer(BIOSWALE_OFFSET_M).boundary.intersection(site_m)
        swale = contour.buffer(BIOSWALE_WIDTH_M / 2.0, cap_style="flat").intersection(park_union)
        parts = [g for g in getattr(swale, "geoms", [swale]) if g.geom_type == "Polygon" and g.area > 10.0]
        for g in parts:
            rows.append({"parcel_id": -1, "zone": "bioswale", "area_m2": round(g.area, 3), "tree_count": 0})
            geoms.append(g)
    if not rows:
        for p in parks.sort_values("parcel_id").itertuples():
            if p.geometry.area < BIOSWALE_MIN_PARK_M2:
                continue
            rect = p.geometry.minimum_rotated_rectangle
            xs, ys = rect.exterior.coords.xy
            edges = [LineString([(xs[k], ys[k]), (xs[k + 1], ys[k + 1])]) for k in range(4)]
            long_edge = max(edges, key=lambda e: e.length)
            c = p.geometry.centroid
            ux, uy = (long_edge.coords[1][0] - long_edge.coords[0][0]) / long_edge.length, \
                     (long_edge.coords[1][1] - long_edge.coords[0][1]) / long_edge.length
            reach = long_edge.length
            axis = LineString([(c.x - ux * reach, c.y - uy * reach), (c.x + ux * reach, c.y + uy * reach)])
            swale = axis.buffer(BIOSWALE_WIDTH_M / 2.0, cap_style="flat").intersection(p.geometry.buffer(-1.0))
            for g in getattr(swale, "geoms", [swale]):
                if g.geom_type == "Polygon" and g.area > 10.0:
                    rows.append({"parcel_id": int(p.parcel_id), "zone": "bioswale", "area_m2": round(g.area, 3),
                                 "tree_count": 0})
                    geoms.append(g)
    if not rows:
        return empty
    return gpd.GeoDataFrame(rows, columns=cols, geometry=geoms, crs=utm).to_crs(4326)


def riparian_park_share(parcels_gdf, site_gdf, nobuild_gdf, band_m: float) -> float:
    """Park area within ``band_m`` of water as a share of all parcel area (0 without water or a band)."""
    if band_m <= 0 or parcels_gdf is None or len(parcels_gdf) == 0 or nobuild_gdf is None or len(nobuild_gdf) == 0:
        return 0.0
    utm, _, water, _, parcels_m = _utm_inputs(site_gdf, nobuild_gdf, None, parcels_gdf)
    if water is None or water.is_empty:
        return 0.0
    total = float(parcels_m.geometry.area.sum())
    park = parcels_m[parcels_m["land_use"] == "park"]
    near = park[park.geometry.distance(water) <= band_m]
    return float(near.geometry.area.sum()) / total if total > 0 else 0.0
