"""Conceptual building footprints and population capacity estimates."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import geopandas as gpd
from shapely import Polygon
from shapely.affinity import scale
from shapely.geometry.base import BaseGeometry

from core.roads import estimate_utm_crs

CONCEPTUAL_DISCLAIMER = (
    "Conceptual estimate only. Capacity figures come from simplified massing and "
    "the assumptions listed here. They are not regulatory, zoning, or engineering "
    "figures and must not be used for approvals or design."
)
BUILDABLE_USES = ("residential", "commercial")
CIVIC_USE = "civic"
CIVIC_FLOORS = {"hospital": 5, "police": 2, "school": 3, "transit": 2, "utility": 1}  # storeys of each civic facility (not in the capacity estimate)
FLOOR_HEIGHT_M = 3.2  # storey height used for 3D extrusion and height-based heuristics


@dataclass(frozen=True)
class BuildingAssumptions:
    """Assumptions behind footprints and the population estimate."""

    setback_m: float = 5.0
    max_coverage: float = 0.5  # footprint area / parcel area
    residential_floors: int = 4
    commercial_floors: int = 3
    efficiency: float = 0.8  # net habitable share of gross floor area
    net_area_per_household_m2: float = 75.0
    household_size: float = 4.0
    min_footprint_m2: float = 60.0

    def __post_init__(self) -> None:
        if self.setback_m < 0:
            raise ValueError("setback_m must be >= 0")
        if not 0 < self.max_coverage <= 1:
            raise ValueError("max_coverage must be in (0, 1]")
        if self.residential_floors < 1 or self.commercial_floors < 1:
            raise ValueError("floors must be >= 1")
        if not 0 < self.efficiency <= 1:
            raise ValueError("efficiency must be in (0, 1]")
        if self.net_area_per_household_m2 <= 0 or self.household_size <= 0:
            raise ValueError("household area and size must be positive")

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class CapacityEstimate:
    population: int
    households: int
    residential_floor_area_m2: float
    commercial_floor_area_m2: float
    assumptions_dict: dict[str, float]
    disclaimer: str = CONCEPTUAL_DISCLAIMER


def _largest(geom: BaseGeometry) -> Polygon | None:
    polys = [geom] if isinstance(geom, Polygon) else list(getattr(geom, "geoms", []))
    polys = [p for p in polys if isinstance(p, Polygon) and not p.is_empty]
    return max(polys, key=lambda p: p.area) if polys else None


def _is_locked(value) -> bool:
    """True for a real True/1 (NaN and None, as found in re-imported files, are not locked)."""
    return value is True or (value == 1 and value == value)


def _footprint(parcel: Polygon, a: BuildingAssumptions) -> Polygon | None:
    inset = _largest(parcel.buffer(-a.setback_m, join_style="mitre"))
    if inset is None or inset.area < a.min_footprint_m2:
        return None
    fp = _largest(inset.minimum_rotated_rectangle.intersection(inset))
    if fp is None:
        return None
    cap = a.max_coverage * parcel.area
    if fp.area > cap:
        k = math.sqrt(cap / fp.area)
        fp = _largest(scale(fp, k, k, origin="centroid").intersection(inset))
    if fp is None or fp.area < a.min_footprint_m2:
        return None
    return fp


def generate_buildings(
    parcels_gdf: gpd.GeoDataFrame,
    assumptions: BuildingAssumptions | None = None,
    floors_by_parcel: dict[int, int] | None = None,
    podium_by_parcel: dict[int, float] | None = None,
) -> gpd.GeoDataFrame:
    """One setback rectangle per residential, commercial or civic parcel (EPSG:4326).

    Civic buildings carry ``facility_type`` (``hospital``, ``police``, ``school``, ``transit``, ``utility``) and
    ``facility_name``; they are left out of the population capacity.

    ``floors_by_parcel`` overrides the storey count of residential / commercial parcels (masterplan archetypes use
    it; locked pins and civic buildings keep their own). ``podium_by_parcel`` raises a building on a base of that many
    metres; it is stored in ``podium_m`` and does not add floor area.
    """
    a = assumptions or BuildingAssumptions()
    cols = ["building_id", "parcel_id", "land_use", "facility_type", "facility_name", "floors",
            "footprint_area_m2", "floor_area_m2", "locked", "podium_m"]
    if len(parcels_gdf) == 0:
        return gpd.GeoDataFrame({c: [] for c in cols}, geometry=[], crs=4326)
    utm = estimate_utm_crs(parcels_gdf)
    parcels_m = parcels_gdf.to_crs(utm).sort_values("parcel_id")
    floors_for = {"residential": a.residential_floors, "commercial": a.commercial_floors}
    rows, geoms = [], []
    for _, p in parcels_m.iterrows():
        civic = p["land_use"] == CIVIC_USE
        if p["land_use"] not in BUILDABLE_USES and not civic:
            continue
        locked = _is_locked(p.get("locked"))
        ftype = p.get("facility_type") if civic else None
        if locked:  # a user-placed structure: the footprint is the building, with its own floor count
            fp = _largest(p.geometry)
            floors = int(p.get("pin_floors") or 0)
            if fp is None or floors < 1:
                continue
        else:
            fp = _footprint(p.geometry, a)
            if fp is None:
                continue
            if civic and ftype not in CIVIC_FLOORS:
                continue
            floors = CIVIC_FLOORS[ftype] if civic else floors_for[p["land_use"]]
            if not civic and floors_by_parcel and int(p["parcel_id"]) in floors_by_parcel:
                floors = max(1, int(floors_by_parcel[int(p["parcel_id"])]))
        area = fp.area
        rows.append(
            {
                "building_id": len(rows),
                "parcel_id": int(p["parcel_id"]),
                "land_use": p["land_use"],
                "facility_type": ftype,
                "facility_name": p.get("facility_name") if civic else None,
                "floors": floors,
                "footprint_area_m2": round(area, 3),
                "floor_area_m2": round(area * floors, 3),
                "locked": locked,
                "podium_m": float((podium_by_parcel or {}).get(int(p["parcel_id"]), 0.0)) if not (civic or locked) else 0.0,
            }
        )
        geoms.append(fp)
    return gpd.GeoDataFrame(rows, columns=cols, geometry=geoms, crs=utm).to_crs(4326)


def estimate_capacity(
    buildings: gpd.GeoDataFrame, assumptions: BuildingAssumptions | None = None
) -> CapacityEstimate:
    """Conceptual population capacity from residential floor area."""
    a = assumptions or BuildingAssumptions()
    if len(buildings):
        res = float(buildings.loc[buildings["land_use"] == "residential", "floor_area_m2"].sum())
        com = float(buildings.loc[buildings["land_use"] == "commercial", "floor_area_m2"].sum())
    else:
        res = com = 0.0
    households = res * a.efficiency / a.net_area_per_household_m2
    return CapacityEstimate(
        population=int(round(households * a.household_size)),
        households=int(round(households)),
        residential_floor_area_m2=round(res, 1),
        commercial_floor_area_m2=round(com, 1),
        assumptions_dict=a.as_dict(),
    )
