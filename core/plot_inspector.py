"""Plain-English indicators and the "Selected Plot Card" behind the Plot & Parcel Inspector.

Everything here turns engineering numbers into a value, a short plain meaning and a status badge
(Good / Moderate / High Risk). The thresholds are conceptual rules of thumb, not planning standards.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import geopandas as gpd
import numpy as np
from shapely.geometry import Point

from core.buildings import FLOOR_HEIGHT_M, BuildingAssumptions

STATUS_LABELS = {"good": "Good", "moderate": "Moderate", "high": "High Risk"}
STATUS_COLORS = {  # (text, background)
    "good": ("#166534", "#dcfce7"),
    "moderate": ("#92400e", "#fef3c7"),
    "high": ("#991b1b", "#fee2e2"),
}

# Building density (FSI = gross floor area / net site area): (upper bound, plain meaning); the last has no bound
DENSITY_BANDS = (
    (0.5, "Low-rise, spacious (villages and large plots)"),
    (1.0, "Low-rise neighborhood density"),
    (2.0, "Mid-rise neighborhood density"),
    (3.5, "Dense mid- to high-rise district"),
    (math.inf, "Very dense high-rise core"),
)
DENSITY_GOOD = (0.5, 2.5)  # a comfortable, well-used range
DENSITY_HIGH_RISK = 3.5  # above this: crowded
COVERAGE_GOOD_MAX, COVERAGE_MODERATE_MAX = 25.0, 40.0  # building footprint, % of net site area
IMPERVIOUS_GOOD_MAX, IMPERVIOUS_MODERATE_MAX = 50.0, 65.0  # paved + roofed, % of net site area (65 = the app's runoff alert)
M2_PER_JOB = 20.0  # net floor area per job, conceptual


@dataclass(frozen=True)
class Indicator:
    """One headline figure: a plain label, the value, what it means, a status badge and optionally a bar."""

    label: str
    value: str
    meaning: str
    status: str  # "good" | "moderate" | "high"
    status_label: str
    help: str
    bar: tuple[float, float] | None = None  # (built / paved %, open / permeable %) for a two-part bar


def density_indicator(fsi: float) -> Indicator:
    meaning = next(text for bound, text in DENSITY_BANDS if fsi < bound)
    if fsi > DENSITY_HIGH_RISK:
        status = "high"
    elif DENSITY_GOOD[0] <= fsi <= DENSITY_GOOD[1]:
        status = "good"
    else:
        status = "moderate"
    return Indicator(
        "Building Density (FSI)", f"{fsi:.2f}×", meaning, status, STATUS_LABELS[status],
        "Floor Space Index: the total floor area of all buildings divided by the buildable land. 1.0× means the "
        "floors add up to the same area as the land; 2.0× is twice that.",
    )


def open_ground_indicator(buildings: gpd.GeoDataFrame, net_area_m2: float) -> Indicator:
    """Open, breathable ground against the ground the buildings sit on (footprints over the net site area)."""
    footprint = float(buildings["footprint_area_m2"].sum()) if buildings is not None and len(buildings) else 0.0
    built = min(100.0, 100.0 * footprint / net_area_m2) if net_area_m2 > 0 else 0.0
    open_pct = 100.0 - built
    status = "good" if built <= COVERAGE_GOOD_MAX else "moderate" if built <= COVERAGE_MODERATE_MAX else "high"
    meaning = (f"{open_pct:.0f}% of the land stays open (parks, roads, yards and gaps between buildings)"
               if status != "high" else f"Crowded: buildings cover {built:.0f}% of the land")
    return Indicator(
        "Open Ground vs. Built Footprint", f"{open_pct:.0f}% open · {built:.0f}% built", meaning, status,
        STATUS_LABELS[status],
        "The share of the buildable land under building footprints (built) and the rest (open ground).",
        bar=(built, open_pct),
    )


def rain_absorption_indicator(impervious_ratio_pct: float) -> Indicator:
    """Share of the site that can soak up rain, from the impervious ratio (roads plus building footprints)."""
    permeable = max(0.0, 100.0 - impervious_ratio_pct)
    if impervious_ratio_pct <= IMPERVIOUS_GOOD_MAX:
        status, badge, meaning = "good", "Low Flood Risk", "Plenty of soil and green space to absorb rainwater"
    elif impervious_ratio_pct <= IMPERVIOUS_MODERATE_MAX:
        status, badge, meaning = "moderate", "Moderate Flood Risk", "Some rain will run off; add green space or permeable paving"
    else:
        status, badge, meaning = "high", "High Runoff Risk", "Too much hard surface: rain runs off and can pond in low areas"
    return Indicator(
        "Rainwater Absorption (Perviousness)", f"{permeable:.0f}% permeable", meaning, status, badge,
        "Share of the site that is not roads or roofs, so rain can soak into the ground. Conceptual: it ignores soil "
        "type and drainage.",
        bar=(impervious_ratio_pct, permeable),
    )


# ---- The selected plot ---------------------------------------------------------------------------------

ZONE_NAMES = {
    "residential": "Residential", "commercial": "Commercial", "park": "Park / open space",
    "civic": "Civic facility", "no_build": "No-Build (kept clear)",
}
FACILITY_NAMES = {"hospital": "Hospital", "police": "Police station", "school": "School",
                  "transit": "Transit hub", "utility": "Utility yard / STP"}


@dataclass(frozen=True)
class PlotCard:
    parcel_id: int
    area_m2: float
    zone: str  # plain zone name, with the facility for civic plots
    land_use: str
    allowed_floors: str
    residents: int
    jobs: int
    note: str


def find_parcel(parcels: gpd.GeoDataFrame | None, lon: float, lat: float):
    """The parcel row whose polygon contains the point (``None`` when the click fell on a road or outside the site)."""
    if parcels is None or len(parcels) == 0:
        return None
    pt = Point(lon, lat)
    hits = parcels[parcels.geometry.contains(pt)]
    return None if len(hits) == 0 else hits.iloc[0]


def nearest_pin(pins: list[dict], lon: float, lat: float, max_m: float = 30.0) -> int | None:
    """Index of the pin closest to the point and within ``max_m`` metres, else ``None``."""
    best, best_d = None, max_m
    k_lat = 111_320.0
    k_lon = k_lat * math.cos(math.radians(lat))
    for i, pin in enumerate(pins or []):
        d = math.hypot((pin["lon"] - lon) * k_lon, (pin["lat"] - lat) * k_lat)
        if d <= best_d:
            best, best_d = i, d
    return best


def plot_card(parcel, buildings: gpd.GeoDataFrame | None, assumptions: BuildingAssumptions | None = None) -> PlotCard:
    """Area, zone, floors, residents and jobs for one parcel row (residents and jobs are conceptual capacity)."""
    a = assumptions or BuildingAssumptions()
    use = str(parcel["land_use"])
    zone = ZONE_NAMES.get(use, use.capitalize())
    ftype = parcel.get("facility_type") if hasattr(parcel, "get") else None
    if use == "civic" and isinstance(ftype, str):
        zone = f"{FACILITY_NAMES.get(ftype, ftype.capitalize())} (civic)"
    mine = (buildings[buildings["parcel_id"] == parcel["parcel_id"]]
            if buildings is not None and len(buildings) else None)
    floors = int(mine["floors"].max()) if mine is not None and len(mine) else 0
    floor_area = float(mine["floor_area_m2"].sum()) if mine is not None and len(mine) else 0.0
    residents = int(round(floor_area * a.efficiency / a.net_area_per_household_m2 * a.household_size)) if use == "residential" else 0
    jobs = int(round(floor_area * a.efficiency / M2_PER_JOB)) if use in ("commercial", "civic") else 0
    note = ""
    if use == "park":
        allowed, note = "No buildings (open space)", "Parks above a minimum size also get a gym court and paths."
    elif use == "no_build":
        allowed, note = "None: kept clear", "Nothing is built here."
    elif floors:
        allowed = f"{floors} floor{'s' if floors != 1 else ''} ({floors * FLOOR_HEIGHT_M:.1f} m)"
    else:
        limit = a.residential_floors if use == "residential" else a.commercial_floors
        allowed, note = f"Up to {limit} floors", "This plot is too small to hold a building after setbacks."
    return PlotCard(int(parcel["parcel_id"]), float(parcel["area_m2"]), zone, use, allowed, residents, jobs, note)
