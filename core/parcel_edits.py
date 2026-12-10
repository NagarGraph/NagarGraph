"""One-click plot conversions: change what a single generated parcel is used for.

A conversion is ``{"lon": ..., "lat": ..., "to": <name from CONVERT_OPTIONS>}``. The point is the spot that was clicked;
it is matched to the parcel that contains it, so a conversion follows the plot when other settings change the layout
(it is dropped, with a note, when no parcel contains the point any more). Locked parcels (placed pins) are not changed.
"""

from __future__ import annotations

import geopandas as gpd
from shapely.geometry import Point

CONVERT_OPTIONS = ("Residential", "Commercial", "Park + Gym", "Hospital", "Police Station", "School", "No-Build")
# option -> (land_use, facility_type, facility_name)
_TARGETS = {
    "Residential": ("residential", None, None),
    "Commercial": ("commercial", None, None),
    "Park + Gym": ("park", None, None),
    "Hospital": ("civic", "hospital", "Hospital / Health Center (converted plot)"),
    "Police Station": ("civic", "police", "Police / Emergency Station (converted plot)"),
    "School": ("civic", "school", "Public School (converted plot)"),
    "No-Build": ("no_build", None, None),
}
MAX_CONVERSIONS = 100


def normalize_conversions(raw) -> list[dict]:
    """Valid conversions only (finite coordinates, a known target); at most ``MAX_CONVERSIONS``."""
    out = []
    for item in raw or []:
        try:
            lon, lat, to = float(item["lon"]), float(item["lat"]), str(item["to"])
        except (KeyError, TypeError, ValueError):
            continue
        if to in _TARGETS and lon == lon and lat == lat and abs(lat) <= 90 and abs(lon) <= 180:
            out.append({"lon": lon, "lat": lat, "to": to})
    return out[:MAX_CONVERSIONS]


def set_conversion(conversions, lon: float, lat: float, to: str, parcels: gpd.GeoDataFrame | None = None) -> list[dict]:
    """The conversion list with ``to`` recorded for the plot at the point (an earlier one for the same plot is replaced)."""
    current = normalize_conversions(conversions)
    same = None
    if parcels is not None and len(parcels):
        hit = parcels[parcels.geometry.contains(Point(lon, lat))]
        same = None if len(hit) == 0 else hit.iloc[0].geometry
    kept = [c for c in current if same is None or not same.contains(Point(c["lon"], c["lat"]))]
    return normalize_conversions(kept + [{"lon": lon, "lat": lat, "to": to}])


def apply_parcel_conversions(parcels: gpd.GeoDataFrame, conversions) -> tuple[gpd.GeoDataFrame, list[str]]:
    """Copy of ``parcels`` with each conversion applied, plus a note for every one that could not be."""
    notes: list[str] = []
    valid = normalize_conversions(conversions)
    if not valid or parcels is None or len(parcels) == 0:
        return parcels, notes
    out = parcels.copy()
    for conv in valid:
        hit = out.index[out.geometry.contains(Point(conv["lon"], conv["lat"]))]
        if len(hit) == 0:
            notes.append(f"A plot converted to {conv['to']} is no longer inside any plot of this layout, so it was ignored.")
            continue
        i = hit[0]
        locked = out.at[i, "locked"] if "locked" in out.columns else False
        if locked is True or (locked == 1 and locked == locked):
            notes.append(f"A placed structure cannot be converted to {conv['to']}; remove its pin instead.")
            continue
        use, ftype, fname = _TARGETS[conv["to"]]
        out.at[i, "land_use"] = use
        if "facility_type" in out.columns:
            out.at[i, "facility_type"] = ftype
        if "facility_name" in out.columns:
            out.at[i, "facility_name"] = fname
    return out, notes
