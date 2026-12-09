"""GeoJSON loading and geometry validation for greenfield sites."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import shapely
from pyproj import CRS, Transformer
from shapely import make_valid
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

SITE_TYPE = "site"
NO_BUILD_TYPE = "no_build"
_POLYGONAL = ("Polygon", "MultiPolygon")
# buffer(0) is only trusted when it keeps at least this share of the area
# that shapely.make_valid() recovers from the same geometry.
_SAFE_FIX_RATIO = 0.99


class ValidationError(ValueError):
    """Raised when the input GeoJSON cannot be used as a site."""


@dataclass
class SiteAnalysis:
    """Validated site, clipped no-build zones and area figures (m²)."""

    site: BaseGeometry
    no_build: list[BaseGeometry]
    utm_epsg: int
    gross_area_m2: float
    no_build_area_m2: float
    net_area_m2: float
    warnings: list[str] = field(default_factory=list)


def load_geojson(source: str | Path | bytes | dict[str, Any]) -> dict[str, Any]:
    """Load GeoJSON from a path, JSON text/bytes or an already-parsed dict.

    Every failure is raised as a ``ValidationError`` with a plain-language message.
    """
    if isinstance(source, dict):
        data = source
    else:
        try:
            if isinstance(source, Path) or (
                isinstance(source, str) and not source.lstrip().startswith(("{", "["))
                and source.strip() != ""
            ):
                text = Path(source).read_text(encoding="utf-8")
            elif isinstance(source, bytes):
                text = source.decode("utf-8")
            else:
                text = source
        except FileNotFoundError as exc:
            raise ValidationError("The GeoJSON file could not be found.") from exc
        except (OSError, UnicodeDecodeError) as exc:
            raise ValidationError(
                "The file could not be read as UTF-8 text. Is it really a .geojson or .json file?"
            ) from exc
        if not text.strip():
            raise ValidationError("The file is empty.")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValidationError(
                f"The file is not valid JSON (line {exc.lineno}, column {exc.colno}: {exc.msg})."
            ) from exc
    if not isinstance(data, dict) or data.get("type") != "FeatureCollection":
        raise ValidationError(
            "The GeoJSON must be a FeatureCollection (a single bare Feature or geometry is not accepted)."
        )
    if not isinstance(data.get("features"), list):
        raise ValidationError("The FeatureCollection has no 'features' list.")
    return data


def _check_bounds(geom: BaseGeometry, label: str) -> None:
    minx, miny, maxx, maxy = geom.bounds
    if minx < -180 or maxx > 180 or miny < -90 or maxy > 90:
        raise ValidationError(
            f"{label} has coordinates outside valid lon/lat bounds "
            "(lon -180..180, lat -90..90)"
        )


def _polygonal_part(geom: BaseGeometry) -> BaseGeometry:
    """Keep only polygon parts of a geometry (e.g. from a collection)."""
    if geom.geom_type in _POLYGONAL:
        return geom
    parts = [g for g in getattr(geom, "geoms", []) if g.geom_type in _POLYGONAL]
    return unary_union(parts) if parts else geom.__class__()


def _parse_geometry(
    feature: dict[str, Any], label: str, warnings: list[str]
) -> BaseGeometry:
    """Parse and validate one feature geometry; repair minor self-intersections."""
    raw = feature.get("geometry")
    if not raw:
        raise ValidationError(f"{label} has no geometry")
    try:
        geom = shape(raw)
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise ValidationError(f"{label} has an unreadable geometry: {exc}") from exc
    if geom.geom_type not in _POLYGONAL:
        raise ValidationError(f"{label} must be a Polygon or MultiPolygon, got {geom.geom_type}")
    if geom.is_empty:
        raise ValidationError(f"{label} geometry is empty")
    _check_bounds(geom, label)

    if not geom.is_valid:
        fixed = geom.buffer(0)
        reference = make_valid(geom)
        if (
            fixed.is_empty
            or fixed.geom_type not in _POLYGONAL
            or reference.area <= 0
            or fixed.area < _SAFE_FIX_RATIO * reference.area
        ):
            raise ValidationError(
                f"{label} is self-intersecting and cannot be repaired safely"
            )
        warnings.append(f"{label} had a minor self-intersection and was repaired")
        geom = fixed
    if geom.area <= 0:
        raise ValidationError(f"{label} has zero area")
    return geom


def utm_crs_for(geom: BaseGeometry) -> CRS:
    """Return the WGS84 UTM CRS for the geometry's centroid."""
    c = geom.centroid
    zone = min(60, max(1, int((c.x + 180) // 6) + 1))
    return CRS.from_epsg((32600 if c.y >= 0 else 32700) + zone)


def _to_crs(geom: BaseGeometry, src: CRS, dst: CRS) -> BaseGeometry:
    tr = Transformer.from_crs(src, dst, always_xy=True)
    return shapely.transform(
        geom, lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1]))
    )


def analyze_site(data: dict[str, Any]) -> SiteAnalysis:
    """Validate a site FeatureCollection and compute net developable area."""
    warnings: list[str] = []
    features = data.get("features", [])
    sites = [f for f in features if (f.get("properties") or {}).get("type") == SITE_TYPE]
    if not sites:
        raise ValidationError("No site boundary found (feature with type 'site')")
    if len(sites) > 1:
        raise ValidationError(f"Expected exactly one site boundary, found {len(sites)}")
    site = _parse_geometry(sites[0], "Site boundary", warnings)

    no_build: list[BaseGeometry] = []
    zones = [f for f in features if (f.get("properties") or {}).get("type") == NO_BUILD_TYPE]
    for i, feat in enumerate(zones, start=1):
        label = f"No-build zone {i}"
        try:
            zone = _parse_geometry(feat, label, warnings)
        except ValidationError as exc:
            warnings.append(f"{exc}; zone ignored")
            continue
        clipped = _polygonal_part(zone.intersection(site))
        if clipped.is_empty or clipped.area <= 0:
            warnings.append(f"{label} lies outside the site and was ignored")
            continue
        if clipped.area < zone.area * (1 - 1e-9):
            warnings.append(f"{label} extends outside the site and was clipped")
        no_build.append(clipped)

    utm = utm_crs_for(site)
    wgs84 = CRS.from_epsg(4326)
    site_m = _to_crs(site, wgs84, utm)
    gross = site_m.area
    blocked_m = unary_union([_to_crs(g, wgs84, utm) for g in no_build]) if no_build else None
    blocked = blocked_m.intersection(site_m).area if blocked_m is not None else 0.0
    return SiteAnalysis(
        site=site,
        no_build=no_build,
        utm_epsg=utm.to_epsg(),
        gross_area_m2=gross,
        no_build_area_m2=blocked,
        net_area_m2=gross - blocked,
        warnings=warnings,
    )


def load_and_analyze(source: str | Path | bytes | dict[str, Any]) -> SiteAnalysis:
    """Convenience wrapper: load GeoJSON then analyze it."""
    return analyze_site(load_geojson(source))
