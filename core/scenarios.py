"""Multi-scenario generation, JSON export/import and trade-off scoring."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import geopandas as gpd

import pandas as pd

from core.parcel_edits import apply_parcel_conversions
from core.archetypes import (
    ARCHETYPE_LABELS,
    ARCHETYPE_SUMMARIES,
    ARCHETYPES,
    TOWER_FLOORS,
    BIOSWALE_WIDTH_M,
    SPONGE_RIPARIAN_M,
    bioswale_corridors,
    building_rules,
    ensure_transit_hub,
    normalize_archetype,
    riparian_buffer_m,
    riparian_park_share,
)
from core.climate import SEASON_LABELS, SEASONS, evaluate_all_seasons, flatten_seasonal
from core.buildings import (
    CONCEPTUAL_DISCLAIMER,
    BuildingAssumptions,
    estimate_capacity,
    generate_buildings,
)
from core.manual_edits import locked_footprints, with_obstacles
from core.metrics import ScenarioMetrics, evaluate_scenario, floor_area_ratio
from core.parcels import civic_summary, generate_park_amenities, generate_parcels, gym_area_m2
from core.roads import generate_road_network

FORMAT = "nagargraph.scenario"
VERSION = 1
ANGLE_STEP_B_DEG = 30.0
SPACING_FACTOR_B = 0.8
SPACING_FACTOR_C = 1.15
PARK_BOOST_C_PP = 5.0
LAYERS = ("roads", "parcels", "buildings")


@dataclass(frozen=True)
class BaseTargets:
    """The user's baseline settings; every scenario is derived from these."""

    spacing_m: float
    angle_deg: float
    pattern: str
    residential_pct: float
    commercial_pct: float
    park_pct: float
    target_population: int
    assumptions: BuildingAssumptions = field(default_factory=BuildingAssumptions)
    seed: int = 42
    hospitals: int = 0  # requested civic counts; 0 = automatic by population
    police: int = 0
    schools: int = 0
    gym_parks: bool = True
    pins: tuple = ()  # manual architect pins as (lon, lat, brush) tuples
    archetype: str = "balanced"  # masterplan archetype: balanced | tod | sponge (see core.archetypes)

    def __post_init__(self) -> None:
        normalize_archetype(self.archetype)  # fail early on a typo


def _civic_counts(inputs: dict) -> dict[str, int]:
    return {"hospital": int(inputs.get("civic_hospitals", 0)), "police": int(inputs.get("civic_police", 0)),
            "school": int(inputs.get("civic_schools", 0))}


@dataclass
class Scenario:
    """One fully evaluated scenario (also what a re-imported JSON file becomes)."""

    scenario_id: str
    name: str
    inputs: dict
    roads: gpd.GeoDataFrame
    parcels: gpd.GeoDataFrame
    buildings: gpd.GeoDataFrame
    metrics: dict  # flat, JSON-safe; identical keys for every scenario
    warnings: list[str]
    assumptions: dict
    disclaimer: str = CONCEPTUAL_DISCLAIMER
    road_warning: str = ""
    seasonal_warnings: dict = field(default_factory=dict)  # season -> [warning, ...]
    seasonal_assumptions: dict = field(default_factory=dict)  # conceptual-heuristic constants
    amenities: gpd.GeoDataFrame | None = None  # park micro-zones (derived from the parcels)


# ---- Metric flattening -----------------------------------------------------


def flatten_metrics(m: ScenarioMetrics, households: int, residential_floor_area_m2: float) -> dict:
    """Flat, JSON-safe metric dict with a fixed set of keys."""
    out: dict = {}
    for d in m.landuse:
        out[f"landuse_{d.land_use}_area_m2"] = float(d.area_m2)
        out[f"landuse_{d.land_use}_target_pct"] = float(d.target_pct)
        out[f"landuse_{d.land_use}_actual_pct"] = float(d.actual_pct)
        out[f"landuse_{d.land_use}_deviation_pp"] = float(d.deviation_pp)
    for layer, area in m.constraints.by_layer.items():
        out[f"violation_{layer}_m2"] = float(area)
    out["violation_total_m2"] = float(m.constraints.total_m2)
    c = m.connectivity
    out.update(
        road_components=int(c.components),
        road_nodes=int(c.nodes),
        road_edges=int(c.edges),
        road_intersection_nodes=int(c.intersection_nodes),
        road_avg_degree=float(c.avg_degree),
        road_dead_end_ratio=float(c.dead_end_ratio),
        road_length_m=float(c.road_length_m),
    )
    p = m.population
    out.update(
        population_estimated=int(p.estimated),
        population_target=int(p.target),
        population_delta=int(p.delta),
        population_delta_pct=float(p.delta_pct),
        households=int(households),
        residential_floor_area_m2=float(residential_floor_area_m2),
        net_developable_area_m2=float(m.net_developable_area_m2),
        max_feasible_population=int(m.max_feasible_population),
        warning_count=len(m.warnings),
    )
    return out


def flatten_civic(
    parcels: gpd.GeoDataFrame, amenities: gpd.GeoDataFrame | None, target_population: float,
    civic_counts: dict[str, int] | None = None,
) -> dict:
    """Facility counts (and how many are required) plus the park gym area."""
    c = civic_summary(parcels, target_population, civic_counts)
    out: dict = {}
    for t, key in (("hospital", "hospitals"), ("police", "police"), ("school", "schools")):
        out[f"civic_{key}"] = c["present"][t]
        out[f"civic_{key}_required"] = c["required"][t]
    out["park_gym_area_m2"] = gym_area_m2(amenities)
    return out


# ---- Scenario derivation and execution -------------------------------------


def boost_park(res: float, com: float, park: float, pp: float = PARK_BOOST_C_PP):
    """Add ``pp`` to park, trimming residential and commercial proportionally."""
    rc = res + com
    take = min(pp, rc)
    if rc <= 0 or take <= 0:
        return res, com, park
    f = (rc - take) / rc
    return round(res * f, 2), round(com * f, 2), round(park + take, 2)


def derive_inputs(base: BaseTargets) -> list[tuple[str, str, dict]]:
    """(id, name, inputs) for scenarios A, B and C."""
    common = dict(
        residential_pct=base.residential_pct,
        commercial_pct=base.commercial_pct,
        park_pct=base.park_pct,
        target_population=int(base.target_population),
        seed=base.seed,
        civic_hospitals=int(base.hospitals), civic_police=int(base.police), civic_schools=int(base.schools),
        gym_parks=bool(base.gym_parks),
        manual_pins=[{"lon": p[0], "lat": p[1], "brush": p[2]} for p in base.pins],
        archetype=normalize_archetype(base.archetype),
    )
    a = dict(common, pattern=base.pattern, spacing_m=base.spacing_m, angle_deg=base.angle_deg)
    b = dict(
        common,
        pattern=base.pattern,
        spacing_m=round(base.spacing_m * SPACING_FACTOR_B, 2),
        angle_deg=(base.angle_deg + ANGLE_STEP_B_DEG) % 180,
    )
    res, com, park = boost_park(base.residential_pct, base.commercial_pct, base.park_pct)
    c = dict(
        common,
        pattern="offset_grid",
        spacing_m=round(base.spacing_m * SPACING_FACTOR_C, 2),
        angle_deg=base.angle_deg,
        residential_pct=res,
        commercial_pct=com,
        park_pct=park,
    )
    return [
        ("A", "Baseline Orthogonal", a),
        ("B", "Rotated Tight Grid", b),
        ("C", "Green-Priority Offset", c),
    ]


@dataclass
class Layout:
    """Parcels, park amenities and buildings of one scenario, plus the land-use targets to judge them against."""

    parcels: gpd.GeoDataFrame
    amenities: gpd.GeoDataFrame
    buildings: gpd.GeoDataFrame
    targets: dict  # residential / commercial / park percentages (park raised to cover a riparian buffer)
    riparian_m: float
    notes: list = field(default_factory=list)  # e.g. plot conversions that could not be applied


def generate_layout(
    site_gdf: gpd.GeoDataFrame,
    nobuild_gdf: gpd.GeoDataFrame | None,
    roads: gpd.GeoDataFrame,
    inputs: dict,
    assumptions: BuildingAssumptions,
    locked: gpd.GeoDataFrame | None = None,
) -> Layout:
    """Parcels, amenities and buildings for ``inputs`` on a given road network, with the masterplan archetype applied.

    ``inputs["archetype"]`` is ``balanced`` (the standard layout), ``tod`` (transit hub, 8-12 floor towers tapering
    to 2-floor low-rise near parks and water) or ``sponge`` (40 m riparian green buffer, bioswale corridors, raised
    residential podiums). Shared by ``run_scenario`` and the app's single-scenario view.
    """
    archetype = normalize_archetype(inputs.get("archetype"))
    band = riparian_buffer_m(archetype)
    parcels = generate_parcels(
        site_gdf, nobuild_gdf, roads,
        inputs["residential_pct"], inputs["commercial_pct"], inputs["park_pct"],
        target_population=inputs["target_population"], civic_counts=_civic_counts(inputs), locked=locked,
        riparian_green_m=band,
    )
    if archetype == "tod":
        parcels = ensure_transit_hub(parcels, roads, site_gdf, nobuild_gdf)
    parcels, conversion_notes = apply_parcel_conversions(parcels, inputs.get("parcel_conversions"))
    amenities = generate_park_amenities(parcels) if inputs.get("gym_parks", True) else generate_park_amenities(None)
    if archetype == "sponge":
        swales = bioswale_corridors(parcels, site_gdf, nobuild_gdf)
        if len(swales):
            amenities = pd.concat([amenities, swales], ignore_index=True) if len(amenities) else swales
            amenities = gpd.GeoDataFrame(amenities, geometry="geometry", crs=4326)
    rules = building_rules(archetype, parcels, roads, site_gdf, nobuild_gdf, assumptions)
    buildings = generate_buildings(parcels, assumptions, rules.floors, rules.podium_m)
    # The riparian buffer is deliberate green: the park target rises to cover it instead of flagging a deviation.
    targets = {"residential": inputs["residential_pct"], "commercial": inputs["commercial_pct"], "park": inputs["park_pct"]}
    forced = riparian_park_share(parcels, site_gdf, nobuild_gdf, band)
    total_t = sum(targets.values())
    if forced > 0 and total_t > 0 and forced > targets["park"] / total_t:
        rest = total_t - targets["park"]
        targets = {"park": 100.0 * forced,
                   **{k: (100.0 * (1.0 - forced) * targets[k] / rest if rest > 0 else 0.0) for k in ("residential", "commercial")}}
    return Layout(parcels, amenities, buildings, targets, band, conversion_notes)


def archetype_metrics(buildings: gpd.GeoDataFrame, parcels: gpd.GeoDataFrame, amenities: gpd.GeoDataFrame | None,
                      riparian_m: float) -> dict:
    """Numbers that show what a masterplan archetype did (identical keys for every scenario)."""
    floors = buildings["floors"].astype(float) if len(buildings) else pd.Series(dtype=float)
    built = buildings[buildings["land_use"].isin(["residential", "commercial"])] if len(buildings) else buildings
    swale_len = 0.0
    if amenities is not None and len(amenities) and (amenities["zone"] == "bioswale").any():
        swale_len = float(amenities.loc[amenities["zone"] == "bioswale", "area_m2"].sum()) / BIOSWALE_WIDTH_M
    hubs = int((parcels["facility_type"] == "transit").sum()) if len(parcels) and "facility_type" in parcels.columns else 0
    return {
        "max_floors": int(floors.max()) if len(floors) else 0,
        "avg_floors": float(floors.mean()) if len(floors) else 0.0,
        "tower_buildings": int((built["floors"] >= TOWER_FLOORS).sum()) if len(built) else 0,
        "lowrise_buildings": int((built["floors"] <= 2).sum()) if len(built) else 0,
        "podium_buildings": int((buildings["podium_m"] > 0).sum()) if len(buildings) and "podium_m" in buildings.columns else 0,
        "riparian_buffer_m": float(riparian_m),
        "bioswale_length_m": round(swale_len, 1),
        "transit_hubs": hubs,
    }


def run_scenario(
    site_gdf: gpd.GeoDataFrame,
    nobuild_gdf: gpd.GeoDataFrame | None,
    scenario_id: str,
    name: str,
    inputs: dict,
    assumptions: BuildingAssumptions,
) -> Scenario:
    """Run roads, parcels, buildings and evaluation for one set of inputs."""
    # User-placed structures are locked first; roads then route around them and parcels are cut around them.
    locked = locked_footprints(inputs.get("manual_pins") or [], site_gdf, nobuild_gdf).gdf
    roads, road_warning = generate_road_network(
        site_gdf, with_obstacles(nobuild_gdf, locked), inputs["spacing_m"], inputs["angle_deg"], inputs["pattern"],
        inputs["seed"],
    )
    layout = generate_layout(site_gdf, nobuild_gdf, roads, inputs, assumptions, locked)
    parcels, amenities, buildings, band = layout.parcels, layout.amenities, layout.buildings, layout.riparian_m
    capacity = estimate_capacity(buildings, assumptions)
    metrics = evaluate_scenario(
        site_gdf, nobuild_gdf, roads, parcels, buildings, layout.targets,
        inputs["target_population"], capacity, assumptions, civic_counts=_civic_counts(inputs),
    )
    seasonal = evaluate_all_seasons(
        site_gdf, nobuild_gdf, roads, parcels, buildings, road_spacing_m=inputs["spacing_m"]
    )
    flat = flatten_metrics(metrics, capacity.households, capacity.residential_floor_area_m2)
    flat.update(flatten_seasonal(seasonal))
    flat.update(flatten_civic(parcels, amenities, inputs["target_population"], _civic_counts(inputs)))
    flat["floor_area_ratio"] = floor_area_ratio(buildings, metrics.net_developable_area_m2)
    flat.update(archetype_metrics(buildings, parcels, amenities, band))
    return Scenario(
        scenario_id=scenario_id,
        name=name,
        inputs=dict(inputs),
        roads=roads,
        parcels=parcels,
        buildings=buildings,
        metrics=flat,
        warnings=list(metrics.warnings),
        assumptions=capacity.assumptions_dict,
        disclaimer=capacity.disclaimer,
        road_warning=road_warning,
        seasonal_warnings={k: list(v.warnings) for k, v in seasonal.items()},
        seasonal_assumptions=seasonal["monsoon"].assumptions_dict,
        amenities=amenities,
    )


def generate_archetype_suite(
    site_gdf: gpd.GeoDataFrame, nobuild_gdf: gpd.GeoDataFrame | None, base_targets: BaseTargets
) -> list[Scenario]:
    """The three masterplan archetypes side by side, all on the same road grid, land-use shares and population.

    Scenario A is the Balanced Grid, B Transit-Oriented Development and C Sponge-City (Flood-Resilient).
    """
    from dataclasses import replace

    suite = []
    for sid, archetype in zip("ABC", ARCHETYPES):
        base = replace(base_targets, archetype=archetype)
        inputs = derive_inputs(base)[0][2]  # the baseline road variant, with this archetype applied
        suite.append(run_scenario(site_gdf, nobuild_gdf, sid, ARCHETYPE_LABELS[archetype], inputs, base.assumptions))
    return suite


def generate_scenario_suite(
    site_gdf: gpd.GeoDataFrame, nobuild_gdf: gpd.GeoDataFrame | None, base_targets: BaseTargets
) -> list[Scenario]:
    """Deterministically generate scenarios A (baseline), B (rotated, tighter) and C (green offset)."""
    return [
        run_scenario(site_gdf, nobuild_gdf, sid, name, inputs, base_targets.assumptions)
        for sid, name, inputs in derive_inputs(base_targets)
    ]


# ---- JSON export / import --------------------------------------------------


def _features(gdf: gpd.GeoDataFrame, layer: str, type_column: str | None) -> list[dict]:
    if len(gdf) == 0:
        return []
    feats = json.loads(gdf.to_json(drop_id=True))["features"]
    for f in feats:
        props = f["properties"]
        props["layer"] = layer
        props["type"] = props[type_column] if type_column else layer.rstrip("s")
    return feats


def scenario_to_dict(s: Scenario) -> dict:
    """JSON-safe export; ``layout`` is one FeatureCollection in EPSG:4326."""
    features = (
        _features(s.roads, "roads", None)
        + _features(s.parcels, "parcels", "land_use")
        + _features(s.buildings, "buildings", None)
    )
    return {
        "format": FORMAT,
        "version": VERSION,
        "scenario_id": s.scenario_id,
        "name": s.name,
        "crs": "EPSG:4326",
        "inputs": s.inputs,
        "assumptions": s.assumptions,
        "disclaimer": s.disclaimer,
        "metrics": s.metrics,
        "warnings": s.warnings,
        "road_warning": s.road_warning,
        "seasonal": {"warnings": s.seasonal_warnings, "assumptions": s.seasonal_assumptions},
        "layout": {"type": "FeatureCollection", "features": features},
    }


def scenario_to_json(s: Scenario) -> str:
    return json.dumps(scenario_to_dict(s), indent=2)


def scenario_from_dict(d: dict) -> Scenario:
    """Rebuild a Scenario from ``scenario_to_dict`` output."""
    if not isinstance(d, dict) or d.get("format") != FORMAT:
        raise ValueError("Not a NagarGraph scenario file")
    if d.get("version") != VERSION:
        raise ValueError(f"Unsupported scenario file version: {d.get('version')!r}")
    try:
        feats = d["layout"]["features"]
        layers = {}
        for name in LAYERS:
            rows = [f for f in feats if f["properties"].get("layer") == name]
            for f in rows:
                f["properties"] = {k: v for k, v in f["properties"].items() if k not in ("layer", "type")}
            layers[name] = (
                gpd.GeoDataFrame.from_features(rows, crs=4326) if rows else gpd.GeoDataFrame(geometry=[], crs=4326)
            )
        return Scenario(
            scenario_id=d["scenario_id"],
            name=d["name"],
            inputs=d["inputs"],
            roads=layers["roads"],
            parcels=layers["parcels"],
            buildings=layers["buildings"],
            metrics=d["metrics"],
            warnings=list(d["warnings"]),
            assumptions=d["assumptions"],
            disclaimer=d.get("disclaimer", CONCEPTUAL_DISCLAIMER),
            road_warning=d.get("road_warning", ""),
            seasonal_warnings=dict(d.get("seasonal", {}).get("warnings", {})),
            seasonal_assumptions=dict(d.get("seasonal", {}).get("assumptions", {})),
        )
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Malformed scenario file: {exc}") from exc


def scenario_from_json(text: str | bytes) -> Scenario:
    try:
        return scenario_from_dict(json.loads(text))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Not valid JSON: {exc}") from exc


# ---- Trade-off explorer ----------------------------------------------------

POP_FIT_ZERO_AT_PCT = 50.0  # population fit is 0 when capacity is this far from target
GREEN_FULL_AT_PCT = 30.0  # green score is 1 when parks cover this share of parcel area
CRITERIA = ("population_fit", "green_space", "connectivity")


def criterion_scores(metrics: dict) -> dict[str, float]:
    """Each criterion on a 0-1 scale using fixed, documented formulas.

    * population_fit = 1 - |capacity vs target %| / 50, floored at 0
    * green_space    = park share of parcel area / 30%, capped at 1
    * connectivity   = (1 / road components) x (1 - dead-end ratio)
    """
    comps = metrics["road_components"]
    return {
        "population_fit": max(0.0, 1.0 - abs(metrics["population_delta_pct"]) / POP_FIT_ZERO_AT_PCT),
        "green_space": min(1.0, metrics["landuse_park_actual_pct"] / GREEN_FULL_AT_PCT),
        "connectivity": (1.0 / comps) * (1.0 - metrics["road_dead_end_ratio"]) if comps else 0.0,
    }


def tradeoff_scores(scenarios: list[Scenario], weights: dict[str, float]) -> list[dict]:
    """Weighted score per scenario. Weights are planner priorities, not a universal optimum."""
    if any(w < 0 for w in weights.values()):
        raise ValueError("weights must be non-negative")
    total_w = sum(weights.get(c, 0.0) for c in CRITERIA)
    rows = []
    for s in scenarios:
        scores = criterion_scores(s.metrics)
        weighted = sum(weights.get(c, 0.0) * scores[c] for c in CRITERIA) / total_w if total_w else 0.0
        rows.append(
            {
                "scenario_id": s.scenario_id,
                "name": s.name,
                **scores,
                "weighted_score": weighted,
                "violates_constraints": s.metrics["violation_total_m2"] > 0.01,
            }
        )
    return rows


# ---- Comparison table and layer exports ------------------------------------

_USES = ("residential", "commercial", "park")


SEASON_ROWS = {
    "monsoon": [
        ("Impervious surface ratio (%)", "impervious_ratio_pct", "{:.2f}"),
        ("Water-buffer safety (% of parcels)", "water_buffer_safety_pct", "{:.2f}"),
        ("Built parcels within 20 m of water", "built_parcels_in_buffer", "{:.0f}"),
        ("Flood resilience score (0-100, conceptual)", "flood_resilience_score", "{:.1f}"),
        ("Monsoon warnings raised", "warning_count", "{:.0f}"),
    ],
    "summer": [
        ("Green cooling coverage (%)", "green_cooling_coverage_pct", "{:.2f}"),
        ("Built-up heat island index (0-100)", "heat_island_index", "{:.1f}"),
        ("Thermal comfort score (0-100, conceptual)", "thermal_comfort_score", "{:.1f}"),
        ("Summer warnings raised", "warning_count", "{:.0f}"),
    ],
    "winter": [
        ("Average building height (m)", "avg_building_height_m", "{:.1f}"),
        ("Road spacing used for aspect ratio (m)", "road_spacing_m", "{:.1f}"),
        ("Aspect ratio (height / spacing)", "aspect_ratio", "{:.3f}"),
        ("Open-space exposure score (0-100, conceptual)", "open_space_exposure_score", "{:.1f}"),
        ("Winter warnings raised", "warning_count", "{:.0f}"),
    ],
}


def comparison_rows(suite: list[Scenario], season: str = "all") -> list[tuple[str, str, list[str]]]:
    """Rows of (section, metric, one display string per scenario) for the comparison table.

    ``season`` is ``"all"`` (every season), or one of ``monsoon``, ``summer``, ``winter``.
    """
    if season != "all" and season not in SEASONS:
        raise ValueError(f"Unknown season {season!r}; choose 'all' or one of {SEASONS}")

    def row(section, label, fn):
        return section, label, [fn(s.metrics, s.inputs) for s in suite]

    rows = [
        row("Inputs", "Masterplan archetype",
            lambda m, i: ARCHETYPE_LABELS.get(normalize_archetype(i.get("archetype")), "Balanced Grid")),
        row("Inputs", "Road pattern", lambda m, i: str(i["pattern"])),
        row("Inputs", "Road spacing (m)", lambda m, i: f"{i['spacing_m']:g}"),
        row("Inputs", "Road angle (deg)", lambda m, i: f"{i['angle_deg']:g}"),
        row(
            "Inputs",
            "Residential / commercial / park input (%)",
            lambda m, i: f"{i['residential_pct']:g} / {i['commercial_pct']:g} / {i['park_pct']:g}",
        ),
    ]
    for use in _USES:
        rows.append(
            row(
                "Land-use shares",
                f"{use.capitalize()}: actual % / target %",
                lambda m, i, u=use: f"{m[f'landuse_{u}_actual_pct']:.2f} / {m[f'landuse_{u}_target_pct']:.2f}",
            )
        )
    rows += [
        row(
            "Land-use shares",
            "Max deviation (pp)",
            lambda m, i: f"{max(m[f'landuse_{u}_deviation_pp'] for u in _USES):.2f}",
        ),
        row("Population capacity vs target", "Estimated capacity (conceptual)", lambda m, i: f"{m['population_estimated']:,}"),
        row("Population capacity vs target", "Target population", lambda m, i: f"{m['population_target']:,}"),
        row(
            "Population capacity vs target",
            "Difference",
            lambda m, i: f"{m['population_delta']:+,} ({m['population_delta_pct']:+.2f}%)",
        ),
        row("Road connectivity", "Connected components (ideal 1)", lambda m, i: str(m["road_components"])),
        row("Road connectivity", "Intersection nodes", lambda m, i: str(m["road_intersection_nodes"])),
        row("Road connectivity", "Total nodes", lambda m, i: str(m["road_nodes"])),
        row("Road connectivity", "Average node degree", lambda m, i: f"{m['road_avg_degree']:.2f}"),
        row("Road connectivity", "Dead-end ratio", lambda m, i: f"{m['road_dead_end_ratio']:.1%}"),
        row("Road connectivity", "Road length (km)", lambda m, i: f"{m['road_length_m'] / 1000:.2f}"),
    ]
    for label, key in (
        ("Roads (with right-of-way)", "roads"),
        ("Parcels", "parcels"),
        ("Buildings", "buildings"),
        ("Total", "total"),
    ):
        rows.append(
            row(
                "Constraint violations (m2 inside no-build zones)",
                label,
                lambda m, i, k=key: f"{m[f'violation_{k}_m2']:.2f}",
            )
        )
    for label, key in (("Hospitals / Health Centers", "hospitals"), ("Police / Emergency Stations", "police"),
                       ("Public Schools", "schools")):
        rows.append(
            row(
                "Civic facilities & park amenities",
                label + " (built / required)",
                lambda m, i, k=key: f"{m.get(f'civic_{k}', 0)} / {m.get(f'civic_{k}_required', 0)}",
            )
        )
    rows.append(row("Population capacity vs target", "Net FSI / FAR (floor area / net area)",
                    lambda m, i: f"{m.get('floor_area_ratio', 0.0):.2f}"))
    rows.append(row("Civic facilities & park amenities", "Park gym & court area (m2)",
                    lambda m, i: f"{m.get('park_gym_area_m2', 0.0):,.0f}"))
    rows += [
        row("Masterplan archetype effects", "Tallest building (floors)", lambda m, i: str(m.get("max_floors", 0))),
        row("Masterplan archetype effects", f"Towers ({TOWER_FLOORS}+ floors)", lambda m, i: str(m.get("tower_buildings", 0))),
        row("Masterplan archetype effects", "Low-rise (2 floors or fewer)", lambda m, i: str(m.get("lowrise_buildings", 0))),
        row("Masterplan archetype effects", "Transit hubs", lambda m, i: str(m.get("transit_hubs", 0))),
        row("Masterplan archetype effects", "Riparian green buffer (m)",
            lambda m, i: f"{m.get('riparian_buffer_m', 0.0):g}"),
        row("Masterplan archetype effects", "Bioswale corridor length (m)",
            lambda m, i: f"{m.get('bioswale_length_m', 0.0):,.0f}"),
        row("Masterplan archetype effects", "Residential blocks on flood podium",
            lambda m, i: str(m.get("podium_buildings", 0))),
    ]
    rows.append(row("Alerts", "Warnings raised", lambda m, i: str(m["warning_count"])))
    for name in SEASONS if season == "all" else (season,):
        for label, key, fmt in SEASON_ROWS[name]:
            rows.append(
                row(
                    f"Seasonal: {SEASON_LABELS[name]} (conceptual heuristics)",
                    label,
                    lambda m, i, n=name, k=key, f=fmt: f.format(m[f"{n}_{k}"]),
                )
            )
    return rows


def comparison_csv(suite: list[Scenario], season: str = "all") -> str:
    """The comparison table as CSV text: Section, Metric, then one column per scenario."""
    import csv
    import io

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["Section", "Metric"] + [f"{s.scenario_id}: {s.name}" for s in suite])
    for section, label, values in comparison_rows(suite, season):
        writer.writerow([section, label, *values])
    return buf.getvalue()


def layout_geojson(scenarios: Scenario | list[Scenario]) -> dict:
    """GeoJSON FeatureCollection (EPSG:4326) of the generated layers.

    Each feature gets ``scenario_id``, ``scenario_name``, ``layer`` and ``type``
    properties, so several scenarios can share one file.
    """
    items = [scenarios] if isinstance(scenarios, Scenario) else list(scenarios)
    features: list[dict] = []
    for s in items:
        for f in scenario_to_dict(s)["layout"]["features"]:
            f["properties"]["scenario_id"] = s.scenario_id
            f["properties"]["scenario_name"] = s.name
            features.append(f)
    return {"type": "FeatureCollection", "name": "nagargraph_layout", "features": features}
