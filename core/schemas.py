"""Data schemas for NagarGraph planning inputs and scenario outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class PlanningTargets:
    """Planning targets a generated layout should aim to satisfy.

    Shares are fractions of the buildable site area (0-1); they should sum to <= 1.
    """

    target_population: int
    residential_share: float = 0.45
    commercial_share: float = 0.10
    green_share: float = 0.15
    road_share: float = 0.20
    max_block_size_m: float = 120.0
    min_road_width_m: float = 12.0
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.target_population <= 0:
            raise ValueError("target_population must be positive")
        shares = (
            self.residential_share,
            self.commercial_share,
            self.green_share,
            self.road_share,
        )
        if any(s < 0 or s > 1 for s in shares):
            raise ValueError("land-use shares must be between 0 and 1")
        if sum(shares) > 1.0 + 1e-9:
            raise ValueError("land-use shares must sum to at most 1")


@dataclass
class ScenarioResult:
    """Output of one generated planning scenario.

    `layout` is a GeoJSON FeatureCollection (EPSG:4326) of the generated
    roads, blocks and land-use parcels.
    """

    scenario_id: str
    targets: PlanningTargets
    layout: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    crs: str = "EPSG:4326"

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "crs": self.crs,
            "targets": self.targets.__dict__.copy(),
            "metrics": dict(self.metrics),
            "warnings": list(self.warnings),
            "layout": self.layout,
        }
