"""The six-step spotlight walkthrough shown to first-time visitors (and replayed from the header button).

Steps are plain data (``TOUR_STEPS``) so they can be checked without a browser; ``build_steps`` turns them into
``streamlit_tour`` steps. ``streamlit_tour`` registers a Streamlit component, which only works inside a running
Streamlit server, so the import is guarded: where it is unavailable (headless tests, missing package) the app simply
runs without the tour.
"""

from __future__ import annotations

from typing import NamedTuple

try:
    from streamlit_tour import Tour
except Exception:  # noqa: BLE001 - package missing, or no component registry outside a Streamlit server
    Tour = None

TOUR_KEY_PREFIX = "ng_tour_"


class TourStep(NamedTuple):
    key: str | None  # the widget's key= (the spotlight target); None for the centred welcome card
    title: str
    desc: str
    side: str | None = None  # where the popover sits: top, bottom, left or right


TOUR_STEPS: tuple[TourStep, ...] = (
    TourStep(
        None, "Welcome to NagarGraph",
        "Sketch a neighbourhood and see its roads, plots, buildings and climate behaviour in seconds. This quick "
        "tour shows the six places you will use most. You can replay it any time with the Guided Tour button.",
    ),
    TourStep(
        "site_source", "1. Pick or draw your site",
        "Start here: use the sample site, upload a GeoJSON file, or choose Draw on map and sketch the boundary with the "
        "polygon tool.", "right",
    ),
    TourStep(
        "prompt_box", "2. Talk to the AI prompt bar",
        "Describe what you want in plain English, such as '50k people, 30% parks, a hospital near the center'. The "
        "interpretation box below shows exactly what was understood and what was not.", "bottom",
    ),
    TourStep(
        "zoning_accordion", "3. Fine-tune roads, zoning and civic buildings",
        "Adjust road spacing and angle, land-use shares, population and floors here. On the 2D map, click any plot to "
        "see its details and convert it to a hospital, park, school and more.", "right",
    ),
    TourStep(
        "view_mode_toggle", "4. Switch to 3D & Street-Level View",
        "Flip from the flat 2D map to a 3D scale model. Orbit around it, drop to street level and try the Maquette "
        "and Blueprint themes.", "bottom",
    ),
    TourStep(
        "season_selector", "5. Test Monsoon, Summer and Winter",
        "Pick a season to see flood ponding, heat islands or winter shadows on the map. Then read the KPI strip under "
        "the map for population, density, green cover and climate score.", "right",
    ),
)
assert len(TOUR_STEPS) == 6


def tour_available() -> bool:
    return Tour is not None


def tour_key(run: int) -> str:
    """Widget key of the tour for replay number ``run``: a new key makes the browser treat it as a fresh tour."""
    return f"{TOUR_KEY_PREFIX}{int(run)}"


def build_steps(steps: tuple[TourStep, ...] = TOUR_STEPS) -> list:
    """``streamlit_tour`` steps for ``steps`` (``Tour.info`` for the welcome card, ``Tour.bind`` for the rest)."""
    if Tour is None:
        raise RuntimeError("streamlit-tour is not available here")
    out = []
    for step in steps:
        if step.key is None:
            out.append(Tour.info(title=step.title, desc=step.desc))
        else:
            out.append(Tour.bind(step.key, title=step.title, desc=step.desc, side=step.side))
    return out


def make_tour(run: int = 0):
    """The (rendered) ``Tour`` for replay number ``run``, or ``None`` when streamlit-tour is unavailable.

    ``one_time_tour=True`` makes the browser remember (in localStorage) that this tour was seen, so a returning visitor
    is not shown it again; replaying uses a new key, so it always shows.
    """
    if Tour is None:
        return None
    return Tour(build_steps(), key=tour_key(run), one_time_tour=True)
