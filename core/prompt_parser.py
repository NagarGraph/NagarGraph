"""Plain-English layout prompts -> planning parameters.

``parse_planning_prompt`` is a fast, deterministic, zero-dependency parser
(regular expressions only). An LLM can optionally *enhance* it: the rules always
run first, the model only fills in fields the rules did not find, and its
answer is sanitised exactly like user input. Any failure falls back to the
built-in parser. Only the prompt text is ever sent to the model, never the site.
"""

from __future__ import annotations

import json
import math
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable

from core.buildings import FLOOR_HEIGHT_M
from core.manual_edits import BRUSHES
from core.placement import PLACEMENT_RELATIONS, placement_label, relation_label, short_brush_name

# ---- Parameter model -------------------------------------------------------

DEFAULTS: dict = {
    "target_population": 40_000,
    "residential_pct": 50,
    "commercial_pct": 15,
    "park_pct": 15,
    "roads_pct": 20,
    "road_pattern": "orthogonal_grid",
    "road_spacing_m": 120,
    "road_angle_deg": 0,
    "residential_floors": 4,
    "commercial_floors": 3,
    "season": "all",
    "hospitals": 0,  # 0 = automatic (by population); otherwise the number requested
    "police": 0,
    "schools": 0,
    "gym_parks": True,
    "avoid_highways": True,
}
CIVIC_KEYS = ("hospitals", "police", "schools")
CIVIC_NAMES = {"hospitals": "hospitals", "police": "police stations", "schools": "schools"}
CIVIC_RANGE = (0, 50)
SHARE_KEYS = ("residential_pct", "commercial_pct", "park_pct", "roads_pct")
SHARE_LABELS = {
    "residential_pct": "residential share",
    "commercial_pct": "commercial share",
    "park_pct": "park share",
    "roads_pct": "roads and utilities share",
}
PATTERNS = ("orthogonal_grid", "offset_grid")
SEASONS = ("all", "monsoon", "summer", "winter")
SEASON_NAMES = {
    "all": "All Seasons Overview",
    "monsoon": "Monsoon (Heavy Rain)",
    "summer": "Summer (Peak Heat)",
    "winter": "Winter (Solar & Wind)",
}

POPULATION_RANGE = (1_000, 1_000_000)
SPACING_RANGE, SPACING_STEP = (40, 300), 10
ANGLE_RANGE, ANGLE_STEP = (0, 180), 5
RES_FLOORS_RANGE = (1, 12)
COM_FLOORS_RANGE = (1, 8)

TIGHT_SPACING_M = 80  # "tight grid", "small blocks"
WIDE_SPACING_M = 180  # "wide blocks"
DEFAULT_ROTATION_DEG = 45  # "angled", "diagonal", "rotated" without a number
HIGH_RISE_FLOORS, MID_RISE_FLOORS, LOW_RISE_FLOORS = 8, 4, 2
MAX_PROMPT_CHARS = 2_000

# ---- Rule-based extraction -------------------------------------------------

_I = re.IGNORECASE
_NUM = r"\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_MULT = r"k|thousand|lakhs?|lacs?|million|mn"
_MULTIPLIERS = {"k": 1e3, "thousand": 1e3, "lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "lacs": 1e5, "million": 1e6, "mn": 1e6}
_POP_WORDS = r"people|persons?|residents?|inhabitants?|citizens?|population|pop|souls|individuals|occupants"

_POP1 = re.compile(rf"(?<![\w.])(?P<num>{_NUM})\s*(?P<mult>{_MULT})?\s*\+?\s*(?:{_POP_WORDS})\b", _I)
_POP2 = re.compile(
    rf"\b(?:population|pop|residents|inhabitants)\s*(?:of|:|=|is|to|at|around|about|approx(?:imately)?\.?|~)?\s*"
    rf"(?P<num>{_NUM})\s*(?P<mult>{_MULT})?\b(?!\s*%)",
    _I,
)
_POP3 = re.compile(r"(?<![\w.])(?P<num>\d+(?:\.\d+)?)\s*(?P<mult>k|lakhs?|lacs?|million|mn)\b", _I)

_SHARE_WORDS = {
    "park_pct": r"parks?|green(?:\s*-?\s*space|ery|ways)?|open[\s-]*space|gardens?",
    "residential_pct": r"residential|housing|homes?|residences?|dwellings?",
    "commercial_pct": r"commercial|retail|business|offices?|shops?|markets?",
    "roads_pct": r"roads?|streets?|roadways?|circulation",
}
_ALL_WORDS = "|".join(f"(?P<{k}>{v})" for k, v in _SHARE_WORDS.items())
_PCT = r"(?P<num>\d+(?:\.\d+)?)\s*(?:%|per\s*cent|percent)"
_FILLER = r"(?:\s+(?:of|the|total|land|area|site|for|as|in|to|dedicated|devoted|allocated|set|aside|use|used|given))*"
_SHARE_FWD = re.compile(rf"{_PCT}{_FILLER}\s*(?:{_ALL_WORDS})\b", _I)
_SHARE_REV = re.compile(
    rf"\b(?:{_ALL_WORDS})\b\s*(?:share|area|land|space|zone|zones|allocation|ratio|proportion)?\s*"
    rf"(?:of|at|to|is|=|:|around|about|~|-)?\s*{_PCT}",
    _I,
)

_ANGLE_DEG = re.compile(r"(?P<n>\d{1,3})(?:\.\d+)?\s*(?:°|degrees?|deg\b)", _I)
_ANGLE_VERB = re.compile(
    r"(?:rotat\w*|angl\w*|tilt\w*|skew\w*|turn\w*|orient\w*)\s*(?:the\s+)?(?:grid\s+)?(?:by|of|to|at|=|:)?\s*"
    r"(?P<n>\d{1,3})(?:\.\d+)?(?!\s*(?:m\b|meters?|metres?|%|k\b|,))",
    _I,
)
_ANGLE_WORD = re.compile(r"\b(?:rotated|rotation|angled|diagonal|skewed|tilted|slanted)\b", _I)
_ANGLE_ZERO = re.compile(r"\b(?:no\s+rotation|unrotated|axis[\s-]*aligned|north[\s-]*south|straight\s+grid)\b", _I)

_UNIT = r"(?:m\b|meters?\b|metres?\b)"
_SPACING_NUM = [
    re.compile(rf"\bspacing\s*(?:of|at|to|=|:|about|around)?\s*(?P<n>\d{{2,3}})\s*{_UNIT}?", _I),
    re.compile(
        rf"(?<![\w.])(?P<n>\d{{2,3}})\s*{_UNIT}\s*(?:wide\s+|long\s+)?(?:road\s+|street\s+)?"
        r"(?:blocks?|spacing|grid|streets?|apart|superblocks?|squares?)",
        _I,
    ),
    re.compile(
        rf"\b(?:blocks?|grid|streets?)\s*(?:of|at|are|every|spaced)?\s*(?:about\s+|around\s+)?(?P<n>\d{{2,3}})\s*{_UNIT}",
        _I,
    ),
    re.compile(rf"\bevery\s+(?P<n>\d{{2,3}})\s*{_UNIT}", _I),
]
_NOUN = r"(?:street\s+|road\s+)?(?:grid|blocks?|streets?|spacing|network)"
_SPACING_TIGHT = re.compile(rf"\b(?:tight(?:er)?|small(?:er)?|fine|compact|dense)\s+{_NOUN}\b", _I)
_SPACING_WIDE = re.compile(rf"\b(?:wide(?:r)?|large(?:r)?|big(?:ger)?|spacious|generous)\s+{_NOUN}\b", _I)

_PATTERN_OFFSET = re.compile(r"\b(?:offset|staggered|stagger|t[\s-]*junctions?|brick[\s-]*pattern)\b", _I)
_PATTERN_ORTHO = re.compile(
    r"\b(?:orthogonal|rectilinear|rectangular\s+grid|square\s+grid|regular\s+grid|standard\s+grid|"
    r"chequerboard|checkerboard)\b",
    _I,
)

_FLOORS_NUM = re.compile(r"(?<![\w.])(?P<n>\d{1,2})[\s-]*(?:floors?|storeys?|stories|story|storied|levels)\b", _I)
_HEIGHT_WORDS = [
    (HIGH_RISE_FLOORS, "high-rise", re.compile(r"\b(?:high[\s-]*rise|highrise|skyscrapers?|towers?|tall(?:er|est)?|high[\s-]*density)\b", _I)),
    (MID_RISE_FLOORS, "mid-rise", re.compile(r"\b(?:mid[\s-]*rise|midrise|medium[\s-]*(?:rise|density)|mid[\s-]*density)\b", _I)),
    (LOW_RISE_FLOORS, "low-rise", re.compile(r"\b(?:low[\s-]*rise|lowrise|villas?|bungalows?|cottages?|low[\s-]*density)\b", _I)),
]

_SEASON_WORDS = {
    "monsoon": re.compile(r"\b(?:rain\w*|monsoon\w*|flood\w*|waterlog\w*|drainage|storm\w*|wet[\s-]*season)\b", _I),
    "summer": re.compile(r"\b(?:summer\w*|heat\w*|hot|cooling|shade|shaded)\b", _I),
    "winter": re.compile(r"\b(?:winter\w*|cold|sunlight|sun[\s-]*access|solar|winds?|windy)\b", _I),
}
_SEASON_ALL = re.compile(r"\b(?:all[\s-]*seasons?|year[\s-]*round|every\s+season)\b", _I)


# ---- Civic facilities, amenities, protection and relative edits -------------

_NUMWORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
             "seven": 7, "eight": 8, "nine": 9, "ten": 10}
_COUNT = r"(?P<n>\d{1,2}|a|an|one|two|three|four|five|six|seven|eight|nine|ten)"
_CIVIC_MOD = r"(?:(?:more|additional|extra|new|another|further|separate)\s+)*"
_CIVIC_WORDS = {
    "hospitals": r"hospitals?|health\s*cent(?:er|re)s?|clinics?|phcs?",
    "police": r"police(?:\s*(?:and\s*emergency\s*)?(?:stations?|posts?))?|emergency\s*stations?",
    "schools": r"(?:public\s+|primary\s+|high\s+)?schools?",
}
_CIVIC = {k: re.compile(rf"\b(?:{_COUNT}\s+)?{_CIVIC_MOD}(?:{w})\b", _I) for k, w in _CIVIC_WORDS.items()}
_RELATIVE_CUE = re.compile(r"\b(?:add|another|more|additional|extra|plus|also|new|one\s+more)\b", _I)
_GYM = re.compile(r"\b(?:gyms?|sports?\s*courts?|fitness|outdoor\s*gyms?|open[\s-]*air\s*gyms?)\b", _I)
_GYM_NEG = re.compile(r"\b(?:no|without|skip|remove|disable|drop|exclude)\s+(?:\w+\s+){0,2}$", _I)
_AVOID_ON = re.compile(
    r"\b(?:avoid|protect|preserve|respect|keep\s+clear\s+of|stay\s+away\s+from|don'?t\s+build\s+(?:on|over|near))\s+"
    r"(?:the\s+)?(?:existing\s+)?(?:major\s+)?(?:highways?|rivers?|railways?|waterways?|water|roads\s+and\s+rivers)\b", _I)
_AVOID_OFF = re.compile(
    r"\b(?:ignore|don'?t\s+(?:avoid|protect)|skip|no)\s+(?:the\s+)?(?:existing\s+)?(?:highways?|rivers?|osm|openstreetmap)\b", _I)
_UP, _DOWN = r"increase|raise|boost|grow|expand|add|up", r"decrease|reduce|lower|cut|trim|shrink|drop|down"
_PCT_UNIT = r"(?:%|per\s*cent|percent|percentage\s+points?|pp\b|points?\b)"
_SHARE_REL = re.compile(
    rf"\b(?P<dir>{_UP}|{_DOWN})\s+(?:the\s+)?(?:{_ALL_WORDS})\b\s*(?:share|area|land|space|zone|zones)?\s*"
    rf"(?:by|with)\s*(?P<num>\d+(?:\.\d+)?)\s*{_PCT_UNIT}", _I)
_SHARE_REL2 = re.compile(
    rf"(?P<num>\d+(?:\.\d+)?)\s*{_PCT_UNIT}\s+(?P<dir>more|extra|additional|less|fewer)\s+(?:{_ALL_WORDS})\b", _I)
_POP_REL = [
    re.compile(rf"\b(?P<dir>{_UP}|{_DOWN})\s+(?:the\s+)?(?:target\s+)?(?:population|pop)\s+(?:by|with)\s*"
               rf"(?P<num>{_NUM})\s*(?P<mult>{_MULT}|%|per\s*cent|percent)?", _I),
    re.compile(rf"\b(?P<dir>add|plus|another|additional|extra|remove)\s+(?:an?\s+)?(?P<num>{_NUM})\s*(?P<mult>{_MULT})?\s*"
               rf"(?:more\s+|extra\s+|additional\s+)?(?:{_POP_WORDS})\b", _I),
    re.compile(rf"(?<![\w.])(?P<num>{_NUM})\s*(?P<mult>{_MULT})?\s*(?P<dir>more|extra|additional|fewer|less)\s+(?:{_POP_WORDS})\b", _I),
]
_HEIGHT_M = re.compile(r"(?P<m>\d{1,3}(?:\.\d+)?)\s*(?:m|meters?|metres?)\s*(?:tall|high)\b", _I)
_NEGATIVE_DIRS = {"decrease", "reduce", "lower", "cut", "trim", "shrink", "drop", "down", "less", "fewer", "remove"}


# ---- Spatial placement ("hospital near the center") -------------------------------------------------------
#
# A placement is a (brush label, relation) pair; ``core.placement.resolve_placement`` turns it into a map pin.
# ``PLACEMENT_FACILITY_PATTERNS`` / ``PLACEMENT_RELATION_PATTERNS`` are deliberately NOT underscore-prefixed:
# they only classify words inside an already matched placement. The underscore-prefixed ``_PL_A`` / ``_PL_B``
# (facility + location, location + facility) are what ``_all_patterns`` uses to mask understood words, so a
# facility word alone ("a park") or a location alone ("near the lake") is still reported as not applied.
# Only a facility together with a location is a placement.

MAX_PLACEMENTS = 6
PLACEMENT_FACILITY_WORDS: dict[str, str] = {
    "Hospital": r"hospitals?|clinics?|health\s*cent(?:er|re)s?|phcs?",
    "Police/Fire Station": (r"police\s*/\s*fire(?:\s*stations?)?|police(?:\s*(?:and\s*emergency\s*)?(?:stations?|posts?))?|"
                            r"fire\s*(?:stations?|brigade)|emergency\s*stations?"),
    "School": r"(?:public\s+|primary\s+|high\s+)?schools?",
    "Transit Hub": (r"(?:transit|mobility|transport)\s*(?:hubs?|stations?)|bus\s*(?:stops?|stations?|terminals?|depots?)|"
                    r"metro(?:\s*stations?)?|(?:railway|train|rail)\s*stations?"),
    "Utility Yard / STP": (r"utility\s*yards?|sewage(?:\s*(?:treatment\s*)?plants?)?|stps?|(?:waste\s*water\s*|wastewater\s*)?"
                           r"treatment\s*plants?"),
    "Landmark Tower (12 floors)": r"landmark(?:\s*towers?)?|towers?",
    "Park Pocket": r"pocket\s*parks?|parks?|gardens?|green\s*spaces?",
    "No-Build Zone": r"no[\s-]*build(?:\s*zones?)?|keep[\s-]*clear(?:\s*zones?)?|keep\s+it\s+clear|keep[\s-]*out\s*zones?",
}
_FAC_ALL = "|".join(f"(?:{w})" for w in PLACEMENT_FACILITY_WORDS.values())
PLACEMENT_FACILITY_PATTERNS: dict[str, re.Pattern] = {
    label: re.compile(rf"\b(?:{w})\b", _I) for label, w in PLACEMENT_FACILITY_WORDS.items()}

_SITE_NOUN = r"(?:site|plot|town|city|layout|map|area|neighbou?rhood|district|campus|project|development)"
_AT = r"(?:in|at|near|around|close\s+to|towards?|by|on|within)"
_REL_WORDS: dict[str, str] = {
    "center": (
        rf"(?:{_AT}\s+(?:the\s+)?(?:{_SITE_NOUN}\s+)?(?:center|centre|middle|heart|core|centroid)"
        rf"(?:\s+of\s+(?:the\s+)?{_SITE_NOUN})?|centrally(?:\s+located)?|(?:a\s+)?central\s+(?:location|spot|position|area))"),
    "near_water": (
        r"(?:near|next\s+to|beside|by|close\s+to|adjacent\s+to|along|alongside|on|at|overlooking|facing|around)\s+"
        r"(?:the\s+|a\s+|our\s+)?(?:(?:existing|main|big|large|nearest)\s+)?"
        r"(?:water\s*bod(?:y|ies)|waterfront|water\s*front|water|lakes?|lakeside|lakefront|ponds?|rivers?|riverside|"
        r"riverfront|canals?|waterways?|streams?)"),
    "near_road": (
        r"(?:near|next\s+to|beside|by|close\s+to|adjacent\s+to|along|alongside|off|on|fronting)\s+"
        r"(?:the\s+|a\s+|our\s+)?(?:(?:existing|main|major|primary|big|nearest)\s+)?"
        r"(?:highways?|(?:ring|arterial|main|major|primary)\s*roads?|arterials?|bypass(?:es)?|expressways?|roads?)"),
}
for _d in ("north", "south", "east", "west"):
    _REL_WORDS[_d] = (
        rf"(?:(?:in|on|at|to|towards?|along|near|across)\s+(?:the\s+)?{_d}(?:ern)?|(?:the\s+)?{_d}ern)"
        rf"(?:[\s-]*(?:east|west|north|south)(?:ern)?)?(?:\s+(?:part|side|end|edge|portion|corner|section|half))?"
        rf"(?:\s+of\s+(?:the\s+)?{_SITE_NOUN})?")
PLACEMENT_RELATION_PATTERNS: dict[str, re.Pattern] = {
    rel: re.compile(rf"\b{w}\b", _I) for rel, w in _REL_WORDS.items()}
_REL_ALL = "|".join(f"(?:{_REL_WORDS[r]})" for r in ("center", "north", "south", "east", "west", "near_water", "near_road"))

_PL_COUNT = r"(?:(?:a|an|one)\s+)?(?:(?:more|additional|extra|new|another|separate|small|big|large)\s+)*"
# An explicit count ("2 hospitals", "three schools") is a count of facilities, not a placement: the placement
# pattern may not start right after one (so the civic-count logic keeps owning it).
_PL_NOCOUNT = (r"(?<!\d )(?<!\d)(?<!two )(?<!three )(?<!four )(?<!five )(?<!six )(?<!seven )(?<!eight )"
               r"(?<!nine )(?<!ten )")
_PL_LIST = (rf"(?:{_FAC_ALL})\b(?:\s*,\s*(?:{_FAC_ALL})\b|(?:\s+(?:and|or|plus)\s+|\s*[&+]\s*)"
            rf"(?:(?:a|an|the|one|new)\s+)?(?:{_FAC_ALL})\b)*")
_PL_BE = (r"(?:\s+(?:should\s+be|must\s+be|to\s+be|can\s+be|will\s+be|be|is|are|go|goes|placed|located|situated|built|"
          r"sited|positioned|set|put|kept|ideally|preferably))*")
_PL_A = re.compile(rf"\b{_PL_COUNT}{_PL_NOCOUNT}{_PL_LIST}{_PL_BE}\s*,?\s*(?:{_REL_ALL})\b", _I)
_PL_LEAD = (r"(?:(?:put|place|build|add|locate|site|with|have|has|there|a|an|the|one|new|our|and|should|be|is|goes|go|"
            r"lets|we|want|need|needs|can|could|please)\s+){0,4}")
_PL_B = re.compile(rf"\b(?:{_REL_ALL})\b\s*,?\s*{_PL_LEAD}{_PL_COUNT}{_PL_NOCOUNT}{_PL_LIST}", _I)


def _fac_label(word: str) -> str | None:
    """Brush label for a facility word or label (``clinic``, ``Hospital``, ``transit hub``), else None."""
    s = " ".join(str(word).split())
    for label in BRUSHES:
        if s.lower() == label.lower():
            return label
    for label, pattern in PLACEMENT_FACILITY_PATTERNS.items():
        m = pattern.search(s)
        if m and m.group(0).lower() == s.lower():
            return label
    return None


def _rel_of(span: str) -> str | None:
    hits = [(m.start(), -len(m.group(0)), rel) for rel, p in PLACEMENT_RELATION_PATTERNS.items() if (m := p.search(span))]
    return min(hits)[2] if hits else None


def _find_placements(text: str) -> tuple[list[tuple[str, str]], list[tuple[int, int]]]:
    """``(placements, spans)``: every facility+location phrase, in order, plus the text spans they consumed."""
    spans: list[tuple[int, int]] = []
    found: list[tuple[int, list[tuple[str, str]]]] = []
    for pattern in (_PL_A, _PL_B):
        for m in pattern.finditer(text):
            s, e = m.span()
            if any(s < te and ts < e for ts, te in spans):  # the first reading of a stretch of text wins
                continue
            span_text = m.group(0)
            rel = _rel_of(span_text)
            facs = []
            for label, p in PLACEMENT_FACILITY_PATTERNS.items():
                hit = p.search(span_text)
                if hit:
                    facs.append((hit.start(), label))
            if rel is None or not facs:
                continue
            spans.append((s, e))
            found.append((s, [(label, rel) for _, label in sorted(facs)]))
    ordered: list[tuple[str, str]] = []
    for _, pairs in sorted(found, key=lambda f: f[0]):
        for pair in pairs:
            if pair not in ordered:
                ordered.append(pair)
    return ordered[:MAX_PLACEMENTS], spans


@dataclass
class Extraction:
    """What was found in a prompt (before it is applied to the current settings)."""

    population: int | None = None
    shares: dict[str, float] = field(default_factory=dict)
    pattern: str | None = None
    angle: int | None = None
    spacing: int | None = None
    floors: int | None = None
    floors_label: str | None = None
    season: str | None = None
    season_note: str | None = None
    llm_fields: set[str] = field(default_factory=set)  # fields that came from the model, not the rules
    clamp_notes: dict[str, str] = field(default_factory=dict)
    # Iterative refinement: edits relative to the current settings.
    civic: dict[str, tuple[int, bool]] = field(default_factory=dict)  # key -> (count, relative to current)
    gym_parks: bool | None = None
    avoid_highways: bool | None = None
    share_deltas: dict[str, float] = field(default_factory=dict)  # percentage points, signed
    population_delta: tuple[str, float] | None = None  # ("abs", people) or ("pct", percent), signed
    placements: list[tuple[str, str]] = field(default_factory=list)  # (brush label, relation), see PLACEMENT_RELATIONS
    insight: str = ""  # the model's one-sentence trade-off insight (already sanitised)

    def recognized(self) -> list[str]:
        names = {
            "population": self.population, "shares": self.shares or None, "pattern": self.pattern,
            "angle": self.angle, "spacing": self.spacing, "floors": self.floors, "season": self.season,
            "civic": self.civic or None, "gym_parks": self.gym_parks, "avoid_highways": self.avoid_highways,
            "share_deltas": self.share_deltas or None, "population_delta": self.population_delta,
            "placements": self.placements or None,
        }
        return [k for k, v in names.items() if v is not None]


def _to_number(text: str) -> float:
    return float(text.replace(",", ""))


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _round_to(value: float, step: int) -> int:
    return int(round(value / step) * step)


def _population(text: str, ext: Extraction) -> None:
    for pattern in _POP_REL:  # "add 10k people", "increase population by 20%" change the current value
        m = pattern.search(text)
        if m:
            mult_text = (m.group("mult") or "").lower()
            sign = -1.0 if m.group("dir").lower() in _NEGATIVE_DIRS else 1.0
            num = _to_number(m.group("num"))
            if mult_text in ("%", "percent", "per cent", "per  cent") or mult_text.startswith("per"):
                ext.population_delta = ("pct", sign * num)
            else:
                ext.population_delta = ("abs", sign * num * _MULTIPLIERS.get(mult_text, 1.0))
            return
    for pattern in (_POP1, _POP2, _POP3):
        m = pattern.search(text)
        if m:
            mult = _MULTIPLIERS.get((m.group("mult") or "").lower(), 1.0)
            raw = int(round(_to_number(m.group("num")) * mult))
            low, high = POPULATION_RANGE
            ext.population = int(_clamp(raw, low, high))
            if ext.population != raw:
                ext.clamp_notes["population"] = f"you asked for {raw:,}; the allowed range is {low:,} to {high:,}"
            return


def _shares(text: str, ext: Extraction) -> None:
    taken: list[tuple[int, int]] = []

    def record(m: re.Match) -> None:
        key = next(k for k in SHARE_KEYS if m.group(k))
        ext.shares[key] = _clamp(_to_number(m.group("num")), 0, 100)

    for m in _SHARE_FWD.finditer(text):
        record(m)
        taken.append(m.span("num"))
    for m in _SHARE_REV.finditer(text):
        s, e = m.span("num")
        if any(s < te and ts < e for ts, te in taken):  # that number already belongs to a "30% parks" match
            continue
        record(m)


def _first(patterns: dict[str, re.Pattern], text: str) -> tuple[str, re.Match] | None:
    hits = [(m.start(), k, m) for k, p in patterns.items() if (m := p.search(text))]
    if not hits:
        return None
    _, key, match = min(hits, key=lambda h: h[0])
    return key, match


def _geometry(text: str, ext: Extraction) -> None:
    found = _first({"offset_grid": _PATTERN_OFFSET, "orthogonal_grid": _PATTERN_ORTHO}, text)
    if found:
        ext.pattern = found[0]

    angle: float | None = None
    for pattern in (_ANGLE_DEG, _ANGLE_VERB):
        m = pattern.search(text)
        if m:
            angle = float(m.group("n"))
            break
    if angle is None:
        if _ANGLE_ZERO.search(text):
            angle = 0.0
        elif _ANGLE_WORD.search(text):
            angle = float(DEFAULT_ROTATION_DEG)
    if angle is not None:
        low, high = ANGLE_RANGE
        angle = angle % 180 if angle > high else angle  # a 270 degree turn is a 90 degree grid
        ext.angle = int(_clamp(_round_to(angle, ANGLE_STEP), low, high))

    spacing: float | None = None
    for pattern in _SPACING_NUM:
        m = pattern.search(text)
        if m:
            spacing = float(m.group("n"))
            break
    if spacing is None:
        if _SPACING_TIGHT.search(text):
            spacing = TIGHT_SPACING_M
        elif _SPACING_WIDE.search(text):
            spacing = WIDE_SPACING_M
    if spacing is not None:
        low, high = SPACING_RANGE
        ext.spacing = int(_clamp(_round_to(spacing, SPACING_STEP), low, high))
        if ext.spacing != int(round(spacing)) and not (low <= spacing <= high and spacing % SPACING_STEP == 0):
            ext.clamp_notes["spacing"] = f"rounded from {spacing:g} m to the nearest allowed value"


def _floors(text: str, ext: Extraction) -> None:
    m = _FLOORS_NUM.search(text)
    if m:
        ext.floors, ext.floors_label = int(m.group("n")), None
        return
    m = _HEIGHT_M.search(text)  # "30 m tall buildings" -> storeys at the 3D floor height
    if m:
        ext.floors, ext.floors_label = max(1, round(float(m.group("m")) / FLOOR_HEIGHT_M)), f"{m.group('m')} m"
        return
    hits = [(h.start(), floors, label) for floors, label, p in _HEIGHT_WORDS if (h := p.search(text))]
    if hits:
        _, ext.floors, ext.floors_label = min(hits)


def _civic(text: str, ext: Extraction) -> None:
    for key, pattern in _CIVIC.items():
        m = pattern.search(text)
        if not m:
            continue
        n = m.group("n")
        count = int(n) if n and n.isdigit() else _NUMWORDS.get((n or "").lower(), 1)
        window = text[max(0, m.start() - 30): m.end()]
        relative = bool(_RELATIVE_CUE.search(window))
        ext.civic[key] = (int(_clamp(count, *CIVIC_RANGE)), relative)


def _flags(text: str, ext: Extraction) -> None:
    m = _GYM.search(text)
    if m:
        ext.gym_parks = not _GYM_NEG.search(text[max(0, m.start() - 24): m.start()])
    if _AVOID_OFF.search(text):
        ext.avoid_highways = False
    elif _AVOID_ON.search(text):
        ext.avoid_highways = True


def _relative_shares(text: str, ext: Extraction) -> None:
    for pattern in (_SHARE_REL, _SHARE_REL2):
        for m in pattern.finditer(text):
            key = next(k for k in SHARE_KEYS if m.group(k))
            sign = -1.0 if m.group("dir").lower() in _NEGATIVE_DIRS | {"less", "fewer"} else 1.0
            ext.share_deltas.setdefault(key, sign * _clamp(_to_number(m.group("num")), 0, 100))
    for key in ext.shares:  # an explicit "parks to 30%" beats a relative "parks by 10%"
        ext.share_deltas.pop(key, None)


def _season(text: str, ext: Extraction) -> None:
    if _SEASON_ALL.search(text):
        ext.season = "all"
        return
    seen = [name for name, p in _SEASON_WORDS.items() if p.search(text)]
    if len(seen) == 1:
        ext.season = seen[0]
    elif len(seen) > 1:
        ext.season = "all"
        ext.season_note = "several seasons were mentioned"


def extract_with_rules(prompt_text: str) -> Extraction:
    """Deterministic extraction of every parameter the prompt mentions."""
    text = (prompt_text or "")[:MAX_PROMPT_CHARS]
    ext = Extraction()
    # A placement phrase ("a hospital near the center", "tower in the north") is consumed whole: it must not
    # also set the hospital count, the building height ("tower") or anything else, so it is blanked out first.
    ext.placements, spans = _find_placements(text)
    if spans:
        chars = list(text)
        for start, end in spans:
            chars[start:end] = " " * (end - start)
        text = "".join(chars)
    _population(text, ext)
    _shares(text, ext)
    _relative_shares(text, ext)
    _civic(text, ext)
    _flags(text, ext)
    _geometry(text, ext)
    _floors(text, ext)
    _season(text, ext)
    return ext


# ---- Applying an extraction to the current settings ------------------------


def _largest_remainder(values: dict[str, float], total: int) -> dict[str, int]:
    """Round non-negative floats to ints that add up to exactly ``total`` (deterministic)."""
    out = {k: int(math.floor(v)) for k, v in values.items()}
    left = total - sum(out.values())
    for k in sorted(values, key=lambda k: (-(values[k] - math.floor(values[k])), k))[: max(0, left)]:
        out[k] += 1
    return out


def rebalance_shares(current: dict[str, int], explicit: dict[str, float]) -> tuple[dict[str, int], list[str]]:
    """Fix the shares the user stated and scale the others so the total is exactly 100.

    Returns ``(shares, notes)``; ``notes`` explains any scaling that was needed.
    """
    notes: list[str] = []
    fixed = {k: int(round(v)) for k, v in explicit.items()}
    others = [k for k in SHARE_KEYS if k not in fixed]
    fixed_sum = sum(fixed.values())
    out = {k: current[k] for k in SHARE_KEYS}

    if fixed_sum > 100 or (not others and fixed_sum != 100):
        if fixed_sum == 0:
            return out, notes
        notes.append(f"The shares you gave add up to {fixed_sum}%, so they were scaled to 100%.")
        scaled = _largest_remainder({k: v * 100 / fixed_sum for k, v in fixed.items()}, 100)
        out.update(scaled)
        for k in others:
            out[k] = 0
        return out, notes

    out.update(fixed)
    remaining = 100 - fixed_sum
    weights = {k: max(0, current[k]) for k in others}
    weight_sum = sum(weights.values())
    if weight_sum == 0:
        weights = {k: 1 for k in others}
        weight_sum = len(others)
    out.update(_largest_remainder({k: remaining * w / weight_sum for k, w in weights.items()}, remaining))
    return out, notes


def _coerce(value, default, kind=int):
    try:
        v = kind(value)
        return v if (kind is not float or math.isfinite(v)) else default
    except (TypeError, ValueError):
        return default


def normalize_targets(current_targets: dict | None) -> dict:
    """Current settings with missing or invalid entries replaced by the defaults."""
    src = dict(current_targets or {})
    out = dict(DEFAULTS)
    for key in ("target_population", "road_spacing_m", "road_angle_deg", "residential_floors", "commercial_floors",
                *SHARE_KEYS):
        out[key] = _coerce(src.get(key), DEFAULTS[key])
    for key in CIVIC_KEYS:
        out[key] = int(_clamp(_coerce(src.get(key), 0), *CIVIC_RANGE))
    for key in ("gym_parks", "avoid_highways"):
        out[key] = bool(src[key]) if isinstance(src.get(key), (bool, int)) and key in src else DEFAULTS[key]
    out["road_pattern"] = src.get("road_pattern") if src.get("road_pattern") in PATTERNS else DEFAULTS["road_pattern"]
    out["season"] = src.get("season") if src.get("season") in SEASONS else DEFAULTS["season"]
    return out


def _ai(ext: Extraction, name: str) -> str:
    return " (AI-assisted)" if name in ext.llm_fields else ""


def apply_extraction(current_targets: dict | None, ext: Extraction) -> tuple[dict, list[str]]:
    """New settings plus a readable list of every parameter that changed."""
    cur = normalize_targets(current_targets)
    new = dict(cur)
    changes: list[str] = []

    if ext.population is None and ext.population_delta is not None:
        kind, amount = ext.population_delta
        base = cur["target_population"]
        raw = base * (1 + amount / 100.0) if kind == "pct" else base + amount
        ext.population = int(_clamp(round(raw), *POPULATION_RANGE))
    if ext.population is not None:
        new["target_population"] = ext.population
        if ext.population != cur["target_population"]:
            note = f" ({ext.clamp_notes['population']})" if "population" in ext.clamp_notes else ""
            changes.append(f"Set target population to {ext.population:,}{note}{_ai(ext, 'population')}")

    wanted = dict(ext.shares)
    for key, delta in ext.share_deltas.items():  # "increase parks by 10%": ten points on top of the current share
        if key not in wanted:
            wanted[key] = _clamp(cur[key] + delta, 0, 100)
    if wanted:
        shares, notes = rebalance_shares({k: cur[k] for k in SHARE_KEYS}, wanted)
        explicit = [k for k in SHARE_KEYS if k in wanted]
        for k in SHARE_KEYS:
            new[k] = shares[k]
            if shares[k] == cur[k]:
                continue
            if k in explicit and not notes:
                changes.append(f"Set {SHARE_LABELS[k]} to {shares[k]}%{_ai(ext, 'shares')}")
            elif k in explicit:
                changes.append(f"Scaled {SHARE_LABELS[k]} to {shares[k]}%{_ai(ext, 'shares')}")
            else:
                changes.append(f"Re-balanced {SHARE_LABELS[k]} to {shares[k]}% so shares total 100%")
        changes.extend(notes)

    if ext.civic:
        from core.parcels import civic_requirements

        required = civic_requirements(new["target_population"])
        by_key = {"hospitals": "hospital", "police": "police", "schools": "school"}
        for key, (count, relative) in ext.civic.items():
            have = cur[key] if cur[key] > 0 else required[by_key[key]]
            value = int(_clamp(have + count if relative else count, *CIVIC_RANGE))
            new[key] = value
            if value != cur[key]:
                verb = f"Added {count} (now {value})" if relative else f"Set to {value}"
                changes.append(f"{verb}: {CIVIC_NAMES[key]}{_ai(ext, 'civic')}")
    if ext.gym_parks is not None:
        new["gym_parks"] = ext.gym_parks
        if ext.gym_parks != cur["gym_parks"]:
            changes.append(f"{'Enabled' if ext.gym_parks else 'Disabled'} gym and sports courts in parks{_ai(ext, 'gym_parks')}")
    if ext.avoid_highways is not None:
        new["avoid_highways"] = ext.avoid_highways
        if ext.avoid_highways != cur["avoid_highways"]:
            changes.append(f"{'Protecting' if ext.avoid_highways else 'Ignoring'} existing highways and rivers{_ai(ext, 'avoid_highways')}")

    if ext.pattern is not None:
        new["road_pattern"] = ext.pattern
        if ext.pattern != cur["road_pattern"]:
            changes.append(f"Set road pattern to {ext.pattern.replace('_', ' ')}{_ai(ext, 'pattern')}")
    if ext.angle is not None:
        new["road_angle_deg"] = ext.angle
        if ext.angle != cur["road_angle_deg"]:
            changes.append(f"Set road angle to {ext.angle}°{_ai(ext, 'angle')}")
    if ext.spacing is not None:
        new["road_spacing_m"] = ext.spacing
        if ext.spacing != cur["road_spacing_m"]:
            changes.append(f"Set road spacing to {ext.spacing} m{_ai(ext, 'spacing')}")

    if ext.floors is not None:
        res = int(_clamp(ext.floors, *RES_FLOORS_RANGE))
        com = int(_clamp(ext.floors, *COM_FLOORS_RANGE))
        new["residential_floors"], new["commercial_floors"] = res, com
        label = f" ({ext.floors_label})" if ext.floors_label else ""
        if res == com and (res != cur["residential_floors"] or com != cur["commercial_floors"]):
            changes.append(f"Set building height to {res} floors{label}{_ai(ext, 'floors')}")
        else:
            if res != cur["residential_floors"]:
                changes.append(f"Set residential floors to {res}{label}{_ai(ext, 'floors')}")
            if com != cur["commercial_floors"]:
                changes.append(f"Set commercial floors to {com}{label} (maximum is {COM_FLOORS_RANGE[1]})")

    if ext.season is not None:
        new["season"] = ext.season
        if ext.season != cur["season"]:
            why = f" ({ext.season_note})" if ext.season_note else ""
            changes.append(f"Set season focus to {SEASON_NAMES[ext.season]}{why}{_ai(ext, 'season')}")
    return new, changes


# ---- Optional LLM enhancement ---------------------------------------------

DEFAULT_LLM_BASE_URL = "https://api.openai.com/v1"
DEFAULT_LLM_MODEL = "gpt-4o-mini"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_MODEL = "gemini-4-hydrogen"  # if this model is unavailable the request fails and the rule parser takes over
PROVIDERS = ("openai", "gemini")
LLM_MAX_OUTPUT_TOKENS = 600
MAX_HISTORY = 3
HISTORY_LINE_CHARS = 300
MAX_INSIGHT_CHARS = 220

_SYSTEM_PROMPT = (
    "You extract urban-planning settings from one short user request. You are also given the CURRENT settings as JSON "
    "and, when present, the RECENT REQUESTS (oldest first) with what each one changed; the request may be a follow-up "
    "such as 'make it bigger' or 'actually move the school to the south' that changes only some settings. "
    "Reply with ONLY a JSON object with exactly these keys, using null for anything the request does not change or state: "
    '"target_population" (integer people, the final value), "residential_pct", "commercial_pct", "park_pct", '
    '"roads_pct" (final percentages 0-100, only if the request changes a share), '
    '"road_pattern" ("orthogonal_grid" or "offset_grid"), "road_angle_deg" (0-180), "road_spacing_m" (40-300), '
    '"floors" (integer storeys: high-rise 8, mid-rise 4, low-rise or villas 2), '
    '"season" ("monsoon", "summer", "winter" or "all"), '
    '"hospitals", "police_stations", "schools" (integer FINAL totals wanted, counting what the current settings '
    'already have; 0 or null when not mentioned), "gym_parks" (true/false), '
    '"avoid_highways" (true to keep existing highways and rivers clear, false to ignore them), '
    '"placements" (an array of {"facility", "location"} for every request to put a facility at a place, such as '
    '"hospital near the center" or "park near the lake"; "facility" is one of the structure names in the schema, '
    '"location" is one of center, north, south, east, west, near_water, near_road; use [] when none), '
    'and "tradeoff_insight" (exactly ONE short sentence, at most 200 characters, on the urban-planning impact or '
    "trade-off of the change; null when nothing changes). "
    "Do not invent values and do not add commentary."
)


def llm_response_schema(gemini: bool = False) -> dict:
    """JSON schema of the model's reply. ``gemini=True`` uses Gemini's upper-case OpenAPI type names."""
    def t(name: str) -> str:
        return name.upper() if gemini else name

    def number(kind: str = "number") -> dict:
        return {"type": t(kind), "nullable": True}

    return {
        "type": t("object"),
        "properties": {
            "target_population": number("integer"),
            "residential_pct": number(), "commercial_pct": number(), "park_pct": number(), "roads_pct": number(),
            "road_pattern": {"type": t("string"), "enum": list(PATTERNS), "nullable": True},
            "road_angle_deg": number(), "road_spacing_m": number(), "floors": number("integer"),
            "season": {"type": t("string"), "enum": list(SEASONS), "nullable": True},
            "hospitals": number("integer"), "police_stations": number("integer"), "schools": number("integer"),
            "gym_parks": {"type": t("boolean"), "nullable": True},
            "avoid_highways": {"type": t("boolean"), "nullable": True},
            "placements": {
                "type": t("array"),
                "items": {
                    "type": t("object"),
                    "properties": {
                        "facility": {"type": t("string"), "enum": list(BRUSHES)},
                        "location": {"type": t("string"), "enum": list(PLACEMENT_RELATIONS)},
                    },
                    "required": ["facility", "location"],
                },
            },
            "tradeoff_insight": {"type": t("string"), "nullable": True},
        },
    }


@dataclass(frozen=True)
class LLMConfig:
    api_key: str
    base_url: str = DEFAULT_LLM_BASE_URL
    model: str = DEFAULT_LLM_MODEL
    timeout_s: float = 15.0
    provider: str = "openai"  # "openai" (any OpenAI-compatible service) or "gemini"

    def __repr__(self) -> str:  # never print the key
        return f"LLMConfig(provider={self.provider!r}, base_url={self.base_url!r}, model={self.model!r})"


def config_for_key(api_key: str, base_url: str | None = None, model: str | None = None,
                   provider: str | None = None) -> LLMConfig:
    """LLMConfig for a key; Google keys (``AIza...``) or ``provider="gemini"`` select Gemini."""
    gemini = (provider or ("gemini" if api_key.startswith("AIza") else "openai")) == "gemini"
    return LLMConfig(
        api_key=api_key,
        base_url=base_url or (GEMINI_BASE_URL if gemini else DEFAULT_LLM_BASE_URL),
        model=model or (GEMINI_MODEL if gemini else DEFAULT_LLM_MODEL),
        provider="gemini" if gemini else "openai",
    )


Transport = Callable[[LLMConfig, str, str], str]


def _check_base_url(url: str) -> None:
    """Refuse to send an API key over plain http (localhost excepted)."""
    local = re.match(r"^http://(localhost|127\.0\.0\.1)(:\d+)?(/|$)", url, _I)
    if not (url.lower().startswith("https://") or local):
        raise ValueError("LLM base URL must use https")


def _post_json(url: str, headers: dict, body: dict, timeout_s: float) -> dict:
    request = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"), method="POST",
        headers={"Content-Type": "application/json", **headers},
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:  # noqa: S310 (https enforced by caller)
        return json.loads(response.read(1_000_000))


def build_llm_request(config: LLMConfig, system_prompt: str, user_text: str) -> tuple[str, dict, dict]:
    """``(url, headers, body)`` of the structured-JSON request for the configured provider (no network).

    Gemini uses the native ``generateContent`` API with a strict ``response_schema``. OpenAI-compatible servers
    keep ``json_object`` mode (the widest compatibility) and get the JSON schema as text in the system prompt.
    The API key only ever appears in a header.
    """
    base = config.base_url.rstrip("/")
    if config.provider == "gemini":
        body = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_text}]}],
            "generationConfig": {
                "temperature": 0, "maxOutputTokens": LLM_MAX_OUTPUT_TOKENS,
                "response_mime_type": "application/json", "response_schema": llm_response_schema(gemini=True),
            },
        }
        return f"{base}/models/{config.model}:generateContent", {"x-goog-api-key": config.api_key}, body
    schema_text = json.dumps(llm_response_schema(), separators=(",", ":"))
    body = {
        "model": config.model,
        "temperature": 0,
        "max_tokens": LLM_MAX_OUTPUT_TOKENS,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": f"{system_prompt}\nJSON schema of the reply: {schema_text}"},
                     {"role": "user", "content": user_text}],
    }
    return f"{base}/chat/completions", {"Authorization": f"Bearer {config.api_key}"}, body


def _http_transport(config: LLMConfig, system_prompt: str, user_text: str) -> str:
    """Send the structured-JSON request to the configured provider; returns the model's text."""
    _check_base_url(config.base_url)
    url, headers, body = build_llm_request(config, system_prompt, user_text)
    payload = _post_json(url, headers, body, config.timeout_s)
    if config.provider == "gemini":
        return payload["candidates"][0]["content"]["parts"][0]["text"]
    return payload["choices"][0]["message"]["content"]


def sanitize_insight(text: object) -> str:
    """One plain sentence of at most ``MAX_INSIGHT_CHARS`` characters (no markup), or ``""``."""
    if not isinstance(text, str):
        return ""
    clean = re.sub(r"[<>`*#]", "", text)
    clean = " ".join(clean.split())
    m = re.match(r"(.+?[.!?])(?:\s|$)", clean)
    sentence = m.group(1) if m else clean
    if len(sentence) > MAX_INSIGHT_CHARS:
        sentence = sentence[: MAX_INSIGHT_CHARS - 1].rsplit(" ", 1)[0].rstrip(" ,;:-")
        sentence = sentence.rstrip(".!?") + "."
    if sentence and sentence[-1] not in ".!?":
        sentence += "."
    return sentence if re.search(r"[A-Za-z]", sentence) else ""


def sanitize_llm_fields(raw: object) -> Extraction:
    """Turn a model's JSON into a validated Extraction: unknown keys dropped, values clamped."""
    ext = Extraction()
    if not isinstance(raw, dict):
        return ext

    def num(key):
        v = raw.get(key)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            return None
        return float(v)

    if (v := num("target_population")) is not None:
        ext.population = int(_clamp(round(v), *POPULATION_RANGE))
    for key in SHARE_KEYS:
        if (v := num(key)) is not None:
            ext.shares[key] = _clamp(v, 0, 100)
    if raw.get("road_pattern") in PATTERNS:
        ext.pattern = raw["road_pattern"]
    if (v := num("road_angle_deg")) is not None:
        ext.angle = int(_clamp(_round_to(v % 180 if v > 180 else v, ANGLE_STEP), *ANGLE_RANGE))
    if (v := num("road_spacing_m")) is not None:
        ext.spacing = int(_clamp(_round_to(v, SPACING_STEP), *SPACING_RANGE))
    if (v := num("floors")) is not None:
        ext.floors = int(_clamp(round(v), 1, RES_FLOORS_RANGE[1]))
    if raw.get("season") in SEASONS:
        ext.season = raw["season"]
    for key, name in (("hospitals", "hospitals"), ("police_stations", "police"), ("schools", "schools")):
        if (v := num(key)) is not None and v >= 1:  # the model gives final totals: absolute, not relative
            ext.civic[name] = (int(_clamp(round(v), *CIVIC_RANGE)), False)
    for key in ("gym_parks", "avoid_highways"):
        if isinstance(raw.get(key), bool):
            setattr(ext, key, raw[key])
    items = raw.get("placements")
    for item in items if isinstance(items, list) else []:
        if len(ext.placements) >= MAX_PLACEMENTS:
            break
        if not isinstance(item, dict) or not isinstance(item.get("facility"), str) or not isinstance(item.get("location"), str):
            continue
        label = _fac_label(item["facility"])
        relation = re.sub(r"[\s-]+", "_", item["location"].strip().lower())
        if label in BRUSHES and relation in PLACEMENT_RELATIONS and (label, relation) not in ext.placements:
            ext.placements.append((label, relation))
    ext.insight = sanitize_insight(raw.get("tradeoff_insight"))
    return ext


def _json_object(text: str) -> object:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in the reply")
    return json.loads(text[start : end + 1])


def _state_summary(current_targets: dict | None) -> str:
    """The current sidebar settings as compact JSON, so a follow-up prompt can refer to them."""
    cur = normalize_targets(current_targets)
    return json.dumps({k: cur[k] for k in DEFAULTS}, sort_keys=True)


def _clean_history_text(value: object, limit: int) -> str:
    text = re.sub(r"[<>\x00-\x1f]", " ", value if isinstance(value, str) else "")
    text = " ".join(text.replace('"', "'").split())
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def history_text(history: list[dict] | None) -> str:
    """Prompt block for the last ``MAX_HISTORY`` requests (oldest first), or ``""``.

    ``history`` items are ``{"prompt": str, "summary": str}``. Each line is sanitised and at most
    ``HISTORY_LINE_CHARS`` characters, so earlier requests can never swamp the prompt.
    """
    items = [h for h in (history or []) if isinstance(h, dict)][-MAX_HISTORY:]
    lines = []
    for i, item in enumerate(items, start=1):
        prefix = f'{i}) "'
        prompt = _clean_history_text(item.get("prompt"), 140)
        summary = _clean_history_text(item.get("summary"), 120) or "nothing"
        line = f'{prefix}{prompt}" -> changed: {summary}'
        lines.append(line if len(line) <= HISTORY_LINE_CHARS else line[: HISTORY_LINE_CHARS - 3] + "...")
    return "RECENT REQUESTS (oldest first): " + " | ".join(lines) if lines else ""


def extract_with_llm(
    prompt_text: str, config: LLMConfig, transport: Transport | None = None, current_targets: dict | None = None,
    history: list[dict] | None = None,
) -> Extraction:
    """Ask the model for the settings in a prompt (given the current settings). Raises on any failure."""
    block = history_text(history)
    user = (f"CURRENT settings: {_state_summary(current_targets)}\n" + (block + "\n" if block else "")
            + f"REQUEST: {(prompt_text or '')[:MAX_PROMPT_CHARS]}")
    reply = (transport or _http_transport)(config, _SYSTEM_PROMPT, user)
    return sanitize_llm_fields(_json_object(reply))


def merge_extractions(rules: Extraction, llm: Extraction) -> Extraction:
    """Rule-based values win; the model only fills what the rules did not find."""
    merged = Extraction(**{k: getattr(rules, k) for k in (
        "population", "pattern", "angle", "spacing", "floors", "floors_label", "season", "season_note",
        "gym_parks", "avoid_highways", "population_delta")})
    merged.shares = dict(rules.shares)
    merged.share_deltas = dict(rules.share_deltas)
    merged.civic = dict(rules.civic)
    merged.clamp_notes = dict(rules.clamp_notes)
    merged.placements = list(rules.placements)
    merged.insight = llm.insight or rules.insight
    pairs = [("population", "population"), ("pattern", "pattern"), ("angle", "angle"),
             ("spacing", "spacing"), ("floors", "floors"), ("season", "season"),
             ("gym_parks", "gym_parks"), ("avoid_highways", "avoid_highways")]
    for name, attr in pairs:
        if getattr(merged, attr) is None and getattr(llm, attr) is not None:
            if attr == "population" and merged.population_delta is not None:
                continue  # the rules read a relative change ("add 10k people"); keep it
            setattr(merged, attr, getattr(llm, attr))
            merged.llm_fields.add(name)
    for key, value in llm.shares.items():
        if key not in merged.shares and key not in merged.share_deltas:
            merged.shares[key] = value
            merged.llm_fields.add("shares")
    for key, value in llm.civic.items():
        if key not in merged.civic:
            merged.civic[key] = value
            merged.llm_fields.add("civic")
    for pair in llm.placements:
        if pair not in merged.placements and len(merged.placements) < MAX_PLACEMENTS:
            merged.placements.append(pair)
            merged.llm_fields.add("placements")
    return merged


# ---- Public API ------------------------------------------------------------


RULE_MODE, LLM_MODE = "Built-in Rule Parser", "LLM AI Mode"

# Settings shown as "Label: before -> after" in the interpretation box: key -> (label, formatter)
_PERCENT = lambda v: f"{v}%"  # noqa: E731
BEFORE_AFTER_FIELDS = {
    "target_population": ("Population", lambda v: f"{int(v):,}"),
    "residential_pct": ("Residential", _PERCENT),
    "commercial_pct": ("Commercial", _PERCENT),
    "park_pct": ("Parks", _PERCENT),
    "roads_pct": ("Roads and utilities", _PERCENT),
    "road_pattern": ("Road pattern", lambda v: str(v).replace("_", " ")),
    "road_spacing_m": ("Road spacing", lambda v: f"{v} m"),
    "road_angle_deg": ("Road angle", lambda v: f"{v}°"),
    "residential_floors": ("Residential floors", str),
    "commercial_floors": ("Commercial floors", str),
    "hospitals": ("Hospitals", lambda v: "automatic" if not v else str(v)),
    "police": ("Police stations", lambda v: "automatic" if not v else str(v)),
    "schools": ("Schools", lambda v: "automatic" if not v else str(v)),
    "gym_parks": ("Park gyms", lambda v: "on" if v else "off"),
    "avoid_highways": ("Protect highways and rivers", lambda v: "on" if v else "off"),
    "season": ("Season", lambda v: SEASON_NAMES.get(v, str(v))),
}


def before_after(old_targets: dict | None, new_targets: dict) -> list[tuple[str, str, str]]:
    """``(label, before, after)`` for every setting the prompt changed."""
    old = normalize_targets(old_targets)
    rows = []
    for key, (label, fmt) in BEFORE_AFTER_FIELDS.items():
        if old.get(key) != new_targets.get(key):
            rows.append((label, fmt(old[key]), fmt(new_targets[key])))
    return rows


# ---- Words the parser did not understand ------------------------------------------------------------------


def _all_patterns() -> list[re.Pattern]:
    """Every compiled pattern the rule parser uses (module level, including those in lists and dicts)."""
    found: list[re.Pattern] = []

    def visit(obj):
        if isinstance(obj, re.Pattern):
            found.append(obj)
        elif isinstance(obj, dict):
            for v in obj.values():
                visit(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                visit(v)

    for name, value in list(globals().items()):
        if name.startswith("_") and not name.startswith("__"):
            visit(value)
    return found


_FILLER_WORDS = set("""a an the and or but with without for of to in on at by from as is are be been being it its this that
these those i we you they me us my our your their please can could would should will shall let lets make makes made want
wants need needs like love give get set put have has had do does don't dont just also then so very really more most some any
all each every into onto over under about around up out if when where which who what how not no yes ok okay thanks thank
design build create plan generate show use using used add keep new town city neighborhood neighbourhood layout area site
land zone zones place plot plots there here than too much many few lot lots bit little kind sort type
grid grids block blocks street streets road roads network wide wider tight tighter narrow large small big hub center centre
suburban suburb urban eco village district community resilient oriented focused based friendly style type mixed""".split())
LOCATION_PHRASE = re.compile(
    r"\b(?:near|next\s+to|beside|close\s+to|adjacent\s+to|around|along|opposite|behind|facing|by)\s+"
    r"(?:the\s+|a\s+|an\s+|my\s+|our\s+)?[a-z][\w'-]*(?:\s+(?!and\b|or\b|with\b|for\b)[a-z][\w'-]*)?", re.IGNORECASE)
WORD_TOKEN = re.compile(r"[A-Za-z][A-Za-z'-]*")
MAX_UNRECOGNIZED = 6


def unrecognized_notes(prompt_text: str) -> list[str]:
    """Plain-language notes for the parts of the prompt no rule understood.

    Every span the rule patterns match is blanked out; locations ("near the lake") get a hint to use the map click
    tool, any other leftover words are listed as not applied. Numbers and filler words are ignored.
    """
    text = (prompt_text or "")[:MAX_PROMPT_CHARS]
    if not text.strip():
        return []
    masked = list(text)
    for pattern in _all_patterns():
        for m in pattern.finditer(text):
            for i in range(m.start(), m.end()):
                masked[i] = " "
    residue = "".join(masked)
    notes: list[str] = []
    for m in LOCATION_PHRASE.finditer(residue):
        phrase = " ".join(m.group(0).split())
        what = phrase.split()[-1]
        notes.append(f"Note: '{phrase}' wasn't applied. Use the map click tool to place a plot near the {what}.")
        residue = residue[:m.start()] + " " * (m.end() - m.start()) + residue[m.end():]
    chunk: list[str] = []
    chunks: list[str] = []
    for token in re.split(r"([^A-Za-z'-]+)", residue):
        if WORD_TOKEN.fullmatch(token) and not all(part in _FILLER_WORDS for part in token.lower().split("-")):
            chunk.append(token)
        elif token and not WORD_TOKEN.fullmatch(token) and re.search(r"[,.;:!?]", token):
            if chunk:
                chunks.append(" ".join(chunk))
            chunk = []
        elif WORD_TOKEN.fullmatch(token or "") and chunk:
            chunks.append(" ".join(chunk))
            chunk = []
    if chunk:
        chunks.append(" ".join(chunk))
    for c in chunks:
        notes.append(f"Note: '{c}' wasn't recognized, so it was not applied. Set it in the sidebar instead.")
    return notes[:MAX_UNRECOGNIZED]


@dataclass
class ParseResult:
    targets: dict
    changes: list[str]
    recognized: list[str]  # which kinds of settings were found (even if unchanged)
    llm_used: bool = False
    llm_error: str | None = None  # short, key-free reason when the model could not be used
    mode: str = RULE_MODE  # RULE_MODE or LLM_MODE
    before_after: list = field(default_factory=list)  # (label, before, after) for each changed setting
    unrecognized: list = field(default_factory=list)  # plain notes on words that were not understood
    placements: list = field(default_factory=list)  # {"brush", "relation", "label"} for each "X near Y" request
    insight: str = ""  # one-sentence trade-off insight ("" when nothing changed)


# ---- Trade-off insight -------------------------------------------------------------------------------------

_SHARE_UP = {
    "park_pct": "More park land cuts runoff and heat but takes land from housing, so residential capacity will fall.",
    "residential_pct": "A bigger residential share adds homes and capacity but leaves less land for parks and jobs, so heat and runoff need watching.",
    "commercial_pct": "More commercial land brings jobs and services closer but adds traffic and takes space from housing.",
    "roads_pct": "A larger roads and utilities share improves access and drainage routes but uses land that could hold homes or green space.",
}
_SHARE_DOWN = {
    "park_pct": "Less park land frees space for buildings but raises runoff and urban heat, so cooling and drainage will suffer.",
    "residential_pct": "A smaller residential share frees land for other uses but lowers housing capacity for the target population.",
    "commercial_pct": "Less commercial land leaves more room for homes and parks but residents will travel farther for jobs and shops.",
    "roads_pct": "A smaller roads and utilities share saves land but may squeeze access, drainage and parking.",
}
_PLACEMENT_EFFECT = {
    "center": "gives most residents short trips but uses prime central land",
    "north": "serves that side best but leaves the opposite side with longer trips",
    "south": "serves that side best but leaves the opposite side with longer trips",
    "east": "serves that side best but leaves the opposite side with longer trips",
    "west": "serves that side best but leaves the opposite side with longer trips",
    "near_water": "adds an amenity and drainage buffer but needs care about flood risk",
    "near_road": "improves access but exposes it to noise and air pollution",
}
_SEASON_INSIGHT = {
    "monsoon": "Planning for monsoon puts drainage and flood risk first, which can mean more open land and less building area.",
    "summer": "Planning for summer heat favors shade and green cover, which can mean fewer buildings on the same land.",
    "winter": "Planning for winter sun favors spacing and orientation for sunlight, which can limit building height and density.",
    "all": "The all-seasons view balances heat, rain and sun but hides how each season performs on its own.",
}


def local_insight(old_targets: dict | None, new_targets: dict, placements: list | None = None) -> str:
    """Deterministic one-sentence planning trade-off for the most significant change ("" when nothing changed).

    Priority: population, the largest land-use share move, building height, placements, civic counts, road
    layout, season, then the park-gym and protection flags.
    """
    old = normalize_targets(old_targets)
    new = normalize_targets(new_targets)
    pop_old, pop_new = old["target_population"], new["target_population"]
    if pop_new != pop_old:
        if pop_new > pop_old:
            return "More residents need more housing floor area, so check that roads, schools and hospitals keep up."
        return "A smaller population eases pressure on housing and services but can leave new infrastructure under-used."
    deltas = {k: new[k] - old[k] for k in SHARE_KEYS if new[k] != old[k]}
    if deltas:
        key = max(sorted(deltas), key=lambda k: abs(deltas[k]))
        return (_SHARE_UP if deltas[key] > 0 else _SHARE_DOWN)[key]
    floors_old = old["residential_floors"] + old["commercial_floors"]
    floors_new = new["residential_floors"] + new["commercial_floors"]
    if floors_new != floors_old:
        if floors_new > floors_old:
            return "Taller buildings fit more people on less land and free space for parks, but they cast longer shadows and raise street-level density."
        return "Lower buildings feel more human-scaled and cast shorter shadows, but they need more land to house the same people."
    if placements:
        first = placements[0]
        brush, relation = (first["brush"], first["relation"]) if isinstance(first, dict) else first
        if brush == "No-Build Zone":
            return f"Keeping land clear {relation_label(relation)} protects it from building but removes that land from development."
        name = " ".join(w if w.isupper() else w.lower() for w in short_brush_name(brush).split())
        return f"Putting the {name} {relation_label(relation)} {_PLACEMENT_EFFECT[relation]}."
    civic_old = [old[k] for k in CIVIC_KEYS]
    civic_new = [new[k] for k in CIVIC_KEYS]
    if civic_new != civic_old:
        if all(o > 0 for o in civic_old) and all(n >= o for n, o in zip(civic_new, civic_old)):
            return "More civic facilities improve access to care, safety and schooling but take land and add running costs."
        if all(n > 0 for n in civic_new) and all(n <= o for n, o in zip(civic_new, civic_old)) and all(o > 0 for o in civic_old):
            return "Fewer civic facilities free land but residents will travel farther for care, safety and schooling."
        return "Fixing the number of civic facilities gives direct control over access to services but replaces sizing by population."
    if old["road_spacing_m"] != new["road_spacing_m"]:
        if new["road_spacing_m"] > old["road_spacing_m"]:
            return "Wider blocks leave more room for buildings and green space but lengthen walking trips between destinations."
        return "Tighter blocks shorten walking trips and improve connectivity but add road area that eats into developable land."
    if old["road_pattern"] != new["road_pattern"]:
        if new["road_pattern"] == "offset_grid":
            return "An offset grid slows traffic at junctions and improves safety but makes routes less direct."
        return "A regular orthogonal grid keeps routes direct and easy to navigate but lets traffic cross junctions faster."
    if old["road_angle_deg"] != new["road_angle_deg"]:
        return "Rotating the grid changes sun and wind exposure for buildings and can lengthen or shorten routes along the main axes."
    if old["season"] != new["season"]:
        return _SEASON_INSIGHT[new["season"]]
    if old["gym_parks"] != new["gym_parks"]:
        if new["gym_parks"]:
            return "Adding gyms and courts to parks encourages activity but uses part of the green space."
        return "Dropping park gyms keeps more green cover but gives residents fewer places to exercise."
    if old["avoid_highways"] != new["avoid_highways"]:
        if new["avoid_highways"]:
            return "Protecting highways and rivers cuts flood and noise risk but removes some land from development."
        return "Ignoring highways and rivers frees land for buildings but exposes residents to flood, noise and traffic."
    return ""


def _placement_dicts(pairs: list[tuple[str, str]]) -> list[dict]:
    return [{"brush": b, "relation": r, "label": placement_label(b, r)} for b, r in pairs]


def parse_planning_prompt_ex(
    prompt_text: str,
    current_targets: dict | None,
    api_key: str | None = None,
    llm_config: LLMConfig | None = None,
    llm_transport: Transport | None = None,
    history: list[dict] | None = None,
) -> ParseResult:
    """Full result of parsing, including whether the optional model was used.

    ``history`` is the list of earlier requests ``{"prompt": str, "summary": str}``; only the last three are sent
    to the model, so follow-ups such as "make it bigger" can be resolved. The rule parser ignores it.
    """
    text = prompt_text if isinstance(prompt_text, str) else ""
    ext = extract_with_rules(text)
    llm_used, llm_error = False, None
    config = llm_config or (config_for_key(api_key.strip()) if api_key and api_key.strip() else None)
    if config is not None and text.strip():
        try:
            ext = merge_extractions(ext, extract_with_llm(text, config, llm_transport, current_targets, history))
            llm_used = True
        except urllib.error.HTTPError as exc:
            llm_error = f"AI parsing unavailable (HTTP {exc.code}); used the built-in parser."
        except Exception as exc:  # noqa: BLE001 - any failure falls back; never echo details (they may hold secrets)
            llm_error = f"AI parsing unavailable ({type(exc).__name__}); used the built-in parser."
    targets, changes = apply_extraction(current_targets, ext)
    placements = _placement_dicts(ext.placements)
    insight = (ext.insight if llm_used and ext.insight else "") or local_insight(current_targets, targets, placements)
    return ParseResult(
        targets, changes, ext.recognized(), llm_used, llm_error,
        mode=LLM_MODE if llm_used else RULE_MODE,
        before_after=before_after(current_targets, targets),
        unrecognized=unrecognized_notes(text),
        placements=placements,
        insight=insight,
    )


def parse_planning_prompt(
    prompt_text: str,
    current_targets: dict,
    api_key: str | None = None,
    llm_config: LLMConfig | None = None,
    llm_transport: Transport | None = None,
) -> tuple[dict, list[str]]:
    """Parse a plain-English layout request.

    Returns ``(updated_targets, changes)``: the full parameter dictionary and a
    readable line for every parameter that changed, such as
    ``["Set target population to 50,000", "Set park share to 30%"]``. The
    optional ``api_key`` enables LLM enhancement; blank means the built-in
    parser only. ``current_targets`` is never modified; missing or invalid
    entries fall back to ``DEFAULTS``.
    """
    result = parse_planning_prompt_ex(prompt_text, current_targets, api_key, llm_config, llm_transport)
    return result.targets, result.changes
