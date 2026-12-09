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
}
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

    def recognized(self) -> list[str]:
        names = {
            "population": self.population, "shares": self.shares or None, "pattern": self.pattern,
            "angle": self.angle, "spacing": self.spacing, "floors": self.floors, "season": self.season,
        }
        return [k for k, v in names.items() if v is not None]


def _to_number(text: str) -> float:
    return float(text.replace(",", ""))


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _round_to(value: float, step: int) -> int:
    return int(round(value / step) * step)


def _population(text: str, ext: Extraction) -> None:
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
    hits = [(h.start(), floors, label) for floors, label, p in _HEIGHT_WORDS if (h := p.search(text))]
    if hits:
        _, ext.floors, ext.floors_label = min(hits)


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
    _population(text, ext)
    _shares(text, ext)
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

    if ext.population is not None:
        new["target_population"] = ext.population
        if ext.population != cur["target_population"]:
            note = f" ({ext.clamp_notes['population']})" if "population" in ext.clamp_notes else ""
            changes.append(f"Set target population to {ext.population:,}{note}{_ai(ext, 'population')}")

    if ext.shares:
        shares, notes = rebalance_shares({k: cur[k] for k in SHARE_KEYS}, ext.shares)
        explicit = [k for k in SHARE_KEYS if k in ext.shares]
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

_SYSTEM_PROMPT = (
    "You extract urban-planning settings from one short user request. Reply with ONLY a JSON object with "
    "exactly these keys, using null for anything the request does not state: "
    '"target_population" (integer people), "residential_pct", "commercial_pct", "park_pct", "roads_pct" '
    "(numbers 0-100, only if a percentage is stated), "
    '"road_pattern" ("orthogonal_grid" or "offset_grid"), "road_angle_deg" (0-180), "road_spacing_m" (40-300), '
    '"floors" (integer storeys: high-rise 8, mid-rise 4, low-rise or villas 2), '
    '"season" ("monsoon", "summer", "winter" or "all"). Do not invent values and do not add commentary.'
)


@dataclass(frozen=True)
class LLMConfig:
    api_key: str
    base_url: str = DEFAULT_LLM_BASE_URL
    model: str = DEFAULT_LLM_MODEL
    timeout_s: float = 15.0

    def __repr__(self) -> str:  # never print the key
        return f"LLMConfig(base_url={self.base_url!r}, model={self.model!r})"


Transport = Callable[[LLMConfig, str, str], str]


def _check_base_url(url: str) -> None:
    """Refuse to send an API key over plain http (localhost excepted)."""
    local = re.match(r"^http://(localhost|127\.0\.0\.1)(:\d+)?(/|$)", url, _I)
    if not (url.lower().startswith("https://") or local):
        raise ValueError("LLM base URL must use https")


def _http_transport(config: LLMConfig, system_prompt: str, user_text: str) -> str:
    _check_base_url(config.base_url)
    body = json.dumps(
        {
            "model": config.model,
            "temperature": 0,
            "max_tokens": 300,
            "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_text}],
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        config.base_url.rstrip("/") + "/chat/completions",
        data=body,
        method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {config.api_key}"},
    )
    with urllib.request.urlopen(request, timeout=config.timeout_s) as response:  # noqa: S310 (https enforced above)
        payload = json.loads(response.read(1_000_000))
    return payload["choices"][0]["message"]["content"]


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
    return ext


def _json_object(text: str) -> object:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in the reply")
    return json.loads(text[start : end + 1])


def extract_with_llm(prompt_text: str, config: LLMConfig, transport: Transport | None = None) -> Extraction:
    """Ask the model for the settings in a prompt. Raises on any failure."""
    reply = (transport or _http_transport)(config, _SYSTEM_PROMPT, (prompt_text or "")[:MAX_PROMPT_CHARS])
    return sanitize_llm_fields(_json_object(reply))


def merge_extractions(rules: Extraction, llm: Extraction) -> Extraction:
    """Rule-based values win; the model only fills what the rules did not find."""
    merged = Extraction(**{k: getattr(rules, k) for k in (
        "population", "pattern", "angle", "spacing", "floors", "floors_label", "season", "season_note")})
    merged.shares = dict(rules.shares)
    merged.clamp_notes = dict(rules.clamp_notes)
    pairs = [("population", "population"), ("pattern", "pattern"), ("angle", "angle"),
             ("spacing", "spacing"), ("floors", "floors"), ("season", "season")]
    for name, attr in pairs:
        if getattr(merged, attr) is None and getattr(llm, attr) is not None:
            setattr(merged, attr, getattr(llm, attr))
            merged.llm_fields.add(name)
    for key, value in llm.shares.items():
        if key not in merged.shares:
            merged.shares[key] = value
            merged.llm_fields.add("shares")
    return merged


# ---- Public API ------------------------------------------------------------


@dataclass
class ParseResult:
    targets: dict
    changes: list[str]
    recognized: list[str]  # which kinds of settings were found (even if unchanged)
    llm_used: bool = False
    llm_error: str | None = None  # short, key-free reason when the model could not be used


def parse_planning_prompt_ex(
    prompt_text: str,
    current_targets: dict | None,
    api_key: str | None = None,
    llm_config: LLMConfig | None = None,
    llm_transport: Transport | None = None,
) -> ParseResult:
    """Full result of parsing, including whether the optional model was used."""
    text = prompt_text if isinstance(prompt_text, str) else ""
    ext = extract_with_rules(text)
    llm_used, llm_error = False, None
    config = llm_config or (LLMConfig(api_key=api_key) if api_key and api_key.strip() else None)
    if config is not None and text.strip():
        try:
            ext = merge_extractions(ext, extract_with_llm(text, config, llm_transport))
            llm_used = True
        except urllib.error.HTTPError as exc:
            llm_error = f"AI parsing unavailable (HTTP {exc.code}); used the built-in parser."
        except Exception as exc:  # noqa: BLE001 - any failure falls back; never echo details (they may hold secrets)
            llm_error = f"AI parsing unavailable ({type(exc).__name__}); used the built-in parser."
    targets, changes = apply_extraction(current_targets, ext)
    return ParseResult(targets, changes, ext.recognized(), llm_used, llm_error)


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
