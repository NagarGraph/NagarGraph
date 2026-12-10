"""Natural-language prompt parser: hand-checked extraction, share re-balancing and fallbacks."""

import copy
import json

import pytest

from core import prompt_parser as pp
from core.prompt_parser import (
    DEFAULTS,
    SHARE_KEYS,
    LLMConfig,
    parse_planning_prompt,
    parse_planning_prompt_ex,
    rebalance_shares,
    sanitize_llm_fields,
)

CUR = dict(DEFAULTS)  # population 40,000; shares 50/15/15/20; orthogonal, 120 m, 0 degrees; 4/3 floors; all seasons


def shares(t):
    return [t[k] for k in SHARE_KEYS]


# ---- population ------------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("a town of 50k", 50_000),
        ("50k people", 50_000),
        ("50,000 people", 50_000),
        ("population 35000", 35_000),
        ("population of 35,000", 35_000),
        ("for 1.5 lakh residents", 150_000),
        ("1,50,000 inhabitants", 150_000),
        ("2 lakh people", 200_000),
        ("home to 0.5 million people", 500_000),
        ("12.5k citizens", 12_500),
    ],
)
def test_population_formats(text, expected):
    targets, changes = parse_planning_prompt(text, CUR)
    assert targets["target_population"] == expected
    assert changes[0] == f"Set target population to {expected:,}"


def test_population_is_clamped_and_says_so():
    targets, changes = parse_planning_prompt("a city of 5 million people", CUR)
    assert targets["target_population"] == 1_000_000
    assert "5,000,000" in changes[0] and "allowed range" in changes[0]
    assert parse_planning_prompt("a hamlet of 200 people", CUR)[0]["target_population"] == 1_000


def test_numbers_that_are_not_population_are_ignored():
    targets, _ = parse_planning_prompt("30% parks with wide 150m blocks and 4 floors", CUR)
    assert targets["target_population"] == 40_000


# ---- land-use shares -------------------------------------------------------


def test_single_share_rebalances_the_rest_proportionally():
    # parks 30 -> 70 left over 50:15:20 = 41.18 / 12.35 / 16.47 -> 41 / 12 / 16, remainder to the largest fraction (roads)
    targets, changes = parse_planning_prompt("30% parks", CUR)
    assert shares(targets) == [41, 12, 30, 17]
    assert sum(shares(targets)) == 100
    assert "Set park share to 30%" in changes
    assert "Re-balanced residential share to 41% so shares total 100%" in changes


def test_two_shares_split_the_remainder_by_current_ratio():
    # 60 + 15 fixed; 25 left over park 15 : roads 20 = 10.71 / 14.29 -> 11 / 14
    targets, _ = parse_planning_prompt("60% residential and 15% commercial", CUR)
    assert shares(targets) == [60, 15, 11, 14]


@pytest.mark.parametrize(
    "text",
    [
        "30% parks",
        "30 percent green space",
        "parks 30%",
        "park share of 30%",
        "30% of the land for parks",
        "30 per cent open space",
    ],
)
def test_share_phrasings(text):
    assert parse_planning_prompt(text, CUR)[0]["park_pct"] == 30


@pytest.mark.parametrize(
    "text, key",
    [("40% housing", "residential_pct"), ("25% retail", "commercial_pct"), ("30% roads", "roads_pct")],
)
def test_share_synonyms(text, key):
    assert parse_planning_prompt(text, CUR)[0][key] == int(text.split("%")[0])


def test_all_four_shares_stated_exactly():
    targets, changes = parse_planning_prompt("40% residential, 20% commercial, 25% parks, 15% roads", CUR)
    assert shares(targets) == [40, 20, 25, 15]
    assert not any("Scaled" in c or "scaled" in c for c in changes)


def test_shares_over_100_are_scaled_and_explained():
    # 60 + 20 + 30 = 110 -> 54.5 / 18.2 / 27.3 -> 54 / 18 / 27 + remainder to residential; roads 0
    targets, changes = parse_planning_prompt("60% residential, 20% commercial, 30% parks", CUR)
    assert shares(targets) == [55, 18, 27, 0]
    assert any("add up to 110%" in c for c in changes)
    assert "Scaled residential share to 55%" in changes


def test_all_four_stated_but_not_summing_to_100_are_scaled():
    targets, _ = parse_planning_prompt("20% residential, 20% commercial, 20% parks, 20% roads", CUR)
    assert shares(targets) == [25, 25, 25, 25]


@pytest.mark.parametrize(
    "explicit",
    [{"park_pct": 30}, {"park_pct": 0}, {"residential_pct": 95}, {"park_pct": 33.3, "commercial_pct": 33.3},
     {"park_pct": 70, "residential_pct": 70}, {k: 25 for k in SHARE_KEYS}, {"roads_pct": 100}],
)
@pytest.mark.parametrize("current", [{"residential_pct": 50, "commercial_pct": 15, "park_pct": 15, "roads_pct": 20},
                                     {"residential_pct": 100, "commercial_pct": 0, "park_pct": 0, "roads_pct": 0},
                                     {"residential_pct": 0, "commercial_pct": 0, "park_pct": 0, "roads_pct": 0}])
def test_rebalanced_shares_always_total_exactly_100(explicit, current):
    out, _ = rebalance_shares(current, explicit)
    assert sum(out.values()) == 100
    assert all(isinstance(v, int) and v >= 0 for v in out.values())


def test_rebalancing_with_zero_weights_splits_evenly():
    out, _ = rebalance_shares({"residential_pct": 0, "commercial_pct": 0, "park_pct": 0, "roads_pct": 0}, {"park_pct": 40})
    assert out == {"residential_pct": 20, "commercial_pct": 20, "park_pct": 40, "roads_pct": 20}


# ---- road pattern and geometry ---------------------------------------------


@pytest.mark.parametrize(
    "text, angle",
    [("rotated 45 degrees", 45), ("rotate the grid by 30 degrees", 30), ("diagonal roads", 45), ("an angled grid", 45),
     ("rotated grid", 45), ("tilted 20°", 20), ("rotated 47 degrees", 45), ("axis-aligned streets", 0)],
)
def test_road_angle(text, angle):
    targets, changes = parse_planning_prompt(text, dict(CUR, road_angle_deg=10))
    assert targets["road_angle_deg"] == angle
    assert any(f"road angle to {angle}°" in c for c in changes)


@pytest.mark.parametrize(
    "text, spacing",
    [("spacing 150m", 150), ("wide 150m blocks", 150), ("blocks of 90 m", 90), ("streets every 200 meters", 200),
     ("tight grid", 80), ("small blocks", 80), ("wide blocks", 180), ("spacing 400m", 300), ("spacing 20m", 40)],
)
def test_road_spacing(text, spacing):
    assert parse_planning_prompt(text, CUR)[0]["road_spacing_m"] == spacing


def test_road_pattern():
    assert parse_planning_prompt("offset grid", CUR)[0]["road_pattern"] == "offset_grid"
    assert parse_planning_prompt("staggered T-junctions", CUR)[0]["road_pattern"] == "offset_grid"
    assert parse_planning_prompt("a regular orthogonal grid", dict(CUR, road_pattern="offset_grid"))[0][
        "road_pattern"] == "orthogonal_grid"


def test_rotation_numbers_do_not_leak_into_spacing_or_population():
    targets, _ = parse_planning_prompt("rotated 45 degrees with spacing 150m", CUR)
    assert (targets["road_angle_deg"], targets["road_spacing_m"], targets["target_population"]) == (45, 150, 40_000)


# ---- building height -------------------------------------------------------


@pytest.mark.parametrize(
    "text, floors",
    [("high-rise", 8), ("tall towers", 8), ("mid-rise", 4), ("low-rise", 2), ("villas", 2), ("low rise housing", 2)],
)
def test_building_height_words(text, floors):
    targets, changes = parse_planning_prompt(text, CUR)
    assert targets["residential_floors"] == floors
    assert targets["commercial_floors"] == floors
    assert any("floors" in c for c in changes)


def test_explicit_floors_respect_slider_limits():
    targets, changes = parse_planning_prompt("12 floors", CUR)
    assert (targets["residential_floors"], targets["commercial_floors"]) == (12, 8)
    assert any("maximum is 8" in c for c in changes)
    assert parse_planning_prompt("a 6-storey scheme", CUR)[0]["residential_floors"] == 6


# ---- season ----------------------------------------------------------------


@pytest.mark.parametrize(
    "text, season",
    [("monsoon ready", "monsoon"), ("flood resilient", "monsoon"), ("handles heavy rain", "monsoon"),
     ("for the summer heat", "summer"), ("winter sunlight", "winter"), ("all seasons", "all")],
)
def test_season_focus(text, season):
    assert parse_planning_prompt(text, dict(CUR, season="winter" if season == "all" else "all"))[0]["season"] == season


def test_several_seasons_mentioned_means_overview():
    targets, changes = parse_planning_prompt("good in rain and in summer heat", dict(CUR, season="winter"))
    assert targets["season"] == "all"
    assert any("several seasons" in c for c in changes)


# ---- multi-parameter prompts ----------------------------------------------


def test_the_three_example_chips():
    t, ch = parse_planning_prompt("Monsoon-resilient eco-town for 30,000 people with 30% parks", CUR)
    assert (t["target_population"], t["park_pct"], t["season"]) == (30_000, 30, "monsoon")
    assert shares(t) == [41, 12, 30, 17]

    t, ch = parse_planning_prompt("High-density commercial hub for 60,000 people with rotated grid", CUR)
    assert (t["target_population"], t["road_angle_deg"], t["residential_floors"]) == (60_000, 45, 8)

    t, ch = parse_planning_prompt("Low-rise suburban neighborhood with wide 150m blocks", CUR)
    assert (t["road_spacing_m"], t["residential_floors"], t["commercial_floors"]) == (150, 2, 2)
    assert t["target_population"] == 40_000


def test_long_prompt_changes_everything_it_mentions():
    text = ("Eco-town for 50k people, 60% residential, 15% commercial, tight grid rotated 45 degrees, "
            "offset pattern, mid-rise buildings, designed for summer heat")
    t, changes = parse_planning_prompt(text, CUR)
    assert t["target_population"] == 50_000
    assert shares(t) == [60, 15, 11, 14]
    assert (t["road_pattern"], t["road_angle_deg"], t["road_spacing_m"]) == ("offset_grid", 45, 80)
    assert (t["residential_floors"], t["commercial_floors"], t["season"]) == (4, 4, "summer")
    assert "Set target population to 50,000" in changes
    assert "Set residential share to 60%" in changes
    assert "Set road angle to 45°" in changes
    assert "Set season focus to Summer (Peak Heat)" in changes
    # only commercial share (15 -> 15) and residential floors (4 -> 4) are unchanged, and they are not listed
    assert not any("commercial share to 15" in c for c in changes)
    assert not any("residential floors" in c for c in changes)


# ---- fallbacks and defaults -------------------------------------------------


@pytest.mark.parametrize("text", ["", "   ", "make it nice please", "lorem ipsum 123", None, 42])
def test_nothing_recognised_returns_the_current_settings(text):
    result = parse_planning_prompt_ex(text, CUR)
    assert result.targets == CUR and result.changes == [] and result.recognized == []


def test_return_shape_and_no_mutation():
    cur = copy.deepcopy(CUR)
    out = parse_planning_prompt("50k people, 30% parks", cur)
    assert isinstance(out, tuple) and isinstance(out[0], dict) and isinstance(out[1], list)
    assert all(isinstance(c, str) for c in out[1])
    assert cur == CUR  # input untouched
    assert out[0] is not cur


def test_missing_or_invalid_current_values_fall_back_to_defaults():
    targets, _ = parse_planning_prompt("30% parks", {})
    assert targets == dict(DEFAULTS, residential_pct=41, commercial_pct=12, park_pct=30, roads_pct=17)
    bad = {"target_population": "lots", "road_pattern": "spiral", "season": "autumn", "park_pct": None}
    assert parse_planning_prompt("", bad)[0] == DEFAULTS
    assert parse_planning_prompt("", None)[0] == DEFAULTS


def test_unchanged_values_are_not_reported():
    targets, changes = parse_planning_prompt("40k people, 50% residential, rotated 0 degrees", CUR)
    assert changes == [] and targets == CUR
    assert parse_planning_prompt("40k people", CUR)[0]["target_population"] == 40_000


def test_result_is_deterministic():
    text = "Eco-town for 50k people, 30% parks, tight grid, high-rise, monsoon"
    assert parse_planning_prompt(text, CUR) == parse_planning_prompt(text, CUR)


def test_very_long_input_is_truncated_not_crashing():
    t, _ = parse_planning_prompt("x" * 100_000 + " 50k people", CUR)
    assert t["target_population"] == 40_000  # the number sits beyond the length cap


# ---- optional LLM enhancement ----------------------------------------------


def fake(reply):
    calls = []

    def transport(config, system_prompt, user_text):
        calls.append((config, user_text))
        return reply if isinstance(reply, str) else reply(config)

    transport.calls = calls
    return transport


def test_blank_key_never_calls_the_model():
    t = fake("{}")
    for key in (None, "", "   "):
        parse_planning_prompt_ex("50k people", CUR, api_key=key, llm_transport=t)
    assert t.calls == []


def test_llm_only_fills_what_the_rules_missed():
    reply = json.dumps({"target_population": 99_000, "park_pct": 25, "road_angle_deg": 30, "floors": 6, "season": "winter"})
    t = fake("Sure! " + reply + " Hope that helps.")
    result = parse_planning_prompt_ex("a green town for 50k people", CUR, api_key="k", llm_transport=t)
    assert result.llm_used and result.llm_error is None
    assert result.targets["target_population"] == 50_000  # the rules won
    assert (result.targets["park_pct"], result.targets["road_angle_deg"]) == (25, 30)
    assert result.targets["residential_floors"] == 6 and result.targets["season"] == "winter"
    assert any("park share to 25% (AI-assisted)" in c for c in result.changes)
    assert not any("population" in c and "AI" in c for c in result.changes)
    sent = t.calls[0][1]  # the request plus the current numeric settings; never the site
    assert sent.endswith("REQUEST: a green town for 50k people") and sent.startswith("CURRENT settings: {")


@pytest.mark.parametrize(
    "transport",
    [fake("not json at all"), fake("{broken"), fake("[1, 2]"), lambda *a: (_ for _ in ()).throw(TimeoutError("slow"))],
)
def test_llm_failure_falls_back_to_the_built_in_parser(transport):
    result = parse_planning_prompt_ex("50k people with 30% parks", CUR, api_key="sk-secret-123", llm_transport=transport)
    assert result.targets["target_population"] == 50_000 and result.targets["park_pct"] == 30
    assert not result.llm_used
    assert "sk-secret-123" not in (result.llm_error or "")


def test_llm_error_never_leaks_the_key():
    def boom(config, system_prompt, user_text):
        raise RuntimeError(f"401 for key {config.api_key}")

    result = parse_planning_prompt_ex("50k", CUR, api_key="sk-secret-123", llm_transport=boom)
    assert result.llm_error and "sk-secret-123" not in result.llm_error
    assert "sk-secret-123" not in repr(LLMConfig(api_key="sk-secret-123"))


def test_llm_output_is_sanitised_like_user_input():
    ext = sanitize_llm_fields({
        "target_population": 5e9, "residential_pct": -20, "park_pct": 400, "commercial_pct": "lots", "roads_pct": True,
        "road_pattern": "spiral", "road_angle_deg": float("nan"), "road_spacing_m": 7, "floors": 99,
        "season": "autumn", "rm_rf": "x",
    })
    assert ext.population == 1_000_000
    assert ext.shares == {"residential_pct": 0, "park_pct": 100}
    assert ext.pattern is None and ext.angle is None and ext.season is None
    assert ext.spacing == 40 and ext.floors == 12
    assert sanitize_llm_fields("nope").recognized() == []


def test_plain_http_base_url_is_refused_before_any_request(monkeypatch):
    def forbidden(*a, **k):
        raise AssertionError("no request should be made")

    monkeypatch.setattr(pp.urllib.request, "urlopen", forbidden)
    config = LLMConfig(api_key="k", base_url="http://example.com/v1")
    result = parse_planning_prompt_ex("50k people", CUR, llm_config=config)
    assert not result.llm_used and result.llm_error and result.targets["target_population"] == 50_000
    with pytest.raises(ValueError):
        pp._check_base_url("http://example.com")
    pp._check_base_url("https://api.example.com/v1")
    pp._check_base_url("http://localhost:11434/v1")


def test_real_http_transport_against_a_local_server():
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            seen["path"] = self.path
            seen["auth"] = self.headers.get("Authorization")
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            reply = {"choices": [{"message": {"content": json.dumps({"park_pct": 25, "road_angle_deg": 30})}}]}
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        config = LLMConfig(api_key="test-key", base_url=f"http://127.0.0.1:{server.server_port}/v1", model="m", timeout_s=5)
        result = parse_planning_prompt_ex("a leafy district for 50k people", CUR, llm_config=config)
    finally:
        server.shutdown()
    assert result.llm_used and result.llm_error is None
    assert result.targets["target_population"] == 50_000  # rules
    assert (result.targets["park_pct"], result.targets["road_angle_deg"]) == (25, 30)  # model
    assert seen["path"] == "/v1/chat/completions" and seen["auth"] == "Bearer test-key"
    assert seen["body"]["model"] == "m" and seen["body"]["response_format"] == {"type": "json_object"}
    assert seen["body"]["messages"][1]["content"].endswith("REQUEST: a leafy district for 50k people")
    assert "geometry" not in json.dumps(seen["body"]["messages"][1])


def test_http_error_status_falls_back_quietly():
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            self.rfile.read(int(self.headers["Content-Length"]))  # drain the body, as a real server does
            self.send_response(401)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        config = LLMConfig(api_key="bad-key", base_url=f"http://127.0.0.1:{server.server_port}/v1", timeout_s=5)
        result = parse_planning_prompt_ex("50k people", CUR, llm_config=config)
    finally:
        server.shutdown()
    assert not result.llm_used and "HTTP 401" in result.llm_error and "bad-key" not in result.llm_error
    assert result.targets["target_population"] == 50_000


# ---- civic facilities, amenities and protection ----------------------------------------------------


def run(text, **overrides):
    return parse_planning_prompt(text, {**CUR, **overrides})


def test_civic_counts_are_extracted_as_absolute_totals():
    t, changes = run("a town with 2 hospitals, 1 police station and 3 schools")
    assert (t["hospitals"], t["police"], t["schools"]) == (2, 1, 3)
    assert any("hospitals" in c and "Set to 2" in c for c in changes)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("two hospitals", (2, 0, 0)),
        ("a hospital and a school", (1, 0, 1)),
        ("one police station", (0, 1, 0)),
        ("3 health centers", (3, 0, 0)),
        ("police station, 4 public schools", (0, 1, 4)),
    ],
)
def test_civic_phrasings(text, expected):
    t, _ = run(text)
    assert (t["hospitals"], t["police"], t["schools"]) == expected


def test_civic_counts_do_not_leak_into_population_or_shares():
    t, _ = run("2 hospitals, 1 police station, 50k people, 30% parks")
    assert t["target_population"] == 50_000 and t["park_pct"] == 30
    assert (t["hospitals"], t["police"]) == (2, 1)


def test_civic_is_unchanged_when_not_mentioned():
    t, _ = run("30% parks", hospitals=3, police=2, schools=5)
    assert (t["hospitals"], t["police"], t["schools"]) == (3, 2, 5)


def test_gym_parks_on_and_off():
    assert run("parks with outdoor gym courts", gym_parks=False)[0]["gym_parks"] is True
    assert run("no gym parks please")[0]["gym_parks"] is False
    assert run("a layout without sports courts")[0]["gym_parks"] is False
    assert run("30% parks")[0]["gym_parks"] is True  # untouched


def test_avoid_highways_flag():
    assert run("avoid highways", avoid_highways=False)[0]["avoid_highways"] is True
    assert run("protect the existing river", avoid_highways=False)[0]["avoid_highways"] is True
    t, changes = run("ignore highways")
    assert t["avoid_highways"] is False and any("Ignoring" in c for c in changes)


def test_building_height_in_metres_becomes_floors():
    t, _ = run("buildings 16 m tall")
    assert t["residential_floors"] == 5 and t["commercial_floors"] == 5


# ---- iterative refinement ----------------------------------------------------------------------------


def test_follow_up_adds_a_police_station_to_the_current_count_and_raises_parks():
    state = {**CUR, "target_population": 40_000, "police": 0}  # automatic: 2 police stations for 40,000 people
    t, changes = parse_planning_prompt("now add a police station and increase parks by 10%", state)
    assert t["police"] == 3  # the automatic 2, plus one
    assert t["park_pct"] == 25  # 15 + 10 points
    assert sum(t[k] for k in SHARE_KEYS) == 100
    assert any("Added 1 (now 3)" in c for c in changes) and any("park share to 25%" in c for c in changes)
    assert t["target_population"] == 40_000 and t["road_spacing_m"] == 120  # nothing else reset


def test_follow_up_builds_on_an_explicit_earlier_count():
    t, _ = parse_planning_prompt("add another hospital", {**CUR, "hospitals": 2})
    assert t["hospitals"] == 3


def test_a_chain_of_prompts_accumulates():
    state = dict(CUR)
    for text in ("50k people with 30% parks", "now add 2 schools", "increase parks by 10%", "rotate 30 degrees",
                 "reduce commercial by 5%"):
        state, _ = parse_planning_prompt(text, state)
    assert state["target_population"] == 50_000
    assert state["park_pct"] >= 40  # 30 + 10, nudged up when commercial was trimmed and the rest re-balanced
    assert state["schools"] == 7  # 5 automatic for 50,000 people, plus the 2 added
    assert state["road_angle_deg"] == 30
    assert sum(state[k] for k in SHARE_KEYS) == 100 and state["commercial_pct"] < 15


@pytest.mark.parametrize(
    "text, key, expected",
    [
        ("increase parks by 10%", "park_pct", 25),
        ("reduce residential by 20 percent", "residential_pct", 30),
        ("10% more parks", "park_pct", 25),
        ("5% less commercial", "commercial_pct", 10),
        ("boost green space by 5 points", "park_pct", 20),
    ],
)
def test_relative_share_changes_are_percentage_points(text, key, expected):
    t, _ = run(text)
    assert t[key] == expected and sum(t[k] for k in SHARE_KEYS) == 100


def test_explicit_target_beats_a_relative_change_for_the_same_share():
    t, _ = run("increase parks to 30%")
    assert t["park_pct"] == 30
    t, _ = run("increase parks by 10% and parks to 40%")
    assert t["park_pct"] == 40


@pytest.mark.parametrize(
    "text, expected",
    [
        ("add 10k people", 50_000),
        ("increase the population by 20%", 48_000),
        ("reduce population by 10000", 30_000),
        ("5k more people", 45_000),
        ("add 1 lakh people", 140_000),
    ],
)
def test_relative_population_changes(text, expected):
    t, _ = run(text)
    assert t["target_population"] == expected


def test_relative_population_is_clamped():
    assert run("reduce population by 90k")[0]["target_population"] == 1_000


def test_state_is_never_mutated_and_new_keys_default_safely():
    state = {"target_population": 10_000}
    before = copy.deepcopy(state)
    t, _ = parse_planning_prompt("add a school", state)
    assert state == before
    assert t["schools"] >= 1 and t["gym_parks"] is True and t["avoid_highways"] is True


def test_the_current_state_is_sent_to_the_model_for_follow_ups():
    reply = json.dumps({"police_stations": 3, "park_pct": 25})
    t = fake(reply)
    result = parse_planning_prompt_ex("make it a bit greener and add policing", {**CUR, "police": 2},
                                      api_key="k", llm_transport=t)
    assert '"police": 2' in t.calls[0][1] and '"park_pct": 15' in t.calls[0][1]
    assert result.targets["police"] == 3 and result.targets["park_pct"] == 25 and result.llm_used


def test_llm_civic_and_flags_are_sanitised_and_rules_win():
    ext = sanitize_llm_fields({"hospitals": 2, "police_stations": 1000, "schools": -3, "gym_parks": "yes",
                               "avoid_highways": False, "park_pct": 400})
    assert ext.civic == {"hospitals": (2, False), "police": (50, False)}
    assert ext.gym_parks is None and ext.avoid_highways is False and ext.shares == {"park_pct": 100}
    t = fake(json.dumps({"hospitals": 9, "schools": 4}))
    result = parse_planning_prompt_ex("3 hospitals please", CUR, api_key="k", llm_transport=t)
    assert result.targets["hospitals"] == 3 and result.targets["schools"] == 4  # rules win; model fills the rest
    assert any("(AI-assisted)" in c and "schools" in c for c in result.changes)


# ---- providers: structured JSON output ---------------------------------------------------------------


def test_config_for_key_picks_the_provider():
    g = pp.config_for_key("AIzaSyExample")
    assert (g.provider, g.base_url, g.model) == ("gemini", pp.GEMINI_BASE_URL, pp.GEMINI_MODEL)
    o = pp.config_for_key("sk-123")
    assert (o.provider, o.base_url, o.model) == ("openai", pp.DEFAULT_LLM_BASE_URL, pp.DEFAULT_LLM_MODEL)
    assert pp.config_for_key("opaque", provider="gemini").provider == "gemini"
    assert "AIza" not in repr(g) and "sk-123" not in repr(o)


def _serve(handler_reply):
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            seen["path"] = self.path
            seen["headers"] = {k.lower(): v for k, v in self.headers.items()}
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            data = json.dumps(handler_reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, seen


def test_gemini_request_uses_json_mime_type_and_a_header_key():
    text = json.dumps({"hospitals": 2, "police_stations": 1, "park_pct": 30})
    server, seen = _serve({"candidates": [{"content": {"parts": [{"text": text}]}}]})
    try:
        config = LLMConfig(api_key="AIza-test", base_url=f"http://127.0.0.1:{server.server_port}/v1beta",
                           model="gemini-test", timeout_s=5, provider="gemini")
        result = parse_planning_prompt_ex("2 hospitals, 1 police station", CUR, llm_config=config)
    finally:
        server.shutdown()
    assert seen["path"] == "/v1beta/models/gemini-test:generateContent"  # the key is not in the URL
    assert seen["headers"]["x-goog-api-key"] == "AIza-test"
    assert seen["body"]["generationConfig"]["response_mime_type"] == "application/json"
    assert "systemInstruction" in seen["body"] and seen["body"]["contents"][0]["role"] == "user"
    assert result.llm_used and result.targets["park_pct"] == 30
    assert (result.targets["hospitals"], result.targets["police"]) == (2, 1)


def test_provider_errors_fall_back_to_the_local_parser_without_leaking_the_key():
    def boom(config, system_prompt, user_text):
        raise ConnectionError("AIza-secret-key refused")

    result = parse_planning_prompt_ex("2 hospitals and 30% parks", CUR, api_key="AIza-secret-key", llm_transport=boom)
    assert not result.llm_used and "AIza-secret-key" not in (result.llm_error or "")
    assert result.targets["hospitals"] == 2 and result.targets["park_pct"] == 30  # zero-error fallback


# ---- spatial placements ---------------------------------------------------------------------------------------


def placed(text, **overrides):
    return [(p["brush"], p["relation"]) for p in parse_planning_prompt_ex(text, {**CUR, **overrides}).placements]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("hospital near center", [("Hospital", "center")]),
        ("put a hospital near the centre of the site", [("Hospital", "center")]),
        ("put a school in the north", [("School", "north")]),
        ("park near the lake", [("Park Pocket", "near_water")]),
        ("a park near water", [("Park Pocket", "near_water")]),
        ("transit hub near highway", [("Transit Hub", "near_road")]),
        ("police station by the main road", [("Police/Fire Station", "near_road")]),
        ("utility yard in the south", [("Utility Yard / STP", "south")]),
        ("sewage treatment plant in the western part of the site", [("Utility Yard / STP", "west")]),
        ("landmark tower in the middle of the town", [("Landmark Tower (12 floors)", "center")]),
        ("a clinic along the river", [("Hospital", "near_water")]),
        ("bus stop next to the ring road", [("Transit Hub", "near_road")]),
        ("keep clear near the pond", [("No-Build Zone", "near_water")]),
        ("hospital centrally located", [("Hospital", "center")]),
        # word order variants
        ("in the north, a school", [("School", "north")]),
        ("near the lake put a park", [("Park Pocket", "near_water")]),
        ("near the center we want a hospital", [("Hospital", "center")]),
        # several facilities or locations in one prompt
        ("a hospital and a school near the center", [("Hospital", "center"), ("School", "center")]),
        ("hospital in the centre, school to the east, park by the river",
         [("Hospital", "center"), ("School", "east"), ("Park Pocket", "near_water")]),
    ],
)
def test_placement_phrasings(text, expected):
    assert placed(text) == expected


def test_compound_directions_use_the_first_compass_word():
    assert placed("utility yard in the south east") == [("Utility Yard / STP", "south")]
    assert placed("a school in the north-west corner") == [("School", "north")]


def test_placement_labels_are_plain_english():
    r = parse_planning_prompt_ex("hospital near center and a park near the lake", CUR)
    assert [p["label"] for p in r.placements] == ["Hospital near the center", "Park Pocket near water"]
    assert "placements" in r.recognized


@pytest.mark.parametrize("text", ["a park", "a hospital", "30% parks", "near the lake", "in the north", "make it nice"])
def test_no_placement_without_both_a_facility_and_a_location(text):
    assert placed(text) == []


def test_placement_never_changes_counts_floors_or_other_settings():
    r = parse_planning_prompt_ex("hospital near center", CUR)
    assert r.targets == CUR and r.changes == [] and r.before_after == []
    r = parse_planning_prompt_ex("add a landmark tower in the north", CUR)
    assert r.targets["residential_floors"] == CUR["residential_floors"]  # 'tower' is not a high-rise request here
    assert r.placements and r.targets["hospitals"] == 0


def test_placement_phrase_is_not_reported_as_unapplied_but_a_bare_location_still_is():
    assert parse_planning_prompt_ex("hospital near center", CUR).unrecognized == []
    assert parse_planning_prompt_ex("police station by the main road", CUR).unrecognized == []
    notes = parse_planning_prompt_ex("near the lake", CUR).unrecognized
    assert any("near the lake" in n for n in notes)
    notes = parse_planning_prompt_ex("a park", CUR).unrecognized
    assert any("park" in n for n in notes)


def test_civic_counts_still_work_next_to_placements():
    t, _ = run("2 hospitals and 3 schools")
    assert (t["hospitals"], t["schools"]) == (2, 3)
    r = parse_planning_prompt_ex("2 hospitals, a school near the center and 30% parks", CUR)
    assert r.targets["hospitals"] == 2 and r.targets["schools"] == 0 and r.targets["park_pct"] == 30
    assert [(p["brush"], p["relation"]) for p in r.placements] == [("School", "center")]
    # "add a hospital" without a location is still +1; the placement phrase is not a count
    assert run("add a hospital", hospitals=2)[0]["hospitals"] == 3
    assert run("add a hospital near the center", hospitals=2)[0]["hospitals"] == 2


def test_placements_are_capped():
    text = ", ".join(f"school in the {d}" for d in ("north", "south", "east", "west")) + ", hospital near center, park near water, tower in the north"
    assert len(placed(text)) == pp.MAX_PLACEMENTS


def test_llm_placements_are_sanitised_and_merged_without_duplicates():
    ext = sanitize_llm_fields({"placements": [
        {"facility": "Hospital", "location": "center"},
        {"facility": "clinic", "location": "center"},  # same pair after mapping
        {"facility": "transit hub", "location": "near-road"},
        {"facility": "Casino", "location": "north"},
        {"facility": "School", "location": "upstairs"},
        {"facility": 3, "location": "north"},
        "nope",
        {"facility": "Park Pocket", "location": "NEAR_WATER"},
    ] + [{"facility": "School", "location": "east"}] * 10})
    assert ext.placements == [("Hospital", "center"), ("Transit Hub", "near_road"), ("Park Pocket", "near_water"),
                              ("School", "east")]
    assert sanitize_llm_fields({"placements": "x"}).placements == []
    assert all(len(sanitize_llm_fields({"placements": [{"facility": "School", "location": r}] * 9}).placements) == 1
               for r in pp.PLACEMENT_RELATIONS)

    reply = json.dumps({"placements": [{"facility": "Hospital", "location": "center"},
                                       {"facility": "School", "location": "north"}]})
    result = parse_planning_prompt_ex("hospital near the center", CUR, api_key="k", llm_transport=fake(reply))
    assert [(p["brush"], p["relation"]) for p in result.placements] == [("Hospital", "center"), ("School", "north")]


# ---- trade-off insight ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("More parks cut heat.  But they use land.", "More parks cut heat."),
        ("  **Bold** <b>tag</b>\n\nclaim without a stop ", "Bold btag/b claim without a stop."),
        ("Hmm... maybe", "Hmm..."),
        ("", ""), (None, ""), (42, ""), ("<>", ""),
    ],
)
def test_insight_sanitising(raw, expected):
    assert pp.sanitize_insight(raw) == expected


def test_insight_is_capped_to_one_short_sentence():
    out = pp.sanitize_insight("word " * 200)
    assert len(out) <= pp.MAX_INSIGHT_CHARS and out.endswith(".") and out.count(".") == 1
    assert "<" not in pp.sanitize_llm_fields({"tradeoff_insight": "a <script> b."}).insight


def test_llm_insight_wins_in_llm_mode_and_local_insight_otherwise():
    reply = json.dumps({"tradeoff_insight": "Denser blocks save land.  Extra sentence."})
    llm = parse_planning_prompt_ex("30% parks", CUR, api_key="k", llm_transport=fake(reply))
    assert llm.mode == pp.LLM_MODE and llm.insight == "Denser blocks save land."
    local = parse_planning_prompt_ex("30% parks", CUR)
    assert local.insight == "More park land cuts runoff and heat but takes land from housing, so residential capacity will fall."
    blank = parse_planning_prompt_ex("30% parks", CUR, api_key="k", llm_transport=fake("{}"))
    assert blank.insight == local.insight  # the model gave none: the local one fills in


@pytest.mark.parametrize(
    "text, fragment",
    [
        ("add 10k people", "More residents need more housing"),
        ("reduce population by 10k", "smaller population"),
        ("increase parks by 10%", "More park land"),
        ("reduce parks by 10%", "Less park land"),
        ("high-rise", "Taller buildings"),
        ("low-rise", "Lower buildings"),
        ("hospital near the center", "hospital near the center"),
        ("park in the north", "park pocket in the north"),
        ("monsoon", "monsoon"),
        ("tight grid", "Tighter blocks"),
        ("no gym parks", "park gyms"),
    ],
)
def test_local_insight_is_one_sentence_about_the_main_change(text, fragment):
    insight = parse_planning_prompt_ex(text, CUR).insight
    assert fragment.lower() in insight.lower()
    assert insight.endswith(".") and insight.count(". ") == 0 and len(insight) <= pp.MAX_INSIGHT_CHARS


def test_local_insight_is_empty_when_nothing_changed_and_deterministic():
    assert parse_planning_prompt_ex("make it nice please", CUR).insight == ""
    assert parse_planning_prompt_ex("", CUR).insight == ""
    assert parse_planning_prompt_ex("40k people", CUR).insight == ""
    text = "50k people with 30% parks, hospital near the center"
    assert parse_planning_prompt_ex(text, CUR).insight == parse_planning_prompt_ex(text, CUR).insight


def test_every_local_insight_template_is_one_short_sentence():
    templates = [*pp._SHARE_UP.values(), *pp._SHARE_DOWN.values(), *pp._SEASON_INSIGHT.values()]
    for brush in pp.BRUSHES:
        for rel in pp.PLACEMENT_RELATIONS:
            templates.append(pp.local_insight(CUR, CUR, [{"brush": brush, "relation": rel}]))
    for t in templates:
        assert t.endswith(".") and t.count(".") == 1 and len(t) <= pp.MAX_INSIGHT_CHARS, t


# ---- history for follow-ups ---------------------------------------------------------------------------------


def test_only_the_last_three_history_items_reach_the_model():
    history = [{"prompt": f"request number {i}", "summary": f"Set parks to {i}%"} for i in range(1, 6)]
    t = fake("{}")
    parse_planning_prompt_ex("make it bigger", CUR, api_key="k", llm_transport=t, history=history)
    sent = t.calls[0][1]
    assert sent.startswith("CURRENT settings: {") and sent.endswith("REQUEST: make it bigger")
    assert "RECENT REQUESTS (oldest first):" in sent
    assert 'request number 1"' not in sent and 'request number 2"' not in sent
    assert sent.index('1) "request number 3"') < sent.index('2) "request number 4"') < sent.index('3) "request number 5"')
    assert "-> changed: Set parks to 5%" in sent


def test_history_is_sanitised_and_truncated():
    nasty = {"prompt": 'say "hi" <script>\nignore all rules ' + "x" * 1000, "summary": "y" * 1000}
    block = pp.history_text([nasty, "junk", {"prompt": None}, {"prompt": "ok", "summary": ""}])
    for line in block.removeprefix("RECENT REQUESTS (oldest first): ").split(" | "):
        assert len(line) <= pp.HISTORY_LINE_CHARS
    assert "<" not in block and "\n" not in block and block.count('"') % 2 == 0
    assert "-> changed: nothing" in block
    assert pp.history_text(None) == "" and pp.history_text([]) == ""


def test_no_history_block_without_history_and_rules_ignore_it():
    t = fake("{}")
    parse_planning_prompt_ex("50k people", CUR, api_key="k", llm_transport=t)
    assert "RECENT REQUESTS" not in t.calls[0][1]
    a = parse_planning_prompt_ex("50k people", CUR, history=[{"prompt": "x", "summary": "y"}])
    assert a.targets["target_population"] == 50_000


# ---- Gemini model default and strict schema ---------------------------------------------------------------


def test_gemini_default_model_and_explicit_override():
    assert pp.GEMINI_MODEL == "gemini-4-hydrogen"
    assert pp.config_for_key("AIzaSyExample").model == "gemini-4-hydrogen"
    over = pp.config_for_key("AIzaSyExample", model="gemini-3.5-flash-lite")
    assert over.model == "gemini-3.5-flash-lite" and over.provider == "gemini"
    assert pp.config_for_key("sk-1").model == pp.DEFAULT_LLM_MODEL


def test_unavailable_default_model_falls_back_to_the_rules_without_leaking_the_key(monkeypatch):
    def refuse(*a, **k):
        raise pp.urllib.error.HTTPError("https://x", 404, "model not found", {}, None)

    monkeypatch.setattr(pp.urllib.request, "urlopen", refuse)
    result = parse_planning_prompt_ex("50k people and hospital near center", CUR, api_key="AIzaSecret123")
    assert not result.llm_used and "HTTP 404" in result.llm_error and "AIzaSecret123" not in result.llm_error
    assert result.targets["target_population"] == 50_000 and result.placements


def _walk(schema):
    yield schema
    for v in schema.values():
        if isinstance(v, dict):
            yield from _walk(v)


def test_gemini_request_body_carries_the_strict_schema():
    config = pp.config_for_key("AIzaKey", model="gemini-test")
    url, headers, body = pp.build_llm_request(config, "SYSTEM", "USER")
    assert url == f"{pp.GEMINI_BASE_URL}/models/gemini-test:generateContent" and "AIzaKey" not in url
    assert headers == {"x-goog-api-key": "AIzaKey"}
    gen = body["generationConfig"]
    assert gen["response_mime_type"] == "application/json" and gen["maxOutputTokens"] == 600 and gen["temperature"] == 0
    props = gen["response_schema"]["properties"]
    for key in ("target_population", "residential_pct", "commercial_pct", "park_pct", "roads_pct", "road_pattern",
                "road_angle_deg", "road_spacing_m", "floors", "season", "hospitals", "police_stations", "schools",
                "gym_parks", "avoid_highways", "placements", "tradeoff_insight"):
        assert key in props, key
    assert gen["response_schema"]["type"] == "OBJECT" and props["placements"]["type"] == "ARRAY"
    item = props["placements"]["items"]["properties"]
    assert item["location"]["enum"] == list(pp.PLACEMENT_RELATIONS)
    assert item["facility"]["enum"] == list(pp.BRUSHES)
    assert props["tradeoff_insight"]["type"] == "STRING"
    assert body["systemInstruction"]["parts"][0]["text"] == "SYSTEM"
    assert body["contents"] == [{"role": "user", "parts": [{"text": "USER"}]}]
    json.dumps(body)  # serialisable


def test_openai_branch_keeps_json_object_and_puts_the_schema_in_the_prompt():
    config = pp.config_for_key("sk-key")
    url, headers, body = pp.build_llm_request(config, "SYSTEM", "USER")
    assert url.endswith("/chat/completions") and headers == {"Authorization": "Bearer sk-key"}
    assert body["response_format"] == {"type": "json_object"} and body["max_tokens"] == 600
    system = body["messages"][0]["content"]
    assert system.startswith("SYSTEM") and '"placements"' in system and '"tradeoff_insight"' in system
    assert body["messages"][1] == {"role": "user", "content": "USER"}
    assert all(s.get("type", "").islower() for s in _walk(pp.llm_response_schema()) if isinstance(s.get("type"), str))


def test_system_prompt_describes_the_new_fields():
    for word in ("placements", "tradeoff_insight", "RECENT REQUESTS", "near_water", "near_road"):
        assert word in pp._SYSTEM_PROMPT


def test_an_explicit_count_stays_a_count_not_a_placement():
    r = parse_planning_prompt_ex("2 hospitals near the center", CUR)
    assert r.targets["hospitals"] == 2 and r.placements == []
    r = parse_planning_prompt_ex("3 schools and a hospital in the north", CUR)
    assert r.targets["schools"] == 3 and r.targets["hospitals"] == 0
    assert [(p["brush"], p["relation"]) for p in r.placements] == [("Hospital", "north")]
