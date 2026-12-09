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
    assert t.calls[0][1] == "a green town for 50k people"  # only the prompt text is sent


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
    assert seen["body"]["model"] == "m" and seen["body"]["messages"][1]["content"] == "a leafy district for 50k people"
    assert "site" not in json.dumps(seen["body"]["messages"][1])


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
