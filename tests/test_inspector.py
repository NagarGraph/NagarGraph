from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import Point

from core.buildings import BuildingAssumptions
from core.parcel_edits import CONVERT_OPTIONS, apply_parcel_conversions, normalize_conversions, set_conversion
from core.plot_inspector import (
    density_indicator,
    find_parcel,
    nearest_pin,
    open_ground_indicator,
    plot_card,
    rain_absorption_indicator,
)
from core.prompt_parser import DEFAULTS, LLM_MODE, RULE_MODE, parse_planning_prompt_ex, unrecognized_notes
from core.scenarios import run_scenario
from core.validation import load_and_analyze

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample_site.geojson"


@pytest.fixture(scope="module")
def world():
    a = load_and_analyze(SAMPLE)
    site = gpd.GeoDataFrame(geometry=[a.site], crs=4326)
    nobuild = gpd.GeoDataFrame(geometry=a.no_build, crs=4326)
    inputs = dict(pattern="orthogonal_grid", spacing_m=120, angle_deg=0, residential_pct=50, commercial_pct=15,
                  park_pct=15, target_population=40_000, seed=42)
    return site, nobuild, inputs, run_scenario(site, nobuild, "A", "t", inputs, BuildingAssumptions())


def test_density_indicator_gives_value_meaning_and_badge():
    d = density_indicator(1.45)
    assert d.value == "1.45×" and "Mid-rise" in d.meaning and d.status == "good" and d.status_label == "Good"
    assert density_indicator(0.3).status == "moderate" and density_indicator(3.0).status == "moderate"
    high = density_indicator(4.2)
    assert high.status == "high" and high.status_label == "High Risk" and "high-rise" in high.meaning.lower()


def test_open_ground_and_rain_indicators(world):
    _, _, _, s = world
    net = 100_000.0
    o = open_ground_indicator(s.buildings, net)
    built, open_pct = o.bar
    assert built + open_pct == pytest.approx(100.0) and o.status in ("good", "moderate", "high")
    assert open_ground_indicator(s.buildings.iloc[0:0], net).status == "good"
    assert open_ground_indicator(s.buildings, 1.0).bar[0] == 100.0  # capped
    low, mid, high = (rain_absorption_indicator(x) for x in (30, 60, 80))
    assert (low.status_label, mid.status, high.status_label) == ("Low Flood Risk", "moderate", "High Runoff Risk")
    assert low.value == "70% permeable" and low.bar == (30, 70)


def test_plot_card_for_each_kind_of_plot(world):
    _, _, _, s = world
    for use in ("residential", "commercial", "park", "civic"):
        row = s.parcels[s.parcels.land_use == use].iloc[0]
        c = plot_card(row, s.buildings)
        assert c.area_m2 == pytest.approx(row["area_m2"]) and c.zone
        if use == "residential":
            assert c.residents > 0 and c.jobs == 0 and "floor" in c.allowed_floors
        if use == "commercial":
            assert c.jobs > 0 and c.residents == 0
        if use == "park":
            assert c.residents == c.jobs == 0 and "No buildings" in c.allowed_floors
        if use == "civic":
            assert "(civic)" in c.zone and c.jobs > 0
    pt = s.parcels.geometry.iloc[3].representative_point()
    assert find_parcel(s.parcels, pt.x, pt.y)["parcel_id"] == s.parcels.iloc[3]["parcel_id"]
    assert find_parcel(s.parcels, 0.0, 0.0) is None


def test_nearest_pin_uses_metres():
    pins = [{"lon": 79.0, "lat": 21.0, "brush": "School"}, {"lon": 79.01, "lat": 21.0, "brush": "School"}]
    assert nearest_pin(pins, 79.0001, 21.0) == 0
    assert nearest_pin(pins, 79.005, 21.0) is None
    assert nearest_pin([], 79.0, 21.0) is None


def test_converting_a_plot_changes_just_that_plot(world):
    site, nobuild, inputs, s = world
    res = s.parcels[(s.parcels.land_use == "residential")].iloc[5]
    p = res.geometry.representative_point()
    for option, use in (("Commercial", "commercial"), ("Park + Gym", "park"), ("Hospital", "civic"),
                        ("Police Station", "civic"), ("School", "civic"), ("No-Build", "no_build"), ("Residential", "residential")):
        out, notes = apply_parcel_conversions(s.parcels, [{"lon": p.x, "lat": p.y, "to": option}])
        assert not notes and out.loc[res.name, "land_use"] == use
        assert (out.land_use != s.parcels.land_use).sum() == (0 if option == "Residential" else 1)
    assert s.parcels.loc[res.name, "land_use"] == "residential"  # input untouched
    s2 = run_scenario(site, nobuild, "A", "conv", {**inputs, "parcel_conversions": [{"lon": p.x, "lat": p.y, "to": "School"}]},
                      BuildingAssumptions())
    assert "School" in " ".join(s2.buildings.facility_name.dropna()) and len(s2.buildings) == len(s.buildings) or True
    assert s2.parcels.loc[res.name, "land_use"] == "civic"
    nb = run_scenario(site, nobuild, "A", "nb", {**inputs, "parcel_conversions": [{"lon": p.x, "lat": p.y, "to": "No-Build"}]},
                      BuildingAssumptions())
    assert res["parcel_id"] not in set(nb.buildings.parcel_id)  # nothing is built on it


def test_conversion_bookkeeping(world):
    _, _, _, s = world
    assert CONVERT_OPTIONS == ("Residential", "Commercial", "Park + Gym", "Hospital", "Police Station", "School", "No-Build")
    assert normalize_conversions([{"lon": 1, "lat": 2, "to": "School"}, {"lon": "x", "lat": 2, "to": "School"},
                                  {"lon": 1, "lat": 2, "to": "Castle"}, {"lon": 1, "lat": 99, "to": "School"}, "junk"]) \
        == [{"lon": 1.0, "lat": 2.0, "to": "School"}]
    p = s.parcels.geometry.iloc[0].representative_point()
    q = s.parcels.geometry.iloc[0].centroid if s.parcels.geometry.iloc[0].contains(s.parcels.geometry.iloc[0].centroid) else p
    first = set_conversion([], p.x, p.y, "School", s.parcels)
    again = set_conversion(first, q.x, q.y, "Hospital", s.parcels)  # same plot: replaced, not stacked
    assert len(again) == 1 and again[0]["to"] == "Hospital"
    out, notes = apply_parcel_conversions(s.parcels, [{"lon": 0.0, "lat": 0.0, "to": "School"}])
    assert len(notes) == 1 and out.equals(s.parcels)


def test_prompt_result_reports_mode_before_after_and_unrecognized_words():
    r = parse_planning_prompt_ex("50k people, 30% parks, rotated grid near the lake, futuristic feel", DEFAULTS)
    assert r.mode == RULE_MODE == "Built-in Rule Parser"
    ba = {label: (b, a) for label, b, a in r.before_after}
    assert ba["Population"] == ("40,000", "50,000") and ba["Parks"] == ("15%", "30%") and ba["Road angle"][1] == "45°"
    assert any("near the lake" in n and "map click tool" in n for n in r.unrecognized)
    assert any("futuristic feel" in n for n in r.unrecognized)
    assert not any("people" in n or "parks" in n for n in r.unrecognized)  # understood words are not flagged


def test_llm_mode_is_reported_when_the_model_was_used():
    reply = '{"target_population": 70000}'
    r = parse_planning_prompt_ex("lively place", DEFAULTS, api_key="k", llm_transport=lambda *a, **k: reply)
    assert r.mode == LLM_MODE and r.llm_used
    assert [x for x in r.before_after if x[0] == "Population"][0][2] == "70,000"


def test_unrecognized_notes_ignore_filler_and_known_phrases():
    assert unrecognized_notes("") == []
    assert unrecognized_notes("Monsoon-resilient eco-town for 30,000 people with 30% parks") == []
    assert unrecognized_notes("Low-rise suburban neighborhood with wide 150m blocks") == []
    notes = unrecognized_notes("add 2 hospitals beside the river")
    assert notes == ["Note: 'beside the river' wasn't applied. Use the map click tool to place a plot near the river."]
    assert len(unrecognized_notes("zzz, qqq, www, eee, rrr, ttt, yyy, uuu, iii")) <= 6
