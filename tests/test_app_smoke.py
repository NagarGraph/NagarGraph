"""Headless Streamlit smoke tests: the app renders in each mode and fails gracefully."""

import shutil
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
TIMEOUT = 180


def run_app(path=ROOT / "app.py"):
    return AppTest.from_file(str(path), default_timeout=TIMEOUT).run()


def labels(elements):
    return [e.label for e in elements]


def test_single_mode_renders_with_assumptions_panel():
    at = run_app()
    assert not at.exception
    assert not at.error
    assert any("Assumptions, Formulas & Limitations" in label for label in labels(at.expander))
    assert any("Scenario Evaluation Metrics" in h.value for h in at.header)
    assert any("Conceptual and non-regulatory" in w.value for w in at.warning)


def test_comparison_mode_renders_downloads_and_tradeoff_note():
    at = run_app()
    at.sidebar.radio[0].set_value("Scenario comparison").run()
    assert not at.exception
    assert not at.error
    buttons = labels(at.get("download_button"))
    assert sum(".json)" in b for b in buttons) == 3
    assert sum(".geojson)" in b for b in buttons) == 4  # one per scenario + all scenarios
    assert any("comparison table (.csv)" in b for b in buttons)
    assert any("universally optimal" in i.value for i in at.info)
    assert any("Assumptions, Formulas & Limitations" in label for label in labels(at.expander))


def test_shares_not_summing_to_100_blocks_generation_with_a_clear_message():
    at = run_app()
    at.sidebar.slider[3].set_value(30).run()  # "Roads and utilities" 20 -> 30
    assert not at.exception
    assert any("must sum to 100%" in e.value for e in at.sidebar.error)
    assert any("sum to 100%" in w.value for w in at.warning)


@pytest.mark.parametrize(
    "content, expected",
    [
        ("", "empty"),
        ("not json at all", "not valid JSON"),
        ('{"type": "FeatureCollection", "features": []}', "No site boundary"),
        ('{"type": "Feature", "properties": {}, "geometry": null}', "FeatureCollection"),
    ],
)
def test_bad_site_file_shows_friendly_error_not_a_traceback(tmp_path, content, expected):
    shutil.copy(ROOT / "app.py", tmp_path / "app.py")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "sample_site.geojson").write_text(content, encoding="utf-8")
    at = run_app(tmp_path / "app.py")
    assert not at.exception
    assert len(at.error) == 1
    assert "can't be used as a site" in at.error[0].value
    assert expected in at.error[0].value


def deck_state(at):
    import json

    decks = at.get("deck_gl_json_chart")
    assert len(decks) == 1
    spec = json.loads(decks[0].proto.json)
    view = spec["initialViewState"]
    return (round(view["pitch"]), round(view["zoom"], 1)), view["bearing"], [layer["id"] for layer in spec["layers"]]


def test_3d_toggle_and_camera_presets_in_single_mode():
    at = run_app()
    assert len(at.get("deck_gl_json_chart")) == 0  # 2D by default
    next(r for r in at.radio if r.label == "Map view").set_value("3D City & Street View").run()
    assert not at.exception and not at.error
    assert labels(at.button) == ["Bird's-Eye", "45° City Model", "Street-Level View"]
    camera, bearing, layer_ids = deck_state(at)
    assert camera == (55, 15.2) and bearing == 30  # oblique is the default
    assert layer_ids[-1] == "buildings"
    expected = {"Bird's-Eye": (0, 14.5), "Street-Level View": (80, 17.5), "45° City Model": (55, 15.2)}
    for label, want in expected.items():
        next(b for b in at.button if b.label == label).click().run()
        assert not at.exception
        assert deck_state(at)[0] == want
    next(r for r in at.radio if r.label == "Map view").set_value("2D Map").run()
    assert not at.exception
    assert len(at.get("deck_gl_json_chart")) == 0


def test_3d_view_for_a_selected_comparison_scenario():
    at = run_app()
    at.sidebar.radio[0].set_value("Scenario comparison").run()
    assert not at.exception
    next(r for r in at.radio if r.label == "Scenarios on map").set_value("C: Green-Priority Offset").run()
    next(r for r in at.radio if r.label == "Map view").set_value("3D City & Street View").run()
    assert not at.exception and not at.error
    assert deck_state(at)[2][-1] == "buildings"


SEASON_LABELS = ["All Seasons Overview", "Monsoon (Heavy Rain)", "Summer (Peak Heat)", "Winter (Solar & Wind)"]


def season_box(at):
    return next(s for s in at.sidebar.selectbox if s.label == "Weather / Season Condition")


def season_sections(at):
    return [h.value for h in at.subheader if any(k in h.value for k in ("Monsoon:", "Summer:", "Winter:"))]


def test_season_selector_controls_the_seasonal_panel_in_single_mode():
    at = run_app()
    assert season_box(at).options == SEASON_LABELS
    assert len(season_sections(at)) == 3  # overview shows all three
    for label, word in (("Monsoon (Heavy Rain)", "Monsoon"), ("Summer (Peak Heat)", "Summer"), ("Winter (Solar & Wind)", "Winter")):
        season_box(at).set_value(label).run()
        assert not at.exception and not at.error
        sections = season_sections(at)
        assert len(sections) == 1 and word in sections[0]
    metric_labels = labels(at.metric)
    assert "Open-space exposure score" in metric_labels
    assert any("Wind is not modelled" in c.value for c in at.caption)
    assert any("conceptual planning heuristics" in c.value for c in at.caption)


def test_season_tints_the_3d_basemap_and_changes_with_selection():
    import json

    at = run_app()
    next(r for r in at.radio if r.label == "Map view").set_value("3D City & Street View").run()
    spec = json.loads(at.get("deck_gl_json_chart")[0].proto.json)
    assert "season-tint" not in [layer["id"] for layer in spec["layers"]]  # overview: no tint
    tints = {}
    for label in SEASON_LABELS[1:]:
        season_box(at).set_value(label).run()
        assert not at.exception
        spec = json.loads(at.get("deck_gl_json_chart")[0].proto.json)
        assert spec["layers"][0]["id"] == "season-tint"
        tints[label] = tuple(spec["layers"][0]["getFillColor"])
    assert len(set(tints.values())) == 3  # a different tint per season
    assert any("lightly tinted" in c.value for c in at.caption)


def test_season_selector_in_comparison_matrix_and_alerts():
    at = run_app()
    at.sidebar.radio[0].set_value("Scenario comparison").run()
    season_box(at).set_value("Monsoon (Heavy Rain)").run()
    assert not at.exception and not at.error
    index = list(at.dataframe[0].value.index)
    assert "Flood resilience score (0-100, conceptual)" in index
    assert "Thermal comfort score (0-100, conceptual)" not in index
    assert any("Scenario A, Monsoon (Heavy Rain)" in w.value for w in at.warning)
    season_box(at).set_value("Winter (Solar & Wind)").run()
    index = list(at.dataframe[0].value.index)
    assert "Open-space exposure score (0-100, conceptual)" in index
    assert "Flood resilience score (0-100, conceptual)" not in index
    assert any("No seasonal warnings" in s.value for s in at.success)
