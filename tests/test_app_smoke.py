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
