import re
from pathlib import Path

import pytest

import core.tour as tour

APP = (Path(__file__).resolve().parent.parent / "app.py").read_text(encoding="utf-8")


class FakeTour:
    created = []

    def __init__(self, steps, *, key="tour", one_time_tour=False, **kw):
        self.steps, self.key, self.one_time_tour = steps, key, one_time_tour
        FakeTour.created.append(self)

    @staticmethod
    def info(title, desc):
        return ("info", title, desc)

    @staticmethod
    def bind(key, title, desc, side=None, align=None):
        return ("bind", key, title, desc, side)


@pytest.fixture
def fake(monkeypatch):
    FakeTour.created = []
    monkeypatch.setattr(tour, "Tour", FakeTour)
    return FakeTour


def test_six_steps_a_welcome_card_then_the_five_spotlight_targets():
    assert [s.key for s in tour.TOUR_STEPS] == [
        None, "site_source", "prompt_box", "zoning_accordion", "view_mode_toggle", "season_selector"]
    assert all(s.title and len(s.desc) > 40 for s in tour.TOUR_STEPS)
    assert "KPI" in tour.TOUR_STEPS[-1].desc  # the last step also explains the KPI strip


def test_every_spotlight_target_has_an_explicit_key_in_the_app():
    for key in ("site_source", "prompt_box", "zoning_accordion", "view_mode_toggle", "season_selector", "kpi_strip"):
        assert re.search(rf'key="{key}"', APP), key


def test_steps_use_info_for_the_welcome_and_bind_for_widgets(fake):
    steps = tour.build_steps()
    assert steps[0][0] == "info" and [s[0] for s in steps[1:]] == ["bind"] * 5
    assert steps[2][1] == "prompt_box" and steps[5][1] == "season_selector"


def test_make_tour_is_one_time_and_each_replay_gets_a_fresh_key(fake):
    t0, t1 = tour.make_tour(0), tour.make_tour(1)
    assert t0.one_time_tour and len(t0.steps) == 6
    assert t0.key != t1.key == tour.tour_key(1)


def test_without_the_package_the_tour_is_simply_absent(monkeypatch):
    monkeypatch.setattr(tour, "Tour", None)
    assert not tour.tour_available() and tour.make_tour(0) is None
    with pytest.raises(RuntimeError):
        tour.build_steps()


def test_app_has_a_guided_tour_button_that_bumps_the_run_counter():
    assert "🧭 Guided Tour" in APP and 'st.session_state["tour_run"]' in APP and "run_guided_tour()" in APP
