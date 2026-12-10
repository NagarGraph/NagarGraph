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


def compare_on(at):
    """Scenario comparison lives in its own tab and runs when its toggle is switched on."""
    at.toggle(key="w_compare").set_value(True).run()
    return at


def test_single_mode_renders_with_assumptions_panel():
    at = run_app()
    assert not at.exception
    assert not at.error
    assert any("Assumptions, Formulas & Limitations" in label for label in labels(at.expander))
    assert any("Scenario Evaluation Metrics" in h.value for h in at.header)
    assert any("Conceptual and non-regulatory" in w.value for w in at.warning)


def test_comparison_mode_renders_downloads_and_tradeoff_note():
    at = run_app()
    compare_on(at)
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
    camera_buttons = [b.label for b in at.button if b.key and "_cam_" in b.key]
    assert camera_buttons == ["Bird's-Eye", "45° City Model", "Street-Level View"]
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
    compare_on(at)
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
    compare_on(at)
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


CHIP_MONSOON = "Monsoon-resilient eco-town for 30,000 people with 30% parks"
CHIP_MONSOON_LABEL = "Monsoon eco-town"


def click(at, label):
    next(b for b in at.button if b.label == label).click().run()


def pillboxes(at):
    return [m.value for m in at.markdown if "ng-pillbox" in m.value and "<div" in m.value]


def test_apply_prompt_updates_every_sidebar_widget():
    at = run_app()
    at.text_input(key="prompt_text").set_value(
        "Eco-town for 50k people, 60% residential, 15% commercial, tight grid rotated 45 degrees, "
        "offset pattern, mid-rise, summer heat"
    )  # inside a form: committed by Apply
    click(at, "Apply")
    assert not at.exception and not at.error
    ss = at.session_state
    assert ss["w_target_population"] == 50_000
    assert [ss["w_residential"], ss["w_commercial"], ss["w_green"], ss["w_roads_pct"]] == [60, 15, 11, 14]
    assert (ss["w_road_pattern"], ss["w_road_angle"], ss["w_road_spacing"]) == ("offset_grid", 45, 80)
    assert (ss["w_res_floors"], ss["w_com_floors"]) == (4, 4)
    assert ss["w_season"] == "Summer (Peak Heat)"
    # the rendered widgets reflect it too, and the share check is happy
    assert at.sidebar.slider(key="w_residential").value == 60
    assert at.sidebar.number_input(key="w_target_population").value == 50_000
    assert at.sidebar.selectbox(key="w_season").value == "Summer (Peak Heat)"
    assert any("sum to 100%" in s.value for s in at.sidebar.success)
    # the pill box lists what changed
    assert any("Population: 40,000 &rarr; 50,000" in m for m in pillboxes(at))
    assert any("Layout updated" in t.value for t in at.toast)


def test_example_chip_applies_immediately_and_fills_the_box():
    at = run_app()
    click(at, CHIP_MONSOON_LABEL)
    assert not at.exception and not at.error
    assert at.text_input(key="prompt_text").value == CHIP_MONSOON
    ss = at.session_state
    assert ss["w_target_population"] == 30_000 and ss["w_green"] == 30
    assert [ss["w_residential"], ss["w_commercial"], ss["w_roads_pct"]] == [41, 12, 17]
    assert at.sidebar.selectbox(key="w_season").value == "Monsoon (Heavy Rain)"
    assert any("Monsoon:" in s.value for s in at.subheader)  # the seasonal panel followed


def test_all_three_chips_exist_and_run_cleanly():
    at = run_app()
    chips = [b.label for b in at.button if b.key and b.key.startswith("chip_")]
    assert len(chips) == 3
    for label in chips:
        click(at, label)
        assert not at.exception and not at.error


def test_prompt_builds_on_manual_slider_changes():
    at = run_app()
    at.sidebar.slider(key="w_road_spacing").set_value(200).run()
    at.text_input(key="prompt_text").set_value("30% parks")  # inside a form: committed by Apply
    click(at, "Apply")
    assert at.session_state["w_road_spacing"] == 200  # untouched by a prompt that does not mention it
    assert at.session_state["w_green"] == 30


def test_unrecognised_prompt_warns_and_changes_nothing():
    at = run_app()
    at.text_input(key="prompt_text").set_value("make it nicer")  # inside a form: committed by Apply
    click(at, "Apply")
    assert not at.exception
    boxes = pillboxes(at)
    assert len(boxes) == 1 and "Mode: Built-in Rule Parser" in boxes[0] and "No setting changed" in boxes[0]
    assert "already in place" not in boxes[0]
    assert any("Try a population" in c.value for c in at.caption)  # example prompts are suggested
    assert at.session_state["w_target_population"] == 40_000


def test_repeating_a_prompt_reports_nothing_new():
    at = run_app()
    at.text_input(key="prompt_text").set_value("30% parks")  # inside a form: committed by Apply
    click(at, "Apply")
    click(at, "Apply")
    assert any("No setting changed (those values were already in place)" in m for m in pillboxes(at))


def test_prompt_works_in_comparison_mode_and_api_key_box_is_optional():
    at = run_app()
    compare_on(at)
    click(at, CHIP_MONSOON_LABEL)
    assert not at.exception and not at.error
    assert at.session_state["w_target_population"] == 30_000
    assert at.sidebar.text_input(key="llm_api_key_input").proto.type == 1  # TextInput.PASSWORD
    assert at.sidebar.text_input(key="llm_api_key_input").value == ""


# ---- v3.0-A studio layout and manual pins ----------------------------------------------------------------

KPI_LABELS = ["Est. Population", "Building Density (FSI)", "Green Coverage", "Climate Score"]
TOWER = "Landmark Tower (12 floors)"


def kpis(at):
    return {m.label: m.value for m in at.metric if m.label in KPI_LABELS}


def test_studio_layout_three_accordions_three_tabs_and_kpi_strip():
    at = run_app()
    assert not at.exception
    assert [e.label for e in at.sidebar.expander] == [
        "1. Site & Draw Boundary", "2. Road Grid & Zoning", "3. Civic & Engineering Scenarios",
    ]
    assert [t.label for t in at.tabs] == ["Live Canvas & KPIs", "Scenario Comparison", "Civil & FAR Breakdown"]
    values = kpis(at)
    assert list(values) == KPI_LABELS
    assert values["Building Density (FSI)"] != "–" and values["Building Density (FSI)"].endswith("×") and values["Green Coverage"].endswith("%")
    assert values["Climate Score"].endswith("/ 100")
    # every control lives in the sidebar accordions, never loose in the sidebar
    assert not at.sidebar.header


def test_comparison_is_lazy_until_the_toggle_is_switched_on():
    at = run_app()
    assert not at.get("download_button")
    assert at.toggle(key="w_compare").value is False


def test_manual_pin_changes_the_layout_and_locks_a_tower():
    base = run_app()
    at = run_app()
    at.session_state["manual_pins"] = [{"lon": 79.008, "lat": 21.1075, "brush": TOWER}]
    at.run()
    assert not at.exception
    assert kpis(at)["Est. Population"] != kpis(base)["Est. Population"]  # the layout adapted around the tower
    assert any(f"{TOWER} x 1" in c.value for c in at.caption)
    assert not any("pin note" in label for label in labels(at.expander))  # the pin was accepted


def test_pin_outside_the_site_is_reported_not_crashing():
    at = run_app()
    at.session_state["manual_pins"] = [{"lon": 10.0, "lat": 10.0, "brush": "School"}]
    at.run()
    assert not at.exception
    assert any("pin note" in label for label in labels(at.expander))


def test_clear_manual_pins_button_empties_the_pins_and_bumps_the_map():
    at = run_app()
    at.session_state["manual_pins"] = [{"lon": 79.008, "lat": 21.1075, "brush": "School"}]
    at.run()
    epoch = at.session_state["map_epoch"]
    next(b for b in at.button if b.label == "Clear Manual Pins").click().run()
    assert at.session_state["manual_pins"] == []
    assert at.session_state["map_epoch"] == epoch + 1


def test_pin_by_coordinates_adds_a_pin_with_the_selected_brush():
    at = run_app()
    at.selectbox(key="w_brush").set_value("Hospital").run()
    at.checkbox(key="w_pin_by_coords").set_value(True).run()
    at.number_input(key="w_pin_lat").set_value(21.1045)
    at.number_input(key="w_pin_lon").set_value(79.005)
    next(b for b in at.button if b.label == "Add pin").click().run()
    assert at.session_state["manual_pins"] == [{"lon": 79.005, "lat": 21.1045, "brush": "Hospital"}]


def test_draw_on_map_shows_a_blank_canvas_then_use_drawn_boundary_switches_the_site():
    at = run_app()
    at.radio(key="w_site_source").set_value("Draw on map").run()
    assert not at.exception
    assert any("Draw your site" in i.value for i in at.info)
    assert not at.metric  # nothing is analysed until a boundary exists
    at.session_state["pending_boundary"] = {
        "type": "Polygon",
        "coordinates": [[[79.0, 21.1], [79.006, 21.1], [79.006, 21.105], [79.0, 21.105], [79.0, 21.1]]],
    }
    at.run()
    next(b for b in at.button if b.label == "Use Drawn Boundary").click().run()
    assert not at.exception
    assert at.session_state["drawn_site"]["type"] == "Polygon"
    assert "pending_boundary" not in at.session_state
    assert kpis(at)  # the drawn site was analysed
    assert at.radio(key="w_site_source").value == "Draw on map"


# ---- v3.0-B: archetypes and live weather ----------------------------------------------------------------

ARCHETYPES_UI = ["Balanced Grid", "Transit-Oriented Development (TOD)", "Sponge-City (Flood-Resilient)"]


def banners(at):
    return [m.value for m in at.markdown if m.value.startswith('<div class="ng-weather-banner')]


def markers(at):
    return [m.value for m in at.markdown if m.value.startswith('<div class="ng-weather-marker')]


def go_3d(at, prefix="single"):
    at.radio(key=f"{prefix}_view_mode").set_value("3D City & Street View").run()
    return at


def test_archetype_picker_lives_in_the_third_accordion_and_changes_the_layout():
    at = run_app()
    box = at.selectbox(key="w_archetype")
    assert box.options == ARCHETYPES_UI and box.value == "Balanced Grid"
    base = kpis(at)
    box.set_value("Transit-Oriented Development (TOD)").run()
    assert not at.exception and not at.error
    tod = kpis(at)
    assert int(tod["Est. Population"].replace(",", "")) > 1.2 * int(base["Est. Population"].replace(",", ""))
    assert float(tod["Building Density (FSI)"].rstrip("×")) > float(base["Building Density (FSI)"].rstrip("×"))
    assert any("Masterplan archetype: Transit-Oriented Development" in s.value for s in at.subheader)
    towers = next(m for m in at.metric if m.label.startswith("Towers"))
    assert int(towers.value) > 20
    at.selectbox(key="w_archetype").set_value("Sponge-City (Flood-Resilient)").run()
    assert not at.exception
    podium = next(m for m in at.metric if m.label == "Residential blocks on flood podium")
    assert int(podium.value) > 100
    assert next(m for m in at.metric if m.label == "Riparian green buffer").value == "40 m"


def test_archetype_comparison_mode_shows_all_three_side_by_side():
    at = run_app()
    compare_on(at)
    assert at.radio(key="w_compare_mode").options == ["Road-grid variants (A / B / C)", "Masterplan archetypes"]
    at.radio(key="w_compare_mode").set_value("Masterplan archetypes").run()
    assert not at.exception and not at.error
    assert any("A is the Balanced Grid" in c.value for c in at.caption)
    names = [r for r in at.radio if r.label == "Scenarios on map"][0].options
    assert names == ["Side by side", "A: Balanced Grid", "B: Transit-Oriented Development (TOD)",
                     "C: Sponge-City (Flood-Resilient)"]
    table = next(df for df in at.dataframe if "Masterplan archetype" in set(df.value.index.get_level_values(-1)))
    row = table.value.loc[table.value.index.get_level_values(-1) == "Masterplan archetype"].iloc[0].tolist()
    assert row == ARCHETYPES_UI
    # a 3D view of one archetype with its weather overlay
    next(r for r in at.radio if r.label == "Scenarios on map").set_value("C: Sponge-City (Flood-Resilient)").run()
    at.selectbox(key="w_season").set_value("Monsoon (Heavy Rain)").run()
    go_3d(at, "cmp")
    assert not at.exception
    ids = deck_state(at)[2]
    assert "building-podiums" in ids and "bioswales" in ids and "flood-ponding" in ids and ids[-1] == "buildings"


def test_grid_variant_comparison_uses_the_selected_archetype():
    at = run_app()
    at.selectbox(key="w_archetype").set_value("Sponge-City (Flood-Resilient)").run()
    compare_on(at)
    assert not at.exception
    assert any("(Sponge-City (Flood-Resilient))" in c.value for c in at.caption)


def test_monsoon_shows_the_rain_banner_overlay_marker_and_flood_ponding():
    at = run_app()
    assert not banners(at) and not markers(at)  # no weather visuals in the All Seasons overview
    at.selectbox(key="w_season").set_value("Monsoon (Heavy Rain)").run()
    assert not at.exception and not at.error
    assert len(banners(at)) == 1 and "ng-w-monsoon" in banners(at)[0] and "Monsoon: heavy rain" in banners(at)[0]
    assert len(markers(at)) == 1 and "ng-w-monsoon" in markers(at)[0]
    css = next(m.value for m in at.markdown if "ng-rain" in m.value and "@keyframes" in m.value)
    assert "animation: ng-rain" in css and "pointer-events: none" in css and "prefers-reduced-motion" in css
    go_3d(at)
    ids = deck_state(at)[2]
    assert "flood-ponding" in ids and ids[-1] == "buildings" and ids[0] == "season-tint"


def test_summer_and_winter_have_their_own_banners_and_overlays():
    at = run_app()
    at.selectbox(key="w_season").set_value("Summer (Peak Heat)").run()
    assert "ng-w-summer" in banners(at)[0] and "hot asphalt" in banners(at)[0]
    assert "heat-overlay" in deck_state(go_3d(at))[2]
    at = run_app()
    at.selectbox(key="w_season").set_value("Winter (Solar & Wind)").run()
    assert "ng-w-winter" in banners(at)[0] and "shaded canyons" in banners(at)[0]
    ids = deck_state(go_3d(at))[2]
    assert {"winter-shadows", "shaded-canyons", "shadow-vectors"} <= set(ids)


def test_realistic_lighting_toggle_renders_pydeck_html_and_back():
    at = run_app()
    at.selectbox(key="w_season").set_value("Winter (Solar & Wind)").run()
    go_3d(at)
    assert len(at.get("deck_gl_json_chart")) == 1
    at.checkbox(key="single_realistic").set_value(True).run()
    assert not at.exception and not at.error
    assert len(at.get("deck_gl_json_chart")) == 0  # swapped for pydeck's own viewer
    at.checkbox(key="single_realistic").set_value(False).run()
    assert len(at.get("deck_gl_json_chart")) == 1


def test_2d_map_carries_the_weather_overlay_without_errors():
    for label in ("Monsoon (Heavy Rain)", "Summer (Peak Heat)", "Winter (Solar & Wind)"):
        at = run_app()
        at.selectbox(key="w_season").set_value(label).run()
        assert not at.exception and not at.error
        assert len(at.get("deck_gl_json_chart")) == 0 and banners(at)


# ---- v3.0-C: inspector, themes and prompt pill box ---------------------------------------------------------

THEME_OPTIONS = ["Architectural Maquette (Daylight)", "Dark GIS Blueprint"]
INSPECTOR_BADGES = ["Good", "Moderate", "High Risk", "Low Flood Risk", "Moderate Flood Risk", "High Runoff Risk"]


def test_3d_theme_radio_has_two_options_and_blueprint_gives_a_dark_basemap():
    import json

    at = go_3d(run_app())
    theme = at.radio(key="single_theme")
    assert theme.label == "3D Visual Theme" and theme.options == THEME_OPTIONS
    assert theme.value == THEME_OPTIONS[0]
    light = json.loads(at.get("deck_gl_json_chart")[0].proto.json)["mapStyle"]
    at.radio(key="single_theme").set_value("Dark GIS Blueprint").run()
    assert not at.exception and not at.error
    dark = json.loads(at.get("deck_gl_json_chart")[0].proto.json)["mapStyle"]
    assert "dark" in str(dark).lower() and dark != light


def test_plot_and_parcel_inspector_shows_three_cards_with_status_badges():
    at = run_app()
    assert not at.exception
    assert any("Plot & Parcel Inspector" in h.value for h in at.subheader)
    cards = [m.value for m in at.markdown if 'class="ng-card"' in m.value]
    assert len(cards) == 3
    for card in cards:
        assert any(f">{badge}<" in card for badge in INSPECTOR_BADGES)


def test_prompt_pill_box_shows_mode_changes_and_the_unapplied_location_note():
    at = run_app()
    at.text_input(key="prompt_text").set_value("50k people, 30% parks near the lake")
    click(at, "Apply")
    assert not at.exception and not at.error
    boxes = pillboxes(at)
    assert len(boxes) == 1
    assert "Built-in Rule Parser" in boxes[0] and "Population" in boxes[0]
    assert "Park Pocket near water: pin placed" in boxes[0]  # "parks near the lake" is now a spatial placement
    at.text_input(key="prompt_text").set_value("futuristic feel near the lake")
    click(at, "Apply")
    assert "near the lake" in pillboxes(at)[0] and "map click tool" in pillboxes(at)[0]  # no facility: still just a hint


def test_spatial_prompt_places_a_pin_and_shows_a_trade_off_insight_and_history():
    at = run_app()
    at.text_input(key="prompt_text").set_value("50k people, hospital near center")
    click(at, "Apply")
    assert not at.exception and not at.error
    pins = at.session_state["manual_pins"]
    assert len(pins) == 1 and pins[0]["brush"] == "Hospital"
    box = pillboxes(at)[0]
    assert "Hospital near the center: pin placed" in box and "Population" in box
    insight = [m.value for m in at.markdown if m.value.startswith('<div class="ng-insight">')]
    assert len(insight) == 1 and "Trade-off insight:" in insight[0] and insight[0].count(".") >= 1
    assert [h["prompt"] for h in at.session_state["prompt_history"]] == ["50k people, hospital near center"]
    # a long conversation keeps only the last three interactions
    for text in ("30% parks", "monsoon", "high-rise", "spacing 150m"):
        at.text_input(key="prompt_text").set_value(text)
        click(at, "Apply")
    assert [h["prompt"] for h in at.session_state["prompt_history"]] == ["monsoon", "high-rise", "spacing 150m"]
    assert len(at.session_state["manual_pins"]) == 1  # the pin is not placed again by later prompts


def test_guided_tour_button_replays_the_tour_with_a_new_key():
    at = run_app()
    assert not at.exception and at.session_state["tour_auto_started"]
    run0 = at.session_state["tour_run"] if "tour_run" in at.session_state else 0
    at.button(key="tour_button").click().run()
    assert not at.exception and at.session_state["tour_run"] == run0 + 1
