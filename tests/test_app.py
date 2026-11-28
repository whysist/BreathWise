"""Streamlit AppTest smoke tests. No network and no LLM key needed."""
from pathlib import Path

import pytest
import requests
from streamlit.testing.v1 import AppTest

from breathewise import data_provider as dp

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture(autouse=True)
def no_llm_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)


def no_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network used")
    monkeypatch.setattr(dp.requests, "get", boom)


def sample_app():
    at = AppTest.from_file(APP, default_timeout=15).run()
    at.checkbox(key="use_sample").check().run()
    return at


def click_build(at):
    next(b for b in at.button if b.label == "Build my plan").click().run()
    return at


def test_app_starts_without_network_and_prompts_for_a_place(monkeypatch):
    no_network(monkeypatch)
    at = AppTest.from_file(APP, default_timeout=15).run()
    assert not at.exception
    assert at.title[0].value == "BreatheWise"
    assert any("Search for a place" in i.value for i in at.info)


def test_aqi_is_the_headline_metric_with_clear_labelling(monkeypatch):
    no_network(monkeypatch)
    at = sample_app()
    assert not at.exception
    assert any("Sample data — not live" in w.value for w in at.warning)
    metrics = {m.label: m.value for m in at.metric}
    assert list(metrics)[0] == "US AQI right now (modelled)"
    assert metrics["US AQI right now (modelled)"].isdigit()
    body = " ".join(m.value for m in at.markdown)
    assert "not India's National AQI" in body
    assert any("Modelled forecast estimate" in i.value for i in at.info)


def test_no_plan_until_the_routine_is_submitted(monkeypatch):
    no_network(monkeypatch)
    at = sample_app()
    assert "Getting around" not in [h.value for h in at.subheader]
    assert "Your plan for today" not in [h.value for h in at.header]
    assert any("Build my plan" in i.value for i in at.info)
    click_build(at)
    assert not at.exception
    assert "Your plan for today" in [h.value for h in at.header]
    assert "Your day in the forecast" in [h.value for h in at.subheader]
    assert any("AI explanations are disabled" in i.value for i in at.info)


def test_plan_reflects_the_entered_routine(monkeypatch):
    no_network(monkeypatch)
    at = sample_app()
    at.selectbox(key="pref_mode").select("motorcycle").run()
    at.number_input(key="pref_distance").set_value(18.0).run()
    at.radio(key="pref_cooking").set_value("biomass").run()
    at.multiselect(key="pref_household").set_value(["children"]).run()
    click_build(at)
    assert not at.exception
    body = " ".join(m.value for m in at.markdown)
    assert "18 km" in body and "Motorcycle" in body and "solid fuel" in body and "young children" in body


def test_outdoor_exercise_time_can_be_selected_before_building_a_plan(monkeypatch):
    no_network(monkeypatch)
    at = sample_app()
    at.radio(key="pref_exercise").set_value("outdoors").run()
    at.radio(key="pref_exercise_time").set_value("evening").run()
    click_build(at)
    assert not at.exception
    assert "Your plan for today" in [h.value for h in at.header]


def test_work_from_home_hides_commute_section(monkeypatch):
    no_network(monkeypatch)
    at = sample_app()
    at.selectbox(key="pref_mode").select("wfh").run()
    click_build(at)
    assert not at.exception
    assert "Getting around" not in [h.value for h in at.subheader]


def test_unavailable_api_shows_error_and_retry(monkeypatch):
    def down(*a, **k):
        raise requests.ConnectionError("down")
    monkeypatch.setattr(dp.requests, "get", down)
    at = AppTest.from_file(APP, default_timeout=15)
    at.session_state["places"] = [{"name": "X", "region": "", "country": "Y", "latitude": 1.0,
                                   "longitude": 2.0, "label": "X, Y"}]
    at.run()
    assert not at.exception
    assert any("unavailable" in e.value for e in at.error)
    assert any("Retry" in b.label for b in at.button)


def test_place_in_url_is_restored_and_shows_the_verdict_first(monkeypatch):
    no_network(monkeypatch)
    sample = dp.load_sample()
    monkeypatch.setattr(dp, "fetch_air_quality", lambda lat, lon: {**sample, "is_sample": False})
    at = AppTest.from_file(APP, default_timeout=15)
    at.query_params.update({"place": "Hyderabad, Telangana, India", "lat": "17.3850", "lon": "78.4867"})
    at.run()
    assert not at.exception
    assert not at.selectbox or all("Which one" not in s.label for s in at.selectbox)  # single place: no dropdown
    assert [m.label for m in at.metric][0] == "US AQI right now (modelled)"
    assert any("Hyderabad, Telangana, India" in c.value for c in at.caption)


def test_bad_coordinates_in_url_are_ignored(monkeypatch):
    no_network(monkeypatch)
    at = AppTest.from_file(APP, default_timeout=15)
    at.query_params.update({"place": "<b>x</b>", "lat": "999", "lon": "abc"})
    at.run()
    assert not at.exception
    assert any("Search for a place" in i.value for i in at.info)


def test_visitor_can_bring_their_own_key_and_it_is_not_kept_in_results(monkeypatch):
    no_network(monkeypatch)
    calls = []

    def fake_explain(context, question, api_key, model, client=None):
        calls.append((api_key, model))
        return {"text": "AI says hello", "note": None}

    monkeypatch.setattr("breathewise.assistant.explain", fake_explain)
    at = click_build(sample_app())
    assert any("AI explanations are disabled" in i.value for i in at.info)
    at.text_input(key="user_gemini_key").input("AIza-test-key").run()
    at.text_area[0].input("Can my child play outside?").run()
    next(b for b in at.button if b.label == "Explain my plan with AI").click().run()
    assert not at.exception
    assert calls == [("AIza-test-key", "gemini-flash-latest")]
    assert "AIza" not in str(at.session_state["ai_result"])
    assert any("AI says hello" in m.value for m in at.markdown)


def test_shared_key_is_capped_per_session(monkeypatch):
    no_network(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "server-key")
    monkeypatch.setattr("breathewise.assistant.explain",
                        lambda *a, **k: {"text": "ok", "note": None})
    at = click_build(sample_app())
    assert not any(t.key == "user_gemini_key" for t in at.text_input)
    at.session_state["ai_calls"] = 5
    at.run()
    assert any("AI questions per visit" in w.value for w in at.warning)


def test_markdown_in_a_crafted_place_url_is_not_rendered(monkeypatch):
    no_network(monkeypatch)
    sample = dp.load_sample()
    monkeypatch.setattr(dp, "fetch_air_quality", lambda lat, lon: {**sample, "is_sample": False})
    at = AppTest.from_file(APP, default_timeout=15)
    at.query_params.update({"place": "![x](http://evil.example/p.png)", "lat": "17.3850", "lon": "78.4867"})
    at.run()
    assert not at.exception
    shown = " ".join(c.value for c in at.caption)
    assert "evil.example" in shown  # the text survives as plain words...
    assert "![" not in shown and "](" not in shown  # ...but the Markdown syntax does not
