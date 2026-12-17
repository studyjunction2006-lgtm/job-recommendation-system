"""Headless Streamlit UI tests using AppTest."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


def test_app_boots_and_renders_default_recommendations():
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    assert not at.exception
    assert len(at.metric) >= 4
    # Top match metric should show a percentage string
    assert "%" in at.metric[2].value
    assert not at.error


def test_preset_switch_updates_profile_and_recommendations():
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    assert not at.exception

    at.button(key="preset_DevOps / SRE").click().run()
    assert not at.exception
    assert "DevOps" in at.session_state["target_role"]
    assert "kubernetes" in at.session_state["selected_skills"]
    assert any("DevOps" in m.value or "Reliability" in m.value for m in at.markdown)


def test_saving_job_updates_saved_count():
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    assert not at.exception
    assert at.session_state["saved_job_ids"] == []

    save_buttons = [b for b in at.button if b.key and b.key.startswith("save_")]
    assert save_buttons, "Expected at least one Save job button on recommendation cards"
    save_buttons[0].click().run()

    assert not at.exception
    assert len(at.session_state["saved_job_ids"]) == 1
    assert at.metric[3].value == "1"


def test_strict_filter_with_high_salary_shows_warning_gracefully():
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    at.sidebar.slider(key="min_salary").set_value(200000).run()
    at.sidebar.segmented_control(key="experience_level").set_value("Junior").run()
    at.sidebar.toggle(key="strict_filters").set_value(True).run()

    assert not at.exception
    assert at.warning
