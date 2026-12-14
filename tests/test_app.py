"""Streamlit AppTest integration tests for app.py."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest


def test_app_loads_and_runs_review_and_benchmark() -> None:
    at = AppTest.from_file("../app.py", default_timeout=15).run()
    assert not at.exception

    # Trigger the 4-step review in Static Fallback mode
    at.button(key="run_review_btn").click().run()
    assert not at.exception
    assert at.session_state["review_report"] is not None
    assert len(at.metric) >= 4

    # Switch display to Table view
    at.segmented_control(key="findings_view_mode").set_value("Table").run()
    assert not at.exception

    # Trigger Historical Benchmark
    at.button(key="run_benchmark_btn").click().run()
    assert not at.exception
    assert at.session_state["benchmark_summary"] is not None
