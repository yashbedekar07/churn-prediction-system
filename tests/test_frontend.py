"""Tests for the Streamlit page running on its own, without the API server."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "frontend" / "app.py")


@pytest.fixture
def page(monkeypatch: pytest.MonkeyPatch) -> AppTest:
    monkeypatch.delenv("API_URL", raising=False)
    return AppTest.from_file(APP_PATH, default_timeout=60).run()


def test_page_loads_without_api(page: AppTest) -> None:
    assert not page.exception
    assert not page.error


def test_prediction_is_shown_and_added_to_history(page: AppTest) -> None:
    page.button[0].click().run()

    assert not page.exception
    assert not page.error
    assert page.metric[0].label == "Churn Probability"
    history = page.dataframe[0].value
    assert f"{history.iloc[0]['churn_probability']:.1%}" == page.metric[0].value
