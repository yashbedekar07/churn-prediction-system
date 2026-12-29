"""Tests for the Streamlit page, run in-process without the API."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from api.database import init_db, recent_predictions
from ml import predict

APP = Path(__file__).resolve().parent.parent / "frontend" / "app.py"


@pytest.fixture
def page() -> AppTest:
    init_db()
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    return app


def test_page_loads_with_data_warning(page: AppTest) -> None:
    assert page.title[0].value == "Customer churn predictor"
    assert "do not enter real customer data" in page.warning[0].value
    assert not page.error


def test_prediction_shows_result_reasons_and_history(page: AppTest) -> None:
    before = len(recent_predictions(500))
    page.button(key="predict").click().run()
    assert not page.exception and not page.error
    assert page.metric[0].label == "Churn probability"
    assert page.metric[0].value.endswith("%")
    text = [m.value for m in page.markdown]
    assert sum("the churn risk." in t for t in text) == 5
    assert any("High risk" in t for t in text)
    assert len(recent_predictions(500)) == before + 1
    assert len(page.dataframe[0].value) == before + 1


def test_no_phone_and_no_internet_is_rejected_with_message(page: AppTest) -> None:
    page.toggle(key="phone").set_value(False)
    page.selectbox(key="internet").select("No").run()
    assert page.toggle(key="multiple_lines").disabled
    assert page.multiselect(key="addons").disabled
    page.button(key="predict").click().run()
    assert "phone service, internet service, or both" in page.error[0].value


@pytest.mark.parametrize("service", ["phone", "internet"])
def test_dependent_fields_never_contradict(page: AppTest, service: str) -> None:
    """Choices made before a service is removed must not leak into the prediction."""
    page.toggle(key="multiple_lines").set_value(True)
    page.multiselect(key="addons").set_value(["TechSupport"]).run()
    if service == "phone":
        page.toggle(key="phone").set_value(False).run()
    else:
        page.selectbox(key="internet").select("No").run()
    page.button(key="predict").click().run()
    assert not page.error and not page.exception


def test_new_customer_with_zero_tenure(page: AppTest) -> None:
    page.slider(key="tenure").set_value(0).run()
    page.button(key="predict").click().run()
    assert not page.error and not page.exception
    assert recent_predictions(1)[0]["customer"]["TotalCharges"] == 0


def test_changed_details_hide_the_old_result(page: AppTest) -> None:
    page.button(key="predict").click().run()
    page.selectbox(key="contract").select("Two year").run()
    assert not page.metric
    assert "details have changed" in page.info[0].value


def test_csv_upload_scores_customers(page: AppTest, customer: dict) -> None:
    bad = customer | {"Contract": "Lifetime"}
    content = pd.DataFrame([customer, customer, bad]).to_csv(index=False).encode()
    page.file_uploader(key="csv").upload("customers.csv", content, "text/csv").run()
    assert not page.exception
    metrics = {m.label: m.value for m in page.metric}
    assert metrics["Customers scored"] == "2" and metrics["High risk"] == "2"
    assert any("1 customers were skipped" in w.value for w in page.warning)
    assert "Download results" in [b.label for b in page.download_button]


def test_bad_csv_shows_clear_error(page: AppTest) -> None:
    page.file_uploader(key="csv").upload("bad.csv", b"a,b\n1,2\n", "text/csv").run()
    assert not page.exception
    assert "Missing columns" in page.error[0].value


def test_missing_model_shows_clear_error(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    predict.load_model.cache_clear()
    monkeypatch.setattr(predict, "MODEL_PATH", tmp_path / "missing.joblib")
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    assert "python -m ml.train" in app.error[0].value
    predict.load_model.cache_clear()
