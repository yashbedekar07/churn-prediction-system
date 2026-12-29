"""Tests for scoring, calibration, risk levels, and the saved model."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ml import predict
from ml.predict import calibrate, load_model, predict_customer, risk_level, score_customers


def test_prediction_has_probability_risk_and_five_reasons(customer: dict) -> None:
    result = predict_customer(customer)
    assert 0 <= result["churn_probability"] <= 1
    assert result["risk_level"] in {"Low", "Medium", "High"}
    assert len(result["reasons"]) == 5


def test_risky_customer_scores_above_loyal_customer(customer: dict, loyal_customer: dict) -> None:
    risky, loyal = score_customers(pd.DataFrame([customer, loyal_customer])).to_dict("records")
    assert risky["risk_level"] == "High" and risky["will_churn"]
    assert loyal["risk_level"] == "Low" and not loyal["will_churn"]


def test_batch_and_single_scores_match(customer: dict, loyal_customer: dict) -> None:
    batch = score_customers(pd.DataFrame([customer, loyal_customer]))["churn_probability"]
    single = [predict_customer(c)["churn_probability"] for c in (customer, loyal_customer)]
    assert batch.tolist() == pytest.approx(single)


def test_risk_level_boundaries() -> None:
    bundle = {"cutoff": 0.25, "high_risk_cutoff": 0.5}
    levels = [risk_level(p, bundle) for p in (0.0, 0.2499, 0.25, 0.4999, 0.5, 1.0)]
    assert levels == ["Low", "Low", "Medium", "Medium", "High", "High"]


def test_calibration_is_logistic_and_increasing() -> None:
    result = calibrate(np.array([-2.0, 0.0, 2.0]), {"slope": 1.0, "intercept": 0.0})
    assert result[1] == pytest.approx(0.5)
    assert (np.diff(result) > 0).all()


def test_missing_model_gives_clear_error(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    load_model.cache_clear()
    monkeypatch.setattr(predict, "MODEL_PATH", tmp_path / "missing.joblib")
    with pytest.raises(predict.ModelNotFoundError, match="ml.train"):
        load_model()
    load_model.cache_clear()


def test_saved_model_reproduces_reported_test_metrics() -> None:
    """The published numbers must come from the model that is actually shipped."""
    from ml.preprocess import TARGET, encode_target, prepare_features
    from ml.train import DATA_PATH, evaluate, split_data

    raw = pd.read_csv(DATA_PATH)
    _, _, X_test, _, _, y_test = split_data(prepare_features(raw), encode_target(raw[TARGET]))
    scores = score_customers(raw.loc[X_test.index])["churn_probability"].to_numpy()
    actual = evaluate(y_test, scores, load_model()["cutoff"])
    assert actual == json.loads(predict.METRICS_PATH.read_text())["test"]
