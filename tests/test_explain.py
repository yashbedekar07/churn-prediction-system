"""Tests for SHAP explanations."""

from __future__ import annotations

import pandas as pd
import pytest

from ml.explain import LABELS, attribute_contributions, describe, explain_customer, get_explainer
from ml.predict import calibrate, load_model, predict_customer


def test_five_reasons_sorted_by_strength(customer: dict) -> None:
    impacts = [abs(r["impact"]) for r in explain_customer(customer)]
    assert len(impacts) == 5
    assert impacts == sorted(impacts, reverse=True)


def test_effect_matches_sign_and_text(customer: dict, loyal_customer: dict) -> None:
    for reason in explain_customer(customer) + explain_customer(loyal_customer):
        assert reason["effect"] == ("raises" if reason["impact"] > 0 else "lowers")
        assert reason["text"] == f"{reason['description']} {reason['effect']} the churn risk."


def test_contract_reason_points_the_right_way(customer: dict, loyal_customer: dict) -> None:
    risky = {r["feature"]: r for r in explain_customer(customer)}
    loyal = {r["feature"]: r for r in explain_customer(loyal_customer)}
    assert risky["Contract"]["text"] == "Month-to-month contract raises the churn risk."
    assert loyal["Contract"]["text"] == "Two year contract lowers the churn risk."


def test_contributions_add_up_to_the_prediction(customer: dict, loyal_customer: dict) -> None:
    calibration = load_model()["calibration"]
    base = float(get_explainer().expected_value)
    for record in (customer, loyal_customer):
        margin = base + attribute_contributions(record).sum() / calibration["slope"]
        expected = predict_customer(record)["churn_probability"]
        assert calibrate(margin, calibration) == pytest.approx(expected, abs=1e-4)


def test_every_attribute_has_a_label_and_description(customer: dict) -> None:
    attributes = attribute_contributions(customer).index
    assert set(attributes) == set(LABELS)
    for attribute in attributes:
        assert describe(attribute, customer, num_services=2)


@pytest.mark.parametrize(
    ("attribute", "value", "expected"),
    [
        ("tenure", 1, "Customer for 1 month"),
        ("PaymentMethod", "Credit card (automatic)", "Pays by credit card automatically"),
        ("InternetService", "No", "No internet service"),
        ("TechSupport", "No internet service", "No tech support (no internet service)"),
        ("StreamingTV", "Yes", "Has streaming TV"),
        ("SeniorCitizen", 1, "Senior citizen"),
        ("MonthlyCharges", 85, "Monthly charge of $85.00"),
    ],
)
def test_plain_language(customer: dict, attribute: str, value: object, expected: str) -> None:
    assert describe(attribute, customer | {attribute: value}, num_services=2) == expected


def test_explanations_do_not_depend_on_other_rows(customer: dict) -> None:
    first = attribute_contributions(customer)
    pd.testing.assert_series_equal(first, attribute_contributions(customer))
