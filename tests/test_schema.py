"""Tests for the shared input rules."""

from __future__ import annotations

import pandas as pd
import pytest
from pydantic import ValidationError

from ml.preprocess import INTERNET_ADDONS, RAW_FEATURES
from ml.schema import CustomerInput, readable_errors
from ml.train import DATA_PATH

NO_INTERNET = {"InternetService": "No"} | {a: "No internet service" for a in INTERNET_ADDONS}


def errors_for(record: dict) -> str:
    with pytest.raises(ValidationError) as caught:
        CustomerInput(**record)
    return " | ".join(readable_errors(caught.value))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"PhoneService": "No", "MultipleLines": "Yes"}, "MultipleLines must be"),
        ({"MultipleLines": "No phone service"}, "MultipleLines cannot be"),
        ({"InternetService": "No"}, "OnlineSecurity must be"),
        ({"TechSupport": "No internet service"}, "TechSupport cannot be"),
        ({"PhoneService": "No", "MultipleLines": "No phone service"} | NO_INTERNET, "or both"),
        ({"tenure": 0}, "when tenure is 0"),
        ({"TotalCharges": None}, "when tenure is above 0"),
        ({"MonthlyCharges": -1}, "MonthlyCharges"),
        ({"MonthlyCharges": float("nan")}, "MonthlyCharges"),
        ({"tenure": 2.5}, "tenure"),
        ({"Contract": "Lifetime"}, "Contract"),
        ({"Nickname": "x"}, "Nickname"),
    ],
)
def test_invalid_input_is_rejected(customer: dict, changes: dict, message: str) -> None:
    assert message in errors_for(customer | changes)


def test_valid_phone_only_and_new_customers(customer: dict) -> None:
    assert CustomerInput(**(customer | NO_INTERNET)).InternetService == "No"
    new = CustomerInput(**(customer | {"tenure": 0, "TotalCharges": None}))
    assert new.TotalCharges == 0.0


def test_every_customer_in_the_dataset_is_valid() -> None:
    """The contradiction rules must never reject real data."""
    raw = pd.read_csv(DATA_PATH)[RAW_FEATURES]
    raw["TotalCharges"] = pd.to_numeric(raw["TotalCharges"], errors="coerce").fillna(0)
    for record in raw.to_dict("records"):
        CustomerInput(**record)
