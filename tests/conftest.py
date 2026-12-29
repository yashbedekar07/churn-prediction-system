"""Shared fixtures. Each test process uses its own temporary SQLite database."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

# Set before any test imports api.database, which reads the variable on import.
_TEMP_DIR = tempfile.TemporaryDirectory(prefix="churn_tests_", ignore_cleanup_errors=True)
os.environ["DATABASE_URL"] = f"sqlite:///{(Path(_TEMP_DIR.name) / 'test.db').as_posix()}"


@pytest.fixture
def customer() -> dict:
    """A new, month-to-month fiber customer: a typical high-risk profile."""
    return {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.0,
        "TotalCharges": 170.0,
    }


@pytest.fixture
def loyal_customer(customer: dict) -> dict:
    """A long-standing, two-year-contract customer: a typical low-risk profile."""
    return customer | {
        "Partner": "Yes",
        "tenure": 70,
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "TechSupport": "Yes",
        "Contract": "Two year",
        "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": 60.0,
        "TotalCharges": 4200.0,
    }
