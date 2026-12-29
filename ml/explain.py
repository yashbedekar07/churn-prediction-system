"""Explain predictions with SHAP, in plain language.

SHAP splits a prediction into one contribution per model input. Contributions
are added up per customer attribute (for example, all "Contract" columns), so
each reason refers to something a person would recognise.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import pandas as pd
import shap

from ml.predict import encode, load_model
from ml.preprocess import CATEGORICAL_FEATURES, NUMERIC_FEATURES, prepare_features

# Engineered features that restate another attribute are reported with it.
MERGED_FEATURES = {"tenure_group": "tenure", "avg_monthly_spend": "MonthlyCharges"}

LABELS = {
    "gender": "Gender",
    "SeniorCitizen": "Senior citizen",
    "Partner": "Partner",
    "Dependents": "Dependents",
    "tenure": "Time as a customer",
    "PhoneService": "Phone service",
    "MultipleLines": "Multiple lines",
    "InternetService": "Internet service",
    "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection",
    "TechSupport": "Tech support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies",
    "Contract": "Contract",
    "PaperlessBilling": "Paperless billing",
    "PaymentMethod": "Payment method",
    "MonthlyCharges": "Monthly charges",
    "TotalCharges": "Total charges",
    "num_services": "Number of services",
}


@lru_cache(maxsize=1)
def get_explainer() -> shap.TreeExplainer:
    return shap.TreeExplainer(load_model()["model"])


@lru_cache(maxsize=1)
def _column_attributes() -> dict[str, str]:
    """Map each encoded model column to the customer attribute it came from."""
    encoder = load_model()["transformer"].named_transformers_["cat"]
    columns = {name: name for name in NUMERIC_FEATURES}
    for feature, categories in zip(CATEGORICAL_FEATURES, encoder.categories_, strict=True):
        columns |= {f"{feature}_{category}": feature for category in categories}
    return {column: MERGED_FEATURES.get(name, name) for column, name in columns.items()}


def attribute_contributions(customer: dict[str, Any]) -> pd.Series:
    """Return each attribute's SHAP contribution to the calibrated log-odds.

    Calibration multiplies the model's log-odds by a constant slope, so scaling
    SHAP values by that slope keeps them consistent with the probability shown.
    """
    encoded = encode(pd.DataFrame([customer]))
    values = pd.Series(get_explainer().shap_values(encoded)[0], index=encoded.columns)
    return values.groupby(_column_attributes()).sum() * load_model()["calibration"]["slope"]


def describe(attribute: str, customer: dict[str, Any], num_services: int) -> str:
    """Describe a customer's value for one attribute in plain language."""
    value = customer.get(attribute)
    match attribute:
        case "tenure":
            months = int(value)
            return f"Customer for {months} month{'' if months == 1 else 's'}"
        case "MonthlyCharges":
            return f"Monthly charge of ${float(value):,.2f}"
        case "TotalCharges":
            return f"Total charges to date of ${float(value or 0):,.2f}"
        case "num_services":
            return f"Uses {num_services} service{'' if num_services == 1 else 's'}"
        case "Contract":
            return f"{value} contract"
        case "PaymentMethod":
            return f"Pays by {str(value).replace(' (automatic)', '').lower()}" + (
                " automatically" if "automatic" in str(value) else ""
            )
        case "InternetService":
            return "No internet service" if value == "No" else f"{value} internet"
        case "SeniorCitizen":
            return "Senior citizen" if int(value) else "Not a senior citizen"
        case "gender":
            return f"Gender: {str(value).lower()}"
    label = LABELS[attribute].lower().replace("tv", "TV")
    if value == "Yes":
        return f"Has {label}"
    if value == "No internet service":
        return f"No {label} (no internet service)"
    if value == "No phone service":
        return f"No {label} (no phone service)"
    return f"No {label}"


def explain_customer(customer: dict[str, Any], top_n: int = 5) -> list[dict[str, Any]]:
    """Return the attributes that moved this prediction most, strongest first.

    ``impact`` is in log-odds: positive raises the churn risk, negative lowers it.
    """
    contributions = attribute_contributions(customer)
    strongest = contributions.abs().sort_values(ascending=False).index[:top_n]
    num_services = int(prepare_features(pd.DataFrame([customer]))["num_services"].iloc[0])

    reasons = []
    for attribute in strongest:
        impact = float(contributions[attribute])
        effect = "raises" if impact > 0 else "lowers"
        description = describe(attribute, customer, num_services)
        reasons.append(
            {
                "feature": attribute,
                "description": description,
                "effect": effect,
                "impact": round(impact, 4),
                "text": f"{description} {effect} the churn risk.",
            }
        )
    return reasons
