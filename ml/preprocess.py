"""Cleaning and feature engineering shared by training and prediction.

``prepare_features`` is the single entry point. Training calls it on the whole
dataset and prediction calls it on one or many customers, so both always see
identical features. Scaling and one-hot encoding are learned from training data
by the transformer returned from ``build_transformer``.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Churn"
ID_COLUMN = "customerID"

INTERNET_ADDONS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

# Columns a customer record must have before feature engineering.
RAW_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    *INTERNET_ADDONS,
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

NUMERIC_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "num_services",
    "avg_monthly_spend",
]
CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    *INTERNET_ADDONS,
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "tenure_group",
]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

TENURE_BINS = [-1, 12, 24, 48, 60, float("inf")]
TENURE_LABELS = ["0-12", "13-24", "25-48", "49-60", "61+"]


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the ID, convert numbers, and simplify redundant categories.

    ``TotalCharges`` is blank in the raw data only for customers with zero
    tenure, who have not been billed yet, so blanks become 0.

    "No internet service" and "No phone service" become "No": the
    InternetService and PhoneService columns already carry that information.
    """
    missing = [c for c in RAW_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    df = df.drop(columns=[ID_COLUMN], errors="ignore").copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    for column in ["SeniorCitizen", "tenure", "MonthlyCharges"]:
        df[column] = pd.to_numeric(df[column], errors="raise")

    df["MultipleLines"] = df["MultipleLines"].replace({"No phone service": "No"})
    for column in INTERNET_ADDONS:
        df[column] = df[column].replace({"No internet service": "No"})
    return df


def encode_target(churn: pd.Series) -> pd.Series:
    """Convert Yes/No to 1/0.

    Mapping by value rather than checking the dtype works on pandas 2 (object
    strings) and pandas 3 (the dedicated ``str`` dtype) alike.
    """
    encoded = churn.map({"Yes": 1, "No": 0, 1: 1, 0: 0})
    if encoded.isna().any():
        raise ValueError("Churn must contain only Yes/No or 1/0 values")
    return encoded.astype(int)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add tenure group, number of services, and average monthly spend."""
    df = df.copy()
    df["tenure_group"] = pd.cut(df["tenure"], bins=TENURE_BINS, labels=TENURE_LABELS).astype(str)

    yes_no_services = ["PhoneService", "MultipleLines", *INTERNET_ADDONS]
    df["num_services"] = (df[yes_no_services] == "Yes").sum(axis=1) + (
        df["InternetService"] != "No"
    ).astype(int)

    # New customers have no billing history, so use their current monthly charge.
    average = df["TotalCharges"] / df["tenure"].where(df["tenure"] > 0)
    df["avg_monthly_spend"] = average.fillna(df["MonthlyCharges"])
    return df


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw customer records into the model's input columns."""
    return engineer_features(clean_data(df))[MODEL_FEATURES]


def build_transformer() -> ColumnTransformer:
    """Return an unfitted scaler and one-hot encoder for prepared features."""
    transformer = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        verbose_feature_names_out=False,
    )
    return transformer.set_output(transform="pandas")
