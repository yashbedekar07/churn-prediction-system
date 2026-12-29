"""Load the trained model and score customers.

The API, the web page, and CSV scoring all go through this module.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ml.preprocess import prepare_features

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "churn_model.joblib"
METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"


class ModelNotFoundError(RuntimeError):
    """The trained model file is missing."""


@lru_cache(maxsize=1)
def load_model() -> dict[str, Any]:
    """Load the saved model bundle once per process.

    Keys: ``transformer``, ``model``, ``calibration`` (slope and intercept),
    ``cutoff``, and ``high_risk_cutoff``.
    """
    if not MODEL_PATH.exists():
        raise ModelNotFoundError(
            f"No trained model at {MODEL_PATH}. Run `python -m ml.train` first."
        )
    return joblib.load(MODEL_PATH)


def calibrate(margin: np.ndarray, calibration: dict[str, float]) -> np.ndarray:
    """Convert raw log-odds into calibrated probabilities.

    SMOTE trains on a 50/50 class mix, which inflates raw probabilities. This
    rescales them so they reflect the real churn rate.
    """
    score = calibration["slope"] * np.asarray(margin, dtype=float) + calibration["intercept"]
    return 1.0 / (1.0 + np.exp(-score))


def risk_level(probability: float, bundle: dict[str, Any]) -> str:
    """Low is below the decision cutoff; High means more likely than not to leave."""
    if probability < bundle["cutoff"]:
        return "Low"
    return "High" if probability >= bundle["high_risk_cutoff"] else "Medium"


def encode(customers: pd.DataFrame) -> pd.DataFrame:
    """Run raw customer records through the saved preprocessing."""
    return load_model()["transformer"].transform(prepare_features(customers))


def score_customers(customers: pd.DataFrame) -> pd.DataFrame:
    """Return churn probability, risk level, and decision for each row."""
    bundle = load_model()
    margin = bundle["model"].predict(encode(customers), output_margin=True)
    probability = calibrate(margin, bundle["calibration"])
    return pd.DataFrame(
        {
            "churn_probability": probability,
            "risk_level": [risk_level(p, bundle) for p in probability],
            "will_churn": probability >= bundle["cutoff"],
        },
        index=customers.index,
    )


def predict_customer(customer: dict[str, Any]) -> dict[str, Any]:
    """Score one customer and explain the result."""
    from ml.explain import explain_customer  # SHAP is slow to import; load it on first use.

    row = score_customers(pd.DataFrame([customer])).iloc[0]
    return {
        "churn_probability": float(row["churn_probability"]),
        "risk_level": str(row["risk_level"]),
        "will_churn": bool(row["will_churn"]),
        "reasons": explain_customer(customer),
    }
