"""Train, evaluate, and save the churn model.

Run with:  python -m ml.train

The data is split 60/20/20 into train, validation, and test sets.

* Train: compare models, tune XGBoost, calibrate probabilities (all by 5-fold
  cross-validation), and fit the final model.
* Validation: choose the decision cutoff.
* Test: used once, for the reported results.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

from ml.predict import METRICS_PATH, MODEL_PATH, PROJECT_ROOT, calibrate
from ml.preprocess import TARGET, build_transformer, encode_target, prepare_features

logger = logging.getLogger(__name__)

DATA_PATH = PROJECT_ROOT / "data" / "telco_churn.csv"
SEED = 42
N_FOLDS = 5
N_TRIALS = 50
TARGET_RECALL = 0.80
HIGH_RISK_CUTOFF = 0.50

Fold = tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]


def split_data(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Stratified 60/20/20 train/validation/test split."""
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=SEED
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def make_folds(X: pd.DataFrame, y: pd.Series) -> list[Fold]:
    """Build cross-validation folds with preprocessing and SMOTE inside each one.

    The transformer and SMOTE only ever see a fold's training part. The folds do
    not depend on model settings, so they are built once and reused.
    """
    folds = []
    splitter = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    for train_idx, val_idx in splitter.split(X, y):
        transformer = build_transformer().fit(X.iloc[train_idx])
        X_fit, y_fit = SMOTE(random_state=SEED).fit_resample(
            transformer.transform(X.iloc[train_idx]), y.iloc[train_idx]
        )
        folds.append((X_fit, y_fit, transformer.transform(X.iloc[val_idx]), y.iloc[val_idx]))
    return folds


def make_xgboost(**params: Any) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        **params, tree_method="hist", eval_metric="logloss", random_state=SEED, n_jobs=2
    )


def cross_val_auc(make_model: Any, folds: list[Fold]) -> tuple[float, float]:
    """Return the mean and standard deviation of ROC-AUC over the folds."""

    def score(fold: Fold) -> float:
        X_fit, y_fit, X_val, y_val = fold
        return roc_auc_score(y_val, make_model().fit(X_fit, y_fit).predict_proba(X_val)[:, 1])

    scores = Parallel(n_jobs=N_FOLDS, prefer="threads")(delayed(score)(f) for f in folds)
    return float(np.mean(scores)), float(np.std(scores))


def tune_xgboost(folds: list[Fold]) -> optuna.Study:
    """Search XGBoost settings, maximising cross-validated ROC-AUC."""

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
        return cross_val_auc(lambda: make_xgboost(**params), folds)[0]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED)
    )
    study.optimize(objective, n_trials=N_TRIALS)
    return study


def fit_calibration(params: dict[str, Any], folds: list[Fold]) -> dict[str, float]:
    """Fit Platt scaling on out-of-fold predictions, which contain no SMOTE rows."""
    margins, targets = [], []
    for X_fit, y_fit, X_val, y_val in folds:
        model = make_xgboost(**params).fit(X_fit, y_fit)
        margins.append(model.predict(X_val, output_margin=True))
        targets.append(y_val)
    scaler = LogisticRegression(C=1e6).fit(
        np.concatenate(margins).reshape(-1, 1), np.concatenate(targets)
    )
    return {"slope": float(scaler.coef_[0, 0]), "intercept": float(scaler.intercept_[0])}


def choose_cutoff(y_true: pd.Series, probability: np.ndarray, target_recall: float) -> float:
    """Return the highest cutoff that still catches ``target_recall`` of churners.

    Lower cutoffs catch more churners but raise more false alarms, so the
    highest cutoff that meets the target wastes the fewest retention offers.
    """
    churner_scores = np.sort(probability[np.asarray(y_true) == 1])[::-1]
    needed = int(np.ceil(target_recall * len(churner_scores)))
    # Round down so that saved values remain at or below the score they must include.
    return float(np.floor(churner_scores[needed - 1] * 10_000) / 10_000)


def evaluate(y_true: pd.Series, probability: np.ndarray, cutoff: float) -> dict[str, Any]:
    """Compute every reported metric at a given cutoff."""
    predicted = probability >= cutoff
    tn, fp, fn, tp = confusion_matrix(y_true, predicted).ravel()
    return {
        "cutoff": round(float(cutoff), 4),
        "accuracy": round(accuracy_score(y_true, predicted), 4),
        "precision": round(precision_score(y_true, predicted, zero_division=0), 4),
        "recall": round(recall_score(y_true, predicted), 4),
        "f1": round(f1_score(y_true, predicted), 4),
        "roc_auc": round(roc_auc_score(y_true, probability), 4),
        "brier": round(brier_score_loss(y_true, probability), 4),
        "confusion_matrix": {
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
        },
    }


def train() -> dict[str, Any]:
    """Run the full pipeline and save the model bundle and metrics."""
    raw = pd.read_csv(DATA_PATH)
    X, y = prepare_features(raw), encode_target(raw[TARGET])
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    logger.info("Train %d, validation %d, test %d rows", len(X_train), len(X_val), len(X_test))

    folds = make_folds(X_train, y_train)
    candidates = {
        "Logistic Regression": lambda: LogisticRegression(max_iter=2000),
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, random_state=SEED, n_jobs=2
        ),
        "XGBoost (default)": make_xgboost,
    }
    comparison = {}
    for name, make_model in candidates.items():
        mean, std = cross_val_auc(make_model, folds)
        comparison[name] = {"cv_roc_auc": round(mean, 4), "cv_std": round(std, 4)}
        logger.info("%s: CV ROC-AUC %.4f (+/- %.4f)", name, mean, std)

    logger.info("Tuning XGBoost with Optuna (%d trials)", N_TRIALS)
    params = tune_xgboost(folds).best_params
    mean, std = cross_val_auc(lambda: make_xgboost(**params), folds)
    comparison["XGBoost (tuned)"] = {"cv_roc_auc": round(mean, 4), "cv_std": round(std, 4)}
    logger.info("XGBoost (tuned): CV ROC-AUC %.4f (+/- %.4f)", mean, std)

    calibration = fit_calibration(params, folds)
    transformer = build_transformer().fit(X_train)
    X_fit, y_fit = SMOTE(random_state=SEED).fit_resample(transformer.transform(X_train), y_train)
    model = make_xgboost(**params).fit(X_fit, y_fit)

    def probability(features: pd.DataFrame) -> np.ndarray:
        margin = model.predict(transformer.transform(features), output_margin=True)
        return calibrate(margin, calibration)

    val_probability, test_probability = probability(X_val), probability(X_test)
    cutoff = choose_cutoff(y_val, val_probability, TARGET_RECALL)
    metrics = {
        "rows": {"train": len(X_train), "validation": len(X_val), "test": len(X_test)},
        "model_comparison": comparison,
        "best_params": params,
        "calibration": calibration,
        "target_recall": TARGET_RECALL,
        "validation": evaluate(y_val, val_probability, cutoff),
        "validation_cutoff_tradeoff": [
            evaluate(y_val, val_probability, c) for c in (0.2, 0.3, 0.4, 0.5, 0.6)
        ],
        "test": evaluate(y_test, test_probability, cutoff),
        "test_at_default_0.5_cutoff": evaluate(y_test, test_probability, 0.5),
        "test_brier_before_calibration": round(
            brier_score_loss(y_test, model.predict_proba(transformer.transform(X_test))[:, 1]), 4
        ),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "transformer": transformer,
        "model": model,
        "calibration": calibration,
        "cutoff": cutoff,
        # High risk must never start below the cutoff.
        "high_risk_cutoff": max(HIGH_RISK_CUTOFF, cutoff),
    }
    joblib.dump(bundle, MODEL_PATH, compress=3)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    logger.info("Saved %s and %s", MODEL_PATH.name, METRICS_PATH.name)
    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    print(json.dumps(train(), indent=2))
