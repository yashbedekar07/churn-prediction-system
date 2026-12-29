"""Tests for the training rules that protect the evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.preprocess import TARGET, encode_target, prepare_features
from ml.train import DATA_PATH, choose_cutoff, evaluate, make_folds, split_data


@pytest.fixture(scope="module")
def dataset() -> tuple[pd.DataFrame, pd.Series]:
    raw = pd.read_csv(DATA_PATH)
    return prepare_features(raw), encode_target(raw[TARGET])


def test_split_is_stratified_and_has_no_overlap(dataset) -> None:
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(*dataset)
    assert len(X_train) + len(X_val) + len(X_test) == 7043
    assert not set(X_train.index) & set(X_val.index)
    assert not (set(X_train.index) | set(X_val.index)) & set(X_test.index)
    for y in (y_train, y_val, y_test):
        assert y.mean() == pytest.approx(0.265, abs=0.005)


def test_smote_balances_only_the_training_part_of_each_fold(dataset) -> None:
    X, y = dataset[0].iloc[:1000], dataset[1].iloc[:1000]
    folds = make_folds(X, y)
    assert sum(len(X_val) for _, _, X_val, _ in folds) == 1000
    for _, y_fit, _, y_val in folds:
        assert y_fit.mean() == pytest.approx(0.5)
        assert y_val.mean() == pytest.approx(y.mean(), abs=0.01)


def test_cutoff_is_highest_that_reaches_target_recall() -> None:
    y = pd.Series([1, 1, 1, 1, 1, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.6, 0.1, 0.65, 0.2, 0.05])
    cutoff = choose_cutoff(y, p, target_recall=0.8)
    assert cutoff == pytest.approx(0.6, abs=1e-3)
    assert evaluate(y, p, cutoff)["recall"] == 0.8
    assert evaluate(y, p, cutoff + 0.01)["recall"] < 0.8
