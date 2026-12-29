"""Tests for CSV scoring."""

from __future__ import annotations

import pandas as pd
import pytest

from ml.batch import MAX_ROWS, CsvError, example_csv, score_csv
from ml.predict import predict_customer
from ml.train import DATA_PATH


def to_csv(*records: dict) -> bytes:
    return pd.DataFrame(list(records)).to_csv(index=False).encode()


def test_scores_match_single_predictions(customer: dict, loyal_customer: dict) -> None:
    scored, rejected = score_csv(to_csv(customer, loyal_customer))
    expected = [predict_customer(c)["churn_probability"] for c in (customer, loyal_customer)]
    assert rejected.empty
    assert scored["churn_probability"].tolist() == pytest.approx(expected, abs=1e-4)


def test_invalid_rows_are_reported_and_valid_rows_still_scored(customer: dict) -> None:
    bad = customer | {"PhoneService": "No", "MultipleLines": "Yes"}
    scored, rejected = score_csv(to_csv(customer, bad, customer))
    assert scored["row"].tolist() == [1, 3]
    assert rejected["row"].tolist() == [2]
    assert "MultipleLines" in rejected.loc[0, "problem"]


def test_full_dataset_scores_without_rejections() -> None:
    scored, rejected = score_csv(DATA_PATH.read_bytes())
    assert len(scored) == 7043
    assert rejected.empty
    assert scored.loc[0, "customerID"] == "7590-VHVEG"


def test_example_csv_is_valid() -> None:
    scored, rejected = score_csv(example_csv().encode("utf-8-sig"))
    assert len(scored) == 1 and rejected.empty


def test_formula_in_customer_id_is_neutralised(customer: dict) -> None:
    scored, _ = score_csv(to_csv({"customerID": "=1+1"} | customer))
    assert scored.loc[0, "customerID"] == "'=1+1"


def test_all_rows_invalid_returns_no_scores(customer: dict) -> None:
    scored, rejected = score_csv(to_csv(customer | {"Contract": "?"}))
    assert scored.empty and len(rejected) == 1


def test_unusable_files_give_clear_errors(customer: dict) -> None:
    without_contract = {k: v for k, v in customer.items() if k != "Contract"}
    cases = {
        b"": "not a valid CSV",
        b"\xff\xfe\x00bad": "UTF-8",
        to_csv(without_contract): "Missing columns: Contract",
        to_csv(customer).splitlines()[0]: "no customers",
        to_csv(*[customer] * (MAX_ROWS + 1)): "limit",
    }
    for content, message in cases.items():
        with pytest.raises(CsvError, match=message):
            score_csv(content)
