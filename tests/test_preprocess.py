"""Tests for ml/preprocess.py."""

from __future__ import annotations

import pandas as pd
import pytest

from ml.preprocess import (
    MODEL_FEATURES,
    build_transformer,
    clean_data,
    encode_target,
    engineer_features,
    prepare_features,
)


def frame(*records: dict) -> pd.DataFrame:
    return pd.DataFrame(list(records))


def test_total_charges_blank_becomes_zero_and_strings_become_numbers(customer: dict) -> None:
    df = frame(customer | {"TotalCharges": " "}, customer | {"TotalCharges": "170.5"})
    assert clean_data(df)["TotalCharges"].tolist() == [0.0, 170.5]


def test_customer_id_is_dropped(customer: dict) -> None:
    assert "customerID" not in clean_data(frame(customer | {"customerID": "A-1"})).columns


def test_redundant_no_service_categories_are_merged(customer: dict) -> None:
    result = clean_data(
        frame(customer | {"MultipleLines": "No phone service", "TechSupport": "No internet service"})
    )
    assert result.loc[0, "MultipleLines"] == "No"
    assert result.loc[0, "TechSupport"] == "No"


def test_missing_column_is_named_in_error(customer: dict) -> None:
    del customer["Contract"]
    with pytest.raises(ValueError, match="Contract"):
        clean_data(frame(customer))


def test_input_frame_is_not_modified(customer: dict) -> None:
    df = frame(customer)
    before = df.copy()
    prepare_features(df)
    pd.testing.assert_frame_equal(df, before)


@pytest.mark.parametrize("dtype", ["object", "string", "string[pyarrow]", "category"])
def test_target_encoding_works_for_every_string_dtype(dtype: str) -> None:
    """pandas 2 reads text as object; pandas 3 uses a dedicated string dtype."""
    result = encode_target(pd.Series(["Yes", "No", "Yes"], dtype=dtype))
    assert result.tolist() == [1, 0, 1]
    assert result.dtype.kind == "i"


def test_target_encoding_with_pandas_3_string_inference() -> None:
    with pd.option_context("future.infer_string", True):
        assert encode_target(pd.Series(["Yes", "No"])).tolist() == [1, 0]


def test_target_encoding_rejects_unknown_values() -> None:
    with pytest.raises(ValueError, match="Churn"):
        encode_target(pd.Series(["Yes", "Maybe"]))


def test_tenure_group_boundaries(customer: dict) -> None:
    tenures = [0, 12, 13, 24, 25, 48, 49, 60, 61]
    result = engineer_features(clean_data(frame(*[customer | {"tenure": t} for t in tenures])))
    assert result["tenure_group"].tolist() == [
        "0-12", "0-12", "13-24", "13-24", "25-48", "25-48", "49-60", "49-60", "61+",
    ]  # fmt: skip


def test_number_of_services_counts_internet_phone_and_addons(customer: dict) -> None:
    result = prepare_features(
        frame(customer, customer | {"InternetService": "No"}, customer | {"TechSupport": "Yes"})
    )
    assert result["num_services"].tolist() == [2, 1, 3]


def test_average_monthly_spend_handles_zero_tenure(customer: dict) -> None:
    result = prepare_features(
        frame(
            customer | {"tenure": 10, "TotalCharges": 500.0},
            customer | {"tenure": 0, "TotalCharges": " ", "MonthlyCharges": 40.0},
        )
    )
    assert result["avg_monthly_spend"].tolist() == [50.0, 40.0]


def test_single_and_batch_rows_get_identical_features(customer: dict, loyal_customer: dict) -> None:
    transformer = build_transformer().fit(prepare_features(frame(customer, loyal_customer)))
    batch = transformer.transform(prepare_features(frame(customer, loyal_customer)))
    single = transformer.transform(prepare_features(frame(loyal_customer)))
    assert batch.iloc[1].tolist() == single.iloc[0].tolist()


def test_unseen_category_is_encoded_as_all_zeros(customer: dict) -> None:
    transformer = build_transformer().fit(prepare_features(frame(customer)))
    encoded = transformer.transform(prepare_features(frame(customer | {"Contract": "Ten year"})))
    assert encoded.filter(like="Contract_").to_numpy().sum() == 0


def test_output_columns_are_fixed(customer: dict) -> None:
    assert prepare_features(frame(customer)).columns.tolist() == MODEL_FEATURES
