"""Validate and score a CSV of customers."""

from __future__ import annotations

import io

import pandas as pd
from pydantic import ValidationError

from ml.predict import score_customers
from ml.preprocess import ID_COLUMN, RAW_FEATURES
from ml.schema import EXAMPLE_CUSTOMER, CustomerInput, readable_errors

MAX_ROWS = 10_000


class CsvError(ValueError):
    """The file as a whole cannot be scored. The message is safe to show."""


def example_csv() -> str:
    """Return a one-customer CSV that shows the expected columns."""
    return pd.DataFrame([{ID_COLUMN: "EXAMPLE-1"} | EXAMPLE_CUSTOMER]).to_csv(index=False)


def score_csv(content: bytes) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score every valid row of a CSV file.

    Returns the scored customers and a table of rejected rows with reasons. Row
    numbers count customers, so row 1 is the first line after the header.
    """
    try:
        table = pd.read_csv(io.BytesIO(content), dtype=str, keep_default_na=False)
    except UnicodeDecodeError as exc:
        raise CsvError("The file is not UTF-8 text. Save it as 'CSV UTF-8' and retry.") from exc
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise CsvError(f"The file is not a valid CSV: {exc}") from exc

    table.columns = table.columns.str.strip().str.removeprefix("\ufeff")
    missing = [c for c in RAW_FEATURES if c not in table.columns]
    if missing:
        raise CsvError(f"Missing columns: {', '.join(missing)}")
    if table.empty:
        raise CsvError("The file has no customers.")
    if len(table) > MAX_ROWS:
        raise CsvError(f"The file has {len(table):,} customers. The limit is {MAX_ROWS:,}.")

    valid, rejected = {}, []
    for row_number, record in enumerate(table[RAW_FEATURES].to_dict("records"), start=1):
        record = {name: value.strip() for name, value in record.items()}
        record["SeniorCitizen"] = {"0": 0, "1": 1}.get(
            record["SeniorCitizen"], record["SeniorCitizen"]
        )
        record["TotalCharges"] = record["TotalCharges"] or None
        try:
            valid[row_number] = CustomerInput(**record).model_dump()
        except ValidationError as exc:
            rejected.append({"row": row_number, "problem": "; ".join(readable_errors(exc))})

    rejected_table = pd.DataFrame(rejected, columns=["row", "problem"])
    if not valid:
        return pd.DataFrame(), rejected_table

    customers = pd.DataFrame.from_dict(valid, orient="index")
    results = pd.concat([score_customers(customers), customers], axis=1)
    results["churn_probability"] = results["churn_probability"].round(4)
    if ID_COLUMN in table.columns:
        ids = table[ID_COLUMN].set_axis(range(1, len(table) + 1))
        results.insert(0, ID_COLUMN, ids.loc[results.index].map(_safe_for_spreadsheets))
    results.insert(0, "row", results.index)
    return results.reset_index(drop=True), rejected_table


def _safe_for_spreadsheets(text: str) -> str:
    """Stop spreadsheet programs from running an uploaded ID as a formula."""
    return f"'{text}" if text.startswith(("=", "+", "-", "@", "\t", "\r")) else text
