"""Streamlit page for churn predictions.

Run with:  streamlit run frontend/app.py

The page loads the model directly, so it works without the API.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, get_args

# Streamlit adds only this file's folder to the import path, not the project root.
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from api.database import init_db, recent_predictions, save_prediction  # noqa: E402
from ml.batch import MAX_ROWS, CsvError, example_csv, score_csv  # noqa: E402
from ml.explain import LABELS  # noqa: E402
from ml.predict import ModelNotFoundError, load_model, predict_customer  # noqa: E402
from ml.preprocess import INTERNET_ADDONS  # noqa: E402
from ml.schema import CustomerInput, readable_errors  # noqa: E402

logger = logging.getLogger(__name__)

RISK_STYLES = {
    "Low": ("green", ":material/check_circle:"),
    "Medium": ("orange", ":material/warning:"),
    "High": ("red", ":material/error:"),
}
RAISES, LOWERS = "Raises risk", "Lowers risk"
EFFECT_COLORS = {RAISES: "#dc3c3d", LOWERS: "#2a78d6"}

prepare_database = st.cache_resource(init_db)


def options(field: str) -> list:
    """Return a field's allowed values from the shared input rules."""
    return list(get_args(CustomerInput.model_fields[field].annotation))


def customer_form() -> dict[str, Any]:
    """Render the inputs and return the customer they describe.

    Phone and internet choices control the fields that depend on them, so the
    form cannot describe a contradictory customer. It is not an ``st.form``
    because those fields must react immediately.
    """
    customer: dict[str, Any] = {}
    account, services, billing = st.columns(3)

    with account.container(border=True):
        st.subheader("Customer")
        customer["gender"] = st.selectbox("Gender", options("gender"))
        customer["SeniorCitizen"] = int(st.toggle("Senior citizen"))
        customer["Partner"] = "Yes" if st.toggle("Has a partner") else "No"
        customer["Dependents"] = "Yes" if st.toggle("Has dependents") else "No"
        customer["tenure"] = st.slider("Months as a customer", 0, 120, 2, key="tenure")

    with services.container(border=True):
        st.subheader("Services")
        has_phone = st.toggle("Phone service", value=True, key="phone")
        customer["PhoneService"] = "Yes" if has_phone else "No"
        multiple = st.toggle("Multiple lines", disabled=not has_phone, key="multiple_lines")
        customer["MultipleLines"] = (
            "No phone service" if not has_phone else "Yes" if multiple else "No"
        )
        customer["InternetService"] = st.selectbox(
            "Internet service", options("InternetService"), index=1, key="internet"
        )
        has_internet = customer["InternetService"] != "No"
        chosen = st.multiselect(
            "Internet add-ons",
            INTERNET_ADDONS,
            format_func=LABELS.get,
            disabled=not has_internet,
            key="addons",
        )
        for addon in INTERNET_ADDONS:
            customer[addon] = (
                "No internet service" if not has_internet else "Yes" if addon in chosen else "No"
            )

    with billing.container(border=True):
        st.subheader("Billing")
        customer["Contract"] = st.selectbox("Contract", options("Contract"), key="contract")
        customer["PaymentMethod"] = st.selectbox("Payment method", options("PaymentMethod"))
        customer["PaperlessBilling"] = "Yes" if st.toggle("Paperless billing", value=True) else "No"
        customer["MonthlyCharges"] = st.number_input(
            "Monthly charges ($)", min_value=1.0, max_value=1000.0, value=85.0, step=1.0
        )
        # Without a key, a new default resets this field when tenure or the bill changes.
        customer["TotalCharges"] = st.number_input(
            "Total charges to date ($)",
            min_value=0.0,
            max_value=120_000.0,
            value=round(customer["tenure"] * customer["MonthlyCharges"], 2),
            step=10.0,
            disabled=customer["tenure"] == 0,
            help="Estimated as months × monthly charges. Replace it with the real total if known.",
        )
    return customer


def reasons_chart(reasons: list[dict[str, Any]]) -> alt.Chart:
    """Bar chart of reasons, strongest first, coloured by direction."""
    data = pd.DataFrame(reasons)
    data["direction"] = data["effect"].map({"raises": RAISES, "lowers": LOWERS})
    return (
        alt.Chart(data)
        .mark_bar(size=18, cornerRadiusEnd=4)
        .encode(
            x=alt.X("impact:Q", title="Effect on churn risk (log-odds)", axis=alt.Axis(tickCount=5)),
            y=alt.Y(
                "description:N",
                title=None,
                sort=None,
                axis=alt.Axis(labelLimit=260, labelOverlap=False),
            ),
            color=alt.Color(
                "direction:N",
                title=None,
                scale=alt.Scale(domain=list(EFFECT_COLORS), range=list(EFFECT_COLORS.values())),
                legend=alt.Legend(orient="top"),
            ),
            tooltip=[
                alt.Tooltip("description:N", title="Reason"),
                alt.Tooltip("direction:N", title="Effect"),
                alt.Tooltip("impact:Q", title="Log-odds", format="+.2f"),
            ],
        )
        .properties(height=330)
    )


def show_result(result: dict[str, Any]) -> None:
    color, icon = RISK_STYLES[result["risk_level"]]
    cutoff = load_model()["cutoff"]
    summary, chart = st.columns([1, 2])
    with summary.container(border=True):
        st.metric("Churn probability", f"{result['churn_probability']:.1%}")
        st.badge(f"{result['risk_level']} risk", icon=icon, color=color)
        st.write(
            "**Likely to leave.** Consider a retention offer."
            if result["will_churn"]
            else "**Likely to stay.** No action needed."
        )
        st.caption(f"Customers at or above {cutoff:.1%} are flagged as likely to leave.")
    with chart.container(border=True):
        st.subheader("Top 5 reasons")
        strongest = result["reasons"][0]
        st.altair_chart(
            reasons_chart(result["reasons"]),
            alt=f"Bar chart of the top 5 reasons. Strongest: {strongest['text']}",
        )
        for number, reason in enumerate(result["reasons"], start=1):
            st.markdown(f"{number}. {reason['text'].replace('$', chr(92) + '$')}")


def single_customer() -> None:
    customer = customer_form()
    if st.button("Predict churn risk", type="primary", key="predict"):
        st.session_state.pop("prediction", None)
        try:
            record = CustomerInput(**customer).model_dump()
        except ValidationError as exc:
            st.error("\n".join(f"- {m}" for m in readable_errors(exc)), title="Check the details")
            return
        with st.spinner("Scoring customer..."):
            result = predict_customer(record)
        st.session_state["prediction"] = {"inputs": customer, "result": result}
        try:
            save_prediction(record, result)
        except Exception:
            logger.exception("Could not save prediction")
            st.warning("The prediction worked but could not be saved to the history.")

    prediction = st.session_state.get("prediction")
    if prediction is None:
        return
    if prediction["inputs"] != customer:
        st.info("The details have changed. Select **Predict churn risk** to update the result.")
        return
    show_result(prediction["result"])


def many_customers() -> None:
    st.write(
        f"Upload a CSV with the Telco dataset columns, up to {MAX_ROWS:,} customers. "
        "Uploaded files are scored in memory and are not added to the history."
    )
    st.download_button(
        "Download example CSV",
        example_csv(),
        "example_customers.csv",
        "text/csv",
        icon=":material/description:",
    )
    upload = st.file_uploader("Customer CSV", type="csv", key="csv")
    if upload is None:
        st.session_state.pop("batch", None)
        return

    if st.session_state.get("batch", {}).get("file_id") != upload.file_id:
        try:
            with st.spinner("Scoring customers..."):
                scored, rejected = score_csv(upload.getvalue())
        except CsvError as exc:
            st.error(str(exc), title="This file could not be scored")
            return
        st.session_state["batch"] = {
            "file_id": upload.file_id,
            "scored": scored,
            "rejected": rejected,
        }

    scored, rejected = (st.session_state["batch"][k] for k in ("scored", "rejected"))
    if not rejected.empty:
        st.warning(f"{len(rejected):,} customers were skipped because of invalid data.")
        st.dataframe(rejected, hide_index=True, alt="Skipped rows and the problem with each")
    if scored.empty:
        st.error("No valid customers were found in this file.")
        return

    counts = scored["risk_level"].value_counts()
    with st.container(horizontal=True):
        st.metric("Customers scored", f"{len(scored):,}", border=True)
        for level in ("High", "Medium", "Low"):
            st.metric(f"{level} risk", f"{counts.get(level, 0):,}", border=True)
    st.dataframe(
        scored.sort_values("churn_probability", ascending=False),
        hide_index=True,
        column_config={
            "churn_probability": st.column_config.NumberColumn(
                "Churn probability", format="percent"
            ),
            "risk_level": "Risk level",
            "will_churn": "Likely to leave",
        },
        alt="Scored customers, highest churn probability first",
    )
    st.download_button(
        "Download results",
        scored.to_csv(index=False),
        "churn_predictions.csv",
        "text/csv",
        type="primary",
        icon=":material/download:",
    )


def show_history() -> None:
    try:
        history = recent_predictions(limit=50)
    except Exception:
        logger.exception("Could not read history")
        st.error("The prediction history could not be read.")
        return
    if not history:
        st.info("No predictions yet.")
        return
    table = pd.DataFrame(
        {
            "Time (UTC)": [h["created_at"].strftime("%Y-%m-%d %H:%M") for h in history],
            "Churn probability": [h["churn_probability"] for h in history],
            "Risk level": [h["risk_level"] for h in history],
            "Contract": [h["customer"]["Contract"] for h in history],
            "Months": [h["customer"]["tenure"] for h in history],
            "Main reason": [h["reasons"][0]["text"] for h in history],
        }
    )
    st.dataframe(
        table,
        hide_index=True,
        column_config={"Churn probability": st.column_config.NumberColumn(format="percent")},
        alt="The 50 most recent predictions, newest first",
    )


def main() -> None:
    st.set_page_config(
        page_title="Customer churn predictor", page_icon=":material/monitoring:", layout="wide"
    )
    st.title("Customer churn predictor")
    st.warning(
        "Demo only: do not enter real customer data. On shared hosting, every visitor can see "
        "the prediction history, and it is erased when the app restarts."
    )
    try:
        load_model()
    except ModelNotFoundError:
        st.error("The trained model is missing. Run `python -m ml.train`, then reload this page.")
        st.stop()
    except Exception:
        logger.exception("Could not load model")
        st.error("The model could not be loaded. Check that the pinned requirements are installed.")
        st.stop()
    try:
        prepare_database()
    except Exception:
        logger.exception("Could not prepare database")
        st.warning("The history database is unavailable. Predictions still work.")

    one, many, history = st.tabs(["One customer", "Upload CSV", "History"])
    with one:
        single_customer()
    with many:
        many_customers()
    with history:
        show_history()


if __name__ == "__main__":
    main()
