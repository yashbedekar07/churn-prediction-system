"""Customer input rules, shared by the API, the web form, and CSV upload."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ml.preprocess import INTERNET_ADDONS

YesNo = Literal["Yes", "No"]
InternetAddon = Literal["Yes", "No", "No internet service"]

EXAMPLE_CUSTOMER = {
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


class CustomerInput(BaseModel):
    """One customer, using the column names and values of the Telco dataset."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": EXAMPLE_CUSTOMER})

    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=120, description="Months as a customer")
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: InternetAddon
    OnlineBackup: InternetAddon
    DeviceProtection: InternetAddon
    TechSupport: InternetAddon
    StreamingTV: InternetAddon
    StreamingMovies: InternetAddon
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(gt=0, le=1_000, allow_inf_nan=False)
    TotalCharges: float | None = Field(
        default=None,
        ge=0,
        le=120_000,
        allow_inf_nan=False,
        description="May be omitted only for new customers with zero tenure",
    )

    @model_validator(mode="after")
    def reject_contradictions(self) -> CustomerInput:
        problems = []
        if self.PhoneService == "No" and self.InternetService == "No":
            problems.append("a customer must have phone service, internet service, or both")
        if self.PhoneService == "No" and self.MultipleLines != "No phone service":
            problems.append(
                "MultipleLines must be 'No phone service' when PhoneService is 'No'"
            )
        if self.PhoneService == "Yes" and self.MultipleLines == "No phone service":
            problems.append(
                "MultipleLines cannot be 'No phone service' when PhoneService is 'Yes'"
            )
        for addon in INTERNET_ADDONS:
            value = getattr(self, addon)
            if self.InternetService == "No" and value != "No internet service":
                problems.append(
                    f"{addon} must be 'No internet service' when InternetService is 'No'"
                )
            if self.InternetService != "No" and value == "No internet service":
                problems.append(
                    f"{addon} cannot be 'No internet service' when the customer has internet"
                )
        if self.tenure == 0 and self.TotalCharges:
            problems.append("TotalCharges must be 0 or blank when tenure is 0")
        if self.tenure > 0 and not self.TotalCharges:
            problems.append("TotalCharges must be above 0 when tenure is above 0")
        if problems:
            raise ValueError("; ".join(problems))

        if self.TotalCharges is None:
            self.TotalCharges = 0.0
        return self


def readable_errors(exc: ValidationError) -> list[str]:
    """Turn Pydantic errors into short messages that name the field."""
    return format_errors(exc.errors())


def format_errors(errors: list[dict]) -> list[str]:
    messages = []
    for error in errors:
        field = ".".join(str(part) for part in error["loc"] if part != "body")
        message = error["msg"].removeprefix("Value error, ")
        messages.append(f"{field}: {message}" if field else message)
    return messages
