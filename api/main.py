"""FastAPI service for churn predictions.

Run with:  uvicorn api.main:app --reload
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated, Any, Literal

from fastapi import FastAPI, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from api.database import database_is_ready, init_db, recent_predictions, save_prediction
from ml.predict import ModelNotFoundError, load_model, predict_customer
from ml.schema import CustomerInput, format_errors


class Reason(BaseModel):
    feature: str
    description: str
    effect: Literal["raises", "lowers"]
    impact: float
    text: str


class PredictionResponse(BaseModel):
    id: int
    churn_probability: float
    risk_level: Literal["Low", "Medium", "High"]
    will_churn: bool
    reasons: list[Reason]


class HistoryItem(PredictionResponse):
    created_at: datetime
    customer: dict[str, Any]


class HealthResponse(BaseModel):
    status: Literal["ok", "unavailable"]
    model_loaded: bool
    database_ready: bool


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    init_db()
    yield


app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predicts telecom customer churn and explains the top 5 reasons.",
    version="2.0.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def invalid_request(_: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={"detail": "Invalid request", "errors": format_errors(exc.errors())},
    )


@app.exception_handler(ModelNotFoundError)
async def model_missing(_: Request, exc: ModelNotFoundError) -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={"detail": "The model is not available. Run `python -m ml.train` first."},
    )


@app.get("/health")
def health(response: Response) -> HealthResponse:
    """Report whether the model and database are usable. Returns 503 if not."""
    try:
        load_model()
        model_loaded = True
    except Exception:  # A corrupt file is as unusable as a missing one.
        model_loaded = False
    database_ready = database_is_ready()
    healthy = model_loaded and database_ready
    if not healthy:
        response.status_code = 503
    return HealthResponse(
        status="ok" if healthy else "unavailable",
        model_loaded=model_loaded,
        database_ready=database_ready,
    )


@app.post("/predict")
def predict(customer: CustomerInput) -> PredictionResponse:
    """Score a customer, explain the result, and save it to the history."""
    record = customer.model_dump()
    result = predict_customer(record)
    return PredictionResponse(id=save_prediction(record, result), **result)


@app.get("/predictions/history")
def prediction_history(limit: Annotated[int, Query(ge=1, le=500)] = 20) -> list[HistoryItem]:
    """Return saved predictions, newest first."""
    return [HistoryItem(**row) for row in recent_predictions(limit)]
