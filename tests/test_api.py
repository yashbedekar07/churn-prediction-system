"""Tests for the FastAPI service."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from api import main
from ml.predict import ModelNotFoundError


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(main.app) as test_client:
        yield test_client


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True, "database_ready": True}


def test_health_reports_missing_model(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def missing() -> None:
        raise ModelNotFoundError("missing")

    monkeypatch.setattr(main, "load_model", missing)
    response = client.get("/health")
    assert response.status_code == 503
    assert response.json()["model_loaded"] is False


def test_predict_returns_probability_risk_and_reasons(client: TestClient, customer: dict) -> None:
    response = client.post("/predict", json=customer)
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["risk_level"] == "High"
    assert len(body["reasons"]) == 5
    assert {r["effect"] for r in body["reasons"]} <= {"raises", "lowers"}


def test_prediction_is_saved_newest_first(client: TestClient, customer: dict, loyal_customer: dict) -> None:
    client.post("/predict", json=customer)
    created = client.post("/predict", json=loyal_customer).json()
    history = client.get("/predictions/history", params={"limit": 2}).json()
    assert len(history) == 2
    assert history[0]["id"] == created["id"] > history[1]["id"]
    assert history[0]["customer"] == loyal_customer
    assert history[0]["reasons"] == created["reasons"]
    assert history[0]["created_at"].endswith(("Z", "+00:00"))


def test_contradiction_is_rejected_and_not_saved(client: TestClient, customer: dict) -> None:
    before = client.get("/predictions/history", params={"limit": 500}).json()
    response = client.post(
        "/predict", json=customer | {"PhoneService": "No", "MultipleLines": "Yes"}
    )
    assert response.status_code == 422
    assert "MultipleLines" in response.json()["errors"][0]
    assert client.get("/predictions/history", params={"limit": 500}).json() == before


def test_missing_and_malformed_input(client: TestClient, customer: dict) -> None:
    del customer["Contract"]
    response = client.post("/predict", json=customer)
    assert response.status_code == 422
    assert response.json()["errors"] == ["Contract: Field required"]
    malformed = client.post(
        "/predict", content="{not json", headers={"Content-Type": "application/json"}
    )
    assert malformed.status_code == 422


@pytest.mark.parametrize("limit", [0, 501, "abc"])
def test_history_rejects_bad_limit(client: TestClient, limit: object) -> None:
    assert client.get("/predictions/history", params={"limit": limit}).status_code == 422


def test_predict_without_model_returns_503(
    client: TestClient, customer: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(_: dict) -> None:
        raise ModelNotFoundError("missing")

    monkeypatch.setattr(main, "predict_customer", missing)
    response = client.post("/predict", json=customer)
    assert response.status_code == 503
    assert "ml.train" in response.json()["detail"]
