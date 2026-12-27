"""Tests for the HR attrition inference API."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hr_analytics.api import (
    DECISION_THRESHOLD,
    MAX_BATCH_SIZE,
    app,
    model_pipeline,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv"

client = TestClient(app)


@pytest.fixture
def valid_record() -> dict:
    dataframe = pd.read_csv(DATA_PATH)
    pipeline = model_pipeline

    if pipeline is None:
        pytest.skip("Fitted model unavailable for API tests.")

    feature_names = list(pipeline.feature_names_in_)
    return dataframe.iloc[0][feature_names].to_dict()


def test_health_reports_model_readiness():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True


def test_model_info_exposes_model_contract():
    response = client.get("/model-info")

    assert response.status_code == 200
    payload = response.json()

    assert payload["model_type"] == "LogisticRegression"
    assert payload["feature_count"] == 30
    assert payload["positive_class"] == 1
    assert payload["decision_threshold"] == DECISION_THRESHOLD
    assert len(payload["required_features"]) == 30
    assert payload["limitations"]


def test_predict_returns_valid_score(valid_record):
    response = client.post(
        "/predict",
        json={"features": valid_record},
    )

    assert response.status_code == 200
    payload = response.json()

    assert 0.0 <= payload["attrition_score"] <= 1.0
    assert payload["threshold"] == DECISION_THRESHOLD
    assert isinstance(payload["predicted_attrition"], bool)
    assert payload["risk_band"] in {"low", "moderate", "high"}
    assert "not a calibrated probability" in payload["score_interpretation"]


def test_predict_rejects_missing_feature(valid_record):
    invalid_record = valid_record.copy()
    invalid_record.pop("Age")

    response = client.post(
        "/predict",
        json={"features": invalid_record},
    )

    assert response.status_code == 422
    assert "Missing required features" in response.json()["detail"]


def test_predict_rejects_extra_feature(valid_record):
    invalid_record = valid_record.copy()
    invalid_record["UnknownColumn"] = 123

    response = client.post(
        "/predict",
        json={"features": invalid_record},
    )

    assert response.status_code == 422
    assert "Unexpected features" in response.json()["detail"]


def test_predict_rejects_invalid_numeric_value(valid_record):
    invalid_record = valid_record.copy()
    invalid_record["Age"] = "not-a-number"

    response = client.post(
        "/predict",
        json={"features": invalid_record},
    )

    assert response.status_code == 422
    assert "must be numeric" in response.json()["detail"]


def test_predict_rejects_nonfinite_numeric_value(valid_record):
    invalid_record = valid_record.copy()
    invalid_record["Age"] = "NaN"

    response = client.post(
        "/predict",
        json={"features": invalid_record},
    )

    assert response.status_code == 422


def test_batch_prediction_returns_all_records(valid_record):
    response = client.post(
        "/predict/batch",
        json={"records": [valid_record, valid_record]},
    )

    assert response.status_code == 200
    payload = response.json()

    assert payload["count"] == 2
    assert len(payload["results"]) == 2
    assert all(
        0.0 <= result["attrition_score"] <= 1.0
        for result in payload["results"]
    )


def test_batch_rejects_empty_list():
    response = client.post(
        "/predict/batch",
        json={"records": []},
    )

    assert response.status_code == 422


def test_batch_rejects_excessive_records(valid_record):
    response = client.post(
        "/predict/batch",
        json={"records": [valid_record] * (MAX_BATCH_SIZE + 1)},
    )

    assert response.status_code == 422
