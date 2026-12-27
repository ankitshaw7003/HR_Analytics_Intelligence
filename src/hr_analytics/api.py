"""Validated FastAPI inference service for HR attrition research."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "reports/modeling/best_model_pipeline.joblib"
MODEL_PATH = Path(os.getenv("HR_MODEL_PATH", str(DEFAULT_MODEL_PATH)))
DECISION_THRESHOLD = float(os.getenv("HR_DECISION_THRESHOLD", "0.71"))
MAX_BATCH_SIZE = 100

app = FastAPI(
    title="HR Attrition Workforce Intelligence API",
    description=(
        "Research demonstration API for a synthetic HR attrition dataset. "
        "Scores are not calibrated probabilities and must not drive "
        "individual employment decisions."
    ),
    version="1.0.0",
)


class PredictionRequest(BaseModel):
    features: dict[str, Any] = Field(
        ...,
        description="One employee record using the model's exact 30 input features.",
    )


class BatchPredictionRequest(BaseModel):
    records: list[dict[str, Any]] = Field(
        ...,
        min_length=1,
        max_length=MAX_BATCH_SIZE,
        description=f"Between 1 and {MAX_BATCH_SIZE} employee feature records.",
    )


def load_pipeline(path: Path):
    """Load and validate the fitted inference pipeline."""
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}")

    pipeline = joblib.load(path)

    if not hasattr(pipeline, "named_steps"):
        raise ValueError("Model artifact must be an sklearn Pipeline.")

    if "preprocessor" not in pipeline.named_steps:
        raise ValueError("Pipeline is missing the preprocessor step.")

    if "classifier" not in pipeline.named_steps:
        raise ValueError("Pipeline is missing the classifier step.")

    classifier = pipeline.named_steps["classifier"]

    if not hasattr(classifier, "classes_"):
        raise ValueError("Classifier is not fitted.")

    if 1 not in classifier.classes_:
        raise ValueError("Classifier does not contain positive class 1.")

    if not hasattr(pipeline, "feature_names_in_"):
        raise ValueError("Pipeline does not expose its input feature schema.")

    return pipeline


def get_feature_types(pipeline) -> tuple[set[str], set[str]]:
    """Extract fitted numeric and categorical input columns."""
    preprocessor = pipeline.named_steps["preprocessor"]
    numeric: set[str] = set()
    categorical: set[str] = set()

    for transformer_name, _, columns in preprocessor.transformers_:
        if transformer_name == "numeric":
            numeric.update(columns)
        elif transformer_name == "categorical":
            categorical.update(columns)

    return numeric, categorical


def validate_record(
    record: dict[str, Any],
    feature_names: list[str],
    numeric_features: set[str],
    categorical_features: set[str],
) -> dict[str, Any]:
    """Validate and normalize one inference record."""
    if not isinstance(record, dict):
        raise TypeError("Each record must be a JSON object.")

    expected = set(feature_names)
    supplied = set(record)

    missing = sorted(expected - supplied)
    extra = sorted(supplied - expected)

    if missing:
        raise ValueError(f"Missing required features: {missing}")

    if extra:
        raise ValueError(f"Unexpected features: {extra}")

    normalized: dict[str, Any] = {}

    for feature in feature_names:
        value = record[feature]

        if value is None:
            raise ValueError(f"Feature '{feature}' cannot be null.")

        if feature in numeric_features:
            if isinstance(value, bool):
                raise ValueError(f"Feature '{feature}' must be numeric.")

            try:
                numeric_value = float(value)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Feature '{feature}' must be numeric."
                ) from error

            if not np.isfinite(numeric_value):
                raise ValueError(
                    f"Feature '{feature}' must be finite."
                )

            normalized[feature] = numeric_value

        elif feature in categorical_features:
            if not isinstance(value, str):
                raise ValueError(
                    f"Feature '{feature}' must be a string category."
                )

            if not value.strip():
                raise ValueError(
                    f"Feature '{feature}' cannot be an empty string."
                )

            normalized[feature] = value.strip()

        else:
            raise RuntimeError(
                f"Model feature '{feature}' has no recognized input type."
            )

    return normalized


def risk_band(score: float) -> str:
    if score < 0.25:
        return "low"
    if score < 0.50:
        return "moderate"
    return "high"


def predict_records(
    pipeline,
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    feature_names = list(pipeline.feature_names_in_)
    numeric_features, categorical_features = get_feature_types(pipeline)

    validated = [
        validate_record(
            record,
            feature_names,
            numeric_features,
            categorical_features,
        )
        for record in records
    ]

    frame = pd.DataFrame(validated, columns=feature_names)
    probabilities = pipeline.predict_proba(frame)

    classifier_classes = list(pipeline.named_steps["classifier"].classes_)
    positive_index = classifier_classes.index(1)
    positive_scores = probabilities[:, positive_index]

    output = []

    for score in positive_scores:
        score_value = float(score)
        output.append(
            {
                "attrition_score": score_value,
                "threshold": DECISION_THRESHOLD,
                "predicted_attrition": bool(
                    score_value >= DECISION_THRESHOLD
                ),
                "risk_band": risk_band(score_value),
                "score_interpretation": (
                    "Model score; not a calibrated probability "
                    "or causal estimate."
                ),
            }
        )

    return output


try:
    model_pipeline = load_pipeline(MODEL_PATH)
    model_load_error: str | None = None
except (OSError, ValueError, TypeError, KeyError, AttributeError, EOFError, ImportError) as error:
    model_pipeline = None
    model_load_error = str(error)


@app.get("/health")
def health() -> dict[str, Any]:
    """Report service and model readiness."""
    return {
        "status": "ok" if model_pipeline is not None else "degraded",
        "model_loaded": model_pipeline is not None,
        "model_error": model_load_error,
    }


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    """Expose model metadata without returning employee information."""
    if model_pipeline is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model unavailable: {model_load_error}",
        )

    return {
        "model_type": type(
            model_pipeline.named_steps["classifier"]
        ).__name__,
        "pipeline_steps": list(model_pipeline.named_steps.keys()),
        "feature_count": len(model_pipeline.feature_names_in_),
        "required_features": list(model_pipeline.feature_names_in_),
        "positive_class": 1,
        "decision_threshold": DECISION_THRESHOLD,
        "risk_bands": {
            "low": "score < 0.25",
            "moderate": "0.25 <= score < 0.50",
            "high": "score >= 0.50",
        },
        "limitations": [
            "The training dataset is public and synthetic.",
            "The score is not a calibrated probability.",
            "The model does not establish causal attrition drivers.",
            "Do not use for automated employment decisions.",
        ],
    }


@app.post("/predict")
def predict(request: PredictionRequest) -> dict[str, Any]:
    """Predict one record's model score and research risk band."""
    if model_pipeline is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model unavailable: {model_load_error}",
        )

    try:
        result = predict_records(model_pipeline, [request.features])[0]
    except (ValueError, TypeError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    return result


@app.post("/predict/batch")
def predict_batch(request: BatchPredictionRequest) -> dict[str, Any]:
    """Predict a bounded batch of records."""
    if model_pipeline is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model unavailable: {model_load_error}",
        )

    try:
        results = predict_records(model_pipeline, request.records)
    except (ValueError, TypeError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    return {
        "count": len(results),
        "results": results,
    }
