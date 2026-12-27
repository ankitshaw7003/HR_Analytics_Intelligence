"""Tests for additive Logistic Regression explainability."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from hr_analytics.explainability import (
    build_employee_explanations,
    build_global_feature_impact,
    calculate_contributions,
    get_transformed_feature_names,
    validate_explanation_inputs,
)


@pytest.fixture
def fitted_pipeline():
    """Build a minimal fitted binary linear pipeline."""
    features = pd.DataFrame(
        {
            "age": [20, 25, 30, 35, 40, 45],
            "satisfaction": [1, 2, 2, 3, 4, 5],
        }
    )
    target = np.array([0, 0, 0, 1, 1, 1])

    pipeline = Pipeline(
        steps=[
            ("preprocessor", StandardScaler()),
            (
                "classifier",
                LogisticRegression(random_state=42),
            ),
        ]
    )
    pipeline.fit(features, target)

    return pipeline, features


def test_get_transformed_feature_names(fitted_pipeline):
    pipeline, _ = fitted_pipeline

    names = get_transformed_feature_names(pipeline)

    assert names == ["age", "satisfaction"]


def test_calculate_contributions_reconstructs_log_odds(fitted_pipeline):
    pipeline, features = fitted_pipeline

    contributions, log_odds, probabilities, names = (
        calculate_contributions(pipeline, features)
    )

    decision_values = pipeline.decision_function(features)

    assert contributions.shape == (6, 2)
    assert len(names) == 2
    assert np.allclose(log_odds, decision_values, atol=1e-8)
    assert np.allclose(
        probabilities,
        pipeline.predict_proba(features)[:, 1],
    )


def test_validate_rejects_feature_order_mismatch(fitted_pipeline):
    pipeline, features = fitted_pipeline
    reordered = features[["satisfaction", "age"]]

    with pytest.raises(ValueError, match="columns or their order"):
        validate_explanation_inputs(pipeline, reordered)


def test_global_impact_ranks_by_absolute_contribution():
    contributions = np.array(
        [
            [0.1, -0.9],
            [0.2, 0.8],
            [-0.1, 0.7],
        ]
    )

    result = build_global_feature_impact(
        contributions,
        ["feature_a", "feature_b"],
        coefficients=np.array([0.2, -1.0]),
    )

    assert result.iloc[0]["feature"] == "feature_b"
    assert result.iloc[0]["mean_absolute_contribution"] == pytest.approx(
        0.8
    )


def test_employee_explanations_return_top_positive_and_negative():
    contributions = np.array(
        [
            [0.8, -0.5, 0.2, -0.1],
        ]
    )

    result = build_employee_explanations(
        employee_ids=np.array([123]),
        actual_attrition=np.array([1]),
        contributions=contributions,
        log_odds=np.array([0.4]),
        probabilities=np.array([0.6]),
        feature_names=["a", "b", "c", "d"],
        top_k=2,
    )

    assert result.iloc[0]["employee_id"] == 123
    assert result.iloc[0]["actual_attrition"] == 1
    assert result.iloc[0]["model_attrition_score"] == pytest.approx(0.6)

    positive = result.iloc[0]["top_positive_drivers"]
    negative = result.iloc[0]["top_negative_drivers"]

    assert '"feature": "a"' in positive
    assert '"feature": "c"' in positive
    assert '"feature": "b"' in negative
    assert '"feature": "d"' in negative


def test_employee_explanations_reject_invalid_top_k():
    with pytest.raises(ValueError, match="top_k"):
        build_employee_explanations(
            employee_ids=np.array([1]),
            actual_attrition=np.array([0]),
            contributions=np.array([[0.2, -0.1]]),
            log_odds=np.array([0.1]),
            probabilities=np.array([0.5]),
            feature_names=["a", "b"],
            top_k=0,
        )


def test_global_impact_rejects_mismatched_names():
    with pytest.raises(ValueError, match="Feature names"):
        build_global_feature_impact(
            np.array([[0.2, 0.1]]),
            ["feature_a"],
            coefficients=np.array([0.2, 0.1]),
        )


def test_global_impact_rejects_empty_contributions():
    with pytest.raises(ValueError, match="cannot be empty"):
        build_global_feature_impact(
            np.empty((0, 2)),
            ["a", "b"],
            coefficients=np.array([0.1, 0.2]),
        )
