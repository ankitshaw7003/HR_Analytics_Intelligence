"""Tests for HR attrition modeling utilities."""

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from hr_analytics.modeling import (
    build_models,
    evaluate_predictions,
    get_feature_importance,
    prepare_features,
    validate_modeling_data,
)


@pytest.fixture
def sample_dataframe() -> pd.DataFrame:
    """Provide a small binary classification dataset."""
    return pd.DataFrame(
        {
            "EmployeeNumber": range(100, 120),
            "EmployeeCount": [1] * 20,
            "Over18": ["Y"] * 20,
            "StandardHours": [80] * 20,
            "Age": list(range(25, 45)),
            "MonthlyIncome": [3000 + i * 100 for i in range(20)],
            "Department": ["Sales", "Research"] * 10,
            "OverTime": ["Yes", "No"] * 10,
            "Attrition": ["Yes"] * 6 + ["No"] * 14,
        },
    )


def test_validate_modeling_data_accepts_valid_data(sample_dataframe):
    validate_modeling_data(sample_dataframe)


def test_validate_modeling_data_rejects_non_dataframe():
    with pytest.raises(TypeError):
        validate_modeling_data([1, 2, 3])


def test_validate_modeling_data_rejects_empty_dataframe():
    with pytest.raises(ValueError, match="empty"):
        validate_modeling_data(pd.DataFrame())


def test_validate_modeling_data_rejects_missing_target(sample_dataframe):
    with pytest.raises(ValueError, match="missing"):
        validate_modeling_data(sample_dataframe.drop(columns="Attrition"))


def test_validate_modeling_data_rejects_null_target(sample_dataframe):
    dataframe = sample_dataframe.copy()
    dataframe.loc[0, "Attrition"] = None
    with pytest.raises(ValueError, match="missing values"):
        validate_modeling_data(dataframe)


def test_validate_modeling_data_rejects_unknown_target(sample_dataframe):
    dataframe = sample_dataframe.copy()
    dataframe.loc[0, "Attrition"] = "Maybe"
    with pytest.raises(ValueError, match="exactly"):
        validate_modeling_data(dataframe)


def test_validate_modeling_data_rejects_duplicate_columns(sample_dataframe):
    dataframe = sample_dataframe.copy()
    dataframe.columns = [
        "Age" if index == 1 else column
        for index, column in enumerate(dataframe.columns)
    ]
    with pytest.raises(ValueError, match="duplicate"):
        validate_modeling_data(dataframe)


def test_prepare_features_maps_target_and_removes_identifiers(sample_dataframe):
    features, target, numeric, categorical = prepare_features(sample_dataframe)

    assert target.tolist() == [1] * 6 + [0] * 14
    assert "EmployeeNumber" not in features.columns
    assert "EmployeeCount" not in features.columns
    assert "Over18" not in features.columns
    assert "StandardHours" not in features.columns
    assert "Age" in numeric
    assert "Department" in categorical


def test_prepare_features_drops_constant_features(sample_dataframe):
    dataframe = sample_dataframe.copy()
    dataframe["ConstantFeature"] = "same"

    features, _, _, _ = prepare_features(dataframe)

    assert "ConstantFeature" not in features.columns


def test_build_models_returns_two_pipeline_models():
    models = build_models(
        numeric_columns=["Age"],
        categorical_columns=["Department"],
    )

    assert set(models) == {"logistic_regression", "random_forest"}
    assert all(isinstance(model, Pipeline) for model in models.values())


def test_models_fit_and_predict_probabilities(sample_dataframe):
    features, target, numeric, categorical = prepare_features(sample_dataframe)
    models = build_models(numeric, categorical)

    for model in models.values():
        model.fit(features, target)
        probabilities = model.predict_proba(features)[:, 1]

        assert probabilities.shape == (len(features),)
        assert np.isfinite(probabilities).all()
        assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_evaluate_predictions_returns_expected_metrics():
    actual = np.array([0, 0, 1, 1])
    probability = np.array([0.1, 0.4, 0.7, 0.9])
    predicted = (probability >= 0.5).astype(int)

    metrics = evaluate_predictions(actual, predicted, probability)

    assert metrics["roc_auc"] == 1.0
    assert metrics["average_precision"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["balanced_accuracy"] == 1.0
    assert metrics["confusion_matrix"]["matrix"] == [[2, 0], [0, 2]]


def test_evaluate_predictions_handles_zero_precision():
    actual = np.array([0, 0, 1, 1])
    probability = np.array([0.1, 0.2, 0.3, 0.4])
    predicted = np.zeros(4, dtype=int)

    metrics = evaluate_predictions(actual, predicted, probability)

    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1"] == 0.0


def test_evaluate_predictions_rejects_invalid_threshold():
    with pytest.raises(ValueError, match="Threshold"):
        evaluate_predictions([0, 1], [0, 1], [0.2, 0.8], threshold=1.5)


def test_evaluate_predictions_rejects_length_mismatch():
    with pytest.raises(ValueError, match="equal nonzero length"):
        evaluate_predictions([0, 1], [0, 1], [0.2])


def test_evaluate_predictions_rejects_invalid_probabilities():
    with pytest.raises(ValueError, match="between 0 and 1"):
        evaluate_predictions([0, 1], [0, 1], [0.2, 1.5])


def test_evaluate_predictions_rejects_inconsistent_predictions():
    with pytest.raises(ValueError, match="do not match"):
        evaluate_predictions([0, 1], [1, 0], [0.2, 0.8])


def test_feature_importance_has_expected_columns(sample_dataframe):
    features, target, numeric, categorical = prepare_features(sample_dataframe)
    model = build_models(numeric, categorical)["random_forest"]
    model.fit(features, target)

    importance = get_feature_importance(model)

    assert {"feature", "importance", "importance_type"}.issubset(
        importance.columns,
    )
    assert not importance.empty
    assert importance["importance"].is_monotonic_decreasing
