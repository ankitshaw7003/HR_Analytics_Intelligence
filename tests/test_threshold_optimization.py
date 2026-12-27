"""Tests for threshold optimization and workforce risk segmentation."""

import json

import numpy as np
import pandas as pd
import pytest

from hr_analytics.threshold_optimization import (
    assign_risk_band,
    build_risk_distribution,
    build_threshold_table,
    select_threshold,
    validate_thresholds,
)


def test_validate_thresholds_sorts_values():
    result = validate_thresholds([0.8, 0.2, 0.5])

    assert result.tolist() == [0.2, 0.5, 0.8]


@pytest.mark.parametrize(
    "thresholds",
    [
        [],
        [[0.2, 0.5]],
        [0.2, 0.2],
        [-0.1, 0.5],
        [0.2, 1.1],
        [np.nan, 0.5],
        [np.inf, 0.5],
    ],
)
def test_validate_thresholds_rejects_invalid_values(thresholds):
    with pytest.raises(ValueError):
        validate_thresholds(thresholds)


def test_assign_risk_band_uses_expected_boundaries():
    probabilities = [0.0, 0.2499, 0.25, 0.4999, 0.5, 1.0]

    result = assign_risk_band(probabilities)

    assert result.tolist() == [
        "low",
        "low",
        "moderate",
        "moderate",
        "high",
        "high",
    ]


@pytest.mark.parametrize(
    "probabilities",
    [
        [[0.2, 0.5]],
        [np.nan, 0.5],
        [-0.1, 0.5],
        [0.2, 1.1],
    ],
)
def test_assign_risk_band_rejects_invalid_probabilities(probabilities):
    with pytest.raises(ValueError):
        assign_risk_band(probabilities)


def test_build_threshold_table_returns_expected_columns():
    actual = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.6, 0.4, 0.9])

    result = build_threshold_table(actual, probabilities, [0.3, 0.5, 0.7])

    expected_columns = {
        "threshold",
        "precision",
        "recall",
        "f1",
        "balanced_accuracy",
        "true_negative",
        "false_positive",
        "false_negative",
        "true_positive",
        "flagged_count",
    }

    assert expected_columns.issubset(result.columns)
    assert len(result) == 3


def test_build_threshold_table_has_correct_confusion_counts():
    actual = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.6, 0.4, 0.9])

    result = build_threshold_table(actual, probabilities, [0.5])
    row = result.iloc[0]

    assert row["true_negative"] == 1
    assert row["false_positive"] == 1
    assert row["false_negative"] == 1
    assert row["true_positive"] == 1
    assert row["flagged_count"] == 2


def test_build_threshold_table_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="equal nonzero length"):
        build_threshold_table([0, 1], [0.2], [0.5])


def test_select_threshold_chooses_maximum_f1():
    table = pd.DataFrame(
        {
            "threshold": [0.3, 0.5, 0.7],
            "precision": [0.4, 0.6, 0.8],
            "recall": [0.9, 0.7, 0.4],
            "f1": [0.56, 0.65, 0.53],
            "balanced_accuracy": [0.7, 0.8, 0.6],
        },
    )

    result = select_threshold(table)

    assert result["threshold"] == 0.5
    assert result["selection_metric"] == "f1"
    assert result["selection_score"] == 0.65


def test_select_threshold_uses_deterministic_tie_breaking():
    table = pd.DataFrame(
        {
            "threshold": [0.3, 0.5, 0.7],
            "precision": [0.4, 0.8, 0.8],
            "recall": [0.9, 0.7, 0.7],
            "f1": [0.6, 0.6, 0.6],
            "balanced_accuracy": [0.7, 0.7, 0.7],
        },
    )

    result = select_threshold(table)

    assert result["threshold"] == 0.7


def test_select_threshold_rejects_invalid_metric():
    table = pd.DataFrame(
        {
            "threshold": [0.5],
            "precision": [0.5],
            "recall": [0.5],
            "f1": [0.5],
            "balanced_accuracy": [0.5],
        },
    )

    with pytest.raises(ValueError, match="Selection metric"):
        select_threshold(table, "roc_auc")


def test_select_threshold_rejects_empty_table():
    with pytest.raises(ValueError, match="empty"):
        select_threshold(pd.DataFrame())


def test_build_risk_distribution_returns_counts_and_proportions():
    result = build_risk_distribution(
        ["low", "low", "moderate", "high", "high"],
    )

    assert result["employee_count"].tolist() == [2, 1, 2]
    assert result["proportion"].sum() == pytest.approx(1.0)
    assert result["risk_band"].tolist() == ["low", "moderate", "high"]


def test_build_risk_distribution_rejects_unknown_band():
    with pytest.raises(ValueError, match="unknown"):
        build_risk_distribution(["low", "critical"])


def test_build_risk_distribution_rejects_empty_input():
    with pytest.raises(ValueError, match="nonempty"):
        build_risk_distribution([])


def test_threshold_report_is_json_serializable():
    table = build_threshold_table(
        [0, 0, 1, 1],
        [0.1, 0.6, 0.4, 0.9],
        [0.5],
    )
    selection = select_threshold(table)

    serialized = json.dumps(selection)
    restored = json.loads(serialized)

    assert restored["threshold"] == 0.5
