"""Explain attrition model predictions using Logistic Regression contributions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.pipeline import Pipeline

from hr_analytics.modeling import prepare_features


def validate_explanation_inputs(
    pipeline: Pipeline,
    features: pd.DataFrame,
) -> None:
    """Validate model and feature compatibility for coefficient explanations."""
    if not isinstance(pipeline, Pipeline):
        raise TypeError("Model must be a fitted sklearn Pipeline.")

    if "preprocessor" not in pipeline.named_steps:
        raise ValueError("Pipeline must contain a preprocessor step.")

    if "classifier" not in pipeline.named_steps:
        raise ValueError("Pipeline must contain a classifier step.")

    classifier = pipeline.named_steps["classifier"]

    if not hasattr(classifier, "coef_"):
        raise TypeError(
            "Coefficient explanations require a linear classifier "
            "with a coef_ attribute."
        )

    if classifier.coef_.ndim != 2 or classifier.coef_.shape[0] != 1:
        raise ValueError("Only binary linear classifiers are supported.")

    if not hasattr(pipeline.named_steps["preprocessor"], "get_feature_names_out"):
        raise ValueError("Preprocessor must expose transformed feature names.")

    if features.empty:
        raise ValueError("Feature dataset is empty.")

    if list(features.columns) != list(pipeline.feature_names_in_):
        raise ValueError(
            "Input feature columns or their order do not match the "
            "fitted pipeline."
        )


def get_transformed_feature_names(pipeline: Pipeline) -> list[str]:
    """Return feature names in the fitted preprocessor's output order."""
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    return [str(name) for name in names]


def calculate_contributions(
    pipeline: Pipeline,
    features: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Calculate additive transformed-feature contributions to log odds."""
    validate_explanation_inputs(pipeline, features)

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    transformed = preprocessor.transform(features)

    if sparse.issparse(transformed):
        transformed = transformed.toarray()

    transformed = np.asarray(transformed, dtype=float)
    coefficients = np.asarray(classifier.coef_[0], dtype=float)
    intercept = float(classifier.intercept_[0])

    if transformed.shape[1] != len(coefficients):
        raise ValueError("Transformed feature count does not match coefficients.")

    contributions = transformed * coefficients[np.newaxis, :]
    log_odds = contributions.sum(axis=1) + intercept

    decision_values = np.asarray(
        classifier.decision_function(transformed),
        dtype=float,
    )

    if not np.allclose(log_odds, decision_values, atol=1e-8):
        raise RuntimeError(
            "Contribution sum does not match classifier decision function."
        )

    probabilities = np.asarray(
        pipeline.predict_proba(features)[:, 1],
        dtype=float,
    )

    feature_names = get_transformed_feature_names(pipeline)

    return contributions, log_odds, probabilities, feature_names


def build_global_feature_impact(
    contributions: np.ndarray,
    feature_names: list[str],
    coefficients: np.ndarray,
) -> pd.DataFrame:
    """Rank features by mean absolute contribution over the population."""
    if contributions.ndim != 2:
        raise ValueError("Contributions must be a 2D matrix.")

    if contributions.shape[1] != len(feature_names):
        raise ValueError("Feature names do not match contribution columns.")

    if contributions.shape[0] == 0:
        raise ValueError("Contributions cannot be empty.")

    if len(coefficients) != len(feature_names):
        raise ValueError("Coefficient count does not match feature names.")

    result = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": coefficients,
            "mean_absolute_contribution": np.mean(
                np.abs(contributions),
                axis=0,
            ),
            "mean_contribution": np.mean(contributions, axis=0),
            "positive_contribution_rate": np.mean(
                contributions > 0,
                axis=0,
            ),
        },
    )

    result["direction"] = np.where(
        result["coefficient"] > 0,
        "higher model attrition score",
        np.where(
            result["coefficient"] < 0,
            "lower model attrition score",
            "no linear contribution",
        ),
    )

    return result.sort_values(
        "mean_absolute_contribution",
        ascending=False,
    ).reset_index(drop=True)


def build_employee_explanations(
    employee_ids: np.ndarray,
    actual_attrition: np.ndarray,
    contributions: np.ndarray,
    log_odds: np.ndarray,
    probabilities: np.ndarray,
    feature_names: list[str],
    top_k: int = 5,
) -> pd.DataFrame:
    """Create concise employee-level strongest positive and negative drivers."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    row_count = contributions.shape[0]

    if any(
        len(values) != row_count
        for values in (
            employee_ids,
            actual_attrition,
            log_odds,
            probabilities,
        )
    ):
        raise ValueError("Employee-level inputs have inconsistent lengths.")

    if contributions.shape[1] != len(feature_names):
        raise ValueError("Feature names do not match contribution columns.")

    rows: list[dict[str, Any]] = []

    for index in range(row_count):
        row_contributions = contributions[index]

        positive_indices = np.argsort(row_contributions)[::-1]
        positive_indices = [
            item
            for item in positive_indices
            if row_contributions[item] > 0
        ][:top_k]

        negative_indices = np.argsort(row_contributions)
        negative_indices = [
            item
            for item in negative_indices
            if row_contributions[item] < 0
        ][:top_k]

        positive_drivers = [
            {
                "feature": feature_names[item],
                "contribution": float(row_contributions[item]),
            }
            for item in positive_indices
        ]

        negative_drivers = [
            {
                "feature": feature_names[item],
                "contribution": float(row_contributions[item]),
            }
            for item in negative_indices
        ]

        rows.append(
            {
                "employee_id": employee_ids[index],
                "actual_attrition": int(actual_attrition[index]),
                "model_attrition_score": float(probabilities[index]),
                "model_log_odds": float(log_odds[index]),
                "top_positive_drivers": json.dumps(positive_drivers),
                "top_negative_drivers": json.dumps(negative_drivers),
            }
        )

    return pd.DataFrame(rows)


def plot_global_feature_impact(
    impact: pd.DataFrame,
    output_path: str | Path,
    top_n: int = 20,
) -> None:
    """Save a horizontal bar chart of mean absolute feature contributions."""
    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    selected = impact.head(top_n).sort_values(
        "mean_absolute_contribution",
        ascending=True,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 9))
    ax.barh(
        selected["feature"],
        selected["mean_absolute_contribution"],
    )
    ax.set_title("Global Attrition Model Feature Impact")
    ax.set_xlabel("Mean absolute contribution to model log odds")
    ax.set_ylabel("Transformed feature")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def run_explainability(
    data_path: str | Path,
    model_path: str | Path = "reports/modeling/best_model_pipeline.joblib",
    output_dir: str | Path = "reports/explainability",
    top_k: int = 5,
    top_n_plot: int = 20,
) -> dict[str, Any]:
    """Explain predictions and persist global and employee-level artifacts."""
    data_path = Path(data_path)
    model_path = Path(model_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataframe = pd.read_csv(data_path)
    features, target, _, _ = prepare_features(dataframe)

    pipeline = joblib.load(model_path)

    contributions, log_odds, probabilities, feature_names = (
        calculate_contributions(pipeline, features)
    )

    classifier = pipeline.named_steps["classifier"]
    coefficients = np.asarray(classifier.coef_[0], dtype=float)

    global_impact = build_global_feature_impact(
        contributions,
        feature_names,
        coefficients,
    )

    employee_ids = (
        dataframe["EmployeeNumber"].to_numpy()
        if "EmployeeNumber" in dataframe.columns
        else dataframe.index.to_numpy()
    )

    employee_explanations = build_employee_explanations(
        employee_ids=employee_ids,
        actual_attrition=target.to_numpy(),
        contributions=contributions,
        log_odds=log_odds,
        probabilities=probabilities,
        feature_names=feature_names,
        top_k=top_k,
    )

    global_impact.to_csv(
        output_dir / "global_feature_impact.csv",
        index=False,
    )

    employee_explanations.to_csv(
        output_dir / "employee_explanations.csv",
        index=False,
    )

    plot_global_feature_impact(
        global_impact,
        output_dir / "global_feature_impact.png",
        top_n=top_n_plot,
    )

    report: dict[str, Any] = {
        "dataset": str(data_path),
        "model": str(model_path),
        "model_type": type(classifier).__name__,
        "dataset_rows_explained": len(dataframe),
        "transformed_feature_count": len(feature_names),
        "explanation_method": (
            "Exact additive Logistic Regression contributions "
            "in transformed feature space"
        ),
        "contribution_space": "log odds",
        "global_ranking_metric": "mean absolute contribution",
        "employee_top_driver_count": top_k,
        "validation": {
            "contribution_sum_matches_decision_function": True,
            "prediction_scores_from_fitted_pipeline": True,
        },
        "limitations": [
            "Dataset is synthetic and static.",
            "Contributions explain model behavior, not causal employee attrition.",
            "One-hot encoded category contributions depend on the fitted reference structure.",
            "Numeric contributions use standardized feature values.",
            "Model scores may not be calibrated real-world probabilities.",
            "Employee-level explanations are sensitive HR information and should be access-controlled.",
            "These outputs must not be used as automated employment decisions.",
        ],
    }

    with (output_dir / "explainability_report.json").open(
        "w",
        encoding="utf-8",
    ) as report_file:
        json.dump(report, report_file, indent=2)

    print("\nHR ATTRITION MODEL EXPLAINABILITY")
    print("=" * 38)
    print(f"Employees explained: {len(dataframe)}")
    print(f"Transformed features: {len(feature_names)}")
    print("\nTop global feature impact:")

    for row in global_impact.head(10).itertuples():
        print(
            f"  {row.feature}: "
            f"{row.mean_absolute_contribution:.4f}"
        )

    print(f"\nArtifacts saved to {output_dir}/")

    return report


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Explain HR attrition Logistic Regression predictions.",
    )
    parser.add_argument(
        "--data",
        default="data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv",
    )
    parser.add_argument(
        "--model",
        default="reports/modeling/best_model_pipeline.joblib",
    )
    parser.add_argument(
        "--output",
        default="reports/explainability",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--top-n-plot", type=int, default=20)
    args = parser.parse_args()

    run_explainability(
        data_path=args.data,
        model_path=args.model,
        output_dir=args.output,
        top_k=args.top_k,
        top_n_plot=args.top_n_plot,
    )


if __name__ == "__main__":
    main()
