from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from hr_analytics.data_validation import DATASET_PATH, load_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

TARGET = "Attrition"
POSITIVE_CLASS = "Yes"
NEGATIVE_CLASS = "No"

CATEGORICAL_FEATURES = [
    "Department",
    "JobRole",
    "Gender",
    "OverTime",
    "BusinessTravel",
    "MaritalStatus",
    "EducationField",
    "JobLevel",
]

NUMERIC_FEATURES = [
    "Age",
    "MonthlyIncome",
    "YearsAtCompany",
    "YearsInCurrentRole",
    "YearsWithCurrManager",
    "TotalWorkingYears",
    "DistanceFromHome",
    "JobSatisfaction",
    "EnvironmentSatisfaction",
    "WorkLifeBalance",
]

sns.set_theme(style="whitegrid", context="notebook")


def calculate_workforce_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Calculate overall workforce and attrition summary metrics."""
    if TARGET not in df.columns:
        raise ValueError(f"Required target column missing: {TARGET}")

    total = len(df)
    attrition_count = int((df[TARGET] == POSITIVE_CLASS).sum())
    retained_count = int((df[TARGET] == NEGATIVE_CLASS).sum())

    summary: dict[str, Any] = {
        "total_employees": total,
        "attrition_count": attrition_count,
        "retained_count": retained_count,
        "attrition_rate_pct": round(
            attrition_count / total * 100, 2
        ) if total else 0.0,
        "retention_rate_pct": round(
            retained_count / total * 100, 2
        ) if total else 0.0,
        "attrition_distribution": {
            str(key): int(value)
            for key, value in df[TARGET].value_counts().items()
        },
    }

    for column in ["Department", "Gender", "JobRole", "OverTime"]:
        if column in df.columns:
            summary[f"{column.lower()}_distribution"] = {
                str(key): int(value)
                for key, value in df[column].value_counts().items()
            }

    return summary


def calculate_group_attrition(
    df: pd.DataFrame,
    feature: str,
) -> pd.DataFrame:
    """Calculate employee count and attrition rate for each feature group."""
    if feature not in df.columns:
        raise ValueError(f"Feature not found: {feature}")

    grouped = (
        df.groupby(feature, dropna=False)[TARGET]
        .agg(
            employee_count="count",
            attrition_count=lambda values: (
                values == POSITIVE_CLASS
            ).sum(),
        )
        .reset_index()
    )

    grouped["attrition_rate_pct"] = (
        grouped["attrition_count"]
        / grouped["employee_count"]
        * 100
    ).round(2)

    return grouped.sort_values(
        "attrition_rate_pct",
        ascending=False,
    ).reset_index(drop=True)


def calculate_numeric_comparison(
    df: pd.DataFrame,
    features: list[str] | None = None,
) -> pd.DataFrame:
    """Compare numeric feature statistics by attrition class."""
    selected_features = features or NUMERIC_FEATURES
    available_features = [
        feature
        for feature in selected_features
        if feature in df.columns
    ]

    records: list[dict[str, Any]] = []

    for feature in available_features:
        for attrition_class in [NEGATIVE_CLASS, POSITIVE_CLASS]:
            values = df.loc[
                df[TARGET] == attrition_class,
                feature,
            ].dropna()

            records.append(
                {
                    "feature": feature,
                    "attrition": attrition_class,
                    "count": int(values.count()),
                    "mean": round(float(values.mean()), 3)
                    if not values.empty else None,
                    "median": round(float(values.median()), 3)
                    if not values.empty else None,
                    "std": round(float(values.std()), 3)
                    if values.count() > 1 else None,
                }
            )

    return pd.DataFrame(records)


def generate_plots(df: pd.DataFrame, output_dir: Path) -> list[str]:
    """Generate EDA visualizations and return created filenames."""
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    def save_plot(filename: str) -> None:
        path = output_dir / filename
        plt.tight_layout()
        plt.savefig(path, dpi=160, bbox_inches="tight")
        plt.close()
        generated.append(str(path))

    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x=TARGET, order=[NEGATIVE_CLASS, POSITIVE_CLASS])
    plt.title("Employee Attrition Distribution")
    plt.xlabel("Attrition")
    plt.ylabel("Employee Count")
    save_plot("attrition_distribution.png")

    for feature in CATEGORICAL_FEATURES:
        if feature not in df.columns:
            continue

        rates = calculate_group_attrition(df, feature)

        plt.figure(figsize=(10, 6))
        sns.barplot(
            data=rates,
            x="attrition_rate_pct",
            y=feature,
            color="steelblue",
        )
        plt.title(f"Attrition Rate by {feature}")
        plt.xlabel("Attrition Rate (%)")
        plt.ylabel(feature)
        save_plot(f"attrition_by_{feature.lower()}.png")

    for feature in NUMERIC_FEATURES:
        if feature not in df.columns:
            continue

        plt.figure(figsize=(8, 5))
        sns.boxplot(data=df, x=TARGET, y=feature, order=[NEGATIVE_CLASS, POSITIVE_CLASS])
        plt.title(f"{feature} by Attrition")
        plt.xlabel("Attrition")
        plt.ylabel(feature)
        save_plot(f"{feature.lower()}_by_attrition.png")

    numeric_df = df.select_dtypes(include="number")

    if numeric_df.shape[1] >= 2:
        plt.figure(figsize=(12, 9))
        sns.heatmap(
            numeric_df.corr(),
            cmap="coolwarm",
            center=0,
            annot=False,
        )
        plt.title("Numerical Feature Correlation Matrix")
        save_plot("numeric_correlation_matrix.png")

    return generated


def run_eda(
    df: pd.DataFrame,
    report_dir: Path = REPORT_DIR,
    figure_dir: Path = FIGURE_DIR,
) -> dict[str, Any]:
    """Run the full EDA pipeline and persist reports and plots."""
    if TARGET not in df.columns:
        raise ValueError(f"Required target column missing: {TARGET}")

    invalid_target_values = set(df[TARGET].dropna().unique()) - {
        POSITIVE_CLASS,
        NEGATIVE_CLASS,
    }
    if invalid_target_values:
        raise ValueError(
            f"Unexpected target labels: {invalid_target_values}"
        )

    report_dir.mkdir(parents=True, exist_ok=True)

    workforce_summary = calculate_workforce_summary(df)

    group_attrition: dict[str, list[dict[str, Any]]] = {}
    for feature in CATEGORICAL_FEATURES:
        if feature in df.columns:
            group_attrition[feature] = (
                calculate_group_attrition(df, feature)
                .to_dict(orient="records")
            )

    numeric_comparison = calculate_numeric_comparison(df)

    correlation = df.select_dtypes(include="number").corr()
    correlation_summary = correlation.round(4).to_dict()

    figures = generate_plots(df, figure_dir)

    report: dict[str, Any] = {
        "dataset_rows": int(df.shape[0]),
        "dataset_columns": int(df.shape[1]),
        "workforce_summary": workforce_summary,
        "group_attrition": group_attrition,
        "numeric_comparison": numeric_comparison.to_dict(
            orient="records"
        ),
        "numeric_correlation": correlation_summary,
        "figures": figures,
        "interpretation_note": (
            "This dataset is a static employee snapshot. "
            "Group differences and correlations are descriptive "
            "associations and do not establish causation or temporal trends."
        ),
    }

    report_path = report_dir / "eda_summary.json"
    with report_path.open("w", encoding="utf-8") as report_file:
        json.dump(report, report_file, indent=4, ensure_ascii=False)

    return report


def main() -> int:
    try:
        dataframe = load_dataset(DATASET_PATH)
        report = run_eda(dataframe)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"EDA ERROR: {exc}", file=sys.stderr)
        return 2

    summary = report["workforce_summary"]

    print("\nHR ANALYTICS EXPLORATORY DATA ANALYSIS")
    print(f"Employees: {summary['total_employees']}")
    print(f"Attrition: {summary['attrition_count']}")
    print(f"Retained: {summary['retained_count']}")
    print(f"Attrition rate: {summary['attrition_rate_pct']}%")
    print(f"Generated figures: {len(report['figures'])}")
    print(f"EDA report: {REPORT_DIR / 'eda_summary.json'}")
    print(f"Figure directory: {FIGURE_DIR}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
