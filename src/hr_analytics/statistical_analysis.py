from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu

DEFAULT_CATEGORICAL_FEATURES = [
    "Department",
    "JobRole",
    "Gender",
    "OverTime",
    "BusinessTravel",
    "MaritalStatus",
    "EducationField",
    "JobLevel",
]

DEFAULT_NUMERIC_FEATURES = [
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

DEFAULT_TARGET = "Attrition"
DEFAULT_ALPHA = 0.05
DEFAULT_MIN_GROUP_SIZE = 20


def _to_json_safe(value: Any) -> Any:
    """Convert NumPy/pandas values and non-finite floats into JSON-safe values."""
    if isinstance(value, dict):
        return {str(key): _to_json_safe(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [_to_json_safe(item) for item in value]

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None

    if isinstance(value, (np.bool_,)):
        return bool(value)

    if pd.isna(value):
        return None

    if isinstance(value, (str, int, bool)):
        return value

    return str(value)


def _validate_target(df: pd.DataFrame, target: str) -> None:
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' is missing.")

    target_values = set(df[target].dropna().astype(str).unique())

    if not {"Yes", "No"}.issubset(target_values):
        raise ValueError(
            f"Target '{target}' must contain both 'Yes' and 'No' labels. "
            f"Found: {sorted(target_values)}"
        )


def wilson_confidence_interval(
    successes: int,
    total: int,
    confidence: float = 0.95,
) -> dict[str, float | None]:
    """Calculate a Wilson score confidence interval for a proportion."""

    if total < 0:
        raise ValueError("total must be non-negative")

    if successes < 0 or successes > total:
        raise ValueError("successes must be between 0 and total")

    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")

    if total == 0:
        return {
            "lower": None,
            "upper": None,
        }

    from scipy.stats import norm

    proportion = successes / total
    z_score = float(norm.ppf(1 - (1 - confidence) / 2))
    z_squared = z_score**2

    denominator = 1 + z_squared / total

    center = (
        proportion + z_squared / (2 * total)
    ) / denominator

    margin = (
        z_score
        * math.sqrt(
            proportion * (1 - proportion) / total
            + z_squared / (4 * total**2)
        )
        / denominator
    )

    lower = max(0.0, center - margin)
    upper = min(1.0, center + margin)

    if successes == 0:
        lower = 0.0

    if successes == total:
        upper = 1.0

    return {
        "lower": lower,
        "upper": upper,
    }

def cramers_v_bias_corrected(
    contingency_table: np.ndarray,
) -> float | None:
    """Calculate bias-corrected Cramér's V from a contingency table."""
    table = np.asarray(contingency_table, dtype=float)

    if table.ndim != 2:
        raise ValueError("Contingency table must be two-dimensional.")

    if table.shape[0] < 2 or table.shape[1] < 2:
        return None

    total = table.sum()

    if total <= 0:
        return None

    chi2, _, _, _ = chi2_contingency(table, correction=False)

    rows, columns = table.shape
    phi_squared = chi2 / total

    correction = (
        (columns - 1) * (rows - 1)
    ) / (total - 1) if total > 1 else 0.0

    corrected_phi_squared = max(0.0, phi_squared - correction)

    corrected_rows = rows - ((rows - 1) ** 2) / (total - 1)
    corrected_columns = columns - ((columns - 1) ** 2) / (total - 1)

    denominator = min(corrected_rows - 1, corrected_columns - 1)

    if denominator <= 0:
        return None

    return float(math.sqrt(corrected_phi_squared / denominator))


def cliffs_delta(
    first: np.ndarray | list[float],
    second: np.ndarray | list[float],
) -> float | None:
    """
    Compute Cliff's delta.

    Positive values mean values in first tend to be larger than values
    in second. Negative values mean values in first tend to be smaller.
    """
    first_values = np.asarray(first, dtype=float)
    second_values = np.asarray(second, dtype=float)

    first_values = first_values[np.isfinite(first_values)]
    second_values = second_values[np.isfinite(second_values)]

    if len(first_values) == 0 or len(second_values) == 0:
        return None

    greater = 0
    less = 0

    for value in first_values:
        greater += int(np.sum(value > second_values))
        less += int(np.sum(value < second_values))

    total_pairs = len(first_values) * len(second_values)

    return float((greater - less) / total_pairs)


def cliffs_delta_magnitude(delta: float | None) -> str | None:
    """Classify absolute Cliff's delta magnitude using common thresholds."""
    if delta is None:
        return None

    magnitude = abs(delta)

    if magnitude < 0.147:
        return "negligible"
    if magnitude < 0.33:
        return "small"
    if magnitude < 0.474:
        return "medium"

    return "large"


def benjamini_hochberg(
    p_values: list[float | None],
) -> list[float | None]:
    """Return Benjamini-Hochberg adjusted p-values in original input order."""
    adjusted: list[float | None] = [None] * len(p_values)

    valid = [
        (index, float(p_value))
        for index, p_value in enumerate(p_values)
        if p_value is not None and math.isfinite(float(p_value))
    ]

    if not valid:
        return adjusted

    valid.sort(key=lambda item: item[1])
    number_of_tests = len(valid)
    running_min = 1.0

    for rank_from_end in range(number_of_tests, 0, -1):
        index, p_value = valid[rank_from_end - 1]

        candidate = p_value * number_of_tests / rank_from_end
        running_min = min(running_min, candidate)

        adjusted[index] = min(1.0, running_min)

    return adjusted


def analyze_categorical_feature(
    df: pd.DataFrame,
    feature: str,
    target: str = DEFAULT_TARGET,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
) -> dict[str, Any]:
    """Analyze categorical feature association with the Attrition target."""
    if feature not in df.columns:
        raise ValueError(f"Feature '{feature}' is missing.")

    subset = df[[feature, target]].dropna().copy()

    subset[feature] = subset[feature].astype(str)
    subset[target] = subset[target].astype(str)

    subset = subset[subset[target].isin(["Yes", "No"])]

    contingency = pd.crosstab(subset[feature], subset[target])

    if "Yes" not in contingency.columns:
        contingency["Yes"] = 0

    if "No" not in contingency.columns:
        contingency["No"] = 0

    contingency = contingency[["No", "Yes"]]

    if contingency.shape[0] < 2 or contingency.shape[1] < 2:
        return {
            "feature": feature,
            "test": "chi_square",
            "status": "insufficient_categories",
            "sample_size": len(subset),
            "chi2": None,
            "degrees_of_freedom": None,
            "p_value": None,
            "cramers_v_bias_corrected": None,
            "expected_frequency_warning": None,
            "group_size_warning": None,
            "groups": [],
        }

    chi2, p_value, degrees_of_freedom, expected = chi2_contingency(
        contingency.to_numpy(),
        correction=False,
    )

    expected_frequency_warning = bool(
        np.any(expected < 5)
    )

    group_results = []

    for group_name, group_data in subset.groupby(feature, observed=True):
        total = len(group_data)
        attrition_count = int((group_data[target] == "Yes").sum())
        rate = attrition_count / total if total else None

        interval = wilson_confidence_interval(
            attrition_count,
            total,
        )

        group_results.append(
            {
                "group": str(group_name),
                "employee_count": total,
                "attrition_count": attrition_count,
                "attrition_rate": rate,
                "attrition_rate_pct": rate * 100 if rate is not None else None,
                "wilson_95_ci": {
                    "lower_pct": (
                        interval["lower"] * 100
                        if interval["lower"] is not None
                        else None
                    ),
                    "upper_pct": (
                        interval["upper"] * 100
                        if interval["upper"] is not None
                        else None
                    ),
                },
                "small_sample_warning": total < min_group_size,
            }
        )

    return {
        "feature": feature,
        "test": "chi_square",
        "status": "ok",
        "sample_size": len(subset),
        "chi2": float(chi2),
        "degrees_of_freedom": int(degrees_of_freedom),
        "p_value": float(p_value),
        "cramers_v_bias_corrected": cramers_v_bias_corrected(
            contingency.to_numpy()
        ),
        "expected_frequency_warning": expected_frequency_warning,
        "minimum_expected_frequency": float(expected.min()),
        "groups": group_results,
    }


def analyze_numeric_feature(
    df: pd.DataFrame,
    feature: str,
    target: str = DEFAULT_TARGET,
) -> dict[str, Any]:
    """Compare numeric feature distributions for retained vs attrited employees."""
    if feature not in df.columns:
        raise ValueError(f"Feature '{feature}' is missing.")

    subset = df[[feature, target]].copy()
    subset[feature] = pd.to_numeric(subset[feature], errors="coerce")
    subset = subset.dropna()
    subset = subset[subset[target].astype(str).isin(["Yes", "No"])]

    retained = subset.loc[subset[target].astype(str) == "No", feature].to_numpy()
    attrited = subset.loc[subset[target].astype(str) == "Yes", feature].to_numpy()

    retained = retained[np.isfinite(retained)]
    attrited = attrited[np.isfinite(attrited)]

    if len(retained) == 0 or len(attrited) == 0:
        return {
            "feature": feature,
            "test": "mann_whitney_u",
            "status": "insufficient_data",
            "retained_count": len(retained),
            "attrition_count": len(attrited),
            "u_statistic": None,
            "p_value": None,
            "cliffs_delta": None,
            "effect_magnitude": None,
        }

    test_result = mannwhitneyu(
        retained,
        attrited,
        alternative="two-sided",
        method="auto",
    )

    delta = cliffs_delta(retained, attrited)

    return {
        "feature": feature,
        "test": "mann_whitney_u",
        "status": "ok",
        "retained_count": len(retained),
        "attrition_count": len(attrited),
        "retained_mean": float(np.mean(retained)),
        "attrition_mean": float(np.mean(attrited)),
        "retained_median": float(np.median(retained)),
        "attrition_median": float(np.median(attrited)),
        "median_difference_attrition_minus_retained": float(
            np.median(attrited) - np.median(retained)
        ),
        "u_statistic": float(test_result.statistic),
        "p_value": float(test_result.pvalue),
        "cliffs_delta_retained_vs_attrition": delta,
        "effect_magnitude": cliffs_delta_magnitude(delta),
        "interpretation": (
            "Positive Cliff's delta means retained employee values tend "
            "to be larger; negative means attrited employee values tend "
            "to be larger."
        ),
    }


def run_statistical_analysis(
    df: pd.DataFrame,
    categorical_features: list[str] | None = None,
    numeric_features: list[str] | None = None,
    target: str = DEFAULT_TARGET,
    alpha: float = DEFAULT_ALPHA,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
) -> dict[str, Any]:
    """Run categorical and numeric statistical tests and FDR corrections."""
    _validate_target(df, target)

    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one.")

    categorical_features = (
        categorical_features
        if categorical_features is not None
        else DEFAULT_CATEGORICAL_FEATURES
    )

    numeric_features = (
        numeric_features
        if numeric_features is not None
        else DEFAULT_NUMERIC_FEATURES
    )

    categorical_results = [
        analyze_categorical_feature(
            df,
            feature,
            target=target,
            min_group_size=min_group_size,
        )
        for feature in categorical_features
    ]

    numeric_results = [
        analyze_numeric_feature(
            df,
            feature,
            target=target,
        )
        for feature in numeric_features
    ]

    categorical_adjusted = benjamini_hochberg(
        [result["p_value"] for result in categorical_results]
    )

    numeric_adjusted = benjamini_hochberg(
        [result["p_value"] for result in numeric_results]
    )

    for result, adjusted_p in zip(
        categorical_results,
        categorical_adjusted,
    ):
        result["fdr_adjusted_p_value"] = adjusted_p
        result["statistically_significant_after_fdr"] = (
            adjusted_p is not None and adjusted_p < alpha
        )

    for result, adjusted_p in zip(
        numeric_results,
        numeric_adjusted,
    ):
        result["fdr_adjusted_p_value"] = adjusted_p
        result["statistically_significant_after_fdr"] = (
            adjusted_p is not None and adjusted_p < alpha
        )

    return _to_json_safe(
        {
            "dataset_rows": len(df),
            "target": target,
            "target_distribution": df[target].astype(str).value_counts().to_dict(),
            "alpha": alpha,
            "multiple_testing_method": "Benjamini-Hochberg FDR",
            "categorical_test_family": {
                "test": "Chi-square test of independence",
                "effect_size": "Bias-corrected Cramer's V",
                "confidence_interval": "Wilson 95% intervals for group attrition rates",
                "results": categorical_results,
            },
            "numeric_test_family": {
                "test": "Mann-Whitney U, two-sided",
                "effect_size": "Cliff's delta",
                "results": numeric_results,
            },
            "interpretation_note": (
                "Results are statistical associations in a static synthetic "
                "dataset. They do not establish causation or temporal trends. "
                "Mann-Whitney U tests compare distributions and are not "
                "generally tests of medians alone. Small groups and low "
                "expected contingency frequencies require caution."
            ),
        }
    )


def print_summary(report: dict[str, Any]) -> None:
    """Print a concise statistical report summary."""
    print("\nHR ANALYTICS STATISTICAL ANALYSIS")
    print("=" * 45)
    print(f"Employees: {report['dataset_rows']}")
    print(f"Target: {report['target']}")
    print(f"Alpha: {report['alpha']}")

    categorical = report["categorical_test_family"]["results"]
    numeric = report["numeric_test_family"]["results"]

    print("\nCategorical features")
    for result in categorical:
        p_value = result.get("fdr_adjusted_p_value")
        effect = result.get("cramers_v_bias_corrected")

        if p_value is None:
            significance = "not tested"
        elif p_value < report["alpha"]:
            significance = "FDR-significant"
        else:
            significance = "not FDR-significant"

        print(
            f"{result['feature']}: "
            f"adjusted p={p_value}, "
            f"Cramer's V={effect}, "
            f"{significance}"
        )

    print("\nNumeric features")
    for result in numeric:
        p_value = result.get("fdr_adjusted_p_value")
        delta = result.get("cliffs_delta_retained_vs_attrition")

        if p_value is None:
            significance = "not tested"
        elif p_value < report["alpha"]:
            significance = "FDR-significant"
        else:
            significance = "not FDR-significant"

        print(
            f"{result['feature']}: "
            f"adjusted p={p_value}, "
            f"Cliff's delta={delta}, "
            f"{significance}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run statistical attrition analysis."
    )
    parser.add_argument(
        "--data",
        default="data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv",
        help="Path to the HR analytics CSV dataset.",
    )
    parser.add_argument(
        "--output",
        default="reports/statistical_analysis.json",
        help="Path to the JSON report output.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help="Statistical significance threshold.",
    )
    parser.add_argument(
        "--min-group-size",
        type=int,
        default=DEFAULT_MIN_GROUP_SIZE,
        help="Minimum group size before a small-sample warning.",
    )

    args = parser.parse_args()

    data_path = Path(args.data)
    output_path = Path(args.output)

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    df = pd.read_csv(data_path)

    report = run_statistical_analysis(
        df,
        alpha=args.alpha,
        min_group_size=args.min_group_size,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print_summary(report)
    print(f"\nStatistical report: {output_path.resolve()}")


if __name__ == "__main__":
    main()
