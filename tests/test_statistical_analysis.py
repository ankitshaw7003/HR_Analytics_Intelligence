import numpy as np
import pandas as pd
import pytest

from hr_analytics.statistical_analysis import (
    analyze_categorical_feature,
    analyze_numeric_feature,
    benjamini_hochberg,
    cliffs_delta,
    cliffs_delta_magnitude,
    cramers_v_bias_corrected,
    run_statistical_analysis,
    wilson_confidence_interval,
)


def make_sample_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Attrition": ["No"] * 40 + ["Yes"] * 20,
            "Department": (
                ["R&D"] * 30
                + ["Sales"] * 10
                + ["R&D"] * 5
                + ["Sales"] * 15
            ),
            "OverTime": (
                ["No"] * 35
                + ["Yes"] * 5
                + ["No"] * 5
                + ["Yes"] * 15
            ),
            "Age": (
                list(range(30, 70))
                + list(range(20, 40))
            ),
            "MonthlyIncome": (
                list(range(4000, 4040))
                + list(range(2000, 2020))
            ),
        }
    )


def test_wilson_interval_for_zero_successes():
    interval = wilson_confidence_interval(0, 100)

    assert interval["lower"] == 0.0
    assert interval["upper"] is not None
    assert interval["upper"] > 0.0


def test_wilson_interval_for_all_successes():
    interval = wilson_confidence_interval(100, 100)

    assert interval["upper"] == 1.0
    assert interval["lower"] < 1.0


def test_wilson_rejects_invalid_success_count():
    with pytest.raises(ValueError):
        wilson_confidence_interval(11, 10)


def test_wilson_rejects_invalid_confidence():
    with pytest.raises(ValueError):
        wilson_confidence_interval(5, 10, confidence=1.0)


def test_cramers_v_is_nonnegative():
    table = np.array([[30, 10], [5, 15]])

    result = cramers_v_bias_corrected(table)

    assert result is not None
    assert result >= 0.0


def test_cramers_v_returns_none_for_single_category():
    table = np.array([[10, 5]])

    assert cramers_v_bias_corrected(table) is None


def test_cliffs_delta_positive_when_first_group_is_larger():
    result = cliffs_delta([10, 11, 12], [1, 2, 3])

    assert result == 1.0


def test_cliffs_delta_negative_when_first_group_is_smaller():
    result = cliffs_delta([1, 2, 3], [10, 11, 12])

    assert result == -1.0


def test_cliffs_delta_zero_for_identical_values():
    result = cliffs_delta([1, 2, 3], [1, 2, 3])

    assert result == 0.0


def test_cliffs_delta_returns_none_for_empty_data():
    assert cliffs_delta([], [1, 2]) is None


def test_cliffs_delta_ignores_nonfinite_values():
    result = cliffs_delta([1, 2, np.nan], [3, 4, np.inf])

    assert result == -1.0


def test_cliffs_delta_magnitude_classification():
    assert cliffs_delta_magnitude(0.05) == "negligible"
    assert cliffs_delta_magnitude(0.2) == "small"
    assert cliffs_delta_magnitude(0.4) == "medium"
    assert cliffs_delta_magnitude(0.8) == "large"
    assert cliffs_delta_magnitude(None) is None


def test_benjamini_hochberg_adjusts_p_values():
    result = benjamini_hochberg([0.01, 0.04, 0.03, 0.20])

    assert len(result) == 4
    assert result[0] == pytest.approx(0.04)
    assert result[1] == pytest.approx(0.0533333333)
    assert result[2] == pytest.approx(0.0533333333)
    assert result[3] == pytest.approx(0.20)


def test_benjamini_hochberg_preserves_none():
    result = benjamini_hochberg([0.01, None, 0.03])

    assert result[1] is None
    assert result[0] is not None
    assert result[2] is not None


def test_categorical_analysis_returns_group_rates_and_ci():
    df = make_sample_dataframe()

    result = analyze_categorical_feature(df, "Department")

    assert result["status"] == "ok"
    assert result["test"] == "chi_square"
    assert result["p_value"] is not None
    assert result["cramers_v_bias_corrected"] is not None
    assert len(result["groups"]) == 2

    for group in result["groups"]:
        assert "attrition_rate_pct" in group
        assert "wilson_95_ci" in group
        assert "small_sample_warning" in group


def test_categorical_analysis_warns_for_small_groups():
    df = make_sample_dataframe()

    result = analyze_categorical_feature(
        df,
        "Department",
        min_group_size=100,
    )

    assert all(
        group["small_sample_warning"]
        for group in result["groups"]
    )


def test_categorical_analysis_rejects_missing_feature():
    df = make_sample_dataframe()

    with pytest.raises(ValueError):
        analyze_categorical_feature(df, "UnknownFeature")


def test_numeric_analysis_returns_mann_whitney_and_effect_size():
    df = make_sample_dataframe()

    result = analyze_numeric_feature(df, "Age")

    assert result["status"] == "ok"
    assert result["test"] == "mann_whitney_u"
    assert result["p_value"] is not None
    assert result["cliffs_delta_retained_vs_attrition"] is not None
    assert result["effect_magnitude"] is not None


def test_numeric_analysis_rejects_missing_feature():
    df = make_sample_dataframe()

    with pytest.raises(ValueError):
        analyze_numeric_feature(df, "UnknownFeature")


def test_full_analysis_applies_fdr_correction():
    df = make_sample_dataframe()

    report = run_statistical_analysis(
        df,
        categorical_features=["Department", "OverTime"],
        numeric_features=["Age", "MonthlyIncome"],
    )

    assert report["dataset_rows"] == 60
    assert report["target"] == "Attrition"

    for result in report["categorical_test_family"]["results"]:
        assert "fdr_adjusted_p_value" in result
        assert "statistically_significant_after_fdr" in result

    for result in report["numeric_test_family"]["results"]:
        assert "fdr_adjusted_p_value" in result
        assert "statistically_significant_after_fdr" in result


def test_full_analysis_rejects_missing_target():
    df = make_sample_dataframe().drop(columns=["Attrition"])

    with pytest.raises(ValueError):
        run_statistical_analysis(
            df,
            categorical_features=[],
            numeric_features=[],
        )


def test_full_analysis_rejects_target_missing_one_class():
    df = make_sample_dataframe()
    df["Attrition"] = "No"

    with pytest.raises(ValueError):
        run_statistical_analysis(
            df,
            categorical_features=[],
            numeric_features=[],
        )


def test_full_analysis_rejects_invalid_alpha():
    df = make_sample_dataframe()

    with pytest.raises(ValueError):
        run_statistical_analysis(df, alpha=1.0)
