import json

import pandas as pd
import pytest

from hr_analytics.eda import (
    calculate_group_attrition,
    calculate_numeric_comparison,
    calculate_workforce_summary,
    run_eda,
)


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame(
        {
            "Attrition": ["No", "Yes", "No", "Yes", "No", "No"],
            "Department": [
                "Sales", "Sales", "Research", "Research", "Sales", "Research"
            ],
            "Gender": ["Male", "Female", "Male", "Female", "Male", "Female"],
            "JobRole": ["Sales", "Sales", "Engineer", "Engineer", "Sales", "Engineer"],
            "OverTime": ["No", "Yes", "No", "Yes", "No", "No"],
            "Age": [35, 24, 42, 29, 31, 40],
            "MonthlyIncome": [5000, 2500, 6000, 3000, 4500, 7000],
            "YearsAtCompany": [5, 1, 8, 2, 4, 10],
            "YearsInCurrentRole": [3, 1, 6, 1, 3, 7],
            "YearsWithCurrManager": [2, 0, 5, 1, 3, 8],
            "TotalWorkingYears": [12, 3, 18, 5, 9, 20],
            "DistanceFromHome": [4, 15, 7, 20, 3, 10],
            "JobSatisfaction": [3, 1, 4, 2, 3, 4],
            "EnvironmentSatisfaction": [3, 1, 4, 2, 3, 4],
            "WorkLifeBalance": [3, 1, 4, 2, 3, 4],
        }
    )


def test_workforce_summary_counts_and_rates(sample_dataframe):
    summary = calculate_workforce_summary(sample_dataframe)

    assert summary["total_employees"] == 6
    assert summary["attrition_count"] == 2
    assert summary["retained_count"] == 4
    assert summary["attrition_rate_pct"] == 33.33


def test_group_attrition_calculates_rates(sample_dataframe):
    result = calculate_group_attrition(sample_dataframe, "Department")

    sales = result[result["Department"] == "Sales"].iloc[0]
    research = result[result["Department"] == "Research"].iloc[0]

    assert sales["employee_count"] == 3
    assert sales["attrition_count"] == 1
    assert sales["attrition_rate_pct"] == 33.33

    assert research["employee_count"] == 3
    assert research["attrition_count"] == 1
    assert research["attrition_rate_pct"] == 33.33


def test_numeric_comparison_has_both_classes(sample_dataframe):
    result = calculate_numeric_comparison(
        sample_dataframe,
        features=["Age"],
    )

    assert len(result) == 2
    assert set(result["attrition"]) == {"Yes", "No"}


def test_numeric_comparison_skips_missing_features(sample_dataframe):
    result = calculate_numeric_comparison(
        sample_dataframe,
        features=["Age", "MissingFeature"],
    )

    assert set(result["feature"]) == {"Age"}


def test_run_eda_writes_report_and_figures(
    sample_dataframe,
    tmp_path,
):
    report_dir = tmp_path / "reports"
    figure_dir = report_dir / "figures"

    report = run_eda(
        sample_dataframe,
        report_dir=report_dir,
        figure_dir=figure_dir,
    )

    report_path = report_dir / "eda_summary.json"

    assert report_path.exists()
    assert len(report["figures"]) > 0

    loaded_report = json.loads(report_path.read_text())
    assert loaded_report["dataset_rows"] == 6
    assert loaded_report["workforce_summary"]["attrition_count"] == 2


def test_run_eda_rejects_missing_target(sample_dataframe, tmp_path):
    dataframe = sample_dataframe.drop(columns=["Attrition"])

    with pytest.raises(ValueError, match="Required target column"):
        run_eda(
            dataframe,
            report_dir=tmp_path / "reports",
            figure_dir=tmp_path / "figures",
        )


def test_run_eda_rejects_invalid_target(sample_dataframe, tmp_path):
    dataframe = sample_dataframe.copy()
    dataframe.loc[0, "Attrition"] = "Unknown"

    with pytest.raises(ValueError, match="Unexpected target labels"):
        run_eda(
            dataframe,
            report_dir=tmp_path / "reports",
            figure_dir=tmp_path / "figures",
        )
