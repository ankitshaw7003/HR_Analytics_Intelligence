import pandas as pd

from hr_analytics.data_validation import validate_dataset


def create_valid_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "EmployeeNumber": [1001, 1002, 1003, 1004],
            "Attrition": ["No", "Yes", "No", "No"],
            "Age": [35, 24, 42, 31],
            "Department": [
                "Sales",
                "Research & Development",
                "Human Resources",
                "Sales",
            ],
        }
    )


def test_valid_dataframe_passes_validation():
    dataframe = create_valid_dataframe()

    report = validate_dataset(dataframe)

    assert report["validation_passed"] is True
    assert report["errors"] == []
    assert report["row_count"] == 4
    assert report["column_count"] == 4


def test_missing_target_column_fails_validation():
    dataframe = create_valid_dataframe().drop(columns=["Attrition"])

    report = validate_dataset(dataframe)

    assert report["validation_passed"] is False
    assert any("Missing required columns" in error for error in report["errors"])


def test_duplicate_employee_identifiers_are_detected():
    dataframe = create_valid_dataframe()
    dataframe.loc[1, "EmployeeNumber"] = 1001

    report = validate_dataset(dataframe)

    assert report["duplicate_identifier_count"] == 1
    assert report["validation_passed"] is False


def test_invalid_attrition_label_is_detected():
    dataframe = create_valid_dataframe()
    dataframe.loc[0, "Attrition"] = "Maybe"

    report = validate_dataset(dataframe)

    assert report["invalid_target_count"] == 1
    assert report["validation_passed"] is False


def test_missing_values_are_reported():
    dataframe = create_valid_dataframe()
    dataframe.loc[0, "Age"] = None

    report = validate_dataset(dataframe)

    assert report["missing_value_count"] == 1


def test_constant_columns_are_detected():
    dataframe = create_valid_dataframe()
    dataframe["ConstantFeature"] = 1

    report = validate_dataset(dataframe)

    assert "ConstantFeature" in report["constant_columns"]


def test_duplicate_rows_are_detected():
    dataframe = create_valid_dataframe()
    dataframe = pd.concat(
        [dataframe, dataframe.iloc[[0]]],
        ignore_index=True,
    )

    report = validate_dataset(dataframe)

    assert report["duplicate_row_count"] == 1
    assert any("Duplicate rows detected" in warning for warning in report["warnings"])
