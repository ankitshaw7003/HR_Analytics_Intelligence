from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
)
REPORT_PATH = PROJECT_ROOT / "reports" / "data_quality_report.json"

EXPECTED_ROWS = 1470
EXPECTED_COLUMNS = 35
TARGET_COLUMN = "Attrition"
IDENTIFIER_COLUMN = "EmployeeNumber"
VALID_TARGET_VALUES = {"Yes", "No"}


def load_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load the HR dataset from a CSV file."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Download the dataset and place the CSV in data/raw/."
        )

    dataframe = pd.read_csv(path)

    if dataframe.empty:
        raise ValueError(f"Dataset is empty: {path}")

    return dataframe


def validate_dataset(dataframe: pd.DataFrame) -> dict[str, Any]:
    """Inspect dataset structure, completeness, and consistency."""
    errors: list[str] = []
    warnings: list[str] = []

    row_count = int(dataframe.shape[0])
    column_count = int(dataframe.shape[1])

    missing_value_count = int(dataframe.isna().sum().sum())
    duplicate_row_count = int(dataframe.duplicated().sum())

    duplicate_column_count = int(dataframe.columns.duplicated().sum())
    if duplicate_column_count:
        errors.append(
            f"Duplicate column names detected: {duplicate_column_count}"
        )

    whitespace_columns = [
        str(column)
        for column in dataframe.columns
        if str(column) != str(column).strip()
    ]
    if whitespace_columns:
        errors.append(
            f"Column names contain surrounding whitespace: "
            f"{whitespace_columns}"
        )

    required_columns = {TARGET_COLUMN, IDENTIFIER_COLUMN}
    missing_columns = sorted(required_columns - set(dataframe.columns))

    if missing_columns:
        errors.append(f"Missing required columns: {missing_columns}")

    if row_count != EXPECTED_ROWS:
        warnings.append(
            f"Expected {EXPECTED_ROWS} rows, found {row_count}"
        )

    if column_count != EXPECTED_COLUMNS:
        warnings.append(
            f"Expected {EXPECTED_COLUMNS} columns, found {column_count}"
        )

    if duplicate_row_count:
        warnings.append(
            f"Duplicate rows detected: {duplicate_row_count}"
        )

    constant_columns = [
        str(column)
        for column in dataframe.columns
        if dataframe[column].nunique(dropna=False) <= 1
    ]

    if constant_columns:
        warnings.append(
            f"Constant columns detected: {constant_columns}"
        )

    duplicate_identifier_count = 0
    missing_identifier_count = 0
    invalid_target_count = 0
    missing_target_count = 0
    attrition_distribution: dict[str, int] = {}

    if IDENTIFIER_COLUMN in dataframe.columns:
        identifiers = dataframe[IDENTIFIER_COLUMN]

        missing_identifier_count = int(identifiers.isna().sum())
        duplicate_identifier_count = int(
            identifiers.dropna().duplicated().sum()
        )

        if missing_identifier_count:
            errors.append(
                f"Missing employee identifiers: "
                f"{missing_identifier_count}"
            )

        if duplicate_identifier_count:
            errors.append(
                f"Duplicate employee identifiers: "
                f"{duplicate_identifier_count}"
            )

        if not pd.api.types.is_numeric_dtype(identifiers):
            warnings.append(
                f"{IDENTIFIER_COLUMN} is not numeric"
            )

    if TARGET_COLUMN in dataframe.columns:
        target = dataframe[TARGET_COLUMN]

        missing_target_count = int(target.isna().sum())

        invalid_target_mask = (
            target.notna()
            & ~target.astype(str).isin(VALID_TARGET_VALUES)
        )
        invalid_target_count = int(invalid_target_mask.sum())

        if missing_target_count:
            errors.append(
                f"Missing target labels: {missing_target_count}"
            )

        if invalid_target_count:
            invalid_values = sorted(
                target[invalid_target_mask].astype(str).unique().tolist()
            )
            errors.append(
                f"Invalid Attrition labels: {invalid_values}"
            )

        attrition_distribution = {
            str(key): int(value)
            for key, value in target.value_counts(dropna=False).items()
        }

    report: dict[str, Any] = {
        "dataset_path": str(DATASET_PATH),
        "row_count": row_count,
        "column_count": column_count,
        "missing_value_count": missing_value_count,
        "duplicate_row_count": duplicate_row_count,
        "duplicate_identifier_count": duplicate_identifier_count,
        "missing_identifier_count": missing_identifier_count,
        "invalid_target_count": invalid_target_count,
        "missing_target_count": missing_target_count,
        "attrition_distribution": attrition_distribution,
        "constant_columns": constant_columns,
        "warnings": warnings,
        "errors": errors,
        "validation_passed": len(errors) == 0,
    }

    return report


def save_report(
    report: dict[str, Any],
    path: Path = REPORT_PATH,
) -> None:
    """Persist the data-quality report as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as report_file:
        json.dump(report, report_file, indent=4, ensure_ascii=False)


def main() -> int:
    """Run dataset validation and print a summary."""
    try:
        dataframe = load_dataset()
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as exc:
        print(f"DATASET ERROR: {exc}", file=sys.stderr)
        return 2

    report = validate_dataset(dataframe)
    save_report(report)

    print("\nHR ANALYTICS DATA QUALITY REPORT")
    print(f"Rows: {report['row_count']}")
    print(f"Columns: {report['column_count']}")
    print(f"Missing values: {report['missing_value_count']}")
    print(f"Duplicate rows: {report['duplicate_row_count']}")
    print(
        "Duplicate identifiers: "
        f"{report['duplicate_identifier_count']}"
    )
    print(
        "Attrition distribution: "
        f"{report['attrition_distribution']}"
    )
    print(f"Validation passed: {report['validation_passed']}")
    print(f"Report saved to: {REPORT_PATH}")

    for warning in report["warnings"]:
        print(f"WARNING: {warning}")

    for error in report["errors"]:
        print(f"ERROR: {error}")

    return 0 if report["validation_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
