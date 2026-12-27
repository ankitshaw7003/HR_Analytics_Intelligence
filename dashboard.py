from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv"
EXPLANATIONS_PATH = ROOT / "reports/explainability/employee_explanations.csv"
FEATURE_IMPACT_PATH = ROOT / "reports/explainability/global_feature_impact.csv"
RISK_DISTRIBUTION_PATH = (
    ROOT / "reports/workforce_intelligence/held_out_test_risk_distribution.csv"
)
PREDICTIONS_PATH = (
    ROOT / "reports/workforce_intelligence/test_predictions_with_risk.csv"
)

st.set_page_config(
    page_title="HR Workforce Intelligence",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.8rem; padding-bottom: 2rem;}
    [data-testid="stMetric"] {
        background: rgba(120, 120, 120, 0.07);
        border: 1px solid rgba(120, 120, 120, 0.15);
        padding: 16px;
        border-radius: 12px;
    }
    .section-caption {
        color: #808495;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_dataset(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data
def load_optional_csv(path: str) -> pd.DataFrame | None:
    file_path = Path(path)
    if not file_path.exists():
        return None
    return pd.read_csv(file_path)


@st.cache_data
def load_json_report(path: str) -> dict:
    file_path = Path(path)
    if not file_path.exists():
        return {}
    with file_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def normalize_attrition(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().map(
        {"yes": 1, "no": 0, "1": 1, "0": 0}
    )


def percentage(value: float) -> str:
    return f"{value:.1%}"


def risk_band(score: float) -> str:
    if score < 0.25:
        return "Low"
    if score < 0.50:
        return "Moderate"
    return "High"


def safe_numeric(data: pd.DataFrame, column: str) -> pd.Series:
    if column not in data.columns:
        return pd.Series(dtype=float)
    return pd.to_numeric(data[column], errors="coerce").dropna()


def parse_driver_json(value: object) -> list[dict]:
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = json.loads(value)
        return parsed if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        return []


def show_driver_table(drivers: list[dict], title: str) -> None:
    st.markdown(f"**{title}**")
    if not drivers:
        st.caption("No driver details available for this record.")
        return

    rows = []
    for driver in drivers:
        rows.append(
            {
                "Feature": driver.get("feature", "Unknown"),
                "Contribution": driver.get("contribution", driver.get("value", None)),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


try:
    data = load_dataset(str(DATA_PATH))
except FileNotFoundError:
    st.error(f"Dataset not found: {DATA_PATH}")
    st.stop()

if "Attrition" not in data.columns:
    st.error("The dataset is missing the required Attrition target column.")
    st.stop()

attrition_numeric = normalize_attrition(data["Attrition"])
valid_attrition = attrition_numeric.dropna()

total_employees = len(data)
attrition_count = int(valid_attrition.sum())
retained_count = int((valid_attrition == 0).sum())
attrition_rate = float(valid_attrition.mean()) if len(valid_attrition) else 0.0

explanations = load_optional_csv(str(EXPLANATIONS_PATH))
feature_impact = load_optional_csv(str(FEATURE_IMPACT_PATH))
risk_distribution = load_optional_csv(str(RISK_DISTRIBUTION_PATH))
predictions = load_optional_csv(str(PREDICTIONS_PATH))

st.title("HR Workforce Intelligence")
st.caption(
    "Employee attrition analytics, predictive model evaluation, "
    "risk segmentation, and explainable ML."
)

st.warning(
    "This dashboard uses a public synthetic HR dataset. Model scores are not "
    "calibrated probabilities and must not be used to make automated hiring, "
    "promotion, termination, or other individual employment decisions."
)

with st.sidebar:
    st.header("Dashboard Controls")
    st.caption("Filters apply to descriptive workforce and employee-explorer views.")

    department_options = (
        sorted(data["Department"].dropna().astype(str).unique())
        if "Department" in data.columns
        else []
    )
    selected_departments = st.multiselect(
        "Department",
        department_options,
        default=department_options,
    )

    attrition_filter = st.selectbox(
        "Attrition status",
        ["All", "Attrition Yes", "Attrition No"],
    )

    st.divider()
    st.caption("Dataset: IBM HR Analytics Employee Attrition")
    st.caption(f"Source rows: {total_employees:,}")
    st.caption("Data is synthetic and cross-sectional.")

filtered_data = data.copy()

if selected_departments and "Department" in filtered_data.columns:
    filtered_data = filtered_data[
        filtered_data["Department"].astype(str).isin(selected_departments)
    ]

if attrition_filter == "Attrition Yes":
    filtered_data = filtered_data[
        filtered_data["Attrition"].astype(str).str.lower() == "yes"
    ]
elif attrition_filter == "Attrition No":
    filtered_data = filtered_data[
        filtered_data["Attrition"].astype(str).str.lower() == "no"
    ]

filtered_target = normalize_attrition(filtered_data["Attrition"]).dropna()
filtered_attrition_rate = (
    float(filtered_target.mean()) if len(filtered_target) else 0.0
)

overview_tab, workforce_tab, model_tab, explain_tab, employee_tab = st.tabs(
    [
        "Overview",
        "Workforce Analytics",
        "Model Performance",
        "Explainability",
        "Employee Explorer",
    ]
)

with overview_tab:
    st.subheader("Workforce Overview")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Employees", f"{len(filtered_data):,}")
    col2.metric("Attrition cases", f"{int(filtered_target.sum()):,}")
    col3.metric("Attrition rate", percentage(filtered_attrition_rate))
    col4.metric("Retained employees", f"{int((filtered_target == 0).sum()):,}")

    st.markdown("### Attrition distribution")

    distribution = filtered_data["Attrition"].value_counts()
    chart_col1, chart_col2 = st.columns([1, 1])

    with chart_col1:
        st.bar_chart(distribution, horizontal=True)

    with chart_col2:
        st.dataframe(
            pd.DataFrame(
                {
                    "Status": distribution.index.astype(str),
                    "Employees": distribution.values,
                    "Share": distribution.values / max(len(filtered_data), 1),
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("### Dataset profile")
    profile_cols = [
        column
        for column in [
            "Age",
            "Department",
            "JobRole",
            "MonthlyIncome",
            "JobSatisfaction",
            "OverTime",
        ]
        if column in filtered_data.columns
    ]
    if profile_cols:
        st.dataframe(
            filtered_data[profile_cols].describe(include="all").T,
            use_container_width=True,
        )

    st.caption(
        "Dataset-level descriptive metrics are not longitudinal workforce trends."
    )

with workforce_tab:
    st.subheader("Workforce & Attrition Analysis")

    if "Department" in filtered_data.columns:
        department_summary = (
            filtered_data.assign(
                AttritionFlag=normalize_attrition(filtered_data["Attrition"])
            )
            .groupby("Department", dropna=False)
            .agg(
                Employees=("AttritionFlag", "size"),
                AttritionCases=("AttritionFlag", "sum"),
                AttritionRate=("AttritionFlag", "mean"),
            )
            .reset_index()
        )

        st.markdown("### Department comparison")
        st.dataframe(
            department_summary.sort_values(
                "AttritionRate", ascending=False
            ).style.format({"AttritionRate": "{:.1%}"}),
            use_container_width=True,
            hide_index=True,
        )
        st.bar_chart(
            department_summary.set_index("Department")["AttritionRate"]
        )

    numeric_columns = [
        column
        for column in [
            "Age",
            "MonthlyIncome",
            "DistanceFromHome",
            "TotalWorkingYears",
            "YearsAtCompany",
            "YearsWithCurrManager",
            "JobSatisfaction",
            "EnvironmentSatisfaction",
        ]
        if column in filtered_data.columns
    ]

    if numeric_columns:
        selected_metric = st.selectbox(
            "Explore workforce attribute",
            numeric_columns,
        )
        st.markdown(f"### {selected_metric} distribution")
        st.bar_chart(filtered_data[selected_metric].value_counts().sort_index())

        if "Attrition" in filtered_data.columns:
            group_summary = filtered_data.groupby("Attrition")[
                selected_metric
            ].agg(["count", "mean", "median"])
            st.dataframe(group_summary, use_container_width=True)

    categorical_columns = [
        column
        for column in ["OverTime", "JobRole", "MaritalStatus", "BusinessTravel"]
        if column in filtered_data.columns
    ]

    if categorical_columns:
        selected_category = st.selectbox(
            "Categorical attrition driver",
            categorical_columns,
        )
        category_summary = (
            filtered_data.assign(
                AttritionFlag=normalize_attrition(filtered_data["Attrition"])
            )
            .groupby(selected_category, dropna=False)
            .agg(
                Employees=("AttritionFlag", "size"),
                AttritionCases=("AttritionFlag", "sum"),
                AttritionRate=("AttritionFlag", "mean"),
            )
            .reset_index()
            .sort_values("AttritionRate", ascending=False)
        )
        st.dataframe(
            category_summary.style.format({"AttritionRate": "{:.1%}"}),
            use_container_width=True,
            hide_index=True,
        )
        st.bar_chart(
            category_summary.set_index(selected_category)["AttritionRate"]
        )

with model_tab:
    st.subheader("Predictive Model Performance")
    st.caption(
        "Held-out test metrics from the verified baseline modeling report. "
        "The dashboard does not retrain the model."
    )

    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
    metric_col1.metric("ROC-AUC", "0.8032")
    metric_col2.metric("Average Precision", "0.5612")
    metric_col3.metric("Recall @ 0.50", "0.6383")
    metric_col4.metric("Precision @ 0.50", "0.3488")

    st.markdown("### Threshold comparison")
    threshold_comparison = pd.DataFrame(
        [
            {
                "Threshold": 0.50,
                "Precision": 0.3488,
                "Recall": 0.6383,
                "F1": 0.4511,
                "Balanced Accuracy": 0.7058,
            },
            {
                "Threshold": 0.71,
                "Precision": 0.5385,
                "Recall": 0.4468,
                "F1": 0.4884,
                "Balanced Accuracy": 0.6870,
            },
        ]
    )
    st.dataframe(
        threshold_comparison.style.format(
            {
                "Threshold": "{:.2f}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1": "{:.4f}",
                "Balanced Accuracy": "{:.4f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.line_chart(
        threshold_comparison.set_index("Threshold")[
            ["Precision", "Recall", "F1", "Balanced Accuracy"]
        ]
    )

    st.info(
        "Threshold 0.71 was selected using training-only out-of-fold predictions. "
        "It improves precision and F1 on the held-out test set, while recall "
        "decreases. Threshold choice depends on the operational trade-off."
    )

    if risk_distribution is not None:
        st.markdown("### Held-out test risk distribution")
        st.dataframe(risk_distribution, use_container_width=True)

    if predictions is not None:
        st.markdown("### Held-out predictions preview")
        st.dataframe(predictions.head(100), use_container_width=True)

with explain_tab:
    st.subheader("Explainable Machine Learning")

    if feature_impact is None:
        st.warning("Global feature impact report not found.")
    else:
        st.caption(
            "Global attribution is based on mean absolute feature contribution "
            "to Logistic Regression log-odds, not causal impact."
        )

        feature_column = next(
            (
                column
                for column in [
                    "feature",
                    "feature_name",
                    "transformed_feature",
                    "Feature",
                ]
                if column in feature_impact.columns
            ),
            feature_impact.columns[0],
        )

        importance_column = next(
            (
                column
                for column in [
                    "mean_absolute_contribution",
                    "mean_abs_contribution",
                    "mean_absolute_impact",
                    "mean_abs_impact",
                    "mean_absolute_value",
                ]
                if column in feature_impact.columns
            ),
            None,
        )

        if importance_column is not None:
            ranked_features = feature_impact.sort_values(
                importance_column, ascending=False
            ).head(15)

            st.markdown("### Top global feature contributions")
            st.bar_chart(
                ranked_features.set_index(feature_column)[importance_column]
            )
        else:
            st.warning(
                "Could not automatically identify the importance-value column. "
                "Displaying the full report table instead."
            )

        st.dataframe(feature_impact, use_container_width=True, hide_index=True)

with employee_tab:
    st.subheader("Employee Explanation Explorer")

    if explanations is None:
        st.warning("Employee explanation artifact not found.")
    elif "model_score" not in explanations.columns:
        st.warning("Employee explanations do not contain a model_score column.")
        st.dataframe(explanations.head(100), use_container_width=True)
    else:
        explorer = explanations.copy()
        explorer["model_score"] = pd.to_numeric(
            explorer["model_score"], errors="coerce"
        )
        explorer["RiskBand"] = explorer["model_score"].apply(
            lambda value: risk_band(value) if pd.notna(value) else "Unknown"
        )

        score_range = st.slider(
            "Model score range",
            min_value=0.0,
            max_value=1.0,
            value=(0.0, 1.0),
            step=0.01,
        )

        selected_bands = st.multiselect(
            "Risk bands",
            ["Low", "Moderate", "High"],
            default=["Low", "Moderate", "High"],
        )

        explorer = explorer[
            explorer["model_score"].between(score_range[0], score_range[1])
            & explorer["RiskBand"].isin(selected_bands)
        ]

        search_column = next(
            (
                column
                for column in ["employee_id", "EmployeeNumber", "employee_number"]
                if column in explorer.columns
            ),
            None,
        )

        if search_column:
            search_value = st.text_input("Search employee identifier")
            if search_value.strip():
                explorer = explorer[
                    explorer[search_column].astype(str).str.contains(
                        search_value.strip(), case=False, na=False
                    )
                ]

        st.metric("Employees matching filters", f"{len(explorer):,}")

        visible_columns = [
            column
            for column in [
                "employee_id",
                "EmployeeNumber",
                "actual_attrition",
                "model_score",
                "RiskBand",
                "log_odds",
            ]
            if column in explorer.columns
        ]
        st.dataframe(
            explorer[visible_columns],
            use_container_width=True,
            hide_index=True,
        )

        if not explorer.empty:
            selected_index = st.selectbox(
                "Select a record for explanation",
                explorer.index.tolist(),
                format_func=lambda index: str(
                    explorer.loc[index, search_column]
                    if search_column
                    else index
                ),
            )

            selected_employee = explorer.loc[selected_index]

            detail_col1, detail_col2 = st.columns(2)
            detail_col1.metric(
                "Model score",
                f"{selected_employee['model_score']:.4f}",
            )
            detail_col2.metric(
                "Model risk band",
                selected_employee["RiskBand"],
            )

            positive_column = next(
                (
                    column
                    for column in [
                        "top_positive_drivers",
                        "positive_drivers",
                    ]
                    if column in explorer.columns
                ),
                None,
            )
            negative_column = next(
                (
                    column
                    for column in [
                        "top_negative_drivers",
                        "negative_drivers",
                    ]
                    if column in explorer.columns
                ),
                None,
            )

            driver_col1, driver_col2 = st.columns(2)

            with driver_col1:
                if positive_column:
                    show_driver_table(
                        parse_driver_json(selected_employee[positive_column]),
                        "Drivers increasing model score",
                    )

            with driver_col2:
                if negative_column:
                    show_driver_table(
                        parse_driver_json(selected_employee[negative_column]),
                        "Drivers decreasing model score",
                    )

            st.caption(
                "This is a model explanation for a synthetic employee record, "
                "not a factual assessment of an actual person."
            )

st.divider()
st.caption(
    "HR Analytics & Workforce Intelligence | "
    "Research and portfolio demonstration | "
    "No automated employment decision use."
)
