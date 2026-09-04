import requests
import streamlit as st
import os
import pandas as pd

API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
)

st.set_page_config(
    page_title="Research Experimet Dashboard",
    layout="wide"
)

st.title("Research Experiment Dashboard")
st.caption("Upload a dataset, inspect its structure, and run predictable baseline experiments")

uploaded_file = st.file_uploader(
    "Upload a CSV dataset",
    type=["csv"]
)

if uploaded_file is not None:
    st.subheader("Dataset")

    target_column = st.text_input(
        "Target column (optional for EDA)"
    )

    files = {
        "file": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            "text/csv"
        )
    }

    params = {}

    if target_column.strip():
        params["target_column"] = target_column.strip()

    try:
        response = requests.post(
            f"{API_URL}/datasets/eda",
            files=files,
            params=params,
            timeout=30
        )
    except requests.RequestException as exc:
        st.error(f"Could not connect to backend: {exc}")
        st.stop()

    if response.status_code != 200:
        st.error(response.json().get("detail", "Request failed"))
        st.stop()

    data = response.json()
    overview = data["overview"]

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Rows",
            overview["num_rows"]
        )

    with col2:
        st.metric(
            "Columns",
            overview["num_columns"]
        )

    st.subheader("Columns")

    st.write(
        {
            "numerical": overview["numerical_columns"],
            "categorical": overview["categorical_columns"]
        }
    )

    st.subheader("Missing values")

    missing_values = overview["missing_values"]

    if sum(missing_values.values()) == 0:
        st.success("No missing values found")
    else:
        st.dataframe(
            [
                {
                    "column": column,
                    "missing_value": count
                }
                for column, count in missing_values.items()
            ],
            width="stretch"
        )

    st.subheader("Summary Statistics")

    summary_statistics = data.get("summary_statistics", {})

    summary_df = pd.DataFrame(summary_statistics)

    summary_df = summary_df.astype(str)

    # print(summary_df)
    # print(summary_df.dtypes)
    # some_df = summary_df.astype(str)
    # print(some_df)
    # print(some_df.dtypes)

    # for col in some_df.columns:
    #     print(f"\nColumn: {col}")
    #     print(some_df[col].apply(type).value_counts())
    
    if not summary_df.empty:
        st.dataframe(
            summary_df,
            width="stretch"
        )
    else:
        st.info("No summary statistics available")

    
    st.subheader("Correlations")

    correlations = data.get("get_correlations", {})

    if correlations:
        st.dataframe(
            correlations,
            width="stretch"
        )
    else:
        st.info("No numerical correlations available")

    target_analysis = data.get("target_analysis")

    if target_analysis:
        st.subheader("Target Analysis")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Unique values",
                target_analysis["unique_values"]
            )

        with col2:
            st.metric(
                "Missing Target values",
                target_analysis["missing_values"]
            )

        class_distribution = target_analysis.get("class_distribution")

        if class_distribution:
            st.write("Class Distribution")

            st.bar_chart(class_distribution)

            st.dataframe(
                [
                    {
                        "class": label,
                        "count": count,
                        "percentage": target_analysis["class_percentages"].get(label)
                    }
                    for label, count, in class_distribution.items()
                ],
                width="stretch"
            )

st.divider()
st.header("Run Experiment")

if uploaded_file is not None:
    if not target_column.strip():
        st.info("Enter a target column above to run an experiment")
    else:
        task_type = st.selectbox(
            "Task type",
            ["classification", "regression"]
        )
        if task_type == "classification":
            model_name = st.selectbox(
                "Model",
                ["logistic_regression", "random_forest"]
            )
        else:
            model_name = st.selectbox(
                "Model",
                ["linear_regression", "random_forest"]
            )
        if st.button("Run Experiment"):
            files = {
                "file": (
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    "text/csv"
                )
            }
            form_data = {
                "target_column": target_column.strip(),
                "task_type": task_type,
                "model_name": model_name
            }

            try:
                with st.spinner("Training baseline model..."):
                    response = requests.post(
                        f"{API_URL}/experiments/run",
                        files=files,
                        data=form_data,
                        timeout=60
                    )
            except requests.RequestException as exc:
                st.error(f"Could not connect to backend: {exc}")
                st.stop()

            if response.status_code != 200:
                st.error(
                    response.json().get("detail", "Experiment failed")
                )
                st.stop()
            experiment = response.json()
            result = experiment["result"]
            metrics = result["metrics"]

            st.success(f"Experiment #{experiment['experiment_id']} completed")

            st.subheader(result["model_name"])

            metric_columns = st.columns(len(metrics))

            for column, (name, value) in zip(metric_columns, metrics.items()):
                column.metric(name.upper(), f"{value:.4f}")

            st.write(
                f"Training samples: {result['train_size']} | "
                f"Test samples: {result['test_size']}"
            )

            if "confusion_matrix" in result:
                st.subheader("Confusion Matrix")

                st.dataframe(
                    result["confusion_matrix"],
                    width="stretch"
                )

            if "feature_importance" in result:
                st.subheader("Feature Importance")

                importance = result["feature_importance"]

                st.bar_chart(importance)

                st.dataframe(
                    [
                        {
                            "feature": feature,
                            "importance": score
                        }
                        for feature, score in importance.items()
                    ],
                    width="stretch"
                )

st.divider()
st.header("Experiment History")

try:
    history_response = requests.get(
        f"{API_URL}/experiments",
        timeout=30
    )
except requests.RequestException as exc:
    st.error("Could not load experiment history: {exc}")

else:
    if history_response.status_code != 200:
        st.error("Could not load experiment history")
    else:
        experiments = history_response.json().get(
            "experiments",
            [],
        )
        if not experiments:
            st.info("No saved experiments yet")

        else:
            history_rows = []

            for experiment in experiments:
                row = {
                    "id": experiment["id"],
                    "dataset": experiment["dataset_name"],
                    "target": experiment["target_column"],
                    "task": experiment["task_type"],
                    "model": experiment["model_name"],
                    "created_at": experiment["created_at"]
                }

                for metric_name, metric_value in experiment["metrics"].items():
                    row[metric_name] = round(metric_value, 4)

                history_rows.append(row)
            st.dataframe(history_rows, width="stretch")