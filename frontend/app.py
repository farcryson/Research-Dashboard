import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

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
                for column, count in missing_values.item()
            ],
            use_container_width=True
        )