import pandas as pd


def load_dataset(file_path: str) -> pd.DataFrame:
    """"Load a CSV datatset into a pandas DataFrame"""
    return pd.read_csv(file_path)

def get_dataset_overview(df: pd.DataFrame) -> dict:
    """Return basic metadata about a datset"""

    numerical_columns = df.select_dtypes(include="number").columns.tolist()
    categorical_columns = df.select_dtypes(exclude="number").columns.tolist()

    return {
        "num_rows": df.shape[0],
        "num_columns": df.shape[1],
        "columns": df.columns.tolist(),
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns,
        "missing_values": df.isnull().sum().to_dict(),
        "data_types": {
            column: str(dtype)
            for column, dtype in df.dtypes.items()
        }
    }

def get_summary_statistics(df: pd.DataFrame) -> dict:
    """Return descriptive statistics for the dataset"""

    return df.describe(include="all").fillna("").to_dict()


def get_correlations(df: pd.DataFrame) -> dict:
    """Return correlation betweeen numerical columns"""

    numerical_df = df.select_dtypes(include="number")

    if numerical_df.empty:
        return {}

    return numerical_df.corr().to_dict()


def get_target_analysis(df: pd.DataFrame, target_column: str) -> dict:
    """Analysis the selected target column"""

    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' is not in the dataset")

    target = df[target_column]

    result = {
        "target_column": target_column,
        "missing_values": int(target.isnull().sum()),
        "unique_values": int(target.nunique())
    }

    if target.nunique() <= 20:
        counts = target.value_counts(dropna=False)
        percentages = target.value_counts(
            normalize=True,
            dropna=False
        ) * 100

        result["class_distribution"] = counts.to_dict()
        result["class_percentages"] = percentages.round(2).to_dict()

    return result