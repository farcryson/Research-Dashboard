import pandas as pd

from sklearn.pipeline import Pipeline 
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score





def train_logistic_regression (
       df: pd.DataFrame,
       target_column: str
) -> dict:
    """Train a logistic regression baseline on a classification dataset"""

    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found")

    X = df.drop(columns=[target_column])
    y = df[target_column]

    numerical_columns = X.select_dtypes(include="number").columns.to_list()
    categoricaL_columns = X.select_dtypes(exclude="number").columns.to_list()

    numerical_pipeline = Pipeline(
        steps = [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    categoricaL_pipeline = Pipeline (
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_columns),
            ("cat", categoricaL_pipeline, categoricaL_columns)
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000))
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        ),
        "f1": f1_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )
    }

    return {
        "model_name": "Logistic Regression",
        "metrics": metrics,
        "train_size": len(X_train),
        "test_size": len(X_test)
    }