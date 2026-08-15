import pandas as pd

from sklearn.pipeline import Pipeline 
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor




def _prepare_classification_data(
        df: pd.DataFrame,
        target_column: str
):
    if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found")
    
    X = df.drop(columns=[target_column])
    y = df[target_column]

    numerical_columns = X.select_dtypes(include="number").columns.to_list()
    categoricaL_columns = X.select_dtypes(exclude="number").columns.to_list()

    X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        numerical_columns,
        categoricaL_columns
    )

def _prepare_regression_data(
          df: pd.DataFrame,
          target_column: str
):
    if target_column not in df.columns:
                 raise ValueError(f"Target column '{target_column}' not found")
         
    X = df.drop(columns=[target_column])
    y = df[target_column]

    numerical_columns = X.select_dtypes(include="number").columns.to_list()
    categoricaL_columns = X.select_dtypes(exclude="number").columns.to_list()

    X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=0.2,
                random_state=42,
            )
    
    return (
            X_train,
            X_test,
            y_train,
            y_test,
            numerical_columns,
            categoricaL_columns
        )


def _get_classification_metrics(y_test, predictions) -> dict:
    return {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        ),
        "recall": recall_score(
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

def _get_regression_metrics(y_test, predictions) -> dict:
      return {
            "rmse": mean_squared_error(
                  y_test,
                  predictions,
            ) ** 0.5,
            "mae": mean_absolute_error(
                  y_test,
                  predictions
            ),
            "r2": r2_score(
                  y_test,
                  predictions
            )
      }

def train_logistic_regression (
       df: pd.DataFrame,
       target_column: str
) -> dict:
    """Train a logistic regression baseline on a classification dataset"""

    (
        X_train,
        X_test,
        y_train,
        y_test,
        numerical_columns,
        categoricaL_columns
    ) = _prepare_classification_data(
        df,
        target_column
    )
    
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

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    matrix = confusion_matrix(y_test, predictions).tolist()

    metrics = _get_classification_metrics(
         y_test,
         predictions
    )

    return {
        "model_name": "Logistic Regression",
        "metrics": metrics,
        "confusion_matrix": matrix,
        "train_size": len(X_train),
        "test_size": len(X_test)
    }

def train_random_forest_classifier(
        df: pd.DataFrame,
        target_column: str
) -> dict:
    """Train a Random forest classification baseline """
    (
            X_train,
            X_test,
            y_train,
            y_test,
            numerical_columns,
            categoricaL_columns
        ) = _prepare_classification_data(
            df,
            target_column
        )
    

    numerical_pipeline = Pipeline(
        steps = [
            ("imputer", SimpleImputer(strategy="median")),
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
            ("classifier", RandomForestClassifier(
                n_estimators=100,
                random_state=42
            ))
        ]
    )

    model.fit(X_train, y_train)

    feature_importance = _get_feature_importance(model, "classifier")

    predictions = model.predict(X_test)

    matrix = confusion_matrix(y_test, predictions).tolist()

    metrics = _get_classification_metrics(
             y_test,
             predictions
        )

    return {
        "model_name": "Random Forest Classifier",
        "metrics": metrics,
        "confusion_matrix": matrix,
        "feature_importance": feature_importance,
        "train_size": len(X_train),
        "test_size": len(X_test)
    }

def train_linear_regression(
            df: pd.DataFrame,
            target_column: str
) -> dict:
      """Train a Linear Regression baseline"""

      (
            X_train,
            X_test,
            y_train,
            y_test,
            numerical_columns,
            categorical_columns
      ) = _prepare_regression_data(
            df,
            target_column
      )

      numerical_pipeline = Pipeline(
            steps=[
                  ("imputer", SimpleImputer(strategy="median")),
                  ("scaler", StandardScaler())
            ]
      )

      categorical_pipeline = Pipeline(
            steps=[
                  ("imputer", SimpleImputer(strategy="most_frequent")),
                  ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]
      )

      preprocessor = ColumnTransformer(
            transformers=[
                  ("num", numerical_pipeline, numerical_columns),
                  ("cat", categorical_pipeline, categorical_columns)
            ]
      )

      model = Pipeline(
            steps=[
                  ("preprocessor", preprocessor),
                  ("regressor", LinearRegression())
            ]
      )

      model.fit(X_train, y_train)

      predictions = model.predict(X_test)

      metrics = _get_regression_metrics(y_test, predictions)

      return {
            "model_name": "Linear Regression",
            "metrics": metrics,
            "train_size": len(X_train),
            "test_size": len(X_test)
      }

def train_random_forest_regressor(df: pd.DataFrame, target_column: str) -> dict:
      """Train a Random Forest regression baseline"""

      (X_train, X_test, y_train, y_test, numerical_columns, categorical_columns) = _prepare_regression_data(df, target_column)

      numerical_pipeline = Pipeline(
            steps=[
                  ("imputer", SimpleImputer(strategy="median"))
            ]
      )

      categorical_pipeline = Pipeline(
            steps=[
                  ("imputer", SimpleImputer(strategy="most_frequent")),
                  ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]
      )

      preprocessor = ColumnTransformer(
            transformers=[
                  ("num", numerical_pipeline, numerical_columns),
                  ("cat", categorical_pipeline, categorical_columns)
            ]
      )

      model = Pipeline(
            steps=[
                  ("preprocessor", preprocessor),
                  (
                        "regressor", 
                        RandomForestRegressor(
                              n_estimators=100,
                              random_state=42
                        )
                   )
            ]
      )

      model.fit(X_train, y_train)

      feature_importance = _get_feature_importance(model, "regressor")

      predictions = model.predict(X_test)

      metrics = _get_regression_metrics(y_test, predictions)

      return {
            "model_name": "Random Forest Regressor",
            "metrics": metrics,
            "feature_importance": feature_importance,
            "train_size": len(X_train),
            "test_size": len(X_test)
      }

def _get_feature_importance(model: Pipeline, estimator_step: str) -> dict:
      """Return feature importance mapped to transformed feature names"""

      preprocessor = model.named_steps["preprocessor"]
      estimator = model.named_steps[estimator_step]

      feature_names = preprocessor.get_feature_names_out()
      importances = estimator.feature_importances_

      importance_pairs = sorted(
            zip(feature_names, importances),
            key=lambda item: item[1],
            reverse=True
      )

      return {
            feature: float(importances)
            for feature, importances in importance_pairs
      }