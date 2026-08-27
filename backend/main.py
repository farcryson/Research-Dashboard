from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException, Form

from backend.database import initialize_database
from backend.services.experiment_service import get_experiments, save_experiment
import pandas as pd
from backend.services.data_service import get_dataset_overview, get_correlations, get_summary_statistics, get_target_analysis
from backend.services.ml_service import train_logistic_regression, train_random_forest_classifier, train_linear_regression, train_random_forest_regressor

@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_database()
    yield

app = FastAPI(
    title="Research Experiment Dashboard API",
    version="1.0.0",
    lifespan=lifespan
)

@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "service": "research-experiment-dashboard"
    }


@app.get("/experiments")
def list_experiments():
    return {
        "experiments": get_experiments()
    }

@app.post("/datasets/eda")
async def dataset_eda(
    file: UploadFile = File(...),
    target_column: str | None = None
):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Only CSV files are supported"
        )
    try:
        df = pd.read_csv(file.file)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not read CSV: {exec}"
        )

    response = {
        "filename": file.filename,
        "overview": get_dataset_overview(df),
        "summary_statistics": get_summary_statistics(df),
        "get_correlations": get_correlations(df)
    }

    if target_column:
        try:
            response["target_analysis"] = get_target_analysis(df, target_column=target_column)

        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail=str(exc)
            )

    return response


@app.post("/experiments/run")
async def run_experiment(
    file: UploadFile = File(...),
    target_column: str = Form(...),
    task_type: str = Form(...),
    model_name: str = Form(...)
):
    if not file.filename.lower().endswith(".csv"):
            raise HTTPException(
                status_code=400,
                detail="Only CSV files are supported"
            )
    try:
        df = pd.read_csv(file.file)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not read CSV: {exec}"
        )

    try:
        if task_type == "classification":
            if model_name == "logistic_regression":
                result = train_logistic_regression(df, target_column)
            elif model_name == "random_forest":
                result = train_random_forest_classifier(df, target_column)
            else:
                raise ValueError("Unsupported classification model")
        elif task_type == "regression":
            if model_name == "linear_regression":
                result = train_linear_regression(df, target_column)
            elif model_name == "random_forest":
                result = train_random_forest_regressor(df, target_column)
            else:
                raise ValueError("Unsupported regression model")
        else:
            raise ValueError("task_type must be 'classification' or 'regression'")
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

    experiment_id = save_experiment(
        dataset_name=file.filename,
        target_column=target_column,
        task_type=task_type,
        model_name=model_name,
        metrics=result["metrics"]
    )

    return {
        "experiment_id": experiment_id,
        "dataset_name": file.filename,
        "target_column": target_column,
        "task_type": task_type,
        "result": result
    }