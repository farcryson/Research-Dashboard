from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException

from backend.database import initialize_database
from backend.services.experiment_service import get_experiments
import pandas as pd
from backend.services.data_service import get_dataset_overview, get_correlations, get_summary_statistics, get_target_analysis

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
            response["target-analysis"] = get_target_analysis(df, target_column=target_column)

        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail=str(exc)
            )

    return response
