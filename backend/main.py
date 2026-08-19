from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException

from backend.database import initialize_database
from backend.services.experiment_service import get_experiments
import pandas as pd
from backend.services.data_service import get_dataset_overview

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

