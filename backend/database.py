import sqlite3
from pathlib import Path
import os


DB_PATH = Path(
    os.getenv(
        "DB_PATH",
        "experiments.db"
    )
)

def get_connection():
    return sqlite3.connect(DB_PATH)


def initialize_database():
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS experiments(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            dataset_name TEXT NOT NULL,
            target_column TEXT NOT NULL,
            task_type TEXT NOT NULL,
            model_name TEXT NOT NULL,
            metrics_json TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )            
"""
        )
        conn.commit()