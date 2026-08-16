import json
import sqlite3

from backend.database import get_connection


def save_experiment(
        dataset_name: str,
        target_column: str,
        task_type: str,
        model_name: str,
        metrics: dict
) -> int:
    """Save one experiment run and return its database ID"""

    metrics_json = json.dumps(metrics)

    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO experiments (
            dataset_name,
            target_column,
            task_type,
            model_name,
            metrics_json
            )
            VALUES (?, ?, ?, ?, ?)
""", (
    dataset_name,
    target_column,
    task_type,
    model_name,
    metrics_json
)
        )
        conn.commit()

        return cursor.lastrowid

def get_experiments() -> list[dict]:
    """Return saved experiments, newest first"""

    with get_connection() as conn:
        conn.row_factory = sqlite3.Row

        rows = conn.execute(
            """
            SELECT * FROM experiments
            ORDER BY created_at DESC
"""
        ).fetchall()

    return [
        {
            "id": row["id"],
            "dataset_name": row["dataset_name"],
            "target_column": row["target_column"],
            "task_type": row["task_type"],
            "model_name": row["model_name"],
            "metrics": json.loads(row["metrics_json"]),
            "created_at": row["created_at"]
        }
        for row in rows
    ]