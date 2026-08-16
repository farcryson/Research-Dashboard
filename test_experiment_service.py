from backend.database import initialize_database
from backend.services.experiment_service import save_experiment, get_experiments

initialize_database()

experiment_id = save_experiment(
    dataset_name="iris.csv",
    target_column="Species",
    task_type="classification",
    model_name="Logistic Regression",
    metrics={
        "accuracy": 0.96,
        "precision": 0.96,
        "recall": 0.96,
        "f1": 0.96
    }
)

print("Saved experiment ID:", experiment_id)


print("\nEXPERIMENT HISTORY")

for experiment in get_experiments():
    print(experiment)