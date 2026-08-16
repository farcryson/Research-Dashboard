from backend.services.data_service import load_dataset
from backend.services.ml_service import train_logistic_regression
from backend.database import initialize_database
from backend.services.experiment_service import save_experiment, get_experiments

initialize_database()

df = load_dataset("data/Iris.csv")

result = train_logistic_regression(df, "Species")

experiment_id = save_experiment(
    dataset_name="Iris.csv",
    target_column="Species",
    task_type="classification",
    model_name=result["model_name"],
    metrics=result["metrics"]
)

print("Saved experiment ID:", experiment_id)

print("\nTRAINING RESULT")
print(result)

print("\nEXPERIMENT HISTORY")
for experiment in get_experiments():
    print(experiment)