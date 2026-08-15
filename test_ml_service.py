from backend.services.data_service import load_dataset
from backend.services.ml_service import train_logistic_regression, train_random_forest_classifier



df = load_dataset("data/Iris.csv")

logistic_result = train_logistic_regression(df, "Species")

forest_result = train_random_forest_classifier(df, "Species")

print("\nLOGISTIC REGRESSION")
print(logistic_result)

print("\nRANDOM FOREST")
print(forest_result)