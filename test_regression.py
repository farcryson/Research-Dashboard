from backend.services.data_service import load_dataset
from backend.services.ml_service import train_linear_regression, train_random_forest_regressor

df = load_dataset("data/diabetes.csv")

linear_result = train_linear_regression(df, target_column="Outcome")

forest_result = train_random_forest_regressor(df, target_column="Outcome")

print("\nLINEAR REGRESSION")
print(linear_result)

print("\nRANDOM FOREST")
print(forest_result)