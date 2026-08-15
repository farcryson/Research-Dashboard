from backend.services.data_service import load_dataset
from backend.services.ml_service import train_linear_regression

df = load_dataset("data/diabetes.csv")

result = train_linear_regression(df, target_column="Outcome")

print(result)