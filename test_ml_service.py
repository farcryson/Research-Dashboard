from backend.services.data_service import load_dataset
from backend.services.ml_service import train_logistic_regression



df = load_dataset("data/Iris.csv")

result = train_logistic_regression(df, "Species")

print(result)