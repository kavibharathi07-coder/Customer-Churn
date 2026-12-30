import pandas as pd
from pathlib import Path

# Get the project root directory
project_root = Path(__file__).resolve().parent.parent

# Build the dataset path
dataset_path = project_root / "data" / "Telco-Customer-Churn.csv"

df = pd.read_csv(dataset_path)
print(df.isnull().sum())

print(df.duplicated().sum())

