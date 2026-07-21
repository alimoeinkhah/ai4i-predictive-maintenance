from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"

data = pd.read_csv(DATA_PATH)
print(data.head())

print("\nDataset shape:", data.shape)

print("\nMissing values:\n", data.isna().sum())

print(
    "\nMachine failure counts:\n",
    data["Machine failure"].value_counts().sort_index(),
)


failure_rate = data["Machine failure"].mean() * 100
print(f"\nMachine failure rate: {failure_rate:.2f}%")