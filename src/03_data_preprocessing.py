
from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = PROJECT_ROOT / "dataset" / "processed" / "fraudguard_sample.csv"
OUTPUT_DIR = PROJECT_ROOT / "dataset" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

SCALER_FILE = MODEL_DIR / "fraudguard_scaler.pkl"

df = pd.read_csv(DATA_FILE)

df["balance_error_orig"] = (
    df["oldbalanceOrg"] - df["amount"] - df["newbalanceOrig"]
)

df["balance_error_dest"] = (
    df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
)

df = df.drop(
    columns=["nameOrig", "nameDest", "isFlaggedFraud"]
)

df = pd.get_dummies(
    df,
    columns=["type"],
    dtype=int
)

cutoff = df["step"].quantile(0.80)

train_df = df[df["step"] <= cutoff].copy()
test_df = df[df["step"] > cutoff].copy()

X_train = train_df.drop(columns=["isFraud"])
y_train = train_df["isFraud"]

X_test = test_df.drop(columns=["isFraud"])
y_test = test_df["isFraud"]

numerical_columns = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "balance_error_orig",
    "balance_error_dest"
]

scaler = StandardScaler()

X_train[numerical_columns] = scaler.fit_transform(
    X_train[numerical_columns].astype(float)
)

X_test[numerical_columns] = scaler.transform(
    X_test[numerical_columns].astype(float)
)

joblib.dump(scaler, SCALER_FILE)

train_data = X_train.copy()
train_data["isFraud"] = y_train

test_data = X_test.copy()
test_data["isFraud"] = y_test

train_data.to_csv(
    OUTPUT_DIR / "train_data.csv",
    index=False
)

test_data.to_csv(
    OUTPUT_DIR / "test_data.csv",
    index=False
)

print("TIME-BASED PREPROCESSING COMPLETED")

print("\nTIME CUTOFF:", cutoff)

print(
    "TRAINING PERIOD:",
    train_df["step"].min(),
    "TO",
    train_df["step"].max()
)

print(
    "TESTING PERIOD:",
    test_df["step"].min(),
    "TO",
    test_df["step"].max()
)

print("\nTRAINING DATA:", X_train.shape)
print("TESTING DATA:", X_test.shape)

print("\nTRAINING FRAUD DISTRIBUTION:")
print(y_train.value_counts())

print("\nTESTING FRAUD DISTRIBUTION:")
print(y_test.value_counts())

print("\nSAVED FILES:")
print("train_data.csv")
print("test_data.csv")
print("fraudguard_scaler.pkl")

print("\nSCALER SAVED AT:", SCALER_FILE)
print("\nPREPROCESSING COMPLETED SUCCESSFULLY")
