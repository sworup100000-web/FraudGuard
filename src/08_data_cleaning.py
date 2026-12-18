
import pandas as pd
import numpy as np
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "dataset" / "raw" / "PS_20174392719_1491204439457_log.csv"
REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
print("Loading PaySim dataset...")
df = pd.read_csv(DATA_PATH)

print("\n========== DATASET OVERVIEW ==========")
print("Dataset shape:", df.shape)
print("\nData types:")
print(df.dtypes)

# 1. Missing value analysis
print("\n========== MISSING VALUE ANALYSIS ==========")
missing_values = df.isnull().sum()
missing_percentage = (missing_values / len(df)) * 100

missing_report = pd.DataFrame({
    "Missing Values": missing_values,
    "Missing Percentage": missing_percentage
})

print(missing_report)

# 2. Duplicate analysis
print("\n========== DUPLICATE ANALYSIS ==========")
duplicate_count = df.duplicated().sum()
print("Total duplicate rows:", duplicate_count)

# 3. Data consistency checks
print("\n========== DATA CONSISTENCY ==========")

print("Invalid transaction amounts:", (df["amount"] < 0).sum())
print("Invalid original balances:", (df["oldbalanceOrg"] < 0).sum())
print("Invalid new original balances:", (df["newbalanceOrig"] < 0).sum())
print("Invalid destination balances:", (df["oldbalanceDest"] < 0).sum())
print("Invalid new destination balances:", (df["newbalanceDest"] < 0).sum())

valid_types = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
invalid_types = (~df["type"].isin(valid_types)).sum()

print("Invalid transaction types:", invalid_types)
print("Invalid fraud labels:", (~df["isFraud"].isin([0, 1])).sum())

# 4. Outlier analysis using IQR
print("\n========== OUTLIER ANALYSIS ==========")

numeric_columns = [
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest"
]

outlier_results = []

for column in numeric_columns:
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = ((df[column] < lower_bound) | (df[column] > upper_bound)).sum()

    outlier_results.append({
        "Feature": column,
        "Q1": Q1,
        "Q3": Q3,
        "IQR": IQR,
        "Lower Bound": lower_bound,
        "Upper Bound": upper_bound,
        "Outlier Count": outliers,
        "Outlier Percentage": (outliers / len(df)) * 100
    })

outlier_report = pd.DataFrame(outlier_results)
print(outlier_report.to_string(index=False))

# 5. Infinite and non-finite value analysis
print("\n========== NON-FINITE VALUE ANALYSIS ==========")

numeric_df = df.select_dtypes(include=np.number)
infinite_counts = np.isinf(numeric_df).sum()

print("Infinite values:")
print(infinite_counts)

# 6. Fraud label distribution
print("\n========== FRAUD LABEL VALIDATION ==========")
print(df["isFraud"].value_counts())

# Save reports
missing_report.to_csv(REPORT_DIR / "missing_value_report.csv")
outlier_report.to_csv(REPORT_DIR / "outlier_analysis_report.csv", index=False)

summary = pd.DataFrame({
    "Check": [
        "Total Rows",
        "Total Columns",
        "Duplicate Rows",
        "Total Missing Values",
        "Total Infinite Values",
        "Invalid Transaction Types",
        "Invalid Fraud Labels"
    ],
    "Result": [
        len(df),
        len(df.columns),
        duplicate_count,
        missing_values.sum(),
        infinite_counts.sum(),
        invalid_types,
        (~df["isFraud"].isin([0, 1])).sum()
    ]
})

summary.to_csv(REPORT_DIR / "data_cleaning_summary.csv", index=False)

print("\n========== CLEANING SUMMARY ==========")
print(summary.to_string(index=False))

print("\nAnalysis completed successfully!")
print("Reports saved in:", REPORT_DIR)
print("Original dataset was not modified.")
