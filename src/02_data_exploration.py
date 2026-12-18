
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = PROJECT_ROOT / "dataset" / "processed" / "fraudguard_sample.csv"
OUTPUT_DIR = PROJECT_ROOT / "visualizations"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_FILE)

sns.set_theme(style="whitegrid")

plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="isFraud")
plt.title("Fraud vs Normal Transactions")
plt.xlabel("Transaction Type (0 = Normal, 1 = Fraud)")
plt.ylabel("Number of Transactions")
plt.savefig(OUTPUT_DIR / "fraud_vs_normal.png", bbox_inches="tight")
plt.show()

plt.figure(figsize=(9, 5))
sns.countplot(data=df, x="type", order=df["type"].value_counts().index)
plt.title("Transaction Type Distribution")
plt.xlabel("Transaction Type")
plt.ylabel("Number of Transactions")
plt.xticks(rotation=30)
plt.savefig(OUTPUT_DIR / "transaction_types.png", bbox_inches="tight")
plt.show()

fraud_data = df[df["isFraud"] == 1]

plt.figure(figsize=(9, 5))
sns.countplot(data=fraud_data, x="type")
plt.title("Fraud Transactions by Transaction Type")
plt.xlabel("Transaction Type")
plt.ylabel("Number of Fraud Transactions")
plt.savefig(OUTPUT_DIR / "fraud_by_type.png", bbox_inches="tight")
plt.show()

plt.figure(figsize=(9, 5))
sns.histplot(data=df, x="amount", bins=50, log_scale=(True, False))
plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount (log scale)")
plt.ylabel("Frequency")
plt.savefig(OUTPUT_DIR / "amount_distribution.png", bbox_inches="tight")
plt.show()

plt.figure(figsize=(9, 5))
sns.boxplot(data=df, x="isFraud", y="amount")
plt.yscale("log")
plt.title("Transaction Amount: Fraud vs Normal")
plt.xlabel("0 = Normal, 1 = Fraud")
plt.ylabel("Transaction Amount (log scale)")
plt.savefig(OUTPUT_DIR / "fraud_amount_comparison.png", bbox_inches="tight")
plt.show()

print("EDA COMPLETED SUCCESSFULLY")
print("Total sample records:", len(df))
print("Fraud records in sample:", len(fraud_data))
print("Charts saved in:", OUTPUT_DIR)
