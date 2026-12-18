
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import StandardScaler, MinMaxScaler

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = BASE_DIR / "dataset" / "processed" / "train_data.csv"
TEST_PATH = BASE_DIR / "dataset" / "processed" / "test_data.csv"

REPORT_DIR = BASE_DIR / "reports"
VISUAL_DIR = BASE_DIR / "visualizations"

REPORT_DIR.mkdir(exist_ok=True)
VISUAL_DIR.mkdir(exist_ok=True)

train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

target = "isFraud"

numeric_features = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "balance_error_orig",
    "balance_error_dest"
]

X_train = train[numeric_features].copy()
X_test = test[numeric_features].copy()

# Standard Scaling
standard_scaler = StandardScaler()

X_train_standard = pd.DataFrame(
    standard_scaler.fit_transform(X_train),
    columns=numeric_features
)

X_test_standard = pd.DataFrame(
    standard_scaler.transform(X_test),
    columns=numeric_features
)

# Min-Max Scaling
minmax_scaler = MinMaxScaler()

X_train_minmax = pd.DataFrame(
    minmax_scaler.fit_transform(X_train),
    columns=numeric_features
)

X_test_minmax = pd.DataFrame(
    minmax_scaler.transform(X_test),
    columns=numeric_features
)

# Scaling comparison report
comparison = pd.DataFrame({
    "Feature": numeric_features,
    "Original Mean": X_train.mean().values,
    "Original Std": X_train.std().values,
    "Standard Scaler Mean": X_train_standard.mean().values,
    "Standard Scaler Std": X_train_standard.std().values,
    "MinMax Minimum": X_train_minmax.min().values,
    "MinMax Maximum": X_train_minmax.max().values
})

comparison.to_csv(
    REPORT_DIR / "scaling_comparison_report.csv",
    index=False
)

# Save scaled training and testing datasets separately
X_train_standard.to_csv(
    REPORT_DIR / "train_standard_scaled.csv",
    index=False
)

X_test_standard.to_csv(
    REPORT_DIR / "test_standard_scaled.csv",
    index=False
)

X_train_minmax.to_csv(
    REPORT_DIR / "train_minmax_scaled.csv",
    index=False
)

X_test_minmax.to_csv(
    REPORT_DIR / "test_minmax_scaled.csv",
    index=False
)

# Visualization
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

X_train[numeric_features].boxplot(ax=axes[0], rot=90)
axes[0].set_title("Original Numerical Features")

X_train_standard.boxplot(ax=axes[1], rot=90)
axes[1].set_title("Standard Scaled Features")

X_train_minmax.boxplot(ax=axes[2], rot=90)
axes[2].set_title("Min-Max Scaled Features")

plt.tight_layout()

plt.savefig(
    VISUAL_DIR / "scaling_comparison.png",
    dpi=300
)

plt.close()

print("FEATURE SCALING COMPLETED")
print("--------------------------------")
print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)
print("\nScaling comparison:")
print(comparison.to_string(index=False))
print("\nReports saved successfully.")
print("Visualization saved successfully.")
