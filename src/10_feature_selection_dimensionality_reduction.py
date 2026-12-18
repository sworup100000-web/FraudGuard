
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.feature_selection import mutual_info_classif
from sklearn.decomposition import PCA

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = BASE_DIR / "dataset" / "processed" / "train_data.csv"
TEST_PATH = BASE_DIR / "dataset" / "processed" / "test_data.csv"

REPORT_DIR = BASE_DIR / "reports"
VISUAL_DIR = BASE_DIR / "visualizations"

REPORT_DIR.mkdir(exist_ok=True)
VISUAL_DIR.mkdir(exist_ok=True)

# --------------------------------------------------
# 2. Load existing training and testing datasets
# --------------------------------------------------

train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

target = "isFraud"

if target not in train.columns or target not in test.columns:
    raise ValueError("Target column 'isFraud' is missing.")

feature_columns = [col for col in train.columns if col != target]

if feature_columns != [col for col in test.columns if col != target]:
    raise ValueError("Training and testing feature columns do not match.")

X_train = train[feature_columns]
X_test = test[feature_columns]

y_train = train[target]
y_test = test[target]

print("DATASETS LOADED")
print("------------------------------")
print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

# --------------------------------------------------
# 3. Feature Selection using Mutual Information
# --------------------------------------------------

print("\nCALCULATING MUTUAL INFORMATION...")

mi_scores = mutual_info_classif(
    X_train,
    y_train,
    random_state=42
)

mi_report = pd.DataFrame({
    "Feature": feature_columns,
    "Mutual Information Score": mi_scores
})

mi_report = mi_report.sort_values(
    by="Mutual Information Score",
    ascending=False
).reset_index(drop=True)

mi_report.to_csv(
    REPORT_DIR / "mutual_information_scores.csv",
    index=False
)

# Select features with scores at or above the median
threshold = mi_report["Mutual Information Score"].median()

selected_features = mi_report[
    mi_report["Mutual Information Score"] >= threshold
]["Feature"].tolist()

pd.DataFrame({
    "Selected Features": selected_features
}).to_csv(
    REPORT_DIR / "selected_features.csv",
    index=False
)

# Mutual Information visualization
plt.figure(figsize=(12, 6))

plt.barh(
    mi_report["Feature"],
    mi_report["Mutual Information Score"]
)

plt.xlabel("Mutual Information Score")
plt.ylabel("Features")
plt.title("Feature Selection using Mutual Information")
plt.gca().invert_yaxis()

plt.tight_layout()
plt.savefig(
    VISUAL_DIR / "mutual_information_scores.png",
    dpi=300
)
plt.close()

# --------------------------------------------------
# 4. Dimensionality Reduction using PCA
# --------------------------------------------------

print("\nPERFORMING PRINCIPAL COMPONENT ANALYSIS...")

# Apply PCA to the 8 continuous numerical features.
# These were already standardized in the existing preprocessing step.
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

missing_features = [
    col for col in numeric_features
    if col not in X_train.columns
]

if missing_features:
    raise ValueError(f"Missing numerical features: {missing_features}")

X_train_numeric = X_train[numeric_features]
X_test_numeric = X_test[numeric_features]

# Fit PCA only on training data to avoid data leakage
pca = PCA(n_components=0.95, svd_solver="full")

X_train_pca = pca.fit_transform(X_train_numeric)
X_test_pca = pca.transform(X_test_numeric)

# Save PCA-transformed training data
pca_columns = [
    f"PC{i + 1}" for i in range(X_train_pca.shape[1])
]

train_pca_df = pd.DataFrame(
    X_train_pca,
    columns=pca_columns
)

train_pca_df[target] = y_train.reset_index(drop=True)

test_pca_df = pd.DataFrame(
    X_test_pca,
    columns=pca_columns
)

test_pca_df[target] = y_test.reset_index(drop=True)

train_pca_df.to_csv(
    REPORT_DIR / "pca_train_data.csv",
    index=False
)

test_pca_df.to_csv(
    REPORT_DIR / "pca_test_data.csv",
    index=False
)

# --------------------------------------------------
# 5. PCA Explained Variance Report
# --------------------------------------------------

explained_variance = pca.explained_variance_ratio_
cumulative_variance = explained_variance.cumsum()

pca_report = pd.DataFrame({
    "Principal Component": pca_columns,
    "Explained Variance Ratio": explained_variance,
    "Cumulative Explained Variance": cumulative_variance
})

pca_report.to_csv(
    REPORT_DIR / "pca_explained_variance.csv",
    index=False
)

# PCA visualization
plt.figure(figsize=(10, 6))

plt.plot(
    range(1, len(cumulative_variance) + 1),
    cumulative_variance,
    marker="o"
)

plt.axhline(
    y=0.95,
    linestyle="--",
    label="95% Variance Threshold"
)

plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("PCA - Cumulative Explained Variance")
plt.xticks(range(1, len(cumulative_variance) + 1))
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig(
    VISUAL_DIR / "pca_explained_variance.png",
    dpi=300
)
plt.close()

# --------------------------------------------------
# 6. Results
# --------------------------------------------------

print("\nFEATURE SELECTION RESULTS")
print("------------------------------")
print(mi_report.to_string(index=False))

print("\nSelected features (median MI threshold):")
for feature in selected_features:
    print("-", feature)

print("\nPCA RESULTS")
print("------------------------------")
print("Original numerical features:", len(numeric_features))
print("Principal components retained:", len(pca_columns))
print(
    "Total explained variance:",
    round(cumulative_variance[-1] * 100, 2),
    "%"
)

print("\nFILES SAVED")
print("------------------------------")
print("reports/mutual_information_scores.csv")
print("reports/selected_features.csv")
print("reports/pca_train_data.csv")
print("reports/pca_test_data.csv")
print("reports/pca_explained_variance.csv")
print("visualizations/mutual_information_scores.png")
print("visualizations/pca_explained_variance.png")

print("\nFEATURE SELECTION AND PCA COMPLETED SUCCESSFULLY.")
