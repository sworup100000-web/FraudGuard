
from pathlib import Path
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "dataset" / "processed"
REPORT_DIR = PROJECT_ROOT / "reports"
MODEL_DIR = PROJECT_ROOT / "models"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

train_data = pd.read_csv(DATA_DIR / "train_data.csv")
test_data = pd.read_csv(DATA_DIR / "test_data.csv")

X_train = train_data.drop(columns=["isFraud"])
y_train = train_data["isFraud"]

X_test = test_data.drop(columns=["isFraud"])
y_test = test_data["isFraud"]

balance_features = [
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "balance_error_orig",
    "balance_error_dest"
]

experiments = {
    "All Features": [],
    "Without Balance Errors": [
        "balance_error_orig",
        "balance_error_dest"
    ],
    "Without Balance Features": balance_features
}

results = []

for experiment, dropped_features in experiments.items():

    print("\nEXPERIMENT:", experiment)

    selected_features = [
        col for col in X_train.columns
        if col not in dropped_features
    ]

    model = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )

    model.fit(
        X_train[selected_features],
        y_train
    )

    predictions = model.predict(
        X_test[selected_features]
    )

    probabilities = model.predict_proba(
        X_test[selected_features]
    )[:, 1]

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    print("FEATURES:", len(selected_features))
    print("CONFUSION MATRIX:")
    print(matrix)

    print("ACCURACY:", accuracy_score(y_test, predictions))
    print("FRAUD PRECISION:", precision_score(y_test, predictions, zero_division=0))
    print("FRAUD RECALL:", recall_score(y_test, predictions, zero_division=0))
    print("FRAUD F1:", f1_score(y_test, predictions, zero_division=0))
    print("ROC-AUC:", roc_auc_score(y_test, probabilities))
    print("PR-AUC:", average_precision_score(y_test, probabilities))

    results.append({
        "Experiment": experiment,
        "Features": len(selected_features),
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1": f1_score(y_test, predictions, zero_division=0),
        "ROC_AUC": roc_auc_score(y_test, probabilities),
        "PR_AUC": average_precision_score(y_test, probabilities)
    })

    if experiment == "All Features":
        joblib.dump(
            model,
            MODEL_DIR / "fraudguard_ablation_full.pkl"
        )

results_df = pd.DataFrame(results)

results_df.to_csv(
    REPORT_DIR / "feature_ablation_results.csv",
    index=False
)

print("\nFINAL EXPERIMENT COMPARISON:")
print(results_df.to_string(index=False))

print("\nRESULTS SAVED:")
print(REPORT_DIR / "feature_ablation_results.csv")
