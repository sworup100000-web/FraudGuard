
from pathlib import Path
import pandas as pd
import joblib

from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "dataset" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load the existing time-based training and testing data
train_data = pd.read_csv(DATA_DIR / "train_data.csv")
test_data = pd.read_csv(DATA_DIR / "test_data.csv")

X_train = train_data.drop(columns=["isFraud"])
y_train = train_data["isFraud"]

X_test = test_data.drop(columns=["isFraud"])
y_test = test_data["isFraud"]

# Load the existing Random Forest model
rf_path = MODEL_DIR / "fraudguard_random_forest.pkl"

if not rf_path.exists():
    raise FileNotFoundError(
        "Existing Random Forest model not found. "
        "Run src/04_model_training.py first."
    )

random_forest = joblib.load(rf_path)

# Define two additional models
decision_tree = DecisionTreeClassifier(
    max_depth=10,
    min_samples_leaf=10,
    class_weight="balanced",
    random_state=42
)

logistic_regression = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42
)

models = {
    "Random Forest": random_forest,
    "Decision Tree": decision_tree,
    "Logistic Regression": logistic_regression
}

results = []
confusion_results = []

print("FRAUDGUARD MODEL COMPARISON")
print("=" * 55)

for name, model in models.items():

    print(f"\nEvaluating {name}...")

    # Train only the two new models
    if name != "Random Forest":
        model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    roc_auc = roc_auc_score(y_test, probabilities)
    pr_auc = average_precision_score(y_test, probabilities)

    matrix = confusion_matrix(y_test, predictions)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc,
        "PR-AUC": pr_auc
    })

    tn, fp, fn, tp = matrix.ravel()

    confusion_results.append({
        "Model": name,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    })

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(matrix)

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    print(f"PR-AUC:    {pr_auc:.4f}")

    if name != "Random Forest":
        model_path = MODEL_DIR / (
            name.lower().replace(" ", "_") + ".pkl"
        )
        joblib.dump(model, model_path)
        print("Model saved:", model_path)

# Save comparison reports
comparison_df = pd.DataFrame(results)
confusion_df = pd.DataFrame(confusion_results)

comparison_path = REPORT_DIR / "model_comparison.csv"
confusion_path = REPORT_DIR / "model_confusion_matrices.csv"

comparison_df.to_csv(comparison_path, index=False)
confusion_df.to_csv(confusion_path, index=False)

print("\n" + "=" * 55)
print("FINAL MODEL COMPARISON")
print("=" * 55)

print(comparison_df.to_string(index=False))

print("\nComparison report saved:", comparison_path)
print("Confusion matrices saved:", confusion_path)

print("\nMODEL COMPARISON COMPLETED")
