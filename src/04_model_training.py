
from pathlib import Path
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "dataset" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

train_data = pd.read_csv(DATA_DIR / "train_data.csv")
test_data = pd.read_csv(DATA_DIR / "test_data.csv")

X_train = train_data.drop(columns=["isFraud"])
y_train = train_data["isFraud"]

X_test = test_data.drop(columns=["isFraud"])
y_test = test_data["isFraud"]

model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

print("TRAINING RANDOM FOREST MODEL...")

model.fit(X_train, y_train)

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, predictions, zero_division=0))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, predictions))

print("\nROC-AUC:", roc_auc_score(y_test, probabilities))
print("PR-AUC:", average_precision_score(y_test, probabilities))

model_path = MODEL_DIR / "fraudguard_random_forest.pkl"
joblib.dump(model, model_path)

importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model.feature_importances_
}).sort_values(by="Importance", ascending=False)

importance.to_csv(REPORT_DIR / "feature_importance.csv", index=False)

print("\nMODEL SAVED AT:", model_path)
print("FEATURE IMPORTANCE SAVED")
print("\nMODEL TRAINING COMPLETED")
