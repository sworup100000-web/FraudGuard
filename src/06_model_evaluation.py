
from pathlib import Path
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "dataset" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "visualizations"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

test_data = pd.read_csv(DATA_DIR / "test_data.csv")

X_test = test_data.drop(columns=["isFraud"])
y_test = test_data["isFraud"]

model = joblib.load(
    MODEL_DIR / "fraudguard_ablation_full.pkl"
)

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

ConfusionMatrixDisplay.from_predictions(
    y_test,
    predictions,
    display_labels=["Normal", "Fraud"],
    cmap="Blues",
    values_format="d"
)

plt.title("FraudGuard - Confusion Matrix")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=300)
plt.close()

RocCurveDisplay.from_predictions(
    y_test,
    probabilities
)

plt.title("FraudGuard - ROC Curve")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "roc_curve.png", dpi=300)
plt.close()

PrecisionRecallDisplay.from_predictions(
    y_test,
    probabilities
)

plt.title("FraudGuard - Precision-Recall Curve")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "precision_recall_curve.png", dpi=300)
plt.close()

print("MODEL EVALUATION VISUALIZATIONS COMPLETED")
print("Saved in:", OUTPUT_DIR)
