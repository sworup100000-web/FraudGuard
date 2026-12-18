
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORT_FILE = PROJECT_ROOT / "reports" / "feature_importance.csv"
OUTPUT_DIR = PROJECT_ROOT / "visualizations"

data = pd.read_csv(REPORT_FILE)

data = data.sort_values(
    by="Importance",
    ascending=True
)

plt.figure(figsize=(10, 7))

plt.barh(
    data["Feature"],
    data["Importance"]
)

plt.xlabel("Importance")
plt.ylabel("Features")
plt.title("FraudGuard - Feature Importance")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "feature_importance.png",
    dpi=300
)

plt.close()

print("FEATURE IMPORTANCE VISUALIZATION COMPLETED")
print("Saved:", OUTPUT_DIR / "feature_importance.png")
