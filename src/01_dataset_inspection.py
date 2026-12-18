
from pathlib import Path
from collections import Counter
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_FILE = PROJECT_ROOT / "dataset" / "raw" / "PS_20174392719_1491204439457_log.csv"
OUTPUT_DIR = PROJECT_ROOT / "dataset" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "fraudguard_sample.csv"

CHUNK_SIZE = 500_000
SAMPLE_FRACTION = 0.10

if not RAW_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {RAW_FILE}")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

total_rows = 0
fraud_count = 0
transaction_types = Counter()
missing_values = Counter()
samples = []

for chunk in pd.read_csv(RAW_FILE, chunksize=CHUNK_SIZE):
    total_rows += len(chunk)
    fraud_count += int(chunk["isFraud"].sum())

    transaction_types.update(chunk["type"].value_counts().to_dict())
    missing_values.update(chunk.isnull().sum().to_dict())

    samples.append(
        chunk.sample(
            frac=SAMPLE_FRACTION,
            random_state=42
        )
    )

sample_data = pd.concat(samples, ignore_index=True)
sample_data.to_csv(OUTPUT_FILE, index=False)

normal_count = total_rows - fraud_count

print("DATASET INSPECTION COMPLETED")
print("TOTAL ROWS:", total_rows)
print("SAMPLED ROWS:", len(sample_data))
print("FRAUD TRANSACTIONS:", fraud_count)
print("NORMAL TRANSACTIONS:", normal_count)
print("ORIGINAL FRAUD PERCENTAGE:", round(fraud_count / total_rows * 100, 4))

print("\nSAMPLE FRAUD DISTRIBUTION:")
print(sample_data["isFraud"].value_counts())

print("\nSAMPLE FRAUD PERCENTAGE:")
print(round(sample_data["isFraud"].mean() * 100, 4))

print("\nTRANSACTION TYPES:")
print(dict(transaction_types))

print("\nMISSING VALUES:")
print(dict(missing_values))

print("\nSAMPLE SAVED AT:", OUTPUT_FILE)
