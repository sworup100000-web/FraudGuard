
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

MODEL_FILES = {
    "Random Forest": "fraudguard_random_forest.pkl",
    "Decision Tree": "decision_tree.pkl",
    "Logistic Regression": "logistic_regression.pkl",
}

SCALER_FILE = MODEL_DIR / "fraudguard_scaler.pkl"

FEATURE_COLUMNS = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "balance_error_orig",
    "balance_error_dest",
    "type_CASH_IN",
    "type_CASH_OUT",
    "type_DEBIT",
    "type_PAYMENT",
    "type_TRANSFER",
]

NUMERICAL_COLUMNS = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "balance_error_orig",
    "balance_error_dest",
]

TRANSACTION_TYPES = [
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER",
]

REQUIRED_COLUMNS = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]

NUMERIC_COLUMNS = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]


@lru_cache(maxsize=3)
def load_model(model_name):
    if model_name not in MODEL_FILES:
        raise ValueError(f"Unknown model: {model_name}")

    model_path = MODEL_DIR / MODEL_FILES[model_name]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    model = joblib.load(model_path)

    expected = list(getattr(model, "feature_names_in_", []))

    if expected and expected != FEATURE_COLUMNS:
        raise ValueError(
            f"{model_name} expects a different feature order. "
            f"Expected: {expected}"
        )

    feature_count = getattr(
        model,
        "n_features_in_",
        len(FEATURE_COLUMNS)
    )

    if feature_count != len(FEATURE_COLUMNS):
        raise ValueError(
            f"{model_name} expects {feature_count} features; "
            f"the app supplies {len(FEATURE_COLUMNS)}."
        )

    return model


@lru_cache(maxsize=1)
def load_scaler():
    if not SCALER_FILE.exists():
        raise FileNotFoundError(
            f"Scaler file not found: {SCALER_FILE}. "
            "Run src/03_data_preprocessing.py first."
        )

    scaler = joblib.load(SCALER_FILE)

    if hasattr(scaler, "feature_names_in_"):
        expected = list(scaler.feature_names_in_)

        if expected != NUMERICAL_COLUMNS:
            raise ValueError(
                "Scaler feature order does not match "
                "the application's numerical features."
            )

    if getattr(scaler, "n_features_in_", None) != len(
        NUMERICAL_COLUMNS
    ):
        raise ValueError(
            "Scaler expects an unexpected number of features."
        )

    return scaler


def scale_features(features):
    scaled = features.copy()

    scaler = load_scaler()

    scaled[NUMERICAL_COLUMNS] = scaler.transform(
        scaled[NUMERICAL_COLUMNS].astype(float)
    )

    return scaled[FEATURE_COLUMNS]


def validate_transaction_type(transaction_type):
    transaction_type = str(transaction_type).strip().upper()

    if transaction_type not in TRANSACTION_TYPES:
        raise ValueError(
            f"Unsupported transaction type: {transaction_type}"
        )

    return transaction_type


def prepare_transaction(
    step,
    amount,
    oldbalanceOrg,
    newbalanceOrig,
    oldbalanceDest,
    newbalanceDest,
    transaction_type,
):
    numeric_values = {
        "step": step,
        "amount": amount,
        "oldbalanceOrg": oldbalanceOrg,
        "newbalanceOrig": newbalanceOrig,
        "oldbalanceDest": oldbalanceDest,
        "newbalanceDest": newbalanceDest,
    }

    validated_values = {}

    for field, value in numeric_values.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(
                f"{field} must be a valid number."
            )

        if not np.isfinite(number) or number < 0:
            raise ValueError(
                f"{field} must be a valid non-negative number."
            )

        validated_values[field] = number

    transaction_type = validate_transaction_type(
        transaction_type
    )

    row = {
        "step": validated_values["step"],
        "amount": validated_values["amount"],
        "oldbalanceOrg": validated_values["oldbalanceOrg"],
        "newbalanceOrig": validated_values["newbalanceOrig"],
        "oldbalanceDest": validated_values["oldbalanceDest"],
        "newbalanceDest": validated_values["newbalanceDest"],
        "balance_error_orig": (
            validated_values["oldbalanceOrg"]
            - validated_values["amount"]
            - validated_values["newbalanceOrig"]
        ),
        "balance_error_dest": (
            validated_values["oldbalanceDest"]
            + validated_values["amount"]
            - validated_values["newbalanceDest"]
        ),
    }

    for kind in TRANSACTION_TYPES:
        row[f"type_{kind}"] = int(
            transaction_type == kind
        )

    features = pd.DataFrame(
        [row],
        columns=FEATURE_COLUMNS
    )

    return scale_features(features)


def prepare_transactions(data):
    if not isinstance(data, pd.DataFrame):
        raise ValueError(
            "Input must be a pandas DataFrame."
        )

    if data.empty:
        raise ValueError(
            "The uploaded CSV contains no transactions."
        )

    df = data.copy()

    normalized_columns = [
        str(column).strip()
        for column in df.columns
    ]

    if len(normalized_columns) != len(set(normalized_columns)):
        raise ValueError(
            "Duplicate column names found after removing whitespace."
        )

    df.columns = normalized_columns

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing_columns)
        )

    df["type"] = (
        df["type"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    invalid_types = sorted(
        set(df["type"]) - set(TRANSACTION_TYPES)
    )

    if invalid_types:
        raise ValueError(
            "Invalid transaction types: "
            + ", ".join(invalid_types)
        )

    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        if df[column].isna().any():
            raise ValueError(
                f"Column '{column}' contains missing or invalid values."
            )

        if not np.isfinite(df[column]).all():
            raise ValueError(
                f"Column '{column}' contains infinite values."
            )

        if (df[column] < 0).any():
            raise ValueError(
                f"Column '{column}' contains negative values."
            )

    features = df[NUMERIC_COLUMNS].copy()

    features["balance_error_orig"] = (
        df["oldbalanceOrg"]
        - df["amount"]
        - df["newbalanceOrig"]
    )

    features["balance_error_dest"] = (
        df["oldbalanceDest"]
        + df["amount"]
        - df["newbalanceDest"]
    )

    for kind in TRANSACTION_TYPES:
        features[f"type_{kind}"] = (
            df["type"] == kind
        ).astype(int)

    features = features[FEATURE_COLUMNS]

    features = scale_features(features)

    return df, features


def get_risk_level(probability):
    if probability >= 0.7:
        return "High"
    elif probability >= 0.3:
        return "Medium"

    return "Low"


def predict_transaction(
    model_name,
    step,
    amount,
    oldbalanceOrg,
    newbalanceOrig,
    oldbalanceDest,
    newbalanceDest,
    transaction_type,
):
    model = load_model(model_name)

    features = prepare_transaction(
        step=step,
        amount=amount,
        oldbalanceOrg=oldbalanceOrg,
        newbalanceOrig=newbalanceOrig,
        oldbalanceDest=oldbalanceDest,
        newbalanceDest=newbalanceDest,
        transaction_type=transaction_type,
    )

    prediction = int(model.predict(features)[0])

    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError(
            f"{model_name} does not contain a fraud class (1)."
        )

    probabilities = model.predict_proba(features)[0]

    fraud_index = classes.index(1)

    fraud_probability = float(
        probabilities[fraud_index]
    )

    return {
        "prediction": prediction,
        "fraud_probability": fraud_probability,
        "model": model_name,
        "risk_level": get_risk_level(fraud_probability),
    }


def predict_transactions(model_name, data):
    model = load_model(model_name)

    original_data, features = prepare_transactions(data)

    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError(
            f"{model_name} does not contain a fraud class (1)."
        )

    predictions = model.predict(features).astype(int)

    probabilities = model.predict_proba(features)

    fraud_index = classes.index(1)

    fraud_probabilities = probabilities[:, fraud_index]

    results = original_data.copy()

    results["predicted_isFraud"] = predictions

    results["fraud_probability"] = fraud_probabilities

    results["risk_level"] = [
        get_risk_level(probability)
        for probability in fraud_probabilities
    ]

    results["prediction_model"] = model_name

    return results
