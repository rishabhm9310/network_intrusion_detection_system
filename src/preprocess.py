"""
Preprocessing pipeline for the UNSW-NB15 Network Intrusion Detection dataset.
Loads raw data, cleans it, encodes categoricals, scales numerics, and
produces train/test splits ready for model training.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os

RAW_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "raw_UNSW_NB15.csv")
ARTIFACT_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(ARTIFACT_DIR, exist_ok=True)


def load_and_clean(path=RAW_PATH):
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]

    # Drop identifier column - not predictive, would leak row order
    if "id" in df.columns:
        df = df.drop(columns=["id"])

    # Normalize categorical text
    for col in ["proto", "service", "state"]:
        df[col] = df[col].astype(str).str.strip().str.lower()
        df[col] = df[col].replace("-", "none")

    # attack_cat has some stray whitespace inconsistencies in the raw file
    df["attack_cat"] = df["attack_cat"].astype(str).str.strip()
    df["attack_cat"] = df["attack_cat"].replace(
        {"Backdoors": "Backdoor"}
    )  # known naming inconsistency in UNSW-NB15

    return df


def build_features(df):
    """One-hot encode low-cardinality categoricals, label-encode target."""
    cat_cols = ["proto", "service", "state"]

    # proto has 100+ rare values - collapse long tail into 'other' to avoid
    # an explosion of near-useless one-hot columns
    top_protos = df["proto"].value_counts().nlargest(10).index
    df["proto"] = df["proto"].where(df["proto"].isin(top_protos), "other")

    df_encoded = pd.get_dummies(df, columns=cat_cols, prefix=cat_cols)

    target_encoder = LabelEncoder()
    y = target_encoder.fit_transform(df_encoded["attack_cat"])

    X = df_encoded.drop(columns=["attack_cat", "label"])
    feature_names = X.columns.tolist()

    return X, y, target_encoder, feature_names


def run_pipeline(test_size=0.25, random_state=42):
    df = load_and_clean()
    X, y, target_encoder, feature_names = build_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Persist artifacts needed later by the CLI / Streamlit app
    joblib.dump(scaler, os.path.join(ARTIFACT_DIR, "scaler.pkl"))
    joblib.dump(target_encoder, os.path.join(ARTIFACT_DIR, "target_encoder.pkl"))
    joblib.dump(feature_names, os.path.join(ARTIFACT_DIR, "feature_names.pkl"))

    return X_train_scaled, X_test_scaled, y_train, y_test, target_encoder, feature_names


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, target_encoder, feature_names = run_pipeline()
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    print(f"Classes ({len(target_encoder.classes_)}): {list(target_encoder.classes_)}")
    print(f"Feature count: {len(feature_names)}")
