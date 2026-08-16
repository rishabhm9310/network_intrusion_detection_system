"""
Trains and compares multiple classifiers for multi-class network intrusion
detection on UNSW-NB15, then saves the best-performing model.
"""
import os
import time
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix
)
from xgboost import XGBClassifier

from preprocess import run_pipeline

ARTIFACT_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
REPORT_DIR = os.path.join(os.path.dirname(__file__), "..", "reports")
os.makedirs(REPORT_DIR, exist_ok=True)


def get_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, n_jobs=-1),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, random_state=42, n_jobs=-1
        ),
        "Linear SVM (SGD)": SGDClassifier(
            loss="hinge", max_iter=1000, random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=7, learning_rate=0.15,
            random_state=42, n_jobs=-1, eval_metric="mlogloss"
        ),
    }


def evaluate_model(name, model, X_train, X_test, y_train, y_test, class_names):
    start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start

    y_pred = model.predict(X_test)

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_macro": f1_score(y_test, y_pred, average="macro"),
        "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "train_time_sec": round(train_time, 2),
    }

    report = classification_report(
        y_test, y_pred, target_names=class_names, zero_division=0, output_dict=True
    )
    cm = confusion_matrix(y_test, y_pred).tolist()

    return model, metrics, report, cm


def main():
    print("Loading and preprocessing data...")
    X_train, X_test, y_train, y_test, target_encoder, feature_names = run_pipeline()
    class_names = list(target_encoder.classes_)

    results = []
    trained_models = {}
    reports = {}

    for name, model in get_models().items():
        print(f"\nTraining {name}...")
        trained_model, metrics, report, cm = evaluate_model(
            name, model, X_train, X_test, y_train, y_test, class_names
        )
        print(f"  Accuracy: {metrics['accuracy']:.4f} | F1-macro: {metrics['f1_macro']:.4f} "
              f"| Time: {metrics['train_time_sec']}s")
        results.append(metrics)
        trained_models[name] = trained_model
        reports[name] = {"classification_report": report, "confusion_matrix": cm}

    results_df = pd.DataFrame(results).sort_values("f1_macro", ascending=False)
    results_df.to_csv(os.path.join(REPORT_DIR, "model_comparison.csv"), index=False)

    with open(os.path.join(REPORT_DIR, "detailed_reports.json"), "w") as f:
        json.dump(reports, f, indent=2)

    print("\n" + "=" * 60)
    print("MODEL COMPARISON (sorted by F1-macro)")
    print("=" * 60)
    print(results_df.to_string(index=False))

    # Best model by macro F1 - the right metric here since classes are
    # imbalanced (Worms has 130 rows, Normal has 56000)
    best_name = results_df.iloc[0]["model"]
    best_model = trained_models[best_name]
    print(f"\nBest model: {best_name}")

    joblib.dump(best_model, os.path.join(ARTIFACT_DIR, "best_model.pkl"))
    with open(os.path.join(ARTIFACT_DIR, "best_model_name.txt"), "w") as f:
        f.write(best_name)

    # Save all models too, in case comparison needs to be revisited
    for name, model in trained_models.items():
        safe_name = name.lower().replace(" ", "_")
        joblib.dump(model, os.path.join(ARTIFACT_DIR, f"{safe_name}.pkl"))

    print(f"\nAll artifacts saved to {ARTIFACT_DIR}")
    print(f"Reports saved to {REPORT_DIR}")


if __name__ == "__main__":
    main()
