"""
Model training and evaluation for 9 datasets (Count/TF-IDF/Word2Vec x 3 corpora).

Instructions:
1) Run data_preprocessing.py first (it creates outputs/datasets_meta.json).
2) Run: python train_models.py

This script trains a simple perceptron-style neural network (dense MLP)
for each dataset, evaluates on a >=15% test split, and saves:
- classification reports
- confusion matrices
- total accuracy (macro precision)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import sparse
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.neural_network import MLPClassifier


# -----------------------------
# CONFIGURATION SECTION
# -----------------------------

OUTPUT_DIR = Path("outputs")
DATASETS_META = OUTPUT_DIR / "datasets_meta.json"
REPORTS_DIR = OUTPUT_DIR / "reports"
CONFUSION_DIR = OUTPUT_DIR / "confusion_matrices"

TEST_SIZE = 0.2  # must be >= 0.15 according to assignment
RANDOM_SEED = 42
EPOCHS = 8
BATCH_SIZE = 64


def ensure_dirs() -> None:
    REPORTS_DIR.mkdir(exist_ok=True)
    CONFUSION_DIR.mkdir(exist_ok=True)


def load_dataset(meta: Dict) -> Tuple[np.ndarray, np.ndarray]:
    """Load dataset based on metadata entry."""
    data_path = Path(meta["data_path"])
    labels_path = Path(meta["labels_path"])

    if meta["format"] == "sparse_npz":
        X = sparse.load_npz(data_path)
    else:
        X = np.load(data_path)

    y = np.load(labels_path)
    return X, y


def build_model() -> MLPClassifier:
    """
    Simple perceptron-style network using scikit-learn MLPClassifier.
    This avoids TensorFlow installation issues and still satisfies ANN requirements.
    """
    return MLPClassifier(
        hidden_layer_sizes=(128,),
        activation="relu",
        solver="adam",
        batch_size=BATCH_SIZE,
        max_iter=EPOCHS,
        random_state=RANDOM_SEED,
    )


def macro_precision_from_report(report: Dict) -> float:
    """
    Total Accuracy (macro precision) calculated as average precision across classes.
    """
    class_precisions = []
    for key, value in report.items():
        if key.isdigit():
            class_precisions.append(value["precision"])
    if not class_precisions:
        return 0.0
    return float(np.mean(class_precisions))


def plot_confusion(cm: np.ndarray, labels: np.ndarray, title: str, filename: str) -> None:
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(CONFUSION_DIR / filename)
    plt.close()


def train_and_evaluate(name: str, X, y: np.ndarray) -> None:
    # Encode labels to integers for the classifier.
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    # Train/test split with stratification.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y_encoded
    )

    # Build and train model; MLPClassifier supports sparse and dense inputs.
    model = build_model()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Classification report.
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    total_accuracy = macro_precision_from_report(report)

    # Save report as json.
    report_path = REPORTS_DIR / f"{name}_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=True, indent=2)

    # Save total accuracy in a separate summary file.
    summary_path = REPORTS_DIR / "total_accuracy.txt"
    with summary_path.open("a", encoding="utf-8") as f:
        f.write(f"{name}: {total_accuracy:.4f}\n")

    # Confusion matrix plot.
    cm = confusion_matrix(y_test, y_pred)
    plot_confusion(cm, encoder.classes_, f"Confusion Matrix: {name}", f"{name}_cm.png")


def main() -> None:
    ensure_dirs()

    if not DATASETS_META.exists():
        raise FileNotFoundError(
            "datasets_meta.json not found. Run data_preprocessing.py first."
        )

    with DATASETS_META.open("r", encoding="utf-8") as f:
        datasets_meta = json.load(f)

    for meta in datasets_meta:
        name = meta["name"]
        X, y = load_dataset(meta)
        train_and_evaluate(name, X, y)

    print("Done. Reports and confusion matrices saved in outputs/.")


if __name__ == "__main__":
    main()

