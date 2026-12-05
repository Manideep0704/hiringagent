"""Reproducible Iris classification; run with `python train.py`."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_pipeline():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ])


def main():
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = pd.Series(iris.target, name="species")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    model = build_pipeline()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    labels = [0, 1, 2]
    matrix = confusion_matrix(y_test, predictions, labels=labels)
    accuracy = accuracy_score(y_test, predictions)
    output = Path(__file__).resolve().parent / "results"
    output.mkdir(exist_ok=True)
    metrics = {
        "dataset": "Iris", "random_state": 42,
        "train_samples": len(X_train), "test_samples": len(X_test),
        "missing_values": int(X.isna().sum().sum()),
        "accuracy": accuracy, "class_order": iris.target_names.tolist(),
        "confusion_matrix": matrix.tolist(),
        "classification_report": classification_report(
            y_test, predictions, labels=labels,
            target_names=iris.target_names, output_dict=True, zero_division=0
        ),
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame({
        "original_row": X_test.index,
        "actual": iris.target_names[y_test.to_numpy()],
        "predicted": iris.target_names[predictions],
    }).to_csv(output / "predictions.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 5))
    ConfusionMatrixDisplay(matrix, display_labels=iris.target_names).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d"
    )
    ax.set_title(f"Iris Logistic Regression | Test accuracy: {accuracy:.1%}")
    fig.tight_layout()
    fig.savefig(output / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")
    print(f"Missing values: {metrics['missing_values']}")
    print(f"Test accuracy: {accuracy:.4f} ({accuracy:.2%})")
    print("Confusion matrix (rows=actual, columns=predicted):")
    print(matrix)
    print(f"Artifacts saved to {output}")


if __name__ == "__main__":
    main()
