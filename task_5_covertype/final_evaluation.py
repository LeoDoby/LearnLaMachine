from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay,
    f1_score,
)

from prepare_data import load_and_split_data


def main():
    print("Loading Covertype dataset...", flush=True)

    X_train, X_val, X_test, y_train, y_val, y_test = (
        load_and_split_data()
    )

    X_final = pd.concat([X_train, X_val])
    y_final = pd.concat([y_train, y_val])

    model = RandomForestClassifier(
        n_estimators=30,
        max_depth=18,
        n_jobs=2,
        random_state=42,
    )

    print("Training final Random Forest...", flush=True)

    start = perf_counter()
    model.fit(X_final, y_final)
    training_time = perf_counter() - start

    start = perf_counter()
    predictions = model.predict(X_test)
    inference_time = perf_counter() - start

    print("\nFinal Test Results:")
    print(f"Test accuracy: {accuracy_score(y_test, predictions):.4f}")
    print(f"Test macro F1: {f1_score(y_test, predictions, average='macro'):.4f}")
    print(f"Training time: {training_time:.2f} seconds")
    print(f"Inference time: {inference_time:.2f} seconds")

    print("\nPer-class Test Results:")
    print(classification_report(y_test, predictions, digits=3))

    classes = sorted(y_test.unique())
    display = ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        labels=classes,
        normalize="true",
        cmap="Blues",
        values_format=".2f",
    )
    display.ax_.set_title("Random Forest - Test Confusion Matrix (Row Normalized)")
    display.figure_.set_size_inches(8, 7)
    display.figure_.tight_layout()

    output_dir = Path(__file__).parent / "figures"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "random_forest_test_confusion_matrix.png"
    display.figure_.savefig(output_path, dpi=150)
    plt.close(display.figure_)
    print(f"\nTest confusion matrix saved to: {output_path}")


if __name__ == "__main__":
    main()
