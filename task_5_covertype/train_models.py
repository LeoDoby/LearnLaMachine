from time import perf_counter

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

from prepare_data import load_and_split_data


def evaluate_model(name, model, X_train, y_train, X_val, y_val):
    print(f"\nTraining {name}...", flush=True)

    start = perf_counter()
    model.fit(X_train, y_train)
    training_time = perf_counter() - start

    start = perf_counter()
    predictions = model.predict(X_val)
    inference_time = perf_counter() - start

    accuracy = accuracy_score(y_val, predictions)
    macro_f1 = f1_score(y_val, predictions, average="macro")

    print(f"Validation accuracy: {accuracy:.4f}")
    print(f"Validation macro F1: {macro_f1:.4f}")
    print(f"Training time: {training_time:.2f} seconds")
    print(f"Inference time: {inference_time:.2f} seconds")
    print("\nPer-class validation results:")
    print(classification_report(
        y_val,
        predictions,
        digits=3,
        zero_division=0,
    ))


def main():
    print("Loading Covertype dataset...", flush=True)

    X_train, X_val, _, y_train, y_val, _ = load_and_split_data()

    models = [
        (
            "Dummy Classifier",
            DummyClassifier(strategy="most_frequent"),
        ),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=30,
                max_depth=18,
                n_jobs=2,
                random_state=42,
            ),
        ),
    ]

    for name, model in models:
        evaluate_model(name, model, X_train, y_train, X_val, y_val)


if __name__ == "__main__":
    main()
