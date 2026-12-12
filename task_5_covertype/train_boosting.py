from sklearn.ensemble import HistGradientBoostingClassifier

from prepare_data import load_and_split_data
from train_models import evaluate_model


def main():
    print("Loading Covertype dataset...", flush=True)
    X_train, X_val, _, y_train, y_val, _ = load_and_split_data()

    model = HistGradientBoostingClassifier(
        learning_rate=0.1,
        max_iter=100,
        max_leaf_nodes=31,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,
        random_state=42,
    )

    evaluate_model(
        "Histogram Gradient Boosting",
        model,
        X_train,
        y_train,
        X_val,
        y_val,
    )
    print(f"Boosting iterations completed: {model.n_iter_}")
    print("Compare Validation Accuracy, Macro F1 and class-5 Recall")
    print("with the existing Random Forest and MLP experiments.")
    print("Do not use the held-out Test split for model selection.")


if __name__ == "__main__":
    main()
