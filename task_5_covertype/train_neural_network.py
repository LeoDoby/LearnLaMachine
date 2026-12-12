import argparse

from sklearn.compose import ColumnTransformer
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from prepare_data import load_and_split_data
from train_models import evaluate_model


def main():
    parser = argparse.ArgumentParser(
        description="Train a neural network on Covertype."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="Maximum number of training epochs (default: 30).",
    )
    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs must be a positive integer")

    print("Loading Covertype dataset...", flush=True)

    X_train, X_val, _, y_train, y_val, _ = load_and_split_data()

    preprocessing = ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                X_train.columns[:10].tolist(),
            ),
        ],
        remainder="passthrough",
    )

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", MLPClassifier(
            hidden_layer_sizes=(64,),
            max_iter=args.epochs,
            batch_size=256,
            early_stopping=True,
            n_iter_no_change=5,
            random_state=42,
            verbose=True,
        )),
    ])

    print(f"\nMaximum training epochs: {args.epochs}")

    evaluate_model(
        f"Neural Network (MLP, max {args.epochs} epochs)",
        model,
        X_train,
        y_train,
        X_val,
        y_val,
    )


if __name__ == "__main__":
    main()
