from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_covtype


def main():
    print("Loading Covertype dataset...", flush=True)
    df = fetch_covtype(as_frame=True).frame
    print("Dataset loaded successfully!")

    print("\nDataset shape:", df.shape)
    print("Missing values:", df.isna().sum().sum())

    class_counts = df["Cover_Type"].value_counts().sort_index()
    class_percentages = class_counts / len(df) * 100

    print("\nClass distribution:")
    print(class_counts)
    print("\nClass percentages:")
    print(class_percentages.round(2))

    numeric_features = df.columns[:10]
    print("\nNumerical feature statistics:")
    print(df[numeric_features].describe().round(2))

    print("\nMedian elevation by cover type:")
    print(df.groupby("Cover_Type")["Elevation"].median())

    q1 = df["Slope"].quantile(0.25)
    q3 = df["Slope"].quantile(0.75)
    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outlier_count = (
        (df["Slope"] < lower_bound)
        | (df["Slope"] > upper_bound)
    ).sum()

    print(f"\nPotential slope outliers (IQR): {outlier_count}")

    output_dir = Path(__file__).parent / "figures"
    output_dir.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    class_counts.plot.bar(ax=ax)

    ax.set_title("Covertype - Class Distribution")
    ax.set_xlabel("Cover Type")
    ax.set_ylabel("Number of Samples")

    fig.tight_layout()
    fig.savefig(output_dir / "class_distribution.png", dpi=150)
    plt.close(fig)

    correlations = df[numeric_features].corr()

    upper_triangle = np.triu(np.ones(correlations.shape, dtype=bool), k=1)
    strongest_pairs = (
        correlations.where(upper_triangle)
        .stack()
        .sort_values(key=lambda values: values.abs(), ascending=False)
        .head(5)
    )

    print("\nFive strongest absolute Pearson correlations:")
    for (feature_a, feature_b), correlation in strongest_pairs.items():
        print(f"{feature_a} / {feature_b}: {correlation:+.3f}")
    print("Note: feature-feature correlations do not measure predictive")
    print("importance or correlation with the target label.")

    fig, ax = plt.subplots(figsize=(12, 8))
    image = ax.imshow(correlations, vmin=-1, vmax=1, cmap="coolwarm")

    ax.set_xticks(range(len(numeric_features)))
    ax.set_yticks(range(len(numeric_features)))
    ax.set_xticklabels(numeric_features, rotation=65, ha="right")
    ax.set_yticklabels(numeric_features)
    ax.set_title("Covertype - Feature Correlations")

    fig.colorbar(image, ax=ax, label="Pearson Correlation")
    fig.tight_layout()
    fig.savefig(output_dir / "correlation_matrix.png", dpi=150)
    plt.close(fig)

    print(f"\nFigures saved in: {output_dir}")


if __name__ == "__main__":
    main()
