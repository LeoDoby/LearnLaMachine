from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
)
from sklearn.metrics.cluster import contingency_matrix


RANDOM_STATE = 42
SAMPLE_SIZE = 10000
N_CLUSTERS = 10

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


def evaluate(name, X, y, filename, output_dir):
    print(f"\nEvaluating {name}...", flush=True)

    model = KMeans(
        n_clusters=N_CLUSTERS,
        n_init=3,
        max_iter=100,
        random_state=RANDOM_STATE,
    )

    clusters = model.fit_predict(X)

    nmi = normalized_mutual_info_score(y, clusters)
    ari = adjusted_rand_score(y, clusters)

    print(f"NMI: {nmi:.4f}")
    print(f"ARI: {ari:.4f}")

    counts = contingency_matrix(y, clusters)

    proportions = counts / counts.sum(axis=0, keepdims=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    heatmap = ax.imshow(
        proportions,
        cmap="Blues",
        vmin=0,
        vmax=1,
        aspect="auto",
    )

    ax.set_xticks(range(N_CLUSTERS))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_yticklabels(CLASS_NAMES)

    ax.set_xlabel("Cluster ID")
    ax.set_ylabel("True Clothing Category")
    ax.set_title(f"{name} - Cluster Composition")

    fig.colorbar(
        heatmap,
        ax=ax,
        label="Proportion within cluster",
    )

    fig.tight_layout()
    fig.savefig(output_dir / filename, dpi=150)
    plt.close(fig)


def main():
    print("Loading Fashion-MNIST dataset...", flush=True)

    dataset = fetch_openml(data_id=40996, as_frame=False)

    rng = np.random.default_rng(RANDOM_STATE)
    indices = rng.choice(
        dataset.data.shape[0],
        size=SAMPLE_SIZE,
        replace=False,
    )

    X = dataset.data[indices].astype(np.float32) / 255.0
    y = dataset.target[indices].astype(int)

    output_dir = Path(__file__).parent / "figures"
    output_dir.mkdir(exist_ok=True)

    evaluate(
        "K-Means Baseline",
        X,
        y,
        "baseline_cluster_composition.png",
        output_dir,
    )

    print("\nApplying PCA...", flush=True)

    pca = PCA(
        n_components=50,
        svd_solver="randomized",
        random_state=RANDOM_STATE,
    )

    X_pca = pca.fit_transform(X)

    evaluate(
        "K-Means with PCA",
        X_pca,
        y,
        "pca_cluster_composition.png",
        output_dir,
    )

    print(f"\nFigures saved in: {output_dir}")


if __name__ == "__main__":
    main()
