from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import fetch_openml


RANDOM_STATE = 42
SAMPLE_SIZE = 10000
N_CLUSTERS = 10


def main():
    print("Loading Fashion-MNIST dataset...", flush=True)

    dataset = fetch_openml(
        data_id=40996,
        as_frame=False,
    )

    rng = np.random.default_rng(RANDOM_STATE)
    indices = rng.choice(
        dataset.data.shape[0],
        size=SAMPLE_SIZE,
        replace=False,
    )

    X = dataset.data[indices].astype(np.float32) / 255.0

    print(f"Samples used: {len(X)}")
    print(f"Features: {X.shape[1]}")
    print(f"Number of clusters: {N_CLUSTERS}")

    model = KMeans(
        n_clusters=N_CLUSTERS,
        n_init=3,
        max_iter=100,
        random_state=RANDOM_STATE,
    )

    print("\nTraining K-Means...", flush=True)

    start = perf_counter()
    clusters = model.fit_predict(X)
    training_time = perf_counter() - start

    print("\nClustering completed!")
    print(f"Training time: {training_time:.2f} seconds")
    print(f"Iterations: {model.n_iter_}")
    print(f"Inertia: {model.inertia_:.2f}")

    cluster_sizes = np.bincount(
        clusters,
        minlength=N_CLUSTERS,
    )

    print("\nCluster sizes:")
    for i, count in enumerate(cluster_sizes):
        print(f"Cluster {i}: {count} images")

    output_dir = Path(__file__).parent / "figures"
    output_dir.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(range(N_CLUSTERS), cluster_sizes)
    ax.set_title("Fashion-MNIST - K-Means Cluster Sizes")
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Number of Images")
    ax.set_xticks(range(N_CLUSTERS))

    fig.tight_layout()
    fig.savefig(output_dir / "cluster_sizes.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 5, figsize=(10, 5))

    for i, ax in enumerate(axes.flat):
        center_image = model.cluster_centers_[i].reshape(28, 28)

        ax.imshow(center_image, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"Cluster {i}")
        ax.axis("off")

    fig.suptitle("Fashion-MNIST - K-Means Cluster Centers")
    fig.tight_layout()

    fig.savefig(output_dir / "cluster_centers.png", dpi=150)
    plt.close(fig)

    print(f"\nFigures saved in: {output_dir}")


if __name__ == "__main__":
    main()
