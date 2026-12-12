from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA


RANDOM_STATE = 42
SAMPLE_SIZE = 10000
N_COMPONENTS = 50
N_CLUSTERS = 10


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

    print("\nApplying PCA...", flush=True)

    pca = PCA(
        n_components=N_COMPONENTS,
        svd_solver="randomized",
        random_state=RANDOM_STATE,
    )

    start = perf_counter()
    X_pca = pca.fit_transform(X)
    pca_time = perf_counter() - start

    explained_variance = pca.explained_variance_ratio_.sum()

    print(f"Original features: {X.shape[1]}")
    print(f"PCA components: {X_pca.shape[1]}")
    print(f"Explained variance: {explained_variance:.2%}")
    print(f"PCA time: {pca_time:.2f} seconds")

    model = KMeans(
        n_clusters=N_CLUSTERS,
        n_init=3,
        max_iter=100,
        random_state=RANDOM_STATE,
    )

    print("\nTraining K-Means with PCA...", flush=True)

    start = perf_counter()
    clusters = model.fit_predict(X_pca)
    training_time = perf_counter() - start

    print("\nClustering completed!")
    print(f"K-Means time: {training_time:.2f} seconds")
    print(f"Total time: {pca_time + training_time:.2f} seconds")
    print(f"Iterations: {model.n_iter_}")
    print(f"Inertia (PCA space): {model.inertia_:.2f}")

    print("\nCluster sizes:")
    counts = np.bincount(clusters, minlength=N_CLUSTERS)

    for i, count in enumerate(counts):
        print(f"Cluster {i}: {count} images")

    centers = pca.inverse_transform(model.cluster_centers_)

    fig, axes = plt.subplots(2, 5, figsize=(10, 5))

    for i, ax in enumerate(axes.flat):
        image = centers[i].reshape(28, 28)
        ax.imshow(np.clip(image, 0, 1), cmap="gray",
                  vmin=0, vmax=1)
        ax.set_title(f"Cluster {i}")
        ax.axis("off")

    fig.suptitle("Fashion-MNIST - PCA + K-Means Centers")
    fig.tight_layout()

    output_dir = Path(__file__).parent / "figures"
    output_dir.mkdir(exist_ok=True)

    fig.savefig(
        output_dir / "pca_cluster_centers.png",
        dpi=150,
    )
    plt.close(fig)

    print(f"\nFigure saved in: {output_dir}")


if __name__ == "__main__":
    main()
