from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import fetch_openml
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

try:
    from umap import UMAP
except ImportError as exc:
    raise SystemExit(
        "UMAP is optional. Install it with: py -m pip install umap-learn"
    ) from exc


RANDOM_STATE = 42
SAMPLE_SIZE = 10_000
N_CLUSTERS = 10


def main():
    print("Loading Fashion-MNIST dataset...", flush=True)
    dataset = fetch_openml(data_id=40996, as_frame=False)

    rng = np.random.default_rng(RANDOM_STATE)
    indices = rng.choice(dataset.data.shape[0], size=SAMPLE_SIZE, replace=False)
    X = dataset.data[indices].astype(np.float32) / 255.0

    reducer = UMAP(
        n_components=2,
        n_neighbors=30,
        min_dist=0.1,
        metric="euclidean",
        random_state=RANDOM_STATE,
    )

    print("Fitting UMAP without labels...", flush=True)
    start = perf_counter()
    embedding = reducer.fit_transform(X)
    umap_time = perf_counter() - start

    model = KMeans(
        n_clusters=N_CLUSTERS,
        n_init=3,
        max_iter=100,
        random_state=RANDOM_STATE,
    )
    print("Clustering the two-dimensional UMAP embedding...", flush=True)
    start = perf_counter()
    clusters = model.fit_predict(embedding)
    kmeans_time = perf_counter() - start

    true_labels = dataset.target[indices].astype(int)
    nmi = normalized_mutual_info_score(true_labels, clusters)
    ari = adjusted_rand_score(true_labels, clusters)

    print(f"Samples: {len(X)}; input dimensions: {X.shape[1]}")
    print(f"UMAP dimensions: {embedding.shape[1]}")
    print("Clusters: 10; metric: Euclidean")
    print(f"UMAP time: {umap_time:.2f} seconds")
    print(f"K-Means time: {kmeans_time:.2f} seconds")
    print(f"Total processing time: {umap_time + kmeans_time:.2f} seconds")
    print(f"NMI (same fitted subset): {nmi:.4f}")
    print(f"ARI (same fitted subset): {ari:.4f}")
    print("Cluster sizes:", np.bincount(clusters, minlength=N_CLUSTERS))

    output_dir = Path(__file__).parent / "figures"
    output_dir.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 7))
    scatter = ax.scatter(
        embedding[:, 0],
        embedding[:, 1],
        c=clusters,
        cmap="tab10",
        vmin=-0.5,
        vmax=N_CLUSTERS - 0.5,
        s=5,
        alpha=0.7,
        rasterized=True,
    )
    fig.colorbar(scatter, ax=ax, ticks=range(N_CLUSTERS), label="K-Means cluster")
    ax.set_title("Fashion-MNIST - UMAP + K-Means (No Training Labels)")
    ax.set_xlabel("UMAP dimension 1")
    ax.set_ylabel("UMAP dimension 2")
    fig.tight_layout()
    output_path = output_dir / "umap_clusters.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Cluster visualization saved to: {output_path}")
    print("Note: 2D UMAP is exploratory and may distort distances/densities.")


if __name__ == "__main__":
    main()
