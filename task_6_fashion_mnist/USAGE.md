# Task 6 - Fashion-MNIST Clustering

## Objective

Explore unsupervised learning by clustering Fashion-MNIST clothing images without using their category labels during training.

The experiments compare three approaches:
- **K-Means baseline:** clustering using the original 784 pixel features.
- **K-Means + PCA:** clustering after reducing the images to 50 principal components.
- **UMAP + K-Means:** nonlinear reduction to 2 dimensions before clustering
  (an optional post-follow-up experiment).

The original labels are used only to explore the dataset and evaluate the resulting clusters, never to fit K-Means or PCA. Clustering does **not** have to recover the ten known clothing categories: a cluster may reflect silhouette, texture, or another data structure. The labels provide one external reference, not a mandatory optimization target.

## Requirements

- Python 3
- NumPy
- Matplotlib
- scikit-learn

From the **repository root**, install the project's dependencies:

```powershell
py -m pip install -r requirements.txt
```

Fashion-MNIST is downloaded automatically from OpenML on first use and cached locally. The first run requires an internet connection.

**Optional nonlinear UMAP experiment:**

```powershell
py -m pip install umap-learn
```

`umap-learn` is deliberately optional and is not required for Tasks 1, 2, 5 or the original Task 6 scripts.

## Dataset and Setup

Fashion-MNIST contains 70,000 grayscale images of clothing, each measuring 28 × 28 pixels (784 features), with 10 known categories.

For clustering experiments, the scripts use the same reproducible random subset of **10,000 images** (`random_state=42`). Pixel values are normalized from 0–255 to 0–1.

Both K-Means configurations use 10 clusters, 3 initializations (`n_init=3`), and at most 100 iterations. K-Means uses Euclidean distance (squared distances in its optimization objective). The PCA experiment uses 50 components and the randomized SVD solver.

## Running the Scripts

Run these commands **from the repository root** in the following order.

### 1. Explore the Dataset

```powershell
py task_6_fashion_mnist/explore_data.py
```

Prints basic dataset information and class counts. Saves a grid of sample images to `task_6_fashion_mnist/figures/sample_images.png`.

### 2. K-Means Baseline

```powershell
py task_6_fashion_mnist/cluster_baseline.py
```

Clusters 10,000 images using 784 normalized pixel features. Prints training time, iteration count, inertia, and cluster sizes. Saves:

- `figures/cluster_sizes.png`
- `figures/cluster_centers.png`

### 3. K-Means with PCA

```powershell
py task_6_fashion_mnist/cluster_pca.py
```

Reduces 784 features to 50 PCA components before clustering. Prints explained variance, PCA time, K-Means time, inertia in PCA space, and cluster sizes. Saves:

- `figures/pca_cluster_centers.png`

**Note:** Inertia measured in the original feature space and inertia measured in PCA space are not directly comparable.

### 4. Evaluate Clustering Quality

```powershell
py task_6_fashion_mnist/evaluate_clusters.py
```

Fits both configurations to the same 10,000-image subset. Computes **Normalized Mutual Information (NMI)** and **Adjusted Rand Index (ARI)** using true labels only *after* clustering. Saves cluster composition heatmaps:

- `figures/baseline_cluster_composition.png`
- `figures/pca_cluster_composition.png`

In the heatmaps, rows are true clothing categories and columns are clusters; each cell shows the proportion of that category **within the cluster**. Cluster IDs are arbitrary and do not correspond to class IDs.

### 5. Nonlinear UMAP Embedding + K-Means (Optional Follow-Up)

```powershell
py task_6_fashion_mnist/cluster_umap.py
```

Uses the **same 10,000-image random subset** as the previous experiments.
Fits UMAP (`n_components=2`, `n_neighbors=30`, `min_dist=0.1`, Euclidean metric)
**without labels**, then fits K-Means (`k=10`) on that 2D embedding.
Only after fitting does the script read labels to compute NMI and ARI.

It prints UMAP and K-Means times separately, NMI, ARI and cluster sizes, and
saves `figures/umap_clusters.png` colored by predicted cluster, not by truth.
This is an exploratory 2D representation, not a guarantee of preserved global
distances or cluster densities. In the recorded run, this method improved NMI
and ARI but required substantially more processing time than the alternatives.
The first UMAP run may include JIT compilation overhead, so timings from a
single run are only indicative.

Other nonlinear possibilities include t-SNE (mostly visualization), Isomap,
and nonlinear spectral methods. They have **not** been run here.

## Interpreting the Evaluation Scores

- **NMI (Normalized Mutual Information, 0 to 1):** measures shared information
  between the cluster assignment and an external partition (here the known
  clothing labels). A perfect match, up to renumbering clusters, gives 1.
  NMI is not adjusted for chance, so 0 is not a universal random baseline.
- **ARI (Adjusted Rand Index, up to 1):** compares whether pairs of samples
  are assigned together or separately in both partitions, adjusted for chance.
  Near 0 is chance-level agreement; negative scores are possible; 1 is perfect.
- Neither is **classification accuracy**. Cluster IDs are arbitrary, multiple
  categories may share a cluster, and a category can split across clusters.
- A lower NMI/ARI does not automatically make a clustering useless. It may
  discover a different, meaningful structure not aligned to the original labels.
- Our NMI/ARI are in-sample descriptive scores on the same 10,000 images
  used for clustering, **not** an estimate of out-of-sample generalization.

## Results Summary

| Metric | K-Means | K-Means + PCA | UMAP + K-Means |
|---|---:|---:|---:|
| Features used by K-Means | 784 | 50 | 2 |
| NMI | 0.5158 | 0.5091 | **0.6130** |
| ARI | 0.3748 | 0.3593 | **0.4611** |
| Processing time | 1.09 s | **0.49 s** | 70.91 s |

The PCA approach retained **86.30%** of the original data variance. All three
reported methods use the same 10,000-image subset. Measured processing time
includes dimension reduction (where applicable) and K-Means, but excludes
dataset loading and figure generation. UMAP's first run may include Numba JIT
compilation overhead. Timings are single local measurements, not controlled
benchmarks.

**Interpretation:** UMAP + K-Means achieved the highest NMI and ARI on the
fitted subset. PCA + K-Means was fastest in the measured runs. The baseline
remains a simple reference. For the original K-Means and PCA experiments,
visually similar clothing categories (such as shirts, T-shirts, pullovers,
and coats) were often mixed. The 2D UMAP plot shows predicted clusters but
is not by itself a measurement of category agreement.

NMI and ARI evaluate agreement with known categories on the **same 10,000 images used for clustering**; they are not classification accuracy or a test of generalization to unseen images.

## Further Details

See [experiment_results.md](experiment_results.md) for the complete experimental configurations, cluster sizes, visualizations, observations, and conclusions.
