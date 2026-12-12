# Task 6 - Fashion-MNIST Experiment Results

## 1. Dataset Exploration

Dataset: Fashion-MNIST.

**Objective:** Group similar clothing images using
unsupervised Machine Learning methods.

- Total samples: 70,000
- Image size: 28 × 28 pixels
- Features: 784 pixel values
- Known categories: 10

### Observations

- The dataset contains grayscale clothing images.
- Some categories have similar visual characteristics.
- Low image resolution may make clustering difficult.
- Original labels will not be used during clustering.

**Visualization:** `figures/sample_images.png`

## 2. Clustering Experiments

### Experiment 1 - K-Means Baseline

**Objective:** Group Fashion-MNIST images using K-Means
without using class labels during training.

#### Configuration

- Dataset subset: 10,000 randomly selected images
- Random state: 42
- Features: 784 grayscale pixel values
- Pixel normalization: [0, 1]
- Algorithm: K-Means
- Number of clusters: 10
- Distance metric: Euclidean distance
- Initializations (n_init): 3
- Maximum iterations: 100

#### Results

| Metric | Result |
|---|---:|
| Training time (s) | 1.09 |
| Actual iterations | 56 |
| Inertia | 318273.69 |

#### Cluster Sizes

| Cluster | Images |
|---|---:|
| 0 | 410 |
| 1 | 1027 |
| 2 | 877 |
| 3 | 1140 |
| 4 | 1420 |
| 5 | 407 |
| 6 | 1248 |
| 7 | 1280 |
| 8 | 994 |
| 9 | 1197 |

**Visualizations:**
- `figures/cluster_sizes.png`
- `figures/cluster_centers.png`

#### Observations

- K-Means successfully produced 10 clusters without labels.
- Several cluster centers resemble recognizable clothing shapes,
  including trousers, shoes, and bags.
- Some centers appear similar, especially for upper-body clothing.
- Cluster sizes vary significantly.
- Pixel-based similarity does not necessarily correspond
  to the actual clothing categories.

#### Conclusion

K-Means provides a functional clustering baseline.

The visualizations suggest that the algorithm identifies
some meaningful visual structures, but quantitative evaluation
is still required to measure agreement with actual categories.

---

### Experiment 2 - K-Means with PCA

**Objective:** Reduce the number of image features using PCA
and compare clustering performance with the baseline.

#### Hypothesis

Reducing dimensionality from 784 to 50 features may
accelerate K-Means while preserving useful information
for clustering.

#### Configuration

- Dataset subset: 10,000 images (same as Experiment 1)
- Random state: 42
- Original features: 784
- PCA components: 50
- PCA solver: randomized
- Number of clusters: 10
- Distance metric: Euclidean distance in PCA space
- K-Means initializations: 3
- Maximum iterations: 100
- Class labels: Not used during training

#### Results

| Metric | Result |
|---|---:|
| Explained variance | 86.30% |
| PCA time (s) | 0.28 |
| K-Means time (s) | 0.20 |
| Total processing time (s) | 0.49 |
| K-Means iterations | 45 |
| Inertia (PCA space) | 226420.59 |

#### Cluster Sizes

| Cluster | Images |
|---|---:|
| 0 | 907 |
| 1 | 1184 |
| 2 | 425 |
| 3 | 916 |
| 4 | 1189 |
| 5 | 582 |
| 6 | 959 |
| 7 | 922 |
| 8 | 1540 |
| 9 | 1376 |

**Visualization:** `figures/pca_cluster_centers.png`

#### Observations

- PCA reduced the feature count from 784 to 50.
- The 50 components retained 86.30% of the data variance.
- Total processing time decreased from 1.09 to 0.49 seconds.
- Cluster centers still resemble recognizable clothing shapes.
- Several clusters appear visually similar.
- Inertia values cannot be directly compared across
  the original and PCA feature spaces.

#### Conclusion

PCA considerably reduced dimensionality and accelerated
the clustering process in this experiment.

However, quantitative evaluation is required to determine
whether PCA improved or reduced clustering quality.

### Experiment 3 - Clustering Quality Evaluation

**Objective:** Compare K-Means clustering with and without PCA,
using quantitative metrics and cluster composition visualizations.

#### Evaluation Method

Both models use the same reproducible subset of 10,000
Fashion-MNIST images.

- K-Means: 784 normalized pixel features.
- K-Means + PCA: 50 principal components.
- Number of clusters: 10.
- Random state: 42.
- Distance metric: Euclidean distance.

Original clothing labels are not used during clustering.
They are used only after fitting to evaluate the results.

The evaluation uses:
- Normalized Mutual Information (NMI).
- Adjusted Rand Index (ARI).
- Cluster composition heatmaps.

#### Results

| Metric | K-Means | K-Means + PCA |
|---|---:|---:|
| NMI | 0.5158 | 0.5091 |
| ARI | 0.3748 | 0.3593 |
| Features | 784 | 50 |
| Processing time (s) | 1.09 | 0.49 |

Processing times exclude dataset loading and come from
separate local runs. The PCA processing time includes
both PCA transformation and K-Means fitting.

PCA retained 86.30% of the original data variance.

#### Cluster Composition Analysis

Cluster composition heatmaps were generated to understand
how the original clothing categories are distributed
among the discovered clusters.

**K-Means Baseline:**
- Clusters 0 and 5 mainly contain bags.
- Cluster 1 mainly contains sandals.
- Cluster 3 mainly contains sneakers.
- Cluster 8 mainly contains ankle boots.
- Upper-body clothing categories are often mixed.

**K-Means with PCA:**
- Cluster 0 mainly contains trousers.
- Cluster 2 mainly contains bags.
- Cluster 4 mainly contains sneakers.
- Cluster 5 mainly contains ankle boots.
- Cluster 9 mainly contains sandals.
- Similar upper-body clothing categories remain mixed.

Cluster IDs are arbitrary and cannot be directly compared
between different models.

Each heatmap column represents one cluster.
Cell intensity represents the proportion of a true
clothing category within that cluster.

**Visualizations:**
- `figures/baseline_cluster_composition.png`
- `figures/pca_cluster_composition.png`

#### Observations

1. Standard K-Means achieved slightly higher clustering
   quality, with NMI = 0.5158 and ARI = 0.3748.

2. PCA reduced dimensionality from 784 to 50 features,
   preserving 86.30% of the original variance.

3. Processing time decreased from 1.09 to 0.49 seconds,
   approximately a 55% reduction in the measured runs.

4. PCA slightly reduced NMI (by 0.0067) and ARI
   (by 0.0155).

5. Some categories, particularly shoes and bags,
   form relatively recognizable clusters.

6. Similar categories such as shirts, T-shirts,
   pullovers and coats are frequently mixed.

7. Some original categories are distributed across
   multiple clusters.

#### Conclusion

Both methods successfully discovered meaningful visual
structures without using labels during clustering.

Standard K-Means achieved slightly better NMI and ARI,
while PCA substantially reduced processing time.

This demonstrates a trade-off between clustering quality
and computational efficiency.

Pixel-based clustering remains limited when dealing
with visually similar clothing categories.

The evaluation was performed on the same 10,000 images
used for fitting. These results measure clustering
quality on that subset, not generalization to unseen data.

---

## 3. Current Conclusions

Four experiments were performed on Fashion-MNIST:

1. K-Means baseline using 784 pixel features.
2. K-Means with PCA using 50 components.
3. Quantitative and visual evaluation of the baseline and PCA methods.
4. A nonlinear 2D UMAP representation followed by K-Means, evaluated using the same sample and external reference labels.

**Key findings:**
- K-Means can discover meaningful visual structures
  without access to clothing labels.
- The baseline achieved NMI = 0.5158 and ARI = 0.3748.
- PCA retained 86.30% of the original variance.
- PCA reduced processing time by approximately 55%.
- The PCA-based method achieved slightly lower NMI and ARI than the baseline.
- UMAP + K-Means achieved the highest agreement with the known categories:
  **NMI 0.6130 and ARI 0.4611**, with a measured first-run processing time
  of 70.91 s (versus 1.09 s for baseline and 0.49 s for PCA + K-Means).
- Similar upper-body clothing categories remain difficult
  to separate using raw pixel-based representations.

**Highest agreement with reference categories (NMI/ARI):** UMAP + K-Means.

**Fastest measured processing:** K-Means with PCA.

**Simple reference method:** K-Means on normalized pixels.

The experiments demonstrate different trade-offs between representation,
processing time, and agreement with known categories. The 2D UMAP scores
measure in-sample agreement, not recovery of a mandatory ground-truth
clustering or generalization to unseen images.

## 4. Next Steps

- [x] Explore Fashion-MNIST.
- [x] Implement K-Means baseline clustering.
- [x] Experiment with PCA dimensionality reduction.
- [x] Evaluate clustering with NMI and ARI.
- [x] Interpret cluster composition visualizations.
- [x] Document experiment results and conclusions.
- [x] Evaluate nonlinear UMAP + K-Means using NMI and ARI.
- [x] Clarify the role of labels and the meaning of clustering scores.
- [ ] Verify reproducibility using USAGE.md.
- [ ] Prepare presentation slides for the final defense.

---

## 5. Post-Follow-Up Clarifications and New Experiment

### Unsupervised Goal and the Role of Labels

The purpose of clustering is to find structure in the **input features**,
not necessarily to reconstruct the dataset author's ten categories. For
example, an unsupervised model could group images by silhouette, orientation
or other shared visual patterns, even when the groups combine several clothing
categories. This is not automatically a failure.

For all previous experiments, **PCA and K-Means were fitted using pixel
features only**. The ground-truth Fashion-MNIST class labels were used for
exploration and **post-hoc external evaluation**, never for assigning clusters
or tuning a supervised prediction objective. The new UMAP experiment follows
the same rule. No filtering by target class was performed to improve the scores.

### Understanding the Metrics

- **NMI** measures shared information between two assignments, independently
  of the numerical cluster IDs. It ranges from 0 to 1 and is not chance-adjusted.
  Higher means stronger agreement with the reference labels, not necessarily
  better discovery of *all possible* meaningful visual patterns.
- **ARI** measures pairwise assignment agreement, adjusted for chance.
  Its maximum is 1, random agreement is around 0 and negative values are
  possible. It is also invariant to cluster-label permutations.
- Neither score is accuracy. Clusters need not match clothing categories
  one to one; cluster identities have no intrinsic semantic meaning.
- Existing scores use the **same** 10,000 training images and therefore do
  not quantify performance on unseen images.

### Experiment 4 - Nonlinear UMAP + K-Means

**Purpose:** Examine a nonlinear representation and compare its clustering
agreement to the existing raw-pixel and PCA experiments.

#### Configuration

- Script: `cluster_umap.py` (optional dependency `umap-learn`).
- Sample: the **same 10,000 images** selected with seed 42.
- Input features: 784 normalized grayscale pixel values.
- UMAP: 2 components, 30 neighbors, min distance 0.1, Euclidean input metric,
  `random_state=42`.
- K-Means: 10 clusters, 3 initializations, maximum 100 iterations,
  `random_state=42`.
- Labels: not used during UMAP embedding or K-Means fitting. The known
  clothing labels were read only after fitting to compute external scores.

#### Results (Same Fitted 10,000-Image Subset)

| Metric | UMAP + K-Means |
|---|---:|
| NMI | **0.6130** |
| ARI | **0.4611** |
| UMAP time (s) | 70.74 |
| K-Means time (s) | 0.17 |
| Total processing time (s) | **70.91** |

Cluster sizes (arbitrary cluster IDs):

| Cluster ID | Samples |
|---|---:|
| 0 | 936 |
| 1 | 930 |
| 2 | 876 |
| 3 | 980 |
| 4 | 783 |
| 5 | 1,519 |
| 6 | 832 |
| 7 | 846 |
| 8 | 1,295 |
| 9 | 1,003 |

**Visualization:** `figures/umap_clusters.png` colors embedded points by
**predicted cluster**, not by original clothing category. It illustrates how
K-Means partitions the two-dimensional embedding; it does not show semantic
purity by itself.

#### Comparison With Previous Methods

| Method | Features for K-Means | NMI | ARI | Processing time (s) |
|---|---:|---:|---:|---:|
| K-Means baseline | 784 | 0.5158 | 0.3748 | 1.09 |
| PCA + K-Means | 50 | 0.5091 | 0.3593 | **0.49** |
| UMAP + K-Means | 2 | **0.6130** | **0.4611** | 70.91 |

#### Interpretation and Conclusion

- The nonlinear UMAP representation produced **higher NMI (+0.0972)** and
  **ARI (+0.0863)** than the raw-pixel K-Means baseline on the same subset.
- PCA + K-Means remains the fastest in the recorded runs. UMAP required much
  longer in this run; the first UMAP execution may also include Numba JIT
  compilation overhead. These timings should not be generalized without
  repeated measurements in a controlled environment.
- The higher NMI/ARI indicates better **agreement with known categories**,
  not that recovering those labels was the unsupervised objective.
- Results are evaluated on the images used for fitting, not an unseen Test
  subset; **generalization has not been measured**.
- A 2D UMAP embedding emphasizes local neighborhoods and visualization but
  may distort original distances and densities. Its behavior depends on
  hyperparameters, so the improvement is specific to this configuration.
- Other nonlinear alternatives such as t-SNE and Isomap remain possible
  future experiments, **not completed methods in this report**.

**Conclusion:** In this experiment, UMAP + K-Means had the strongest external
category agreement, at a substantially larger observed processing cost.
The best method depends on whether the priority is speed, simplicity, or
agreement with the reference labels.
