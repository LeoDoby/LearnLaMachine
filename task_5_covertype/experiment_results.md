# Task 5 - Covertype Experiment Results

This document records the dataset analysis, model experiments, evaluation results, and conclusions for Task 5.

All experiments use the Covertype dataset and reproducible data splitting.

## 1. Dataset Exploration

### Dataset Overview

Dataset: [Covertype - UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/31/covertype)

**Objective:** Predict the dominant forest cover type in Colorado using geographical and environmental features.

- Samples: 581,012
- Features: 54
- Target classes: 7
- Missing values: 0

The dataset contains 10 continuous features and 44 binary features describing wilderness areas and soil types.

### Class Distribution

| Class | Samples | Percentage |
|---|---:|---:|
| 1 | 211,840 | 36.46% |
| 2 | 283,301 | 48.76% |
| 3 | 35,754 | 6.15% |
| 4 | 2,747 | 0.47% |
| 5 | 9,493 | 1.63% |
| 6 | 17,367 | 2.99% |
| 7 | 20,510 | 3.53% |

### Observations

- The dataset is strongly imbalanced: classes 1 and 2 represent approximately 85.22% of all samples.
- No missing values were detected.
- Median elevation varies between cover types, from 2,231 m for class 4 to 3,363 m for class 7.
- The IQR method identified 15,316 potential outliers in the `Slope` feature. These observations are not necessarily invalid.
- The correlation matrix reveals relationships between some terrain and hillshade features.

**Visualizations:**

- `figures/class_distribution.png`
- `figures/correlation_matrix.png`

**Conclusion:** Class imbalance must be considered when evaluating models. Accuracy alone may hide poor performance on minority classes.

## 2. Data Preparation

The dataset was split using `train_test_split` with `random_state=42` and stratification.

| Dataset | Samples | Percentage | Purpose |
|---|---:|---:|---|
| Train | 406,708 | 70% | Model training |
| Validation | 87,152 | 15% | Model comparison and selection |
| Test | 87,152 | 15% | Final evaluation |

### Preparation Decisions

- Stratification preserves approximately the same class proportions in all subsets.
- No overlapping sample indices were detected.
- The Test set is reserved for final evaluation.
- Tree-based models use the original features without scaling.
- Neural networks use `StandardScaler` on the 10 continuous features.
- Scaling parameters are fitted on training data only to avoid data leakage.

## 3. Model Experiments

All experiments report:

- **Validation Accuracy:** Proportion of correctly classified samples.
- **Validation Macro F1:** Average F1-score across the seven classes, giving equal importance to each class.
- **Training Time:** Time required to fit the model.
- **Inference Time:** Time required to predict the complete Validation set.

Execution times are measured locally and may vary between runs.

Experiments 1 and 2 use the external **Validation** set (87,152 samples). Experiment 3 evaluates the originally selected Random Forest on the untouched **Test** set (87,152 samples). The later follow-up Experiment 4 returns to **Validation** for an additional model comparison; it does not report a new Test result.

### Experiment 1 - Initial Model Comparison

**Objective:** Establish a baseline and compare different Machine Learning approaches, including an ensemble method and a neural network.

#### Model Configurations

**Dummy Classifier**

- Strategy: `most_frequent`
- Purpose: Majority-class baseline

**Random Forest**

- Estimators: 30
- Maximum depth: 18
- Parallel jobs: 2
- Random state: 42
- Feature scaling: None

**MLP Neural Network**

- Architecture: One hidden layer with 64 neurons
- Maximum epochs: 30
- Batch size: 256
- Early stopping: Enabled
- Random state: 42
- Feature scaling: StandardScaler on the 10 continuous features

#### Results

| Model | Accuracy | Macro F1 | Training (s) | Inference (s) |
|---|---:|---:|---:|---:|
| Dummy Classifier | 0.4876 | 0.0936 | 0.01 | ~0.00 |
| Random Forest | 0.8629 | 0.7983 | 5.89 | 0.14 |
| MLP (30 epochs) | 0.8291 | 0.7365 | 20.83 | 0.04 |

#### Per-Class F1-Score

| Class | Dummy | Random Forest | MLP |
|---|---:|---:|---:|
| 1 | 0.000 | 0.847 | 0.826 |
| 2 | 0.656 | 0.880 | 0.855 |
| 3 | 0.000 | 0.901 | 0.819 |
| 4 | 0.000 | 0.837 | 0.731 |
| 5 | 0.000 | 0.424 | 0.515 |
| 6 | 0.000 | 0.806 | 0.587 |
| 7 | 0.000 | 0.894 | 0.822 |

#### Per-Class Recall

| Class | Random Forest | MLP |
|---|---:|---:|
| 1 | 0.818 | 0.842 |
| 2 | 0.922 | 0.855 |
| 3 | 0.908 | 0.866 |
| 4 | 0.786 | 0.689 |
| 5 | 0.271 | 0.394 |
| 6 | 0.727 | 0.509 |
| 7 | 0.826 | 0.771 |

#### Observations

1. The Dummy Classifier achieves 48.76% accuracy simply by predicting class 2, the majority class. Its macro F1-score is extremely low because it fails to recognize the other classes.
2. Random Forest achieves the highest overall validation accuracy (86.29%) and macro F1 (0.7983).
3. The MLP achieves lower overall accuracy (82.91%) and macro F1 (0.7365), but faster inference in this experiment.
4. Class 5 is particularly difficult. Random Forest identifies only 27.1% of its actual samples, while the MLP identifies 39.4%.
5. The MLP reaches its maximum of 30 epochs without convergence. Its training loss is still decreasing, suggesting that additional training could improve its performance.

#### Conclusion

Random Forest is the strongest overall model in this initial comparison.

However, the MLP performs better on class 5 according to recall and F1-score, demonstrating that the best overall model is not necessarily the best for every class.

The MLP convergence warning motivates a second experiment with additional training epochs.

---

### Experiment 2 - Extended MLP Training

**Objective:** Evaluate whether allowing more training epochs improves the neural network's performance.

#### Hypothesis

The first MLP experiment stopped after 30 epochs while the training loss was still decreasing.

Increasing the maximum number of epochs may improve validation accuracy and macro F1.

#### Model Configuration

- Model: MLPClassifier
- Architecture: One hidden layer with 64 neurons
- Maximum epochs: 60 (previously 30)
- Batch size: 256
- Early stopping: Enabled
- `n_iter_no_change`: 5
- Random state: 42
- Feature scaling: Unchanged
- Actual training epochs: 46

All other parameters remain unchanged from Experiment 1.

#### Results

| Metric | MLP (30 epochs) | MLP (max 60 epochs) |
|---|---:|---:|
| Validation Accuracy | 0.8291 | 0.8371 |
| Validation Macro F1 | 0.7365 | 0.7465 |
| Training Time (s) | 20.83 | 29.05 |
| Inference Time (s) | 0.04 | 0.04 |
| Actual Epochs | 30 | 46 |

#### Per-Class F1-Score

| Class | MLP 30 | MLP 60 |
|---|---:|---:|
| 1 | 0.826 | 0.830 |
| 2 | 0.855 | 0.866 |
| 3 | 0.819 | 0.819 |
| 4 | 0.731 | 0.737 |
| 5 | 0.515 | 0.512 |
| 6 | 0.587 | 0.629 |
| 7 | 0.822 | 0.832 |

#### Per-Class Recall

| Class | MLP 30 | MLP 60 |
|---|---:|---:|
| 1 | 0.842 | 0.809 |
| 2 | 0.855 | 0.892 |
| 3 | 0.866 | 0.848 |
| 4 | 0.689 | 0.677 |
| 5 | 0.394 | 0.389 |
| 6 | 0.509 | 0.599 |
| 7 | 0.771 | 0.784 |

#### Observations

1. Validation accuracy increased from 82.91% to 83.71%, an improvement of 0.80 percentage points.
2. Macro F1 increased from 0.7365 to 0.7465.
3. Training time increased from 20.83 to 29.05 seconds (approximately 39% longer).
4. Early stopping terminated training after 46 epochs because internal validation performance stopped improving sufficiently.
5. The best internal validation accuracy was approximately 83.84%, reached at epoch 40.
6. Class 6 improved noticeably, with recall increasing from 0.509 to 0.599.
7. Class 5 recall slightly decreased from 0.394 to 0.389, despite the overall improvement.

#### Conclusion

Increasing the maximum number of epochs improved overall validation performance, confirming the initial hypothesis.

However, additional training required more computation time and did not improve every class equally.

Early stopping prevented the model from continuing to the full 60 epochs once internal validation performance stopped improving.

Random Forest remains the strongest overall model.

---

### Experiment 3 - Final Random Forest Evaluation

**Objective:** Evaluate the selected model on the untouched Test dataset.

#### Model Configuration

The Random Forest configuration was selected using Validation results.

- Estimators: 30
- Maximum depth: 18
- Parallel jobs: 2
- Random state: 42
- Training data: Train + Validation (493,860 samples)
- Test data: 87,152 samples

The model was retrained on the combined Train and Validation sets.

The Test set was not used during model selection or training.

#### Final Test Results

| Metric | Result |
|---|---:|
| Test Accuracy | 0.8646 |
| Test Macro F1 | 0.8076 |
| Training Time (s) | 7.39 |
| Inference Time (s) | 0.16 |

#### Per-Class Test Results

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| 1 | 0.877 | 0.823 | 0.849 |
| 2 | 0.843 | 0.919 | 0.879 |
| 3 | 0.904 | 0.908 | 0.906 |
| 4 | 0.889 | 0.818 | 0.852 |
| 5 | 0.959 | 0.293 | 0.449 |
| 6 | 0.896 | 0.730 | 0.804 |
| 7 | 0.976 | 0.859 | 0.914 |

#### Observations

- The final model achieved 86.46% Test Accuracy.
- Test Macro F1 reached 0.8076.
- Results were similar to those obtained during Validation.
- Class 5 remains difficult, with a recall of only 0.293.
- The final model was trained on more samples than during the initial validation experiments.

#### Conclusion

Random Forest demonstrated good generalization performance on the independent Test dataset.

Its overall performance is satisfactory, but some minority classes remain difficult to identify.

The final Test results support our selection of Random Forest based on Validation performance.

---

## 4. Final Conclusions

- **Dummy Classifier:** A useful majority-class baseline (Validation Accuracy: 0.4876), but it fails to recognize the minority classes.
- **Random Forest:** Highest Validation Accuracy among the compared models (0.8629), with Validation Macro F1 of 0.7983. Its configuration was selected from the original experiments, retrained using Train + Validation, and achieved **Test Accuracy: 0.8646** and **Test Macro F1: 0.8076**.
- **MLP (30 epochs):** Lower overall Validation performance (Accuracy: 0.8291; Macro F1: 0.7365), but faster inference in the recorded run.
- **MLP (maximum 60 epochs):** Improved Validation Accuracy to 0.8371 and Macro F1 to 0.7465, stopping after 46 epochs due to early stopping. The improvement required more training time.
- **HistGradientBoosting (follow-up):** Validation Accuracy 0.8377 and **Macro F1 0.8009**, marginally above Random Forest's 0.7983. Class 5 Validation Recall improved to **0.601**, compared with Random Forest's 0.271.

**Main finding:** Model ranking depends on the metric. Random Forest leads on Validation Accuracy, while Histogram Gradient Boosting narrowly leads on Validation Macro F1 (+0.0026) and substantially improves class 5 Recall (+0.330 absolute). These are single-run results, not evidence that the small Macro F1 difference is statistically significant. The Random Forest Test evaluation was completed before the new boosting comparison; no boosting Test result is available.

**Limitation:** The dataset is imbalanced. In particular, the selected Random Forest identified only 29.3% of actual class 5 samples on Test (Recall: 0.293), despite high Precision (0.959). Global Accuracy alone does not describe this weakness. The boosting improvement for class 5 is measured on **Validation**, not Test.

The results demonstrate solid performance on the held-out Covertype test split, but they do not establish real-world deployment readiness or performance on other data sources.

## 5. Project Status and Next Steps

- [x] Explore the dataset and analyze its statistical properties.
- [x] Prepare reproducible Train, Validation, and Test splits.
- [x] Compare a baseline, an ensemble model, and a neural network.
- [x] Analyze per-class performance.
- [x] Experiment with additional MLP training epochs.
- [x] Select the preferred model using Validation results.
- [x] Retrain and evaluate the selected model on the untouched Test set.
- [x] Document final Test results and conclusions.
- [x] Compare Histogram Gradient Boosting on Validation and analyze its per-class performance.
- [x] Interpret feature correlations and generate a Test confusion matrix for the existing Random Forest.
- [ ] Verify that the setup and execution instructions in `USAGE.md` work on a fresh environment.
- [ ] Prepare presentation slides for the final defense.

---

## 6. Post-Follow-Up Improvements

### Interpretation of the Feature Correlation Matrix

The figure `figures/correlation_matrix.png` contains pairwise Pearson
correlations for the ten continuous input features. The diagonal equals 1 by
definition. Off-diagonal cells show how two input features vary together.

- `Hillshade_9am` and `Hillshade_3pm` have a strong **negative** relationship:
  surfaces illuminated more strongly in the morning are often less illuminated
  in the afternoon. This is physically plausible given terrain orientation.
- `Aspect` and `Hillshade_3pm` show a positive relationship, while `Aspect`
  and `Hillshade_9am` have a negative one. Terrain direction helps explain
  illumination at different times of day.
- The horizontal and vertical distances to hydrology show a positive
  relationship, which is plausible but does not indicate causality.
- The matrix shows **feature-to-feature** linear relationships; it does not
  directly show which features are most predictive of `Cover_Type`, and
  correlation alone is not feature importance.

The five strongest absolute Pearson correlations printed by `explore_data.py`
(on the ten continuous input features) are:

| Feature pair | Pearson r |
|---|---:|
| `Hillshade_9am` / `Hillshade_3pm` | -0.780 |
| `Aspect` / `Hillshade_3pm` | +0.647 |
| `Horizontal_Distance_To_Hydrology` / `Vertical_Distance_To_Hydrology` | +0.606 |
| `Hillshade_Noon` / `Hillshade_3pm` | +0.594 |
| `Aspect` / `Hillshade_9am` | -0.579 |

These are descriptive correlations, not a feature-importance ranking.
`Aspect` is an angular feature, so a conventional Pearson correlation does
not fully account for its circular nature (0 and 360 degrees are adjacent).

### Final Random Forest Test Confusion Matrix

The script `final_evaluation.py` additionally generates
`figures/random_forest_test_confusion_matrix.png` with **row normalization**.
Rows represent true class labels; columns represent predictions. A diagonal
value measures recall of that class. This should make the already observed
low Test recall for class 5 (0.293) more evident and show which other classes
receive its misclassified samples. The Test set must not be used to adjust
hyperparameters after inspecting the matrix.

### Experiment 4 - Histogram Gradient Boosting (Validation)

**Purpose:** Compare another tree-based ensemble method with the existing
Random Forest and MLP on the **same external Validation split**, especially
for minority classes.

#### Configuration

- Script: `train_boosting.py`
- Model: `HistGradientBoostingClassifier`
- Max boosting iterations: 100; learning rate: 0.1; max leaf nodes: 31.
- Early stopping: enabled with internal fraction 0.1 of Train;
  `n_iter_no_change=10`.
- Random state: 42.
- Training data: Train (406,708 samples); external evaluation: Validation
  (87,152 samples). The held-out Test set was not used for this experiment.
- Actual boosting iterations: **57**.

#### Validation Results

| Metric | HistGradientBoosting |
|---|---:|
| Validation Accuracy | 0.8377 |
| Validation Macro F1 | 0.8009 |
| Training time (s) | 5.82 |
| Inference time (s) | 0.13 |
| Boosting iterations | 57 |

#### Per-Class Validation Results

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| 1 | 0.836 | 0.796 | 0.815 |
| 2 | 0.837 | 0.877 | 0.856 |
| 3 | 0.847 | 0.888 | 0.867 |
| 4 | 0.718 | 0.731 | 0.724 |
| 5 | 0.845 | 0.601 | 0.703 |
| 6 | 0.783 | 0.727 | 0.754 |
| 7 | 0.914 | 0.862 | 0.887 |

#### Comparison on the Same Validation Split

| Model | Accuracy | Macro F1 | Class 5 Recall | Training (s) |
|---|---:|---:|---:|---:|
| Random Forest | **0.8629** | 0.7983 | 0.271 | 5.89 |
| HistGradientBoosting | 0.8377 | **0.8009** | **0.601** | 5.82 |
| MLP (max 60 epochs) | 0.8371 | 0.7465 | 0.389 | 29.05 |

#### Interpretation and Conclusion

- Random Forest remains best on **Validation Accuracy** (86.29% versus 83.77%).
- HistGradientBoosting has a **slightly higher Validation Macro F1**
  (0.8009 versus 0.7983, a difference of 0.0026). This small difference
  should not be overstated without repeated runs or uncertainty estimates.
- Class 5 Recall rises from **0.271 to 0.601** on Validation; class 5
  F1 rises from 0.424 to 0.703. In exchange, performance on other classes
  and total Accuracy is lower.
- The recorded training times are similar, but a single timing run does not
  establish a consistent speed advantage.
- The choice of model depends on the goal: prefer Random Forest for the
  measured overall Accuracy, or consider Gradient Boosting when Macro F1 and
  class 5 detection matter more.
- The existing Random Forest **Test** results belong to the earlier final
  evaluation (Experiment 3). The new Gradient Boosting model has **no Test
  result**, so a direct Test comparison is not available.
