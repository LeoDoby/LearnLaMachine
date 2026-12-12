# Task 2.2 — Training time optimization on MNIST

**Goal:** reach **0.97 test accuracy** on MNIST as fast as possible, measuring the *complete* learning
procedure (data loading + optimisation), and compare methods by isolating one factor at a time.
Starting point: the course model `ML_tek5/code/day_2/neural_networks/mnist/main_learn_net.py`.

**Headline result (median of 5 seeds, test accuracy ≥ 0.97):**

| pipeline | time to 0.97 (s) | speed-up | inference, 10 000 test images (ms) |
|---|---|---|---|
| course baseline (CNN, Adam 1e-3, batch 32, `DataLoader`) | 10.98 | 1× | 261 |
| best CNN (course CNN + batch norm, tuned) | 3.01 | 3.6× | 260 |
| **best overall (MLP 784-128-10 + batch norm, SGD Nesterov)** | **0.56** | **19.5×** | **4.5** |

![baseline vs best](images/best_vs_baseline_curves.png)

---

## 1. Problem definition

- **Task:** supervised multiclass classification (10 classes, digits 0–9).
- **Inputs:** 28×28 grey-level images → **784 features**, integer pixel intensities in [0, 255].
- **Output:** the predicted class (the model outputs 10 logits, trained with the cross-entropy loss).
- **Samples:** 60 000 training samples, 10 000 test samples (balanced, ~10% per class).
- **Score:** accuracy (fraction of correctly classified images) on the **test set**.
  Every accuracy in this document is a **test** accuracy.

## 2. Hardware and software

| | |
|---|---|
| CPU | AMD Ryzen 7 7700X (Zen 4), 8 cores / 16 threads, 4.5 GHz base, AVX-512 incl. AVX512-BF16 |
| RAM | 32 GB |
| GPU | AMD Radeon RX 5700 XT — **not used**: PyTorch has no ROCm support for this GPU on Windows |
| OS | Windows 11 (build 26300) |
| Software | Python 3.13, PyTorch 2.15.0 (CPU build, oneDNN backend), NumPy 2.5 |

Everything runs on the CPU.

## 3. Protocol

- **What is timed** (`common.train_until_target`): reading the `.npy` files + preprocessing into tensors
  (*data loading*) → model/optimiser creation and optimisation steps (*optimisation*) → periodic test-set
  evaluations used to decide when to stop (*evaluation*). The clock stops as soon as an evaluation gives
  test accuracy ≥ 0.97 (as allowed by the subject).
- The test accuracy is checked every `eval_every_samples` training samples (5 000 by default)
  and at the end of each epoch. This makes the evaluation cost part of the measured time (see §4.10).
- **Inference time** is measured after training, not included in the training time:
  the time to predict the 10 000 test images (batches of 2 500), and the single-image latency
  (batch of 1, median of 200 calls).
- **One factor at a time:** every experiment starts from a reference config and changes one factor.
  Reference = course baseline + preloaded tensor batching (`REFERENCE` in `experiments.py`).
- **Repetitions:** every configuration is run with 3 seeds (5 for the final comparison). Plots show the
  **median** and **min/max** error bars. A warm-up run is done (and discarded) before each experiment.
- Runs that do not reach 0.97 within 10 epochs or 60 s are reported as failures (red annotations / crosses).
- *Caveat:* early stopping on the test set is what the subject asks for, but it means the test set is
  used for model selection. In a real setting, a validation split should decide when to stop.

## 4. Results

All CSVs (one row per run) are in [results/](results/), all figures in [images/](images/).

### 4.1 Data pipeline — `data_pipeline`

| batching | median time (s) |
|---|---|
| `torch.utils.data.DataLoader`, 0 workers | 9.86 |
| `DataLoader`, 4 workers | 11.57 |
| **slicing preloaded tensors** (`x[perm[i:i+bs]]`) | **8.65** |

![](images/data_pipeline_breakdown.png)

- Data loading itself is negligible (≈ 0.04 s: MNIST is 55 MB of uint8).
- The `DataLoader` calls `__getitem__` per sample and then collates; slicing the preloaded tensor avoids
  that (profiler: batch fetching 0.42 → 0.07 ms per step).
- Worker processes make it *slower*: on Windows they are started with `spawn` and the dataset is pickled
  to each worker, an overhead that cannot pay off when the data is already in RAM.
- Even here, about **40% of the time is spent in test evaluations** (see §4.10).

### 4.2 Batch size × learning rate (Adam) — `batch_size_lr`

![](images/learning_rate.png)
![](images/batch_size_epochs.png)

- Classic U-shape in the learning rate: too small → many epochs; too large → training stalls
  (crosses: batch ≤ 64 with lr ≥ 1e-2 never reached 0.97).
- The best learning rate grows with the batch size (3e-3 at batch 32–64, 1e-2 at batch 128–1024),
  consistent with the linear-scaling intuition (gradient noise ∝ lr / batch size).
- Larger batches use the CPU better per sample, but need more epochs (right figure). With this CNN the
  best trade-off is **batch 64, lr 3e-3: 4.9 s** (vs 8.1 s at the course setting 32 / 1e-3).

### 4.3 Optimizer — `optimizer` (batch 128)

![](images/optimizer.png)

Best of each family: **SGD + Nesterov momentum lr 0.1: 3.7 s**, AdamW 1e-2: 6.4 s, SGD 0.3: 7.1 s,
Adam 1e-2: 7.2 s, RMSprop 3e-3: 8.6 s. With a well-chosen learning rate, momentum SGD is
the fastest here; adaptive methods are mostly more forgiving about the learning rate.

### 4.4 Numerical precision — `precision`

![](images/precision.png)

| precision | batch 32 (s) | batch 128 (s) | inference (ms) |
|---|---|---|---|
| fp64 | 12.6 | 16.9 | 340 |
| fp32 | 7.8 | 10.9 | 242 |
| bf16 autocast (fp32 weights, bf16 matmuls/convs) | 7.6 | 9.9 | 187 |
| pure bf16 (weights + optimiser state in bf16) | 13.0 | 15.6 | 184 |

- fp64 is ~60% slower: twice the memory traffic and half the SIMD width.
- **bf16 autocast** uses the AVX512-BF16 instructions: training time ≈ same as fp32 (−3% to −9%, within
  noise), but **inference is 23% faster** with no loss of accuracy.
- **Pure bf16 needs 70% more epochs** (1.83 vs 1.08): bf16 has only 8 bits of mantissa, so small weight
  updates (lr × gradient) are rounded away. That is why mixed precision keeps fp32 master weights.
- Single-image latency gets *worse* with bf16 (0.20 vs 0.11 ms): conversion overhead dominates tiny batches.

### 4.5 Input preprocessing — `preprocessing` (batch 128)

![](images/preprocessing.png)

| preprocessing | lr 1e-3 (s) | lr 3e-3 (s) |
|---|---|---|
| none (raw values 0–255) | 24.2 | never reached |
| scale to [0, 1] (course) | 11.2 | 8.1 |
| **standardize** (zero mean, unit variance, train statistics) | **5.7** | **4.3** |

Standardizing the inputs halves the time compared to the course preprocessing. Centred inputs give a
better-conditioned loss surface (LeCun et al., *Efficient BackProp*, 1998). Raw 0–255 inputs give huge
initial activations and gradients.

### 4.6 Architecture — `architecture` (Adam 3e-3, batch 128)

![](images/architecture_tradeoff.png)

| model | params | best test acc. | time to 0.97 (s) | inference 10k (ms) |
|---|---|---|---|---|
| logistic regression | 7 850 | 0.927 | never | 3.8 |
| MLP 32 | 25 450 | 0.970 | 2.7 (1/3 seeds) | 3.0 |
| MLP 64 | 50 890 | 0.971 | 1.07 | 3.0 |
| MLP 128 | 101 770 | 0.972 | 0.92 | 5.0 |
| MLP 512 | 407 050 | 0.973 | 1.05 | 16.8 |
| **MLP 128 + batch norm** | 101 898 | 0.971 | **0.72** | 5.1 |
| course CNN | 607 394 | 0.974 | 8.0 | 243 |
| course CNN + batch norm | 607 550 | 0.974 | 2.9 | 347 |

**The largest gain of the whole study.** 0.97 is a modest target: a linear model cannot reach it, but a
single hidden layer of ~64–128 units can. The course CNN needs fewer epochs, but each epoch costs far more:
the convolution and max-pooling over 28 channels × 26×26 dominate. The MLP is also **~50× faster at
inference**. The CNN would only be the right choice for a higher target (≥ 0.99).

### 4.7 Methods from the literature — `paper_methods` (batch 128)

1. **Batch normalization** — Ioffe & Szegedy, 2015, *Batch Normalization: Accelerating Deep Network
   Training by Reducing Internal Covariate Shift* (arXiv:1502.03167); also Deep Learning book §8.7.1.
2. **One-cycle learning-rate policy** — Smith & Topin, 2017, *Super-Convergence: Very Fast Training of
   Neural Networks Using Large Learning Rates* (arXiv:1708.07120).

![](images/paper_methods.png)

- **Batch norm gives a 2.5–4× speed-up** on the course CNN (7–11 s → 2.3–2.9 s), reaching 0.97 after
  **0.25–0.33 epoch** instead of 1.1–1.7. It also makes training **insensitive to the learning rate**:
  every lr from 1e-3 to 3e-2 works, while without BN lr = 3e-2 never converges. This is the paper's claim.
- **One-cycle** helps the plain CNN (best 7.0 → 4.8 s) and makes it tolerate higher lrs, but slows down the
  BN model (2.3 → 3.5 s): the cycle was 1 epoch long, while the BN model already reaches the target after
  0.25 epoch, i.e. still in the warm-up phase. The cycle length must match the expected training length.
  It also failed for some seeds at 3e-3 and 3e-2: after the cycle the lr drops to ~0 and training freezes.

### 4.8 CPU threads — `threads`

![](images/threads.png)

| threads | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| CNN batch 32 (s) | 23.4 | 18.7 | 11.8 | 7.7 | 7.0 |
| MLP 128 batch 256 (s) | 1.83 | 1.51 | 1.30 | 0.88 | 0.80 |

Scaling is well below linear (8 threads → only 3× faster). Small batches and small layers do not provide
enough parallel work, and per-step Python and framework overhead is serial. The 16 SMT threads still give
another 5–10% over 8.

### 4.9 Memory layout (found by profiling) — `memory_format`

The profiler (§5) shows that `aten::max_pool2d_with_indices` (31%) and `aten::mkldnn_convolution` (27%)
dominate the CPU time of the course CNN. oneDNN kernels are optimised for the NHWC
(`torch.channels_last`) layout.

![](images/memory_format_inference.png)

| | NCHW (default) | NHWC (channels_last) |
|---|---|---|
| course CNN, batch 32 — train (s) | 8.10 | **5.88** (−27%) |
| course CNN — inference 10k (ms) | 268 | **116** (−57%) |
| CNN + BN, batch 32 — train (s) | 2.53 | **2.01** (−21%) |

The optimisation trajectory is identical (same epochs, same accuracy): only the speed of the kernels changes.

### 4.10 Evaluation frequency — `eval_frequency`

![](images/eval_frequency_breakdown.png)

Checking the test accuracy every 1 000 samples costs 15.7 s of evaluation (19.4 s in total).
Every 20 000 samples: 1.3 s of evaluation (5.4 s in total). Too rare is also bad: once per epoch
(60 000) gives 6.7 s, because training continues long after the target was crossed.
For the CNN, one evaluation of the 10 000 test images costs ~0.25 s, as much as ~100 training steps.

### 4.11 `torch.compile` — `compile`

Fails on this machine: `InductorError: InvalidCxxCompiler: Compiler: cl is not found`. On Windows the
inductor CPU backend needs the MSVC compiler, which is not installed. Recorded as a negative result.
It would also add a compilation time of several seconds, which is large compared to a 0.5–3 s training.

### 4.12 Combined tuning — `final_tuning`

The factors interact (for instance, the best lr depends on BN and on the optimizer). The winning factors
were therefore combined (tensor batching, standardization, 16 threads, NHWC for the CNN), and optimizer, lr,
batch size and evaluation period were re-tuned for the two finalists:

- **MLP 128 + BN:** SGD Nesterov lr 0.3, batch 128, evaluation every 10 000 samples → 0.53 s.
  Batch 32 is 3–4× slower for the same number of epochs: for such a cheap model, per-step overhead dominates.
- **course CNN + BN (NHWC):** Adam 3e-3, batch 128, evaluation every 5 000 samples → 1.8 s.

## 5. Profiling — `profile_training.py`

`torch.profiler` records 50 optimisation steps (after 10 warm-up steps), including one test evaluation.
Chrome traces are written to `traces/*.json` (open them on <https://ui.perfetto.dev>). Operator tables are in
[results/profile_*.txt](results/).

![](images/profile_breakdown.png)

- **Baseline:** one test evaluation (≈ 260 ms) costs as much as ~80 training steps (≈ 3.3 ms each). In the operator table,
  `max_pool2d_with_indices` (31%) and `mkldnn_convolution` (27%) are the top operators, which led to the
  `channels_last` experiment (§4.9). `DataLoader.__next__` costs 0.4 ms per step, 5× more than tensor slicing.
- **Best MLP:** 1.1 ms per step in total. Forward, backward and optimizer step are each a few hundred µs,
  so Python and framework overhead is now a significant share.
- In the best CNN, the backward pass dominates (batch norm + NHWC backward kernels).

## 6. Inference — `inference_benchmark.py`

![](images/inference_throughput.png)

| model / variant | test acc. | size | latency batch 1 (ms) | throughput batch 10 000 (img/s) |
|---|---|---|---|---|
| MLP 128 fp32 | 0.9717 | 400 kB | **0.028** | 1.67 M |
| MLP 128 bf16 autocast | 0.9717 | 400 kB | 0.078 | 3.43 M |
| MLP 128 int8 dynamic quantization | 0.9716 | **103 kB** | 0.164 | **3.44 M** |
| MLP 128 fp32, 1 thread | 0.9717 | 400 kB | 0.029 | 0.51 M |
| course CNN fp32 | 0.9732 | 2 375 kB | 0.129 | 25 k |
| course CNN bf16 autocast | 0.9733 | 2 375 kB | 0.275 | 43 k |
| course CNN int8 dynamic | 0.9730 | 598 kB | 0.265 | 30 k |

- The architecture dominates again: the MLP processes ~65× more images per second than the CNN.
- **bf16 / int8 double the throughput of large batches, but double to triple the single-image latency**
  (conversion and quantization overhead). For an embedded, one-image-at-a-time use, plain fp32 is best.
- int8 dynamic quantization divides the model size by 4 with no accuracy loss (0.9717 → 0.9716).
- Multithreading only helps large batches; batch-1 latency is the same with 1 thread.

## 7. Conclusions

1. **Problem solved:** 0.97 test accuracy in **0.56 s** (median, 5 seeds, min 0.46 s / max 0.66 s),
   data loading and evaluations included, vs 10.98 s for the course baseline (**19.5×** faster).
   The final model is also 50× faster at inference (4.5 ms for 10 000 images, 0.04 ms for one image).
2. **Ranking of the levers** (largest first): model architecture (a small MLP is enough for 0.97) ≫
   batch normalization ≈ input standardization ≈ optimizer/lr tuning > evaluation frequency >
   memory layout (CNN) > CPU threads > tensor batching > bf16 (inference only).
   Negative or neutral results: DataLoader workers, pure bf16, fp64, `torch.compile` (unavailable),
   one-cycle combined with BN.
3. **Methods from the literature:** batch normalization brought the largest gain after the architecture
   change, and made the result robust to the learning rate. One-cycle helps only when its cycle length matches
   the training length.
4. **What precision can be expected on unseen data?** The stopping rule uses the test set, so 0.97 is a
   slightly optimistic estimate. The final models typically end at 0.970–0.973 test accuracy. A held-out
   validation set should be used to stop training if the model were to be deployed.
5. **Limits:** CPU only (no supported GPU), timings vary by ±10–30% between seeds and runs (OS noise,
   turbo boost), which is why medians over seeds are reported. One-factor-at-a-time studies miss
   interactions, which is why a final combined tuning was run.

## 8. How to run

```bash
uv sync                                   # Python 3.13 + torch, numpy, pandas, matplotlib
uv run prepare_data.py                    # download MNIST to data/ (or --from-npy <course data dir>)
uv run experiments.py all                 # all experiments (~1.5 h on the CPU above)
uv run experiments.py batch_size_lr       # ... or a single one
uv run experiments.py all --replot        # redraw figures from results/*.csv
uv run profile_training.py                # torch.profiler traces + breakdown
uv run inference_benchmark.py             # inference variants
```

| file | content |
|---|---|
| `common.py` | data loading, models, timed training loop (`train_until_target`), inference timing |
| `experiments.py` | every experiment (one function each, with a docstring) and the final configs `BEST_CNN`, `BEST_MLP` |
| `plots.py` | figure helpers (median + min/max over seeds, labelled axes with units) |
| `profile_training.py` | torch.profiler / perfetto traces |
| `inference_benchmark.py` | fp32 / bf16 / int8 / threads inference comparison |
| `results/` | raw results (CSV, one row per run), training curves (JSON), profiler tables, logs |
| `images/` | all figures |
