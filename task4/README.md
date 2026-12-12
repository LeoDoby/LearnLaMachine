# Task 2.4 — Compression of a Food-101 classifier

**Goal:** starting from networks already trained on Food-101, find models that are much **smaller**
(memory, number of parameters) and **faster** (inference time) while keeping a **test accuracy close to
the best networks**. We compare quantization, pruning (unstructured and structured) and knowledge
distillation, then study the trade-off between the amount of compression and the test score.

**Headline results** (test accuracy on 20 200 held-out images, CPU latency for one image):

| model | test acc. | parameters | size | latency | vs. best reference |
|---|---|---|---|---|---|
| Swin-B fp32 (best reference) | **92.0 %** | 86.8 M | 348 MB | 68 ms | — |
| **Swin-B + int8 dynamic quantization** | **91.8 %** | 86.8 M | **90 MB** | **42 ms** | −0.2 pt, **3.9× smaller**, 1.6× faster |
| ViT-B + bf16 weights | 89.2 % | 85.9 M | 172 MB | 30 ms | same score as ViT-B fp32, 2× smaller, 2.1× faster |
| **MobileNetV3-L distilled from Swin-B (bf16)** | **83.4 %** | **4.4 M** | **8.8 MB** | 9 ms | −8.6 pt, **39× smaller**, 20× fewer params |
| MobileNetV3-L distilled from Swin-B (fp32) | 83.6 % | 4.4 M | 17.5 MB | **7 ms** | −8.4 pt, 20× smaller, **9.5× faster** |
| MobileNetV3-S distilled from Swin-B (bf16) | 73.9 % | 1.6 M | 3.3 MB | 7 ms | −18 pt, **104× smaller** |

![size trade-off](images/tradeoff_size.png)
![latency trade-off](images/tradeoff_latency.png)

---

## 1. Problem definition

- **Task:** supervised multiclass classification, **101 classes** (dishes: `apple_pie`, `baby_back_ribs`, …, `waffles`).
- **Inputs:** RGB photos of food, resized to 224×224 → **150 528 features** (3 colour channels × 224 × 224
  pixel intensities in [0, 255]), then normalised with the mean/std each model was trained with.
- **Output:** the predicted class (the networks output 101 logits).
- **Samples:** 75 750 train images (750 per class), 25 250 official test images (250 per class).
  The train labels are known to be noisy (the dataset authors did not clean them); the test images were cleaned.
- **Score:** accuracy (fraction of correctly classified images).
- **Compression metrics:** number of parameters, size of the saved weights (MB, 1 MB = 10⁶ bytes),
  latency (ms to predict 1 image) and throughput (images/s with batches of 32).

## 2. Hardware and software

| | |
|---|---|
| CPU | AMD Ryzen 7 7700X (Zen 4), 8 cores / 16 threads, AVX-512 with BF16 and VNNI (int8) instructions |
| RAM | 32 GB |
| GPU | AMD RX 5700 XT — **not used**: PyTorch has no backend for this GPU on Windows |
| Software | Python 3.13, PyTorch 2.15 (CPU, oneDNN backend), torchvision 0.29, transformers 5.25 |

Everything (evaluation, training) runs on the CPU, with 16 threads. On this machine, one pass of ViT-B over the
25 250 test images takes ~30 min in fp32, so the compute budget shaped the protocol below.

## 3. Protocol

### 3.1 Reference networks
Two networks already fine-tuned on Food-101 were downloaded from Hugging Face:

| name | architecture | source | pre-training |
|---|---|---|---|
| `vit_b16` | ViT-B/16 (Dosovitskiy et al. 2021), 12 transformer blocks | `nateraw/food` | ImageNet-21k |
| `swin_b` | Swin-B (Liu et al. 2021), 24 blocks in 4 stages | `skylord/swin-finetuned-food101` | ImageNet-22k |

Pitfall found on the way: the two checkpoints do not use the same class indices (`nateraw/food` swaps
`cheese_plate` and `cheesecake`). The outputs are reordered by class *name* (`common.HFWrapper`) and checked on
real images before any evaluation.

### 3.2 Validation / test split
The networks were fine-tuned on **all** the train images; a validation set carved from the train set would
therefore be memorised (Swin-B reaches 97.8 % on train images vs 92.0 % on test). Instead, the official test set is
split in two, stratified by class:
- **validation: 50 images / class = 5 050 images** — used for **every choice** (sparsity, which layers to drop,
  best epoch, evaluation resolution of the students…);
- **test: 200 images / class = 20 200 images** — used **only to report** the final scores.

Standard error of a test accuracy around 90 %: √(0.9·0.1/20 200) ≈ **0.2 point** (0.4–0.5 point on validation).

### 3.3 Measurements
- Accuracy in **fp32** for every final model (val + test). The long sweeps (number of bits, sparsity, number of
  blocks) are run on the **validation set only** with **bf16 compute** to halve their cost: this is justified by
  §4.1 (bf16 changes ViT-B's accuracy by 0.0 point on test).
- **Size** = size of the saved `state_dict` (what you would ship). For the simulated k-bit quantization the size
  is computed: k bits per weight + one fp16 scale per channel/group + the other parameters in fp32.
  `zip_mb` = size after LZMA compression, which is where pruned zeros become visible.
- **Latency** = median of 30 forward passes on 1 image (after 5 warm-up passes); **throughput** = images/s
  with batches of 32. Same machine, same 16 threads, one model at a time.

## 4. Methods and results

All CSVs (one row per model) are in [results/](results/), the full summary in
[results/summary.csv](results/summary.csv), all figures in [images/](images/).

### 4.0 Reference networks — `reference.py`

| model | val acc. | **test acc.** | parameters | size | latency | throughput |
|---|---|---|---|---|---|---|
| ViT-B/16 | 88.9 % | **89.2 %** | 85.9 M | 344 MB | 63 ms | 17 img/s |
| Swin-B | 91.7 % | **92.0 %** | 86.8 M | 348 MB | 68 ms | 15 img/s |

These match the accuracies published with the checkpoints (89.1 % and 92.1 % on the full official test set),
which validates the pipeline (preprocessing, class order). Swin-B is the "optimal performance" target;
ViT-B is the network whose internals we study (its 12 identical blocks of `Linear` layers make the methods easy
to isolate).

### 4.1 Post-training quantization — `quantization.py`
Quantization stores each weight with fewer bits. *Post-training*: no retraining at all.
- **bf16**: every weight is stored as a 16-bit "brain float" (same exponent range as fp32, 8 bits of mantissa),
  and the computation runs in bf16 (native on Zen 4).
- **int8 dynamic** (Jacob et al. 2018): the weights of every `Linear` layer are stored as 8-bit integers with one
  scale per output channel, *w ≈ s·q*. At inference the activations are quantized on the fly, the matrix product runs
  in integers (VNNI instructions), and the result is rescaled. In ViT-B about 99 % of the weights and almost all of
  the compute are in `Linear` layers, so this covers almost the whole network.

| model | method | test acc. | size | latency | throughput |
|---|---|---|---|---|---|
| ViT-B | fp32 (reference) | 89.2 % | 344 MB | 63 ms | 17 img/s |
| ViT-B | bf16 | **89.2 %** | 172 MB | 30 ms | 39 img/s |
| ViT-B | int8 dynamic, per-channel | 87.6 % | 90 MB | 24 ms | 51 img/s |
| Swin-B | fp32 (reference) | 92.0 % | 348 MB | 68 ms | 15 img/s |
| Swin-B | int8 dynamic, per-channel | **91.8 %** | 90 MB | 42 ms | 29 img/s |

(ViT-B int8 with one scale per *matrix* instead of per channel: 86.9 % vs 87.1 % on validation.)

- **bf16 is free**: exactly the same test accuracy, half the size, 2.1× faster.
- **int8 is 3.9× smaller** and 1.6–2.6× faster. It costs **0.2 point for Swin-B but 1.6 points for ViT-B.** A
  plausible reason (not verified here): ViT activations contain a few very large values (outliers), which make a
  single int8 scale per activation tensor coarse for all the other values (see FQ-ViT, Lin et al. 2022;
  PTQ4ViT, Yuan et al. 2022).

**How many bits are really needed?** The ViT-B weights were rounded to *k* bits (simulation, `compress.fake_quantize`)
with one scale per output channel, or one scale per group of 64 weights:

![bits](images/quantization_bits.png)

| bits per weight | 8 | 6 | 4 | 3 | 2 |
|---|---|---|---|---|---|
| per-channel (val acc.) | 88.9 % | 89.0 % | 88.3 % | 53.0 % | — |
| group of 64 (val acc.) | — | — | 88.5 % | 85.7 % | 1.3 % |
| size | 89 MB | 67 MB | 46–49 MB | 36–38 MB | 27 MB |

Down to **4 bits (7× smaller than fp32) the accuracy stays within 0.6 point**. Below that, the rounding error
explodes; a finer scale (per group) rescues 3 bits, and 2 bits is random guessing (1/101 ≈ 1 %). On CPU no
kernel computes directly with 4-bit weights, so this part shows the *storage* potential only.

### 4.2 Unstructured magnitude pruning — `pruning.py`
Pruning sets weights to zero. Unstructured magnitude pruning (Han et al. 2015) removes the individual weights
with the smallest |w|, with one global threshold over all the `Linear` layers. No retraining.

![pruning](images/pruning.png)

| sparsity | 0 % | 10 % | 20 % | 30 % | 40 % | 50 % | 60 % | 70 % |
|---|---|---|---|---|---|---|---|---|
| magnitude (val acc.) | 89.0 % | 88.9 % | 88.6 % | 88.0 % | 85.6 % | 76.4 % | 32.1 % | 1.4 % |
| random weights (val acc.) | 89.0 % | 81.1 % | — | 1.3 % | — | 1.2 % | — | — |

- The **magnitude criterion matters**: removing 30 % of random weights destroys the network, while removing the
  30 % smallest ones costs 1 point. Small weights contribute little to the outputs.
- The selected sparsity (largest within 1 validation point) is **30 %**: **88.2 % test accuracy**.
- **But the model is not smaller nor faster**: zeros are still stored and multiplied in dense matrices (344 MB,
  58 ms). The gain only shows with a sparse or compressed format: **236 MB after LZMA** instead of 316 MB.
  Real speed-ups need sparse kernels or structured sparsity (whole rows, heads, blocks…).
- Pruning + int8 (the "Deep Compression" pipeline of Han et al. 2016): 86.6 % test, 90 MB, 66 MB compressed.
  Here it is dominated by int8 alone (87.6 %, same size).

![pruning size](images/pruning_zip.png)

### 4.3 Structured pruning: dropping transformer blocks — `layer_drop.py`
Almost all of ViT-B's cost is in 12 identical blocks, so removing whole blocks makes the network really smaller
and faster (6 blocks ≈ half the time). We follow the strategies of Sajjad et al. 2020: drop the *top* blocks
(close to the classifier), the *bottom* ones (close to the input), *alternate* blocks, or the *middle* ones.

![layer drop](images/layer_drop.png)

| blocks kept | 10 | 8 | 6 |
|---|---|---|---|
| drop top (val acc.) | 7.0 % | 2.7 % | 2.1 % |
| drop bottom | 1.0 % | 0.8 % | 1.4 % |
| drop alternate | 65.5 % | 40.1 % | 1.2 % |
| drop middle | 67.9 % | 8.3 % | 2.7 % |

- **Without retraining, dropping blocks is brutal**, much more than for the BERT language models of Sajjad et
  al. Removing *any* of the first blocks collapses the network (bottom → chance level, even with 10 blocks), and
  the last blocks are needed too (top). Every block works on the representation produced by the previous one, so
  the network is not robust to skipping one.
- **Recovery by distillation:** the best configuration on validation was fine-tuned for one pass over 24 240 train
  images (240/class, ~25 min of CPU) to imitate Swin-B (see §4.4):

| blocks kept | params | test acc. | size | latency | + int8: test acc. / size / latency |
|---|---|---|---|---|---|
| 12 (reference) | 85.9 M | 89.2 % | 344 MB | 63 ms | 87.6 % / 90 MB / 24 ms |
| 8 (alternate), + KD | 57.5 M | **79.7 %** (from 40 %) | 230 MB | 37 ms | 76.2 % / 61 MB / 16 ms |
| 6 (middle), + KD | 43.3 M | 43.3 % (from 3 %) | 173 MB | 27 ms | 43.0 % / 47 MB / 12 ms |

  The fine-tuning recovers a lot (40 % → 80 % for 8 blocks), but with this CPU budget it stays far below
  quantization. *Limitation:* with 6 blocks every strategy was at chance level zero-shot, so the choice of
  "middle" was essentially random. A real recovery would need several epochs over the full train set.

### 4.4 Knowledge distillation into small CNNs — `teacher_logits.py`, `distill.py`
Knowledge distillation (Hinton et al. 2015) trains a small *student* network to reproduce the outputs of a
large *teacher*. The loss mixes the usual cross-entropy on the labels and the KL divergence between the
teacher's and the student's output distributions, both "softened" by a temperature T:

  loss = α·T²·KL(softmax(z_teacher/T) ‖ softmax(z_student/T)) + (1−α)·CE(z_student, y),  with α = 0.9, T = 4.

The softened teacher distribution carries more information than a one-hot label: it says *which wrong classes
are plausible* (a `steak` that looks like `filet_mignon`). T = 4 also counteracts the over-confidence of the teacher
on the train images it has memorised (97.8 % train accuracy).

- **Teacher:** Swin-B (the best reference). Its logits on the 75 750 train images are computed **once** (bf16,
  43 min) and stored; the students then train against them (one teacher forward per step would cost more than the
  student itself on this CPU).
- **Students:** MobileNetV3-Large (4.4 M parameters) and MobileNetV3-Small (1.6 M) (Howard et al. 2019),
  ImageNet-pretrained, with a new 101-class output layer.
- **Training:** 4 epochs, AdamW (lr 10⁻³, weight decay 0.05), linear warm-up then cosine decay, batch 64, bf16,
  random-resized crops + horizontal flips, **160×160 images** (2× cheaper than 224). The best epoch and the
  evaluation resolution (160, 192 or 224) are chosen on validation. Training at low resolution and testing a bit
  higher helps (Touvron et al. 2019, "Fixing the train-test resolution discrepancy"): 82.2 % at 160 →
  **83.7 % at 192** → 82.4 % at 224 (validation, MobileNetV3-L KD).
- **Ablation:** the same student, same schedule, labels only (α = 0) — to measure what the teacher brings.

![curves](images/distillation_curves.png)

| student | teacher? | train time | val acc. | **test acc.** | params | size fp32 / bf16 | latency | throughput |
|---|---|---|---|---|---|---|---|---|
| MobileNetV3-L | Swin-B (KD) | 39 min | 83.7 % | **83.6 %** | 4.36 M | 17.5 / 8.8 MB | 7.1 ms | 337 img/s |
| MobileNetV3-L | none (labels only) | 40 min | 82.2 % | 82.8 % | 4.36 M | 17.5 / 8.8 MB | 7.0 ms | 334 img/s |
| MobileNetV3-S | Swin-B (KD) | 17 min | 75.0 % | 73.4 % | 1.63 M | 6.6 / 3.3 MB | 4.1 ms | 1 451 img/s |

- **Distillation gives the largest compression by far**: 20× fewer parameters, 9.5× faster, for −8.4 points
  vs Swin-B. In bf16: **8.8 MB (39× smaller)**, same accuracy (83.4 %), 2× the throughput (695 img/s).
- **The teacher helps, a little:** +0.8 point on test, +1.5 on validation, with the same network and
  schedule (one seed only). The gain is limited because (i) the teacher sees the *full* image while the student sees
  a random crop (the stored logits cannot follow the crop; Beyer et al. 2022 show that "consistent" teaching, where
  teacher and student see the same crop, plus long training, is what makes distillation shine), and (ii) only
  4 epochs.
- **Static int8 quantization of the students failed** (FX graph mode, weights *and* activations in int8,
  calibrated on 512 train images): MobileNetV3-L drops to 74–76 %, MobileNetV3-S collapses to 3.3 %, and both
  become **2× slower** (15 ms instead of 7). MobileNetV3 is known to be hard to quantize after training
  (depthwise convolutions, hard-swish activations, squeeze-and-excitation multiplications) and usually needs
  quantization-aware training. On this CPU the int8 path also seems to add quantize/dequantize conversions around
  unsupported operations. bf16 was used instead (`distill_bf16.py`).

## 5. Conclusions

- **Smallest model with a score "close to optimal": Swin-B + int8 dynamic quantization**:
  **91.8 % test accuracy (−0.2 point), 3.9× smaller (90 MB), 1.6× faster**, in one line of code, without
  retraining. Its 95 % confidence interval on unseen images of the same distribution is about ±0.4 point.
  bf16 is the other free win (exactly no loss on ViT-B, 2× smaller).
- **4 bits per weight** would keep ViT-B within 0.6 point at 7× compression, but needs dedicated kernels.
- **Unstructured pruning** keeps the score up to 30–40 % sparsity, but gives nothing in memory or speed without a
  sparse format — and it combines badly with int8 here.
- **Dropping blocks** gives real speed, but the network does not survive it without serious retraining. With
  one short fine-tuning: −9.5 points for 1.7× speed.
- **For a real size/speed jump, change the architecture: distillation into MobileNetV3-L** gives 83.6 % with
  20× fewer parameters and 9.5× less latency (39× smaller in bf16). The remaining 8-point gap is the price of a
  network 20× smaller trained for 40 min on a CPU.
- **Could these models be used?** Yes. Swin-B int8 for accuracy (42 ms per image, 29 images/s in batches: fine for an
  app). MobileNetV3-L distilled (7 ms, 8.8 MB) for a phone or embedded target, where ~83 % (5 out of 6 dishes right,
  over 101 classes) is useful. Expected accuracy on unseen data is the test accuracy ± ~0.5 point, *for photos
  similar to Food-101*.
- **What failed, and why:** zero-shot layer dropping (blocks are co-adapted), static int8 on MobileNetV3
  (activation quantization without QAT), 2–3-bit round-to-nearest (error too large).

**Next steps:** quantization-aware training of the student; distillation with consistent crops and more epochs;
GPTQ-style 4-bit quantization (error-compensating); combining distillation with structured pruning over several
epochs; exporting to ONNX Runtime for faster int8 CNN kernels.

## 6. Code

| file | role |
|---|---|
| [common.py](common.py) | data (uint8 memmaps), val/test split, model loading, evaluation, size and latency measurement |
| [compress.py](compress.py) | compression primitives: bf16, int8, k-bit simulation, magnitude pruning, block dropping |
| [prepare_data.py](prepare_data.py) | decode the Food-101 parquet files once into 224×224 uint8 arrays |
| [reference.py](reference.py) | §4.0 evaluate the reference networks |
| [quantization.py](quantization.py) | §4.1 bf16, int8, k-bit sweep |
| [pruning.py](pruning.py) | §4.2 magnitude / random pruning sweep, selected sparsity, + int8 |
| [teacher_logits.py](teacher_logits.py) | §4.4 teacher outputs on the train set (computed once) |
| [layer_drop.py](layer_drop.py) | §4.3 block dropping sweep + distillation recovery |
| [distill.py](distill.py) | §4.4 knowledge distillation (training loop, KD loss, int8 static) |
| [distill_bf16.py](distill_bf16.py) | §4.4 bf16 students |
| [plots.py](plots.py) | figures and `results/summary.csv` |
| [run_all.sh](run_all.sh) | the whole pipeline, resumable (~8 h on the CPU above) |

```bash
cd task4
uv sync
uv run python -c "from huggingface_hub import snapshot_download as d; \
  [d(m, allow_patterns=['*.json','*.bin','*.safetensors'], cache_dir='data/hf') for m in ['nateraw/food','skylord/swin-finetuned-food101']]; \
  d('ethz/food101', repo_type='dataset', allow_patterns=['data/*.parquet'], cache_dir='data/hf')"
bash run_all.sh
```

## References

- Hinton, Vinyals, Dean (2015). *Distilling the Knowledge in a Neural Network.*
- Han, Pool, Tran, Dally (2015). *Learning both Weights and Connections for Efficient Neural Networks.*
- Han, Mao, Dally (2016). *Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding.*
- Jacob et al. (2018). *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference.*
- Sajjad, Dalvi, Durrani, Nakov (2020). *On the Effect of Dropping Layers of Pre-trained Transformer Models.*
- Fan, Grave, Joulin (2019). *Reducing Transformer Depth on Demand with Structured Dropout.*
- Touvron, Vedaldi, Douze, Jégou (2019). *Fixing the train-test resolution discrepancy.*
- Beyer et al. (2022). *Knowledge distillation: A good teacher is patient and consistent.*
- Howard et al. (2019). *Searching for MobileNetV3.*
- Dosovitskiy et al. (2021). *An Image is Worth 16x16 Words (ViT)*; Liu et al. (2021). *Swin Transformer.*
- Lin et al. (2022). *FQ-ViT*; Yuan et al. (2022). *PTQ4ViT* — post-training quantization of vision transformers.
- Bossard, Guillaumin, Van Gool (2014). *Food-101 – Mining Discriminative Components with Random Forests.*
