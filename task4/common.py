"""
Shared code for task 2.4: compression of a trained Food-101 classifier.

Objective (ML vocabulary): supervised multiclass image classification,
101 classes (dishes). Inputs are RGB photos, resized to 224x224
(3 x 224 x 224 = 150 528 features, pixel intensities in [0, 255]).
Output: one of 101 classes (the network outputs 101 logits).
Samples: 75 750 train images (750 / class), 25 250 test images (250 / class).

We start from networks that were already fine-tuned on Food-101 (the
"reference" / teacher models) and compress them: fewer parameters, smaller
size in memory, lower inference time, while keeping the test accuracy close
to the reference.

This module contains: data access (preprocessed uint8 memmaps), model
loading, evaluation (accuracy), size and latency measurement.
"""

from __future__ import annotations

import io
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
HF_CACHE = DATA_DIR / "hf"
RESULTS_DIR = ROOT / "results"
IMAGES_DIR = ROOT / "images"
CKPT_DIR = ROOT / "checkpoints"
for _d in (RESULTS_DIR, IMAGES_DIR, CKPT_DIR):
    _d.mkdir(exist_ok=True)

NUM_CLASSES = 101
IMG_SIZE = 224

# Hugging Face models already fine-tuned on Food-101 (the "reference" networks).
TEACHERS = {
    "vit_b16": "nateraw/food",  # ViT-B/16, ImageNet-21k pretrained, 86M params
    "swin_b": "skylord/swin-finetuned-food101",  # Swin-B, 87M params
}

# PyTorch default = 16 threads (8 cores x SMT); measured 733 vs 580 GFLOP/s with 8 threads.
torch.set_num_threads(os.cpu_count())


# --------------------------------------------------------------------------- data


def load_split(split: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Return (images, labels) for split in {"train", "test"}.
    images: uint8 memmap of shape (N, 224, 224, 3), labels: int64 array (N,).
    Produced once by prepare_data.py.
    """
    x = np.load(DATA_DIR / f"{split}_224.npy", mmap_mode="r")
    y = np.load(DATA_DIR / f"{split}_labels.npy")
    return x, y


def val_test_indices(n_val_per_class: int = 50, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """
    Split the official Food-101 test set (250 images / class) into
      - validation: 50 / class = 5 050 images, used for EVERY choice we make
        (which layers to drop, distillation hyperparameters, best epoch...)
      - test:      200 / class = 20 200 images, only used to report scores.

    Why not take the validation set from the train set? Because the reference
    networks were fine-tuned on the whole train set: their accuracy on train
    images is inflated (memorised), so a validation set carved out of train
    would not measure generalisation. The official test images were seen by
    nobody, so splitting them gives a clean validation AND a clean test set.
    """
    _, y = load_split("test")
    rng = np.random.default_rng(seed)
    val = np.concatenate(
        [rng.choice(np.flatnonzero(y == c), n_val_per_class, replace=False) for c in range(NUM_CLASSES)]
    )
    mask = np.ones(len(y), dtype=bool)
    mask[val] = False
    return np.sort(val), np.flatnonzero(mask)


# Each teacher was fine-tuned with its own normalisation; students use ImageNet stats.
NORMS = {
    "half": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),  # ViT (google/vit-* processors)
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
}


def to_tensor(batch_u8: np.ndarray, norm: str, size: int = IMG_SIZE, dtype=torch.float32) -> torch.Tensor:
    """uint8 (B, H, W, 3) -> normalised float (B, 3, size, size)."""
    x = torch.from_numpy(np.ascontiguousarray(batch_u8)).permute(0, 3, 1, 2).float().div_(255)
    if size != x.shape[-1]:
        x = nn.functional.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    mean, std = NORMS[norm]
    x = (x - torch.tensor(mean).view(1, 3, 1, 1)) / torch.tensor(std).view(1, 3, 1, 1)
    return x.to(dtype)


# --------------------------------------------------------------------------- models


class HFWrapper(nn.Module):
    """
    Wrap a transformers image classifier so that forward(x) returns logits in the
    class order of the dataset. Some checkpoints index classes differently
    (nateraw/food swaps cheese_plate / cheesecake), so the outputs are reordered by
    class name.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model
        names = json.loads((DATA_DIR / "label_names.json").read_text())
        label2id = {v: int(k) for k, v in model.config.id2label.items()}
        perm = [label2id[n] for n in names]
        self.perm = None if perm == list(range(len(perm))) else perm

    def forward(self, x):
        logits = self.model(pixel_values=x).logits
        return logits if self.perm is None else logits[:, self.perm]


def load_teacher(name: str) -> tuple[nn.Module, str]:
    """Return (model in eval mode, normalisation key)."""
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    repo = TEACHERS[name]
    model = AutoModelForImageClassification.from_pretrained(repo, cache_dir=HF_CACHE).eval()
    proc = AutoImageProcessor.from_pretrained(repo, cache_dir=HF_CACHE)
    norm = "half" if tuple(proc.image_mean) == (0.5, 0.5, 0.5) else "imagenet"
    return HFWrapper(model), norm


def check_label_order(model: nn.Module, norm: str, n_per_class: int = 10) -> None:
    """
    Sanity check of the class mapping on real images of the classes the checkpoints
    disagree on (cheese_plate=16, cheesecake=17) and two others.
    """
    _, y = load_split("train")
    for c in (0, 16, 17, 100):
        idx = np.flatnonzero(y == c)[:n_per_class]
        acc = evaluate(model, "train", idx, norm, verbose=False)
        print(f"    class {c}: accuracy {acc:.2f} on {n_per_class} train images")
        assert acc >= 0.7, "class mapping looks wrong"


# --------------------------------------------------------------------------- evaluation


@torch.inference_mode()
def predict_logits(
    model: nn.Module,
    split: str,
    indices: np.ndarray,
    norm: str,
    size: int = IMG_SIZE,
    batch_size: int = 64,
    autocast_bf16: bool = False,
    verbose: bool = True,
) -> np.ndarray:
    """Logits (N, 101) of the model on split[indices]."""
    model.eval()
    x, _ = load_split(split)
    out = []
    t0 = time.perf_counter()
    for i in range(0, len(indices), batch_size):
        idx = indices[i : i + batch_size]
        xb = to_tensor(x[idx], norm, size)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast_bf16):
            out.append(model(xb).float())
        if verbose and (i // batch_size) % 50 == 0:
            done = i + len(idx)
            print(f"    {done}/{len(indices)}  {done / (time.perf_counter() - t0):.1f} img/s", flush=True)
    return torch.cat(out).numpy()


def accuracy(logits: np.ndarray, labels: np.ndarray) -> float:
    return float((logits.argmax(1) == labels).mean())


def evaluate(model, split, indices, norm, **kw) -> float:
    _, y = load_split(split)
    return accuracy(predict_logits(model, split, indices, norm, **kw), y[indices])


# --------------------------------------------------------------------------- size / speed


def count_params(model: nn.Module, nonzero: bool = False) -> int:
    """Number of parameters (or of non-zero parameters, for pruned models)."""
    total = 0
    for p in model.state_dict().values():
        if isinstance(p, torch.Tensor) and p.is_floating_point():
            total += int((p != 0).sum()) if nonzero else p.numel()
    # quantized linear layers store their weights in packed params, count them too
    for m in model.modules():
        if hasattr(m, "_packed_params") and hasattr(m, "weight"):
            w, b = m.weight(), m.bias()
            total += int((w.dequantize() != 0).sum()) if nonzero else w.numel()
            if b is not None:
                total += int((b != 0).sum()) if nonzero else b.numel()
    return total


def serialized_size_mb(model: nn.Module) -> float:
    """Size of the saved state_dict on disk (MB, 1 MB = 1e6 bytes)."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes / 1e6


def zipped_size_mb(model: nn.Module) -> float:
    """Size of the state_dict after generic compression (relevant for pruned = mostly-zero weights)."""
    import zipfile

    with tempfile.TemporaryDirectory() as d:
        raw = Path(d) / "m.pt"
        torch.save(model.state_dict(), raw)
        z = Path(d) / "m.zip"
        with zipfile.ZipFile(z, "w", compression=zipfile.ZIP_LZMA) as zf:
            zf.write(raw, "m.pt")
        return z.stat().st_size / 1e6


@torch.inference_mode()
def measure_latency(
    model: nn.Module,
    size: int = IMG_SIZE,
    batch_size: int = 1,
    n_runs: int = 30,
    autocast_bf16: bool = False,
) -> float:
    """Median wall-clock time (ms) of one forward pass on a batch of random images."""
    model.eval()
    x = torch.randn(batch_size, 3, size, size)
    times = []
    for i in range(n_runs + 5):
        t0 = time.perf_counter()
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast_bf16):
            model(x)
        if i >= 5:  # warm-up
            times.append(time.perf_counter() - t0)
    return 1000 * float(np.median(times))


@torch.inference_mode()
def measure_throughput(model: nn.Module, size: int = IMG_SIZE, batch_size: int = 32, n_runs: int = 5, **kw) -> float:
    """Images per second when predicting batches of `batch_size` images."""
    ms = measure_latency(model, size, batch_size, n_runs, **kw)
    return 1000 * batch_size / ms


def full_report(
    csv_name: str,
    model: nn.Module,
    norm: str,
    info: dict,
    size: int = IMG_SIZE,
    autocast_bf16: bool = False,
    eval_test: bool = True,
    size_mb: float | None = None,
    measure_speed: bool = True,
    save_logits: str | None = None,
) -> dict:
    """
    Evaluate a (compressed) model and append one row to results/<csv_name>:
      val_acc, test_acc     accuracy on the validation / test split (see val_test_indices)
      params, nonzero       number of (non-zero) parameters
      size_mb               size of the saved weights (MB); can be overridden (theoretical size)
      zip_mb                size after LZMA compression (meaningful for pruned models)
      latency_ms            single image (batch 1) prediction time, median (ms)
      throughput            images / s with batches of 32
    """
    val_idx, test_idx = val_test_indices()
    idx = np.concatenate([val_idx, test_idx]) if eval_test else val_idx
    t0 = time.perf_counter()
    logits = predict_logits(model, "test", idx, norm, size, autocast_bf16=autocast_bf16, verbose=False)
    eval_s = time.perf_counter() - t0
    _, y = load_split("test")
    row = dict(info)
    row["val_acc"] = accuracy(logits[: len(val_idx)], y[val_idx])
    row["test_acc"] = accuracy(logits[len(val_idx) :], y[test_idx]) if eval_test else float("nan")
    row["params"] = count_params(model)
    row["nonzero"] = count_params(model, nonzero=True)
    row["size_mb"] = size_mb if size_mb is not None else serialized_size_mb(model)
    row["zip_mb"] = zipped_size_mb(model)
    if measure_speed:
        row["latency_ms"] = measure_latency(model, size, 1, 30, autocast_bf16=autocast_bf16)
        row["throughput"] = measure_throughput(model, size, 32, 5, autocast_bf16=autocast_bf16)
    row["eval_seconds"] = eval_s
    if save_logits:
        (DATA_DIR / "logits").mkdir(exist_ok=True)
        np.save(DATA_DIR / "logits" / f"{save_logits}.npy", logits)
    append_row(csv_name, row)
    return row


def append_row(csv_name: str, row: dict) -> None:
    """Append one result row to results/<csv_name> (creates the header if needed)."""
    import pandas as pd

    path = RESULTS_DIR / csv_name
    df = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        if list(old.columns) != list(df.columns):  # different keys: rewrite with the union of columns
            df = pd.concat([old, df], ignore_index=True)
            df.to_csv(path, index=False)
            print("  ->", row, flush=True)
            return
    df.to_csv(path, mode="a", header=not path.exists(), index=False)
    print("  ->", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
