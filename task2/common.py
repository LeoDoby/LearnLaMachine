"""
Shared code for task 2.2: data loading, models, and the timed training loop.

Objective (ML vocabulary): supervised multiclass classification. Inputs are
28x28 grey-level images (784 features, integer pixel intensities in [0, 255]),
outputs are one of 10 classes (digits 0-9). 60 000 training samples,
10 000 test samples.

What is timed (the "learning procedure" of the subject):
    data loading (read .npy from disk + preprocessing into tensors)
  + model construction + optimisation steps
  + periodic test-set evaluations used to decide when to stop.
Training stops as soon as the test accuracy reaches TARGET_ACCURACY.

Inference time is measured separately, after training, on the trained model.
"""

from __future__ import annotations

import contextlib
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
IMAGES_DIR = ROOT / "images"
TRACES_DIR = ROOT / "traces"
TARGET_ACCURACY = 0.97

PRECISION_DTYPES = {
    "fp64": torch.float64,
    "fp32": torch.float32,
    "bf16_autocast": torch.float32,  # weights/data in fp32, matmuls/convs in bf16
    "bf16": torch.bfloat16,  # everything (weights, data, optimizer state) in bf16
}


# --------------------------------------------------------------------------- data


def load_mnist(normalize: str = "scale", dtype: torch.dtype = torch.float32):
    """
    Load MNIST from the .npy files and preprocess it into tensors of shape
    (N, 1, 28, 28).

    normalize:
        "none"        raw intensities in [0, 255]
        "scale"       x / 255, values in [0, 1] (course preprocessing)
        "standardize" (x / 255 - mean) / std, mean and std computed on the train set
    """
    x_train = torch.from_numpy(np.load(DATA_DIR / "x_train.npy"))
    y_train = torch.from_numpy(np.load(DATA_DIR / "y_train.npy")).long()
    x_test = torch.from_numpy(np.load(DATA_DIR / "x_test.npy"))
    y_test = torch.from_numpy(np.load(DATA_DIR / "y_test.npy")).long()

    x_train = x_train.unsqueeze(1).to(dtype)
    x_test = x_test.unsqueeze(1).to(dtype)
    if normalize in ("scale", "standardize"):
        x_train /= 255
        x_test /= 255
    if normalize == "standardize":
        mean, std = x_train.mean(), x_train.std()
        x_train = (x_train - mean) / std
        x_test = (x_test - mean) / std
    elif normalize not in ("none", "scale"):
        raise ValueError(normalize)
    return x_train, y_train, x_test, y_test


def tensor_batches(x, y, batch_size: int, generator: torch.Generator):
    """Shuffle once per epoch, then slice batches directly from the preloaded tensors."""
    perm = torch.randperm(len(x), generator=generator)
    for start in range(0, len(x), batch_size):
        idx = perm[start : start + batch_size]
        yield x[idx], y[idx]


def make_batch_iterator(loader: str, x, y, batch_size: int, generator: torch.Generator):
    """
    loader:
        "dataloader"     torch DataLoader over a TensorDataset (per-sample __getitem__
                         + collate, the textbook pytorch pipeline)
        "dataloader_w4"  same with 4 worker processes
        "tensor"         manual batching by fancy-indexing the preloaded tensors
    Returns a function that yields the batches of one epoch.
    """
    if loader == "tensor":
        return lambda: tensor_batches(x, y, batch_size, generator)
    workers = {"dataloader": 0, "dataloader_w4": 4}[loader]
    dl = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, y),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=workers,
        persistent_workers=workers > 0,
    )
    return lambda: iter(dl)


# ------------------------------------------------------------------------- models


def build_model(name: str) -> nn.Module:
    """
    logreg          multinomial logistic regression (linear model)
    mlp_<h>         784 -> h -> 10, ReLU
    mlp_<h>_bn      same with batch normalization after the hidden layer
    cnn_course      pytorch port of the course Keras model
                    (Conv 28x3x3 -> MaxPool 2 -> Dense 128 ReLU -> Dropout 0.2 -> Dense 10)
    cnn_course_bn   same with batch normalization (Ioffe & Szegedy, 2015)
    """
    if name == "logreg":
        return nn.Sequential(nn.Flatten(), nn.Linear(784, 10))
    if name.startswith("mlp_"):
        parts = name.split("_")
        hidden = int(parts[1])
        bn = parts[-1] == "bn"
        layers = [nn.Flatten(), nn.Linear(784, hidden, bias=not bn)]
        if bn:
            layers.append(nn.BatchNorm1d(hidden))
        layers += [nn.ReLU(), nn.Linear(hidden, 10)]
        return nn.Sequential(*layers)
    if name == "cnn_course":
        return nn.Sequential(
            nn.Conv2d(1, 28, kernel_size=3),  # no activation, as in the Keras model
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(28 * 13 * 13, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 10),
        )
    if name == "cnn_course_bn":
        return nn.Sequential(
            nn.Conv2d(1, 28, kernel_size=3, bias=False),
            nn.BatchNorm2d(28),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(28 * 13 * 13, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 10),
        )
    raise ValueError(name)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def build_optimizer(name: str, params, lr: float) -> torch.optim.Optimizer:
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr)
    if name == "sgd_momentum":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=True)
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr)
    raise ValueError(name)


# ----------------------------------------------------------------- run definition


@dataclass
class RunConfig:
    """One point of the experiment grid. Defaults = course baseline."""

    model: str = "cnn_course"
    optimizer: str = "adam"
    lr: float = 1e-3
    batch_size: int = 32
    loader: str = "dataloader"
    precision: str = "fp32"
    normalize: str = "scale"
    scheduler: str = "constant"  # "constant" | "onecycle"
    cycle_epochs: float = 1.0  # length of the one-cycle schedule, in epochs
    num_threads: int = 0  # 0 = pytorch default (one thread per physical core)
    compile: bool = False
    channels_last: bool = False  # NHWC memory layout (found via profiling: speeds up max-pool / conv)
    eval_every_samples: int = 5000  # test accuracy is checked every ~5000 training samples
    max_epochs: int = 10
    max_steps: int = 0  # 0 = unlimited (used by the profiler to record a fixed number of steps)
    time_budget_s: float = 60.0  # give up after this wall time
    target: float = TARGET_ACCURACY
    seed: int = 0


@dataclass
class RunResult:
    reached: bool = False
    time_total_s: float = math.nan  # time to target (data + train + eval)
    time_data_s: float = math.nan
    time_train_s: float = math.nan
    time_eval_s: float = math.nan
    steps: int = 0
    samples_seen: int = 0
    epochs: float = 0.0
    test_accuracy: float = math.nan  # last measured test accuracy
    n_params: int = 0
    infer_test_ms: float = math.nan  # time to predict the 10 000 test images (one pass)
    infer_single_ms: float = math.nan  # latency for one image (batch of 1)
    error: str = ""
    curve: list = field(default_factory=list)  # [(elapsed_s, samples_seen, test_acc)]


def autocast_ctx(precision: str):
    if precision == "bf16_autocast":
        return torch.autocast(device_type="cpu", dtype=torch.bfloat16)
    return contextlib.nullcontext()


@torch.inference_mode()
def evaluate(model: nn.Module, x, y, precision: str, batch: int = 2500) -> float:
    model.eval()
    correct = 0
    with autocast_ctx(precision):
        for start in range(0, len(x), batch):
            logits = model(x[start : start + batch])
            correct += (logits.argmax(1) == y[start : start + batch]).sum().item()
    model.train()
    return correct / len(x)


@torch.inference_mode()
def measure_inference(model: nn.Module, x, precision: str, repeats_full: int = 3, repeats_single: int = 200):
    """Median wall times (ms): full test set in batches of 2500, and a single image."""
    model.eval()
    with autocast_ctx(precision):
        full = []
        for _ in range(repeats_full + 1):
            t = time.perf_counter()
            for start in range(0, len(x), 2500):
                model(x[start : start + 2500])
            full.append(time.perf_counter() - t)
        single_x = x[:1]
        for _ in range(10):
            model(single_x)
        single = []
        for i in range(repeats_single):
            t = time.perf_counter()
            model(x[i : i + 1])
            single.append(time.perf_counter() - t)
    model.train()
    return 1000 * float(np.median(full[1:])), 1000 * float(np.median(single))


def train_until_target(cfg: RunConfig, measure_infer: bool = True, profiler=None) -> RunResult:
    """
    Run the full timed learning procedure for one configuration.
    `profiler`, if given, is a torch.profiler.profile object that is stepped
    after every optimisation step.
    """
    res = RunResult()
    previous_threads = torch.get_num_threads()
    if cfg.num_threads:
        torch.set_num_threads(cfg.num_threads)
    torch.manual_seed(cfg.seed)
    generator = torch.Generator().manual_seed(cfg.seed)
    try:
        t_start = time.perf_counter()

        # ---- data loading (timed)
        with torch.profiler.record_function("data_loading"):
            x_train, y_train, x_test, y_test = load_mnist(cfg.normalize, PRECISION_DTYPES[cfg.precision])
            if cfg.channels_last:
                x_train = x_train.contiguous(memory_format=torch.channels_last)
                x_test = x_test.contiguous(memory_format=torch.channels_last)
        res.time_data_s = time.perf_counter() - t_start

        # ---- model / optimizer construction (timed, counted as training)
        model = build_model(cfg.model).to(PRECISION_DTYPES[cfg.precision])
        if cfg.channels_last:
            model = model.to(memory_format=torch.channels_last)
        res.n_params = count_parameters(model)
        optimizer = build_optimizer(cfg.optimizer, model.parameters(), cfg.lr)
        steps_per_epoch = math.ceil(len(x_train) / cfg.batch_size)
        scheduler = None
        sched_steps = 0
        if cfg.scheduler == "onecycle":
            sched_steps = max(2, int(cfg.cycle_epochs * steps_per_epoch))
            scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=cfg.lr, total_steps=sched_steps)
        forward = torch.compile(model) if cfg.compile else model
        loss_fn = nn.CrossEntropyLoss()
        epoch_batches = make_batch_iterator(cfg.loader, x_train, y_train, cfg.batch_size, generator)
        eval_every = max(1, round(cfg.eval_every_samples / cfg.batch_size))

        eval_time = 0.0
        done = False
        for _epoch in range(cfg.max_epochs):
            batches = epoch_batches()
            while True:
                with torch.profiler.record_function("batch_fetch"):
                    batch = next(batches, None)
                if batch is None:
                    break
                xb, yb = batch
                with torch.profiler.record_function("forward"), autocast_ctx(cfg.precision):
                    loss = loss_fn(forward(xb), yb)
                with torch.profiler.record_function("backward"):
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                with torch.profiler.record_function("optimizer_step"):
                    optimizer.step()
                    if scheduler is not None and res.steps < sched_steps - 1:
                        scheduler.step()
                res.steps += 1
                res.samples_seen += len(xb)
                if profiler is not None:
                    profiler.step()

                if res.steps % eval_every == 0 or res.steps % steps_per_epoch == 0:
                    t_eval = time.perf_counter()
                    with torch.profiler.record_function("evaluation"):
                        acc = evaluate(forward, x_test, y_test, cfg.precision)
                    eval_time += time.perf_counter() - t_eval
                    elapsed = time.perf_counter() - t_start
                    res.test_accuracy = acc
                    res.curve.append((elapsed, res.samples_seen, acc))
                    if acc >= cfg.target:
                        res.reached = True
                        done = True
                    elif not math.isfinite(loss.item()):
                        res.error = "diverged (nan loss)"
                        done = True
                    elif elapsed > cfg.time_budget_s:
                        res.error = "time budget exceeded"
                        done = True
                if cfg.max_steps and res.steps >= cfg.max_steps:
                    res.error = res.error or "max steps reached"
                    done = True
                if done:
                    break
            if done:
                break

        total = time.perf_counter() - t_start
        res.epochs = res.samples_seen / len(x_train)
        res.time_eval_s = eval_time
        res.time_train_s = total - res.time_data_s - eval_time
        if res.reached:
            res.time_total_s = total
        elif not res.error:
            res.error = "max epochs reached"

        if measure_infer:
            res.infer_test_ms, res.infer_single_ms = measure_inference(forward, x_test, cfg.precision)
    except Exception as exc:  # noqa: BLE001 - we want to record any failure (e.g. torch.compile)
        message = (str(exc).splitlines() or [""])[0][:200]
        res.error = f"{type(exc).__name__}: {message}"
    finally:
        torch.set_num_threads(previous_threads)
    return res


def result_row(cfg: RunConfig, res: RunResult) -> dict:
    row = asdict(cfg)
    row.update({k: v for k, v in asdict(res).items() if k != "curve"})
    return row


def describe(cfg: RunConfig, res: RunResult) -> str:
    status = f"{res.time_total_s:6.2f}s" if res.reached else f"FAIL ({res.error})"
    return (
        f"{cfg.model:14s} {cfg.optimizer:12s} lr={cfg.lr:<8g} bs={cfg.batch_size:<5d} "
        f"{cfg.loader:13s} {cfg.precision:13s} {cfg.normalize:11s} {cfg.scheduler:8s} "
        f"thr={cfg.num_threads:<2d} seed={cfg.seed} -> {status} "
        f"(acc={res.test_accuracy:.4f}, epochs={res.epochs:.2f}, data={res.time_data_s:.2f}s, "
        f"eval={res.time_eval_s:.2f}s)"
    )
