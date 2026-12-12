"""
Inference-time benchmark of trained models.

Each model is first trained to the 0.97 target (best training settings), then
several inference variants are measured on the 10 000 test images:
    fp32            eager pytorch, float32
    bf16_autocast   matmuls / convolutions in bfloat16 (AVX512-BF16 on Zen 4)
    int8_dynamic    dynamic int8 quantization of the Linear layers
    fp32_1thread    float32 with a single CPU thread
For every variant: test accuracy, model size on disk, single-image latency,
and throughput as a function of the inference batch size.

Outputs: results/inference.csv, images/inference_latency.png, images/inference_throughput.png
Usage:   uv run inference_benchmark.py
"""

from __future__ import annotations

import contextlib
import io
import time
from dataclasses import replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from common import IMAGES_DIR, RESULTS_DIR, build_model, load_mnist
from experiments import REFERENCE

MODELS = ["mlp_128", "mlp_128_bn", "cnn_course", "cnn_course_bn"]
BATCH_SIZES = [1, 16, 128, 1024, 10000]


def train_model(name: str) -> torch.nn.Module:
    """Train with the same loop as the experiments and return the trained module."""
    import common

    captured = {}
    original = common.build_model

    def capture(n):
        captured["model"] = original(n)
        return captured["model"]

    common.build_model = capture
    try:
        # constant learning rate: robust for every model (a one-cycle schedule ends with lr ~ 0)
        cfg = replace(REFERENCE, model=name, batch_size=128, lr=3e-3, max_epochs=20)
        res = common.train_until_target(cfg, measure_infer=False)
    finally:
        common.build_model = original
    print(f"trained {name}: reached={res.reached} acc={res.test_accuracy:.4f} in {res.time_total_s:.2f}s")
    return captured["model"].eval()


def quantize_int8(model: torch.nn.Module):
    try:
        from torch.ao.quantization import quantize_dynamic

        return quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    except Exception as exc:  # noqa: BLE001
        print(f"int8 dynamic quantization unavailable: {exc}")
        return None


def model_size_kb(model: torch.nn.Module) -> float:
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.tell() / 1024


@torch.inference_mode()
def timed_pass(model, x, batch: int, ctx_factory) -> float:
    """Wall time (s) to predict all of x with the given batch size (median of a few repeats)."""
    n_images = len(x) if batch >= 128 else min(len(x), 50 * batch)  # small batches: fewer images
    times = []
    for _ in range(4):
        with ctx_factory():
            t = time.perf_counter()
            for start in range(0, n_images, batch):
                model(x[start : start + batch])
            times.append((time.perf_counter() - t) / n_images)
    return float(np.median(times[1:]))  # seconds per image


@torch.inference_mode()
def accuracy(model, x, y, ctx_factory) -> float:
    with ctx_factory():
        return float((model(x).argmax(1) == y).float().mean())


def main() -> None:
    _, _, x_test, y_test = load_mnist("scale")
    no_ctx = contextlib.nullcontext
    bf16 = lambda: torch.autocast("cpu", dtype=torch.bfloat16)  # noqa: E731
    default_threads = torch.get_num_threads()
    rows = []
    for name in MODELS:
        model = train_model(name)
        variants = {"fp32": (model, no_ctx, default_threads), "bf16_autocast": (model, bf16, default_threads)}
        q = quantize_int8(model)
        if q is not None:
            variants["int8_dynamic"] = (q, no_ctx, default_threads)
        variants["fp32_1thread"] = (model, no_ctx, 1)
        for vname, (m, ctx, threads) in variants.items():
            torch.set_num_threads(threads)
            acc = accuracy(m, x_test, y_test, ctx)
            size = model_size_kb(m)
            for bs in BATCH_SIZES:
                s_per_img = timed_pass(m, x_test, bs, ctx)
                rows.append({"model": name, "variant": vname, "batch_size": bs, "test_accuracy": acc,
                             "size_kb": size, "us_per_image": 1e6 * s_per_img,
                             "images_per_s": 1 / s_per_img, "batch_latency_ms": 1000 * s_per_img * bs})
            print(f"  {name:14s} {vname:14s} acc={acc:.4f} size={size:8.1f} kB "
                  f"latency(bs=1)={rows[-len(BATCH_SIZES)]['batch_latency_ms']:.3f} ms "
                  f"throughput(bs=10000)={rows[-1]['images_per_s']:.0f} img/s")
        torch.set_num_threads(default_threads)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "inference.csv", index=False)

    fig, axes = plt.subplots(1, len(MODELS), figsize=(4 * len(MODELS), 4), sharey=True)
    for ax, name in zip(axes, MODELS):
        for vname, sub in df[df["model"] == name].groupby("variant", sort=False):
            ax.plot(sub["batch_size"], sub["images_per_s"], marker="o", label=vname)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("inference batch size (images)")
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("throughput (images / s)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Inference throughput on the 10 000 test images (Ryzen 7 7700X, CPU)", fontsize=10)
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "inference_throughput.png", dpi=130)
    plt.close(fig)

    single = df[df["batch_size"] == 1].pivot(index="model", columns="variant", values="batch_latency_ms").loc[MODELS]
    ax = single.plot.bar(figsize=(9, 4.5), rot=0)
    ax.set_xlabel("model")
    ax.set_ylabel("latency for one image, batch of 1 (ms)")
    ax.set_title("Single-image inference latency (median)", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "inference_latency.png", dpi=130)


if __name__ == "__main__":
    main()
