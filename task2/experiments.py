"""
Task 2.2 experiments: isolate ONE factor of the learning pipeline at a time and
measure its effect on the time needed to reach 0.97 test accuracy (and on the
inference time of the resulting model).

Usage:
    uv run experiments.py all
    uv run experiments.py data_pipeline batch_size_lr --seeds 3

Each experiment writes results/<name>.csv (one row per run) and images/<name>*.png.
Every configuration is repeated over several seeds; plots show the median and
the min/max over seeds.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace

import pandas as pd

import plots
from common import (
    IMAGES_DIR,
    RESULTS_DIR,
    RunConfig,
    describe,
    result_row,
    train_until_target,
)

# Course baseline: Keras CNN ported to pytorch, Adam lr=1e-3, batch 32, torch DataLoader.
BASELINE = RunConfig()

# Reference for the one-factor-at-a-time experiments: baseline + preloaded-tensor
# batching (the clear winner of `data_pipeline`), so that every other factor is
# measured on a pipeline that is not dominated by data-loader overhead.
REFERENCE = replace(BASELINE, loader="tensor")

# Best combinations, chosen from the results of `final_tuning` (see README for the reasoning).
# Best pipeline keeping the course CNN (+ batch norm):
BEST_CNN = replace(
    REFERENCE,
    model="cnn_course_bn",
    optimizer="adam",
    lr=3e-3,
    batch_size=128,
    normalize="standardize",
    num_threads=16,
    channels_last=True,
    eval_every_samples=5000,
)
# Fastest pipeline overall (architecture changed to a small MLP + batch norm):
BEST_MLP = replace(
    REFERENCE,
    model="mlp_128_bn",
    optimizer="sgd_momentum",
    lr=0.3,
    batch_size=128,
    normalize="standardize",
    num_threads=16,
    eval_every_samples=10000,
)
BEST = BEST_MLP


REPLOT = False  # set by --replot: reuse results/<name>.csv instead of training again


def run_grid(name: str, configs: list[RunConfig], seeds: int) -> tuple[pd.DataFrame, dict]:
    """Run every config for `seeds` seeds, save results/<name>.csv and return it with the curves."""
    if REPLOT:
        with open(RESULTS_DIR / f"{name}_curves.json") as f:
            return pd.read_csv(RESULTS_DIR / f"{name}.csv"), json.load(f)
    # warm-up run (discarded): first-call costs (oneDNN kernel creation, allocator, file cache)
    train_until_target(replace(REFERENCE, batch_size=256), measure_infer=False)
    rows, curves = [], {}
    print(f"\n=== {name}: {len(configs)} configs x {seeds} seeds")
    for cfg in configs:
        for seed in range(seeds):
            run_cfg = replace(cfg, seed=seed)
            res = train_until_target(run_cfg)
            print(describe(run_cfg, res), flush=True)
            rows.append(result_row(run_cfg, res))
            curves.setdefault(_label(cfg), []).append(res.curve)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / f"{name}.csv", index=False)
    with open(RESULTS_DIR / f"{name}_curves.json", "w") as f:
        json.dump(curves, f)
    return df, curves


def _label(cfg: RunConfig) -> str:
    return f"{cfg.model}|{cfg.optimizer}|{cfg.lr:g}|{cfg.batch_size}|{cfg.loader}|{cfg.precision}|{cfg.normalize}|{cfg.scheduler}|{cfg.num_threads}|{cfg.compile}|{cfg.eval_every_samples}"


# ------------------------------------------------------------------ experiments


def exp_data_pipeline(seeds: int) -> None:
    """How are mini-batches produced? DataLoader (0 or 4 workers) vs slicing preloaded tensors."""
    configs = [replace(BASELINE, loader=l) for l in ["dataloader", "dataloader_w4", "tensor"]]
    df, _ = run_grid("data_pipeline", configs, seeds)
    plots.bar_plot(df, "loader", "data_pipeline.png", "batching method", "Effect of the data pipeline (course CNN, Adam 1e-3, batch 32)")
    plots.breakdown_plot(df, "loader", "data_pipeline_breakdown.png", "batching method", "Where does the time go?")


def exp_batch_size_lr(seeds: int) -> None:
    """2D grid batch size x learning rate (Adam), the two most coupled hyperparameters."""
    configs = [
        replace(REFERENCE, batch_size=bs, lr=lr)
        for bs in [16, 32, 64, 128, 256, 512, 1024]
        for lr in [3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
    ]
    df, _ = run_grid("batch_size_lr", configs, seeds)
    plots.line_plot(df, "lr", "learning_rate.png", "Adam learning rate (log scale)",
                    "Time to target vs learning rate, one curve per batch size", hue="batch_size", logx=True, logy=True)
    plots.line_plot(df, "batch_size", "batch_size.png", "batch size (samples, log scale)",
                    "Time to target vs batch size, one curve per learning rate", hue="lr", logx=True, logy=True)
    plots.line_plot(df, "batch_size", "batch_size_epochs.png", "batch size (samples, log scale)",
                    "Number of epochs needed vs batch size", hue="lr", logx=True, value="epochs",
                    ylabel="epochs needed to reach target (passes over the 60 000 images)")


def exp_optimizer(seeds: int) -> None:
    """Optimizer comparison, each with a small learning-rate grid (batch 128)."""
    grid = {
        "sgd": [0.03, 0.1, 0.3],
        "sgd_momentum": [0.01, 0.03, 0.1],
        "rmsprop": [3e-4, 1e-3, 3e-3],
        "adam": [1e-3, 3e-3, 1e-2],
        "adamw": [1e-3, 3e-3, 1e-2],
    }
    configs = [replace(REFERENCE, batch_size=128, optimizer=o, lr=lr) for o, lrs in grid.items() for lr in lrs]
    df, _ = run_grid("optimizer", configs, seeds)
    df["optimizer_lr"] = df["optimizer"] + " lr=" + df["lr"].map("{:g}".format)
    plots.bar_plot(df, "optimizer_lr", "optimizer.png", "optimizer and learning rate",
                   "Optimizer comparison (course CNN, batch 128)")


def exp_precision(seeds: int) -> None:
    """Numerical precision of weights / activations / data: fp64, fp32, bf16 autocast, pure bf16."""
    configs = [
        replace(REFERENCE, batch_size=bs, precision=p)
        for bs in [32, 128]
        for p in ["fp64", "fp32", "bf16_autocast", "bf16"]
    ]
    df, _ = run_grid("precision", configs, seeds)
    df["precision_bs"] = df["precision"] + " bs=" + df["batch_size"].astype(str)
    plots.bar_plot(df, "precision_bs", "precision.png", "numerical precision, batch size",
                   "Effect of numerical precision (course CNN, Adam 1e-3)")
    plots.bar_plot(df, "precision_bs", "precision_inference.png", "numerical precision, batch size",
                   "Inference time of the trained model", value="infer_test_ms",
                   ylabel="inference time, 10 000 test images (ms)")


def exp_preprocessing(seeds: int) -> None:
    """Input preprocessing: raw [0,255], scaled [0,1], standardized (zero mean, unit variance)."""
    configs = [
        replace(REFERENCE, batch_size=128, lr=lr, normalize=n)
        for n in ["none", "scale", "standardize"]
        for lr in [1e-3, 3e-3]
    ]
    df, _ = run_grid("preprocessing", configs, seeds)
    df["normalize_lr"] = df["normalize"] + " lr=" + df["lr"].map("{:g}".format)
    plots.bar_plot(df, "normalize_lr", "preprocessing.png", "input preprocessing, Adam learning rate",
                   "Effect of input preprocessing (course CNN, batch 128)")


def exp_architecture(seeds: int) -> None:
    """Model capacity / type: linear, MLPs of various widths, CNNs. Trade-off with inference time."""
    models = ["logreg", "mlp_32", "mlp_64", "mlp_128", "mlp_512", "mlp_128_bn", "cnn_course", "cnn_course_bn"]
    configs = [replace(REFERENCE, model=m, batch_size=128, lr=3e-3) for m in models]
    df, _ = run_grid("architecture", configs, seeds)
    plots.bar_plot(df, "model", "architecture.png", "model", "Effect of the architecture (Adam 3e-3, batch 128)")
    plots.tradeoff_plot(df, "model", "architecture_tradeoff.png",
                        "Training time vs inference time (median over seeds)")
    plots.tradeoff_plot(df, "model", "architecture_tradeoff_latency.png",
                        "Training time vs single-image latency (median over seeds)",
                        y="infer_single_ms", ylabel="latency for one image, batch of 1 (ms)")


def exp_paper_methods(seeds: int) -> None:
    """
    Methods from the literature:
      - Batch normalization (Ioffe & Szegedy, 2015, arXiv:1502.03167; Deep Learning book, sec. 8.7.1):
        normalizing activations allows larger learning rates and faster convergence.
      - One-cycle learning-rate policy / super-convergence (Smith & Topin, 2017, arXiv:1708.07120):
        warm-up then annealing of the learning rate within a single cycle.
    Factorial design: {with, without BN} x {constant, one-cycle} x learning rate.
    """
    configs = [
        replace(REFERENCE, model=m, batch_size=128, lr=lr, scheduler=s)
        for m in ["cnn_course", "cnn_course_bn"]
        for s in ["constant", "onecycle"]
        for lr in [1e-3, 3e-3, 1e-2, 3e-2]
    ]
    df, _ = run_grid("paper_methods", configs, seeds)
    df["variant"] = df["model"] + " + " + df["scheduler"]
    plots.line_plot(df, "lr", "paper_methods.png", "(max) learning rate, Adam (log scale)",
                    "Batch normalization and one-cycle schedule (batch 128)", hue="variant", logx=True, logy=True)


def exp_threads(seeds: int) -> None:
    """Intra-op CPU parallelism (torch.set_num_threads), for a CNN and an MLP, batch 32 and 256."""
    configs = [
        replace(REFERENCE, model=m, batch_size=bs, lr=lr, num_threads=t)
        for m, bs, lr in [("cnn_course", 32, 1e-3), ("cnn_course", 256, 3e-3), ("mlp_128", 256, 3e-3)]
        for t in [1, 2, 4, 8, 16]
    ]
    df, _ = run_grid("threads", configs, seeds)
    df["setting"] = df["model"] + " bs=" + df["batch_size"].astype(str)
    plots.line_plot(df, "num_threads", "threads.png", "number of CPU threads",
                    "Effect of CPU parallelism (8 physical cores / 16 logical)", hue="setting", logy=True)
    plots.line_plot(df, "num_threads", "threads_inference.png", "number of CPU threads",
                    "Inference time vs CPU threads", hue="setting", value="infer_test_ms",
                    ylabel="inference time, 10 000 test images (ms)")


def exp_compile(seeds: int) -> None:
    """Graph compilation with torch.compile (inductor) vs eager mode."""
    configs = [replace(REFERENCE, batch_size=128, compile=c) for c in [False, True]]
    df, _ = run_grid("compile", configs, seeds)
    plots.bar_plot(df, "compile", "compile.png", "torch.compile", "Eager vs compiled model (course CNN, batch 128)")


def exp_memory_format(seeds: int) -> None:
    """
    NCHW (pytorch default) vs NHWC / channels_last memory layout. Motivated by the profiler:
    aten::max_pool2d_with_indices and aten::mkldnn_convolution dominate the CPU time, and
    oneDNN kernels are written for NHWC (otherwise layouts are converted at each call).
    """
    configs = [
        replace(REFERENCE, model=m, batch_size=bs, channels_last=cl)
        for m in ["cnn_course", "cnn_course_bn"]
        for bs in [32, 128]
        for cl in [False, True]
    ]
    df, _ = run_grid("memory_format", configs, seeds)
    df["setting"] = df["model"] + " bs=" + df["batch_size"].astype(str) + df["channels_last"].map({True: " NHWC", False: " NCHW"})
    plots.bar_plot(df, "setting", "memory_format.png", "model, batch size, memory layout",
                   "Effect of the memory layout (Adam 1e-3)")
    plots.bar_plot(df, "setting", "memory_format_inference.png", "model, batch size, memory layout",
                   "Inference time of the trained model vs memory layout", value="infer_test_ms",
                   ylabel="inference time, 10 000 test images (ms)")


def exp_eval_frequency(seeds: int) -> None:
    """How often is the test accuracy checked? Trade-off between evaluation cost and stopping late."""
    configs = [replace(REFERENCE, batch_size=128, lr=3e-3, eval_every_samples=e) for e in [1000, 2500, 5000, 10000, 20000, 60000]]
    df, _ = run_grid("eval_frequency", configs, seeds)
    plots.line_plot(df, "eval_every_samples", "eval_frequency.png", "training samples between two test evaluations (log scale)",
                    "Effect of the evaluation frequency (course CNN, Adam 3e-3, batch 128)", logx=True)
    plots.breakdown_plot(df, "eval_every_samples", "eval_frequency_breakdown.png",
                         "training samples between two test evaluations", "Time breakdown vs evaluation frequency")


def exp_final_tuning(seeds: int) -> None:
    """
    The factors above were isolated one at a time on the course CNN, but they interact
    (e.g. the best learning rate depends on batch norm and on the optimizer). This grid
    combines the winning factors and re-tunes the coupled ones, for two finalists:
      - the course CNN + batch norm (architecture kept close to the course),
      - the MLP 128 + batch norm (fastest architecture of `architecture`).
    Fixed: tensor batching, standardized inputs, 16 threads, NHWC for the CNN.
    """
    common = dict(loader="tensor", normalize="standardize", num_threads=16)
    configs = []
    for model, extra in [("cnn_course_bn", dict(channels_last=True)), ("mlp_128_bn", {})]:
        for opt, lr in [("adam", 3e-3), ("adam", 1e-2), ("sgd_momentum", 0.1), ("sgd_momentum", 0.3)]:
            for bs in [32, 128]:
                for ev in [5000, 10000]:
                    configs.append(replace(REFERENCE, model=model, optimizer=opt, lr=lr, batch_size=bs,
                                           eval_every_samples=ev, **common, **extra))
    df, _ = run_grid("final_tuning", configs, seeds)
    df["setting"] = (df["optimizer"] + " lr=" + df["lr"].map("{:g}".format) + " bs=" + df["batch_size"].astype(str)
                     + " eval/" + df["eval_every_samples"].astype(str))
    for model in ["cnn_course_bn", "mlp_128_bn"]:
        plots.bar_plot(df[df["model"] == model], "setting", f"final_tuning_{model}.png", "optimizer, lr, batch size, evaluation period",
                       f"Combined tuning for {model} (standardized inputs, tensor batching, 16 threads)")


def exp_best_vs_baseline(seeds: int) -> None:
    """Final comparison: course baseline vs the best combination found."""
    pipelines = {
        "course baseline": BASELINE,
        "baseline + tensor batching": REFERENCE,
        "best CNN (course CNN + BN)": BEST_CNN,
        "best overall (MLP + BN)": BEST_MLP,
    }
    if REPLOT:
        print("best_vs_baseline: figures are only produced by a full run")
        return
    frames, curves = [], {}
    for name, cfg in pipelines.items():
        df, c = run_grid(f"_tmp_{len(frames)}", [cfg], seeds)
        (RESULTS_DIR / f"_tmp_{len(frames)}.csv").unlink()
        (RESULTS_DIR / f"_tmp_{len(frames)}_curves.json").unlink()
        df.insert(0, "pipeline", name)
        frames.append(df)
        curves[name] = next(iter(c.values()))[0]  # seed 0
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(RESULTS_DIR / "best_vs_baseline.csv", index=False)
    plots.breakdown_plot(df, "pipeline", "best_vs_baseline.png", "pipeline", "Course baseline vs optimized pipelines")
    plots.curves_plot(curves, "best_vs_baseline_curves.png", "Test accuracy during training (seed 0)")
    plots.bar_plot(df, "pipeline", "best_vs_baseline_inference.png", "pipeline",
                   "Inference time of the final models", value="infer_test_ms",
                   ylabel="inference time, 10 000 test images (ms)")


EXPERIMENTS = {
    "data_pipeline": exp_data_pipeline,
    "batch_size_lr": exp_batch_size_lr,
    "optimizer": exp_optimizer,
    "precision": exp_precision,
    "preprocessing": exp_preprocessing,
    "architecture": exp_architecture,
    "paper_methods": exp_paper_methods,
    "threads": exp_threads,
    "compile": exp_compile,
    "memory_format": exp_memory_format,
    "eval_frequency": exp_eval_frequency,
    "final_tuning": exp_final_tuning,
    "best_vs_baseline": exp_best_vs_baseline,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiments", nargs="+", choices=[*EXPERIMENTS, "all"])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--replot", action="store_true", help="only redraw the figures from the saved CSVs")
    args = parser.parse_args()
    global REPLOT
    REPLOT = args.replot
    RESULTS_DIR.mkdir(exist_ok=True)
    IMAGES_DIR.mkdir(exist_ok=True)
    names = list(EXPERIMENTS) if "all" in args.experiments else args.experiments
    for name in names:
        EXPERIMENTS[name](args.seeds)


if __name__ == "__main__":
    main()
