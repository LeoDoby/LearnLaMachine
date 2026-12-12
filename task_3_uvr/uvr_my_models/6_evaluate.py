"""Step 6: SDR of separation methods on the test clips, clean and degraded (#21).

Usage (from task_3_uvr/uvr_my_models):
    uv run 6_evaluate.py                                   # the 3 baselines, both test sets
    uv run 6_evaluate.py my_model --datasets musdb7_phone  # another model, one test set
    uv run 6_evaluate.py --summary                         # table and figure only
Needs: 0_download_data.py, 5_degrade_data.py, 1_create_benchmark_model.py, and
UVR-MDX-NET-Inst_HQ_3.onnx in UVR's MDX-Net folder.

A model is "mixture" (baseline: the mixture is the estimate of each stem), or
the name of an ONNX file in UVR's MDX-Net folder, separated exactly as the
GUI does with its default options (src/uvr_inference.py, checked in #20).

Scores (plain SDR and BSSEval v4 SDR in dB, see src/metrics.py) of each clip
and stem go to results/sdr_scores.csv; the rows of a (model, dataset) pair
already there are replaced, so models can be added one at a time. Then:
    results/sdr_summary.md    median and mean over the 50 clips
    figures/sdr_baselines.png per-clip BSS SDR of each method
"""

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.evaluation import STEMS, evaluate, mixture_estimator, save_scores, summarize
from src.model_saving import MDX_DIR
from src.uvr_inference import make_separator

TASK_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = TASK_DIR / "results"
FIGURES_DIR = TASK_DIR / "figures"
SCORES_CSV = RESULTS_DIR / "sdr_scores.csv"
SUMMARY_MD = RESULTS_DIR / "sdr_summary.md"

BASELINES = ["mixture", "Benchmark_CentreChannel", "UVR-MDX-NET-Inst_HQ_3"]
DATASETS = {"musdb7": "clean", "musdb7_phone": "phone (degraded)"}
# Categorical colours, fixed per test set (validated for colour-blind readers)
DATASET_COLORS = {"musdb7": "#2a78d6", "musdb7_phone": "#eb6834"}
BOX_WIDTH = 0.36


def make_estimator(model: str):
    if model == "mixture":
        return mixture_estimator
    return make_separator(MDX_DIR / f"{model}.onnx")


def write_summary(scores: pd.DataFrame):
    table = summarize(scores)
    print(table.to_string())
    table.columns = [f"{metric} {stat}" for metric, stat in table.columns]
    n_clips = scores.groupby(["dataset", "model"])["clip"].nunique().max()
    SUMMARY_MD.write_text(
        f"SDR in dB on the {n_clips} test clips (median and mean over clips). "
        "sdr = plain SDR, bss_sdr = BSSEval v4 SDR (museval). Higher is better.\n\n"
        + table.reset_index().to_markdown(index=False)
        + "\n"
    )
    print("saved", SUMMARY_MD)


def plot_scores(scores: pd.DataFrame):
    """One panel per stem; per method, a box of the clip scores for each test set."""
    models = [m for m in BASELINES if m in set(scores["model"])]
    models += sorted(set(scores["model"]) - set(models))
    fig, axes = plt.subplots(1, len(STEMS), figsize=(12, 4.8), sharey=True)
    for ax, stem in zip(axes, STEMS):
        for offset, (dataset, label) in zip((-BOX_WIDTH / 2, BOX_WIDTH / 2), DATASETS.items()):
            rows = scores[(scores["stem"] == stem) & (scores["dataset"] == dataset)]
            data = [rows.loc[rows["model"] == m, "bss_sdr"].dropna() for m in models]
            color = DATASET_COLORS[dataset]
            ax.boxplot(
                data,
                positions=[i + offset for i in range(len(models))],
                widths=BOX_WIDTH * 0.85,
                patch_artist=True,
                boxprops={"facecolor": color, "edgecolor": color, "alpha": 0.35},
                medianprops={"color": color, "linewidth": 2},
                whiskerprops={"color": color},
                capprops={"color": color},
                flierprops={"markeredgecolor": color, "markersize": 4},
            )
            ax.plot([], [], color=color, linewidth=6, alpha=0.5, label=label)  # legend entry
        ax.axhline(0, color="0.6", linewidth=0.8)
        ax.set_xticks(range(len(models)), [m.replace("UVR-MDX-NET-", "").replace("_", " ")
                                           for m in models])
        ax.set_title(f"{stem} estimate")
        ax.grid(axis="y", color="0.9")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("BSSEval v4 SDR per clip (dB)")
    axes[0].legend(title="Test set", loc="upper left")
    fig.suptitle("Separation methods on the 50 MUSDB18-7 test clips (higher is better)")
    fig.tight_layout()
    FIGURES_DIR.mkdir(exist_ok=True)
    out = FIGURES_DIR / "sdr_baselines.png"
    fig.savefig(out, dpi=150)
    print("saved", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("models", nargs="*", help=f"default: {' '.join(BASELINES)}")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--summary", action="store_true", help="only rebuild the table and figure")
    args = parser.parse_args()

    for model in [] if args.summary else (args.models or BASELINES):
        estimator = make_estimator(model)
        for dataset in args.datasets:
            start = time.perf_counter()
            scores = evaluate(estimator, dataset)
            save_scores(scores, model, dataset, SCORES_CSV)
            medians = scores.groupby("stem")[["sdr", "bss_sdr"]].median()
            print(f"{model} on {dataset} ({time.perf_counter() - start:.0f} s): "
                  + ", ".join(f"{stem} SDR {row.sdr:.2f} / BSS {row.bss_sdr:.2f} dB"
                              for stem, row in medians.iterrows()))

    scores = pd.read_csv(SCORES_CSV)
    write_summary(scores)
    plot_scores(scores)


if __name__ == "__main__":
    main()
