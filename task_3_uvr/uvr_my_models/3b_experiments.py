"""Step 3b: compare architectures, data augmentation and training datasets (2.3.2).

Usage (from task_3_uvr/uvr_my_models):
    uv run 3b_experiments.py                       # every experiment, 2 runs at a time
    uv run 3b_experiments.py --groups arch --jobs 3 --threads 6
    uv run 3b_experiments.py --summary             # table and figure only
    uv run 3b_experiments.py --final               # retrain the best config longer, export it
Needs: 0_download_data.py and 5_degrade_data.py.

Each experiment is a run of 3_train_small_nn.py (same steps, same seed, same
validation songs) that changes one thing with respect to the reference run
`ref` (U-Net mask, width 16, 3 levels, clean data, remix augmentation):
    arch   conv_mask (the smallest network), unet_mask width 8, unet_direct
    aug    no augmentation at all, remix + random gain + L/R swap
    data   10 and 30 training songs instead of 80, phone data, clean + phone
Runs are not exported to UVR: model selection is done on the validation
songs only. A run whose summary.json exists is skipped, so an interrupted
call can be resumed. Logs: results/runs/<name>/train.log.

Outputs:
    results/small_nn_experiments.csv / .md   best validation SDR of each run
    figures/small_nn_experiments.png         the same, one bar per run
    figures/small_nn_curves.png              validation curves of all runs
--final retrains the run with the best clean validation SDR for
--final-steps steps under the name SmallNN_<architecture>, and exports it to
UVR; then `uv run 6_evaluate.py SmallNN_<architecture>` scores it on the
test set.
"""

import argparse
import os
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.training import RUNS_DIR

TASK_DIR = Path(__file__).resolve().parents[1]
RESULTS_CSV = TASK_DIR / "results" / "small_nn_experiments.csv"
RESULTS_MD = TASK_DIR / "results" / "small_nn_experiments.md"
FIGURES_DIR = TASK_DIR / "figures"
VALIDATION_COLORS = {"musdb7": "#2a78d6", "musdb7_phone": "#eb6834"}

# name -> (group, flags of 3_train_small_nn.py on top of the reference run)
EXPERIMENTS = {
    "ref": ("ref", []),
    "arch_conv_mask": ("arch", ["--architecture", "conv_mask"]),
    "arch_unet_w8": ("arch", ["--width", "8"]),
    "arch_unet_direct": ("arch", ["--architecture", "unet_direct"]),
    "aug_none": ("aug", ["--no-remix"]),
    "aug_gain_swap": ("aug", ["--gain", "--channel-swap"]),
    "data_10_songs": ("data", ["--n-train-clips", "10"]),
    "data_30_songs": ("data", ["--n-train-clips", "30"]),
    "data_phone": ("data", ["--dataset", "musdb7_phone"]),
    "data_clean_phone": ("data", ["--dataset", "both"]),
}
GROUPS = sorted({group for group, _ in EXPERIMENTS.values()})


def run(name, flags, steps, threads):
    run_dir = RUNS_DIR / name
    if (run_dir / "summary.json").exists():
        print(f"{name}: already done, skipped")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "3_train_small_nn.py", "--name", name, "--steps", str(steps),
               "--threads", str(threads), "--no-export", *flags]
    print(f"{name}: started ({' '.join(flags) or 'reference'})", flush=True)
    with open(run_dir / "train.log", "w") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                cwd=Path(__file__).resolve().parent)
    print(f"{name}: {'done' if result.returncode == 0 else 'FAILED, see train.log'}", flush=True)


def collect():
    rows = []
    for name, (group, flags) in EXPERIMENTS.items():
        summary_path = RUNS_DIR / name / "summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text())
            rows.append({"group": group, "run": name, "change": " ".join(flags) or "reference",
                         **{k: summary[k] for k in (
                             "architecture", "dataset", "n_train_songs", "n_parameters",
                             "best_step", "val_sdr_musdb7", "val_sdr_musdb7_phone",
                             "initial_selection_sdr", "train_time_s")}})
    return pd.DataFrame(rows)


def write_summary(table: pd.DataFrame):
    table.to_csv(RESULTS_CSV, index=False)
    RESULTS_MD.write_text(
        "Small networks trained from scratch: vocals SDR (plain, dB, median over the "
        "14 validation songs) of the best checkpoint of each run. Validation scores, "
        "not test scores.\n\n" + table.to_markdown(index=False) + "\n")
    print(table.to_string(index=False))
    print("saved", RESULTS_CSV, RESULTS_MD)

    fig, ax = plt.subplots(figsize=(11, 4.5))
    positions = range(len(table))
    for offset, (dataset, color) in zip((-0.2, 0.2), VALIDATION_COLORS.items()):
        ax.bar([p + offset for p in positions], table[f"val_sdr_{dataset}"], width=0.4,
               color=color, label=f"{dataset} validation songs")
    ax.set_xticks(list(positions), table["run"], rotation=30, ha="right")
    ax.set_ylabel("median vocals SDR, 14 validation songs (dB)")
    ax.axhline(0, color="0.6", linewidth=0.8)
    ax.grid(axis="y", color="0.9")
    ax.set_axisbelow(True)
    ax.legend()
    ax.set_title("Small networks trained from scratch: best checkpoint of each run")
    fig.tight_layout()
    FIGURES_DIR.mkdir(exist_ok=True)
    fig.savefig(FIGURES_DIR / "small_nn_experiments.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, dataset in zip(axes, VALIDATION_COLORS):
        for name in table["run"]:
            history = pd.read_csv(RUNS_DIR / name / "history.csv")
            ax.plot(history["step"], history[f"val_sdr_{dataset}"], marker=".", label=name)
        ax.set_xlabel("training step")
        ax.set_title(f"{dataset} validation songs")
        ax.grid(color="0.9")
    axes[0].set_ylabel("median vocals SDR (dB)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "small_nn_curves.png", dpi=150)
    plt.close(fig)
    print("saved", FIGURES_DIR / "small_nn_experiments.png", FIGURES_DIR / "small_nn_curves.png")


def final(table: pd.DataFrame, steps: int, threads: int):
    best = table.loc[table["val_sdr_musdb7"].idxmax(), "run"]
    _, flags = EXPERIMENTS[best]
    architecture = table.loc[table["run"] == best, "architecture"].iloc[0]
    name = "SmallNN_" + "".join(part.capitalize() for part in architecture.split("_"))
    print(f"best run on the clean validation songs: {best} -> {name}, {steps} steps")
    command = [sys.executable, "3_train_small_nn.py", "--name", name, "--steps", str(steps),
               "--threads", str(threads), *flags]
    subprocess.run(command, check=True, cwd=Path(__file__).resolve().parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS,
                        help="the reference run is always included")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--jobs", type=int, default=2, help="runs in parallel")
    parser.add_argument("--threads", type=int, default=0,
                        help="torch threads per run (0: cores / jobs)")
    parser.add_argument("--summary", action="store_true", help="only rebuild the table and figures")
    parser.add_argument("--final", action="store_true", help="retrain the best run longer and export it")
    parser.add_argument("--final-steps", type=int, default=2000)
    args = parser.parse_args()

    threads = args.threads or max(1, (os.cpu_count() or 2) // args.jobs)
    if args.final:
        final(collect(), args.final_steps, args.threads or (os.cpu_count() or 1))
        return
    if not args.summary:
        names = [n for n, (g, _) in EXPERIMENTS.items() if g == "ref" or g in args.groups]
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(lambda n: run(n, EXPERIMENTS[n][1], args.steps, threads), names))
    table = collect()
    if table.empty:
        print("no finished run yet")
        return
    write_summary(table)


if __name__ == "__main__":
    main()
