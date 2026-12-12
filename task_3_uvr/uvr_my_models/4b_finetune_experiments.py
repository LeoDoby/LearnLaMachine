"""Step 4b: compare fine-tuning settings of HQ_3 on degraded audio (2.3.3).

Usage (from task_3_uvr/uvr_my_models):
    uv run 4b_finetune_experiments.py                    # every experiment, 2 runs at a time
    uv run 4b_finetune_experiments.py --groups mse       # only the MSE runs (the L1 ones are done)
    uv run 4b_finetune_experiments.py --groups lr --jobs 1
    uv run 4b_finetune_experiments.py --summary          # table and figure only
    uv run 4b_finetune_experiments.py --final            # retrain the best setting longer, export it
Needs: 0_download_data.py, 5_degrade_data.py, UVR-MDX-NET-Inst_HQ_3.onnx.

Each experiment is a run of 4_finetune.py (same steps, seed and validation
songs) that changes one thing with respect to the reference `ft_ref`
(HQ_3, phone recordings, lr 1e-5, whole network trained, remix, L1 loss):
    lr      learning rate 1e-4 and 1e-6
    freeze  only the decoder trained
    data    clean + phone recordings (does it forget less on clean audio?)
    aug     remix + random gain + L/R swap
    mse     MSE loss instead of L1, at lr 1e-5 and 1e-6, and on clean + phone
These first runs (all but mse) used the L1 loss and all made HQ_3 worse: the
L1 on the spectrogram is not aligned with the SDR (see src/finetuning.py).
Runs are not exported to UVR; a run whose summary.json exists is skipped.
Logs: results/runs/<name>/train.log; live graph: uv run 3c_watch_training.py.

Outputs:
    results/finetune_experiments.csv / .md   validation SDR of each run vs HQ_3
    figures/finetune_experiments.png         instrumental SDR gain over HQ_3
--final retrains the run with the best phone instrumental validation SDR for
--final-steps steps as HQ3_FT_Phone and exports it to UVR; then
`uv run 6_evaluate.py HQ3_FT_Phone` scores it on the test set.
"""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.training import RUNS_DIR

TASK_DIR = Path(__file__).resolve().parents[1]
RESULTS_CSV = TASK_DIR / "results" / "finetune_experiments.csv"
RESULTS_MD = TASK_DIR / "results" / "finetune_experiments.md"
FIGURE = TASK_DIR / "figures" / "finetune_experiments.png"
FINAL_NAME = "HQ3_FT_Phone"
VALIDATION_COLORS = {"musdb7": "#2a78d6", "musdb7_phone": "#eb6834"}

# name -> (group, flags of 4_finetune.py on top of the reference run)
L1 = ["--loss", "l1"]
EXPERIMENTS = {
    "ft_ref": ("ref", L1),
    "ft_lr_1e-4": ("lr", [*L1, "--lr", "1e-4"]),
    "ft_lr_1e-6": ("lr", [*L1, "--lr", "1e-6"]),
    "ft_freeze_encoder": ("freeze", [*L1, "--freeze", "encoder"]),
    "ft_clean_phone": ("data", [*L1, "--dataset", "both"]),
    "ft_gain_swap": ("aug", [*L1, "--gain", "--channel-swap"]),
    "ft_mse": ("mse", ["--loss", "mse"]),
    "ft_mse_lr_1e-6": ("mse", ["--loss", "mse", "--lr", "1e-6"]),
    "ft_mse_clean_phone": ("mse", ["--loss", "mse", "--dataset", "both"]),
}
GROUPS = sorted({group for group, _ in EXPERIMENTS.values()} - {"ref"})


def run(name, flags, steps, threads):
    run_dir = RUNS_DIR / name
    if (run_dir / "summary.json").exists():
        print(f"{name}: already done, skipped")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "4_finetune.py", "--name", name, "--steps", str(steps),
               "--threads", str(threads), "--no-export", *flags]
    print(f"{name}: started ({' '.join(flags) or 'reference'})", flush=True)
    with open(run_dir / "train.log", "w") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                cwd=Path(__file__).resolve().parent)
    print(f"{name}: {'done' if result.returncode == 0 else 'FAILED, see train.log'}", flush=True)


def collect():
    rows = []
    for name, (group, flags) in EXPERIMENTS.items():
        path = RUNS_DIR / name / "summary.json"
        if not path.exists():
            continue
        s = json.loads(path.read_text())
        row = {"group": group, "run": name, "change": " ".join(flags) or "reference",
               "best_step": s["best_step"], "n_trained": s["n_trained"]}
        for data in VALIDATION_COLORS:
            for stem in ("instr", "vocals"):
                row[f"{stem}_{data}"] = s[f"val_{stem}_{data}"]
                row[f"{stem}_{data}_gain"] = round(s[f"val_{stem}_{data}"] - s[f"base_val_{stem}_{data}"], 3)
        # the best checkpoint is HQ_3 itself (step 0) when no step beats it:
        # the last validation shows where the training itself went
        last = pd.read_csv(RUNS_DIR / name / "history.csv").iloc[-1]
        for data in VALIDATION_COLORS:
            row[f"last_instr_{data}_gain"] = round(last[f"val_instr_{data}"] - s[f"base_val_instr_{data}"], 3)
        row["train_time_s"] = s["train_time_s"]
        rows.append(row)
    return pd.DataFrame(rows)


def write_summary(table: pd.DataFrame):
    table.to_csv(RESULTS_CSV, index=False)
    RESULTS_MD.write_text(
        "HQ_3 fine-tuned on degraded audio: plain SDR (dB, median over the 14 validation "
        "songs) of the best checkpoint of each run, and its gain over HQ_3 (step 0); "
        "last_instr_*_gain: instrumental gain at the last validation step. "
        "Validation scores, not test scores.\n\n" + table.to_markdown(index=False) + "\n")
    print(table.to_string(index=False))
    print("saved", RESULTS_CSV, RESULTS_MD)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    positions = range(len(table))
    for offset, (data, color) in zip((-0.2, 0.2), VALIDATION_COLORS.items()):
        ax.bar([p + offset for p in positions], table[f"last_instr_{data}_gain"], width=0.4,
               color=color, label=f"{data} validation songs")
    ax.set_xticks(list(positions), table["run"], rotation=20, ha="right")
    ax.axhline(0, color="0.4", linewidth=0.8)
    ax.set_ylabel("instrumental SDR gain over HQ_3 (dB)")
    ax.set_title("HQ_3 fine-tuned: gain at the last step of each run (validation)")
    ax.grid(axis="y", color="0.9")
    ax.set_axisbelow(True)
    ax.legend()
    fig.tight_layout()
    FIGURE.parent.mkdir(exist_ok=True)
    fig.savefig(FIGURE, dpi=150)
    plt.close(fig)
    print("saved", FIGURE)


def final(table: pd.DataFrame, steps: int, threads: int):
    best = table.loc[table["instr_musdb7_phone"].idxmax(), "run"]
    print(f"best run on the phone validation songs: {best} -> {FINAL_NAME}, {steps} steps")
    command = [sys.executable, "4_finetune.py", "--name", FINAL_NAME, "--steps", str(steps),
               "--threads", str(threads), *EXPERIMENTS[best][1]]
    subprocess.run(command, check=True, cwd=Path(__file__).resolve().parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS,
                        help="the reference run is always included")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--jobs", type=int, default=2, help="runs in parallel")
    parser.add_argument("--threads", type=int, default=0, help="torch threads per run (0: cores / jobs)")
    parser.add_argument("--summary", action="store_true", help="only rebuild the table and figure")
    parser.add_argument("--final", action="store_true", help="retrain the best run longer and export it")
    parser.add_argument("--final-steps", type=int, default=600)
    args = parser.parse_args()

    if args.final:
        final(collect(), args.final_steps, args.threads or (os.cpu_count() or 1))
        return
    threads = args.threads or max(1, (os.cpu_count() or 2) // args.jobs)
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
