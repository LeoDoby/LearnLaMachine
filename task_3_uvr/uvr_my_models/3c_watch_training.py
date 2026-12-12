"""Step 3c: watch training runs live (train loss and validation SDR) (2.3.2, 2.3.3).

Usage (from task_3_uvr/uvr_my_models), in a second terminal while
3_train_small_nn.py, 3b_experiments.py, 4_finetune.py or 4b_finetune_experiments.py runs:
    uv run 3c_watch_training.py                        # the 4 most recent runs
    uv run 3c_watch_training.py ref arch_conv_mask     # chosen runs
    uv run 3c_watch_training.py --all --interval 30
    uv run 3c_watch_training.py --once                 # no window: PNG + table, then exit

Reads the files that src/training.py rewrites while it trains, in
results/runs/<name>/: steps.csv (loss of every step), history.csv (validation
SDR every eval_every steps), config.json, and summary.json once the run is
finished. Every --interval seconds it redraws a window with:
    left   train L1 loss, moving average over 20 steps, one line per run
    right  median SDR on the 14 validation songs, clean (solid) and phone
           (dashed), one colour per run: of the vocals for the small networks
           (3_train_small_nn.py), of the instrumental for fine-tuned models
           (4_finetune.py)
and prints a status table (step, loss, best validation SDR, ETA).
Close the window or press Ctrl+C to stop; the training is not affected.
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.training import RUNS_DIR, SMOOTHING_WINDOW, format_duration

LIVE_PNG = RUNS_DIR / "live.png"
DEFAULT_LAST = 4


def find_runs(names, show_all):
    if names:
        return [RUNS_DIR / name for name in names]
    runs = sorted((p.parent for p in RUNS_DIR.glob("*/steps.csv")), key=lambda p: p.stat().st_mtime)
    return runs if show_all else runs[-DEFAULT_LAST:]


def read_csv(path: Path):
    """A CSV being written: the last line may be incomplete, skip it."""
    try:
        return pd.read_csv(path, on_bad_lines="skip").dropna(subset=["step"])
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def read_run(run_dir: Path):
    config = json.loads((run_dir / "config.json").read_text()) if (run_dir / "config.json").exists() else {}
    return {
        "name": run_dir.name,
        "config": config,
        "steps": read_csv(run_dir / "steps.csv"),
        "history": read_csv(run_dir / "history.csv"),
        "done": (run_dir / "summary.json").exists(),
        "age_s": time.time() - (run_dir / "steps.csv").stat().st_mtime
        if (run_dir / "steps.csv").exists() else None,
    }


def sdr_prefix(history):
    """Validation columns: vocals SDR for 3_train_small_nn.py runs, instrumental
    SDR for 4_finetune.py runs (HQ_3's output is the instrumental)."""
    return "val_instr_" if "val_instr_musdb7" in history else "val_sdr_"


def status_row(run):
    steps, history, config = run["steps"], run["history"], run["config"]
    total = config.get("steps", 0)
    row = {"run": run["name"], "state": "done" if run["done"] else "running"}
    if not run["done"] and run["age_s"] is not None and run["age_s"] > 600:
        row["state"] = "stalled?"  # no new step for 10 minutes (crashed, or a long validation)
    if steps.empty:
        return {**row, "step": f"0/{total}"}
    last = int(steps["step"].iloc[-1])
    recent = steps.tail(SMOOTHING_WINDOW)
    row.update({
        "step": f"{last}/{total}",
        "loss (avg)": round(recent["loss"].mean(), 4),
        "s/step": round(recent["step_s"].mean(), 2),
        "elapsed": format_duration(steps["time_s"].iloc[-1]),
    })
    dataset = config.get("dataset", "musdb7")
    if not history.empty:
        prefix = sdr_prefix(history)
        column = f"{prefix}musdb7" if dataset == "both" else f"{prefix}{dataset}"
        best = history.loc[history[column].idxmax()]
        row["best val (dB)"] = f"{best[column]:.2f} @ {int(best['step'])}"
        if not run["done"]:
            eval_every = config.get("eval_every", 100)
            evals_left = (total - last) // eval_every + (1 if total % eval_every else 0)
            eval_s = history["eval_s"].iloc[-1] if "eval_s" in history else 0
            row["ETA"] = format_duration((total - last) * row["s/step"] + evals_left * eval_s)
    return row


def draw(runs, axes):
    ax_loss, ax_sdr = axes
    ax_loss.clear()
    ax_sdr.clear()
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for run, color in zip(runs, colors * 3):
        steps, history = run["steps"], run["history"]
        label = run["name"] + ("" if run["done"] else " (running)")
        if not steps.empty:
            smoothed = steps["loss"].rolling(SMOOTHING_WINDOW, min_periods=1).mean()
            ax_loss.plot(steps["step"], smoothed, color=color, label=label)
        if not history.empty:
            prefix = sdr_prefix(history)
            stem = "instr." if prefix == "val_instr_" else "vocals"
            ax_sdr.plot(history["step"], history[f"{prefix}musdb7"], marker="o", color=color,
                        label=f"{run['name']} clean {stem}")
            ax_sdr.plot(history["step"], history[f"{prefix}musdb7_phone"], marker="x",
                        linestyle="--", color=color, label=f"{run['name']} phone {stem}")
    ax_loss.set_yscale("log")
    ax_loss.set_xlabel("training step")
    ax_loss.set_ylabel(f"train loss on the spectrogram (L1 or MSE)\n(moving average, {SMOOTHING_WINDOW} steps)")
    ax_loss.set_title("Training loss", loc="left")
    ax_sdr.set_xlabel("training step")
    ax_sdr.set_ylabel("median SDR, 14 validation songs (dB)\nvocals (2.3.2) / instrumental (2.3.3)")
    ax_sdr.set_title("Validation (solid: clean, dashed: phone)", loc="left")
    for ax in axes:
        ax.grid(color="0.9")
        if ax.lines:
            ax.legend(fontsize=7)


def refresh(run_dirs, axes):
    runs = [read_run(d) for d in run_dirs if d.exists()]
    draw(runs, axes)
    table = pd.DataFrame([status_row(r) for r in runs]).fillna("")
    print(f"\n{time.strftime('%H:%M:%S')}\n" + (table.to_string(index=False) if len(table) else "no run yet"),
          flush=True)
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="*", help=f"run names; default: the {DEFAULT_LAST} most recent")
    parser.add_argument("--all", action="store_true", help="every run with a steps.csv")
    parser.add_argument("--interval", type=float, default=10.0, help="seconds between refreshes")
    parser.add_argument("--once", action="store_true", help=f"save {LIVE_PNG.name} and exit (no window)")
    args = parser.parse_args()

    if args.once:
        plt.switch_backend("Agg")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Small networks trained from scratch: live training")
    if args.once:
        refresh(find_runs(args.runs, args.all), axes)
        fig.tight_layout()
        fig.savefig(LIVE_PNG, dpi=120)
        print("saved", LIVE_PNG)
        return

    plt.ion()
    plt.show()
    try:
        while plt.fignum_exists(fig.number):
            # the list is searched again at each refresh: new runs of 3b_experiments appear
            refresh(find_runs(args.runs, args.all), axes)
            fig.tight_layout()
            fig.canvas.draw_idle()
            plt.pause(args.interval)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
