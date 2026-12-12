"""
Profile the training loop with torch.profiler to locate the bottlenecks.

For each pipeline (course baseline, baseline + tensor batching, best combination),
50 optimisation steps are recorded (after 10 warm-up steps); one test-set
evaluation is forced inside the recorded window.

Outputs:
    traces/<pipeline>.json          chrome trace, open it on https://ui.perfetto.dev
    results/profile_<pipeline>.txt  top operators by self CPU time
    images/profile_breakdown.png    share of each phase of the loop

Usage: uv run profile_training.py
"""

from __future__ import annotations

from dataclasses import replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile, schedule

from common import IMAGES_DIR, RESULTS_DIR, TRACES_DIR, train_until_target
from experiments import BASELINE, BEST_CNN, BEST_MLP, REFERENCE

WAIT, WARMUP, ACTIVE = 5, 5, 50
PHASES = ["batch_fetch", "forward", "backward", "optimizer_step", "evaluation"]


def profile_pipeline(name: str, cfg) -> dict[str, float]:
    # evaluation forced once inside the recorded window (at step WAIT + WARMUP + 25)
    cfg = replace(cfg, eval_every_samples=(WAIT + WARMUP + 25) * cfg.batch_size, max_epochs=1, target=2.0,
                  time_budget_s=1e9, max_steps=WAIT + WARMUP + ACTIVE)
    holder = {}

    def on_ready(prof):
        prof.export_chrome_trace(str(TRACES_DIR / f"{name}.json"))
        holder["table"] = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=25)
        holder["events"] = {e.key: e.cpu_time_total for e in prof.key_averages()}

    with profile(activities=[ProfilerActivity.CPU], schedule=schedule(wait=WAIT, warmup=WARMUP, active=ACTIVE),
                 on_trace_ready=on_ready) as prof:
        train_until_target(cfg, measure_infer=False, profiler=prof)

    (RESULTS_DIR / f"profile_{name}.txt").write_text(holder["table"])
    # record_function totals in microseconds -> ms per step
    return {p: holder["events"].get(p, 0.0) / 1000 / ACTIVE for p in PHASES}


def main() -> None:
    TRACES_DIR.mkdir(exist_ok=True)
    pipelines = {"baseline": BASELINE, "tensor_batching": REFERENCE, "best_cnn": BEST_CNN, "best_mlp": BEST_MLP}
    train_until_target(replace(REFERENCE, batch_size=256), measure_infer=False)  # warm-up
    breakdown = {}
    for name, cfg in pipelines.items():
        breakdown[name] = profile_pipeline(name, cfg)
        print(name, {k: round(v, 3) for k, v in breakdown[name].items()}, "ms/step")

    # per-step cost is not comparable across batch sizes -> also show per 1000 samples
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, per_samples in zip(axes, [False, True]):
        bottom = np.zeros(len(pipelines))
        for phase in PHASES:
            vals = np.array([breakdown[n][phase] for n in pipelines])
            if per_samples:
                vals = vals / np.array([c.batch_size for c in pipelines.values()]) * 1000
            ax.bar(list(pipelines), vals, bottom=bottom, label=phase)
            bottom += vals
        ax.set_xlabel("pipeline")
        ax.set_ylabel("CPU time per 1000 training samples (ms)" if per_samples else "CPU time per optimisation step (ms)")
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend()
    fig.suptitle(f"torch.profiler: time per phase ({ACTIVE} recorded steps, 1 test evaluation included)", fontsize=10)
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "profile_breakdown.png", dpi=130)


if __name__ == "__main__":
    main()
