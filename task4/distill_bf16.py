"""
Step 6b - bf16 version of the distilled students (checkpoints from distill.py).

Added after distill.py because static int8 quantization of MobileNetV3 lost 9 points
(large) or collapsed (small) and was slower than fp32 on this CPU (see README).
bf16 halves the size with no calibration and no accuracy loss for the reference networks.

Output: rows appended to results/distillation.csv

usage: uv run distill_bf16.py
"""

import pandas as pd
import torch

from common import CKPT_DIR, RESULTS_DIR, full_report
from compress import to_bf16
from distill import build_student

if __name__ == "__main__":
    df = pd.read_csv(RESULTS_DIR / "distillation.csv")
    runs = df[df.method == "distilled fp32"]
    for _, r in runs.iterrows():
        print(r.model)
        student = build_student(r.arch)
        student.load_state_dict(torch.load(CKPT_DIR / f"{r.model}.pt"))
        row = {k: r[k] for k in ("model", "arch", "alpha", "T", "epochs", "lr", "eval_size")}
        full_report(
            "distillation.csv", to_bf16(student.eval()), "imagenet", row | {"method": "distilled + bf16"}, size=int(r.eval_size)
        )
