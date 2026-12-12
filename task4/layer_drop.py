"""
Step 5 - structured pruning of ViT-B: remove whole transformer blocks (12 -> 10, 8, 6).
Unlike unstructured pruning, the network really becomes smaller AND faster: the cost of
ViT-B is almost entirely in its 12 identical blocks, so 6 blocks ~ half the time.

A. Zero-shot (no retraining), validation only, bf16 autocast: which blocks to drop?
   Strategies from Sajjad et al. 2020 (top / bottom / alternate / middle, see compress.py).
B. Recovery: for 8 and 6 remaining blocks, the best strategy (on validation) is fine-tuned
   by knowledge distillation from the full teacher (stored logits) on a subset of the train
   set (240 images / class, 1 epoch, CPU budget), then evaluated on val + test (fp32),
   alone and + int8.

Output: results/layer_drop.csv (zero-shot), results/layer_drop_selected.csv

usage: uv run layer_drop.py
"""

import numpy as np
import pandas as pd

from common import RESULTS_DIR, full_report, load_split, load_teacher
from compress import drop_vit_layers, layers_to_keep, quantize_int8
from distill import TEACHER, train_student

N_LAYERS = 12
STRATEGIES = ("top", "bottom", "alternate", "middle")
N_DROP = (2, 4, 6)
RECOVER = (4, 6)  # number of dropped blocks that are fine-tuned

if __name__ == "__main__":
    model, norm = load_teacher("vit_b16")

    # ---------------- A: zero-shot sweep
    for strategy in STRATEGIES:
        for n_drop in N_DROP:
            keep = layers_to_keep(N_LAYERS, n_drop, strategy)
            print(f"{strategy}: drop {n_drop}, keep {keep}")
            full_report(
                "layer_drop.csv",
                drop_vit_layers(model, keep),
                norm,
                {"model": "vit_b16", "strategy": strategy, "n_layers": len(keep), "kept": " ".join(map(str, keep))},
                autocast_bf16=True,
                eval_test=False,
                measure_speed=False,
            )

    # ---------------- B: recovery with distillation
    df = pd.read_csv(RESULTS_DIR / "layer_drop.csv")
    _, y = load_split("train")
    rng = np.random.default_rng(0)
    subset = np.sort(np.concatenate([rng.choice(np.flatnonzero(y == c), 240, replace=False) for c in range(101)]))
    for n_drop in RECOVER:
        rows = df[df.n_layers == N_LAYERS - n_drop]
        best = rows.loc[rows.val_acc.idxmax()]
        keep = [int(i) for i in best.kept.split()]
        print(f"=== recovery, {len(keep)} blocks, strategy {best.strategy} (zero-shot val acc {best.val_acc:.4f})")
        student = drop_vit_layers(model, keep)
        run = f"vit_{len(keep)}layers_kd"
        info = train_student(
            run, student, norm, 224, 224, alpha=0.9, T=4.0, epochs=1, lr=3e-5,
            batch_size=32, aug="flip", train_indices=subset, teacher=TEACHER,
        )
        row = {"model": "vit_b16", "strategy": best.strategy, "n_layers": len(keep), "teacher": TEACHER} | info
        full_report("layer_drop_selected.csv", student.eval(), norm, row | {"method": f"{len(keep)} blocks + KD"})
        full_report("layer_drop_selected.csv", quantize_int8(student), norm, row | {"method": f"{len(keep)} blocks + KD + int8"})
