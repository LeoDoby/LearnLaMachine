"""
Step 3 - unstructured magnitude pruning of ViT-B (no retraining).

A. Sweep: global magnitude pruning of all Linear weights at sparsity 0 -> 90%, plus a
   random-pruning control at a few sparsities. Validation only, bf16 autocast.
B. The largest sparsity whose validation accuracy is within 1 point of the unpruned
   model is selected, then evaluated on val + test (fp32), alone and combined with
   int8 quantization (pruning + quantization = "Deep Compression", Han et al. 2016).

Zeroed weights are still stored and multiplied in a dense matrix: size_mb and latency do
not change. The gain appears only with a sparse / compressed storage: zip_mb (LZMA) is
reported to measure it.

Output: results/pruning.csv, results/pruning_selected.csv

usage: uv run pruning.py
"""

import pandas as pd

from common import RESULTS_DIR, full_report, load_teacher
from compress import magnitude_prune, quantize_int8

SPARSITIES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
RANDOM_SPARSITIES = (0.1, 0.3, 0.5)

if __name__ == "__main__":
    model, norm = load_teacher("vit_b16")

    # ---------------- A: sweep (validation only)
    for criterion, sparsities in (("magnitude", SPARSITIES), ("random", RANDOM_SPARSITIES)):
        for s in sparsities:
            print(f"{criterion} pruning, sparsity {s}")
            full_report(
                "pruning.csv",
                magnitude_prune(model, s, random=criterion == "random"),
                norm,
                {"model": "vit_b16", "criterion": criterion, "sparsity": s},
                autocast_bf16=True,
                eval_test=False,
                measure_speed=False,
            )

    # ---------------- B: selected sparsity, val + test
    df = pd.read_csv(RESULTS_DIR / "pruning.csv")
    mag = df[df.criterion == "magnitude"]
    ref = mag[mag.sparsity == 0].val_acc.iloc[0]
    s_best = float(mag[mag.val_acc >= ref - 0.01].sparsity.max())
    print(f"selected sparsity {s_best} (validation accuracy within 1 point of {ref:.4f})")
    pruned = magnitude_prune(model, s_best)
    full_report("pruning_selected.csv", pruned, norm, {"model": "vit_b16", "method": f"magnitude pruning {s_best:.0%}"})
    full_report(
        "pruning_selected.csv",
        quantize_int8(pruned),
        norm,
        {"model": "vit_b16", "method": f"pruning {s_best:.0%} + int8"},
    )
