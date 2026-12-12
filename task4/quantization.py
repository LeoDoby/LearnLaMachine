"""
Step 2 - post-training quantization (PTQ): no retraining, only the number format changes.

Part A (real compression, real kernels, val + test):
  both reference networks: int8 dynamic (per-channel) quantization of all Linear layers.
  ViT only: bf16 weights, and int8 per-tensor (one scale per matrix, validation only).
Part B (simulation, validation only): ViT-B weights quantized to k bits (8 -> 2), one scale
  per output channel or per group of 64 weights. Shows where accuracy collapses.
  Run with bf16 autocast to halve the time (part A measures that bf16 changes accuracy negligibly).

Output: results/quantization.csv, results/quantization_bits.csv

usage: uv run quantization.py
"""

from common import TEACHERS, full_report, load_teacher
from compress import fake_quantize, quantize_int8, to_bf16

if __name__ == "__main__":
    # ---------------- A: real formats
    for name in TEACHERS:
        model, norm = load_teacher(name)
        if name == "vit_b16":
            print(name, "bf16")
            full_report("quantization.csv", to_bf16(model), norm, {"model": name, "method": "bf16 weights"})
        print(name, "int8 dynamic per-channel")
        full_report(
            "quantization.csv",
            quantize_int8(model, per_channel=True),
            norm,
            {"model": name, "method": "int8 dynamic (per-channel)"},
            save_logits=f"{name}_int8",
        )
        if name == "vit_b16":
            print(name, "int8 dynamic per-tensor")
            full_report(
                "quantization.csv",
                quantize_int8(model, per_channel=False),
                norm,
                {"model": name, "method": "int8 dynamic (per-tensor)"},
                eval_test=False,
            )

    # ---------------- B: k-bit sweep (simulated), ViT-B, validation only
    model, norm = load_teacher("vit_b16")
    for group, bit_list in ((None, (8, 6, 4, 3)), (64, (4, 3, 2))):
        for bits in bit_list:
            print(f"vit_b16 {bits} bits, group={group}")
            qmodel, size_mb = fake_quantize(model, bits, group)
            full_report(
                "quantization_bits.csv",
                qmodel,
                norm,
                {"model": "vit_b16", "bits": bits, "granularity": "per-channel" if group is None else f"group {group}"},
                autocast_bf16=True,
                eval_test=False,
                size_mb=size_mb,
                measure_speed=False,
            )
