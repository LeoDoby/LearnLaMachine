"""
Step 7 - figures and the summary table, from the CSVs in results/.

  images/quantization_bits.png   validation accuracy vs number of bits per weight
  images/pruning.png             validation accuracy vs sparsity (magnitude vs random)
  images/pruning_zip.png         compressed (LZMA) size vs sparsity
  images/layer_drop.png          validation accuracy vs number of kept blocks
  images/distillation_curves.png validation accuracy per epoch of the students
  images/tradeoff_size.png       TEST accuracy vs size (MB)    - all final models
  images/tradeoff_latency.png    TEST accuracy vs latency (ms) - all final models
  results/summary.csv            every final model, one row each

usage: uv run plots.py
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import IMAGES_DIR, RESULTS_DIR

# one hue per method family (fixed order, validated for colour-blind separation);
# marker shapes carry the same information for print / colour-blind readers
FAMILY_STYLE = {
    "reference": ("#3d3d3d", "o"),
    "quantization": ("#257de0", "s"),
    "unstructured pruning": ("#f47230", "^"),
    "layer dropping": ("#00b894", "D"),
    "distillation": ("#6a4ce2", "P"),
    "random (control)": ("#f2a600", "v"),
}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e5e5e5", "grid.linewidth": 0.8, "font.size": 10, "lines.linewidth": 2})


def read(name):
    p = RESULTS_DIR / name
    return pd.read_csv(p) if p.exists() else None


def save(fig, name):
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / name, dpi=150)
    plt.close(fig)
    print("saved", name)


def ref_val(model="vit_b16"):
    ref = read("reference.csv")
    return float(ref[ref.model == model].val_acc.iloc[0])


def plot_bits():
    df = read("quantization_bits.csv")
    if df is None:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for (gran, g), color in zip(df.groupby("granularity"), ("#257de0", "#f47230")):
        g = g.sort_values("bits")
        ax.plot(g.bits, g.val_acc, marker="o", markersize=7, color=color, label=gran)
        dy = 8 if gran.startswith("group") else -14  # group sizes above the points, per-channel below
        for b, a, s in zip(g.bits, g.val_acc, g.size_mb):
            ax.annotate(f"{s:.0f} MB", (b, a), textcoords="offset points", xytext=(6, dy), fontsize=8, color="#555")
    ax.axhline(ref_val(), color="#3d3d3d", ls="--", lw=1.2, label="fp32 (32 bits), 343 MB")
    ax.set_xlabel("bits per Linear weight")
    ax.set_ylabel("validation accuracy")
    ax.set_title("ViT-B: weight quantization (round-to-nearest, no retraining)")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right")
    save(fig, "quantization_bits.png")


def plot_pruning():
    df = read("pruning.csv")
    if df is None:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    for crit, label in (("magnitude", "unstructured pruning"), ("random", "random (control)")):
        g = df[df.criterion == crit].sort_values("sparsity")
        if crit == "random":  # random control starts from the same unpruned model
            g = pd.concat([df[(df.criterion == "magnitude") & (df.sparsity == 0)], g])
        color, marker = FAMILY_STYLE[label]
        ax.plot(100 * g.sparsity, g.val_acc, marker=marker, markersize=7, color=color,
                label="smallest |w| removed (magnitude)" if crit == "magnitude" else "random weights removed")
    ax.axhline(ref_val() - 0.01, color="#3d3d3d", ls=":", lw=1.2, label="unpruned - 1 point")
    ax.set_xlabel("sparsity of the Linear weights (%)")
    ax.set_ylabel("validation accuracy")
    ax.set_title("ViT-B: global unstructured pruning (no retraining)")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=9, frameon=False)
    save(fig, "pruning.png")

    g = df[df.criterion == "magnitude"].sort_values("sparsity")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(100 * g.sparsity, g.size_mb, marker="o", color="#3d3d3d", label="saved state_dict (dense)")
    ax.plot(100 * g.sparsity, g.zip_mb, marker="^", color="#f47230", label="after LZMA compression")
    ax.set_xlabel("sparsity of the Linear weights (%)")
    ax.set_ylabel("size on disk (MB)")
    ax.set_ylim(0, None)
    ax.set_title("Zeros only save space with a compressed / sparse format")
    ax.legend()
    save(fig, "pruning_zip.png")


def plot_layer_drop():
    df = read("layer_drop.csv")
    if df is None:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    colors = ("#257de0", "#f47230", "#00b894", "#6a4ce2")
    markers = ("o", "s", "D", "^")
    for (strategy, g), c, m in zip(df.groupby("strategy"), colors, markers):
        g = pd.concat([g, pd.DataFrame([{"n_layers": 12, "val_acc": ref_val()}])]).sort_values("n_layers")
        ax.plot(g.n_layers, g.val_acc, marker=m, markersize=7, color=c, label=f"drop {strategy} blocks")
    sel = read("layer_drop_selected.csv")
    if sel is not None:
        s = sel[~sel.method.str.contains("int8")]
        ax.scatter(s.n_layers, s.val_acc, s=120, marker="*", color="#3d3d3d", zorder=5, label="best strategy + KD fine-tuning")
    ax.set_xlabel("number of transformer blocks kept (of 12)")
    ax.set_ylabel("validation accuracy")
    ax.set_title("ViT-B: dropping whole blocks")
    ax.set_ylim(0, 1)
    ax.set_xticks([6, 8, 10, 12])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=9, frameon=False)
    save(fig, "layer_drop.png")


def plot_distillation_curves():
    p = RESULTS_DIR / "distillation_curves.json"
    if not p.exists():
        return
    curves = json.loads(p.read_text())
    fig, ax = plt.subplots(figsize=(6.5, 4))
    names = {"mnv3l_kd": ("MobileNetV3-L, distilled from Swin-B (alpha 0.9, T 4)", "#257de0", "o"),
             "mnv3l_ce": ("MobileNetV3-L, labels only (no teacher)", "#f47230", "s"),
             "mnv3s_kd": ("MobileNetV3-S, distilled from Swin-B", "#00b894", "D")}
    for run, (label, color, marker) in names.items():
        if run in curves:
            c = curves[run]
            ax.plot(c["epoch"], c["val_acc"], marker=marker, markersize=7, color=color, label=label)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation accuracy (160x160 images)")
    ax.set_title("Students: training curves")
    ax.legend(loc="lower right", fontsize=9)
    save(fig, "distillation_curves.png")


def summary() -> pd.DataFrame:
    """All final models (evaluated on the test split) in one table."""
    parts = []
    for name, family in (
        ("reference.csv", "reference"),
        ("quantization.csv", "quantization"),
        ("pruning_selected.csv", "unstructured pruning"),
        ("layer_drop_selected.csv", "layer dropping"),
        ("distillation.csv", "distillation"),
    ):
        df = read(name)
        if df is None:
            continue
        df = df.copy()
        df["family"] = family
        if family == "distillation":
            df["method"] = df["model"] + ": " + df["method"]
            df["model"] = df["arch"]
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    df = df[df.test_acc.notna()]
    cols = ["family", "model", "method", "test_acc", "val_acc", "params", "nonzero", "size_mb", "zip_mb", "latency_ms", "throughput"]
    df = df[cols].sort_values("size_mb", ascending=False)
    df.to_csv(RESULTS_DIR / "summary.csv", index=False)
    print(df.to_string(index=False))
    return df


SHORT_MODEL = {"swin_b": "Swin-B", "vit_b16": "ViT-B", "mobilenet_v3_large": "MNv3-L", "mobilenet_v3_small": "MNv3-S"}


def label_of(row):
    """Short label: '<model> <what was done>'."""
    m = SHORT_MODEL.get(row.model, row.model)
    meth = row.method
    if row.family == "distillation":
        run, meth = meth.split(": ")
        kind = "KD" if run.endswith("_kd") else "no KD"
        fmt = "int8" if "int8" in meth else "bf16" if "bf16" in meth else "fp32"
        return f"{m} {kind} {fmt}"
    meth = (meth.replace("reference fp32", "fp32").replace("int8 dynamic (per-channel)", "int8")
            .replace("bf16 weights", "bf16").replace("magnitude pruning", "pruned").replace("pruning", "pruned"))
    return f"{m} {meth}"


def pareto(df, xcol):
    """Points not dominated (smaller x AND higher test accuracy)."""
    d = df.sort_values([xcol, "test_acc"], ascending=[True, False])
    best, keep = -1, []
    for i, r in d.iterrows():
        if r.test_acc > best:
            keep.append(i)
            best = r.test_acc
    return df.loc[keep].sort_values(xcol)


def plot_tradeoff(df, xcol, xlabel, fname, title, ymin=40, offsets=None, legend_loc="lower right"):
    offsets = offsets or {}
    from matplotlib.ticker import FuncFormatter

    fig, ax = plt.subplots(figsize=(10, 6))
    shown = df[100 * df.test_acc >= ymin]
    hidden = df[100 * df.test_acc < ymin]
    for fam, (color, marker) in FAMILY_STYLE.items():
        g = shown[shown.family == fam]
        if len(g):
            ax.scatter(g[xcol], 100 * g.test_acc, s=80, color=color, marker=marker, label=fam,
                       edgecolors="white", linewidths=1.5, zorder=3)
    p = pareto(shown, xcol)
    ax.plot(p[xcol], 100 * p.test_acc, color="#9a9a9a", lw=1, ls="--", zorder=2, label="Pareto front")
    # direct labels on the Pareto points; default = right of the point, `offsets` places crowded ones
    for _, r in p.iterrows():
        lab = label_of(r)
        dx, dy, ha = offsets.get(lab, (8, -3, "left"))
        ax.annotate(lab, (r[xcol], 100 * r.test_acc), textcoords="offset points", xytext=(dx, dy),
                    fontsize=8.5, color="#222", ha=ha)
    if len(hidden):
        txt = "off chart: " + ", ".join(f"{label_of(r)} = {100 * r.test_acc:.1f} %" for _, r in hidden.iterrows())
        ax.text(0.01, 0.01, txt, transform=ax.transAxes, fontsize=8, color="#555")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}" if str(f"{v:g}")[0] in "25" else ""))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("test accuracy (%)")
    ax.set_ylim(ymin, 95)
    ax.set_title(title)
    ax.legend(loc=legend_loc, fontsize=9)
    save(fig, fname)


ABOVE, BELOW = (0, 9, "center"), (0, -15, "center")
SIZE_OFFSETS = {
    "MNv3-S KD bf16": BELOW,
    "MNv3-L no KD int8": (6, 6, "left"),
    "MNv3-L KD bf16": ABOVE,
    "MNv3-L KD fp32": BELOW,
    "Swin-B int8": ABOVE,
    "Swin-B fp32": (-8, 6, "right"),
}
LATENCY_OFFSETS = {
    "MNv3-S KD fp32": (-4, 8, "left"),
    "MNv3-S KD bf16": BELOW,
    "MNv3-L no KD fp32": (6, -14, "left"),
    "MNv3-L KD fp32": ABOVE,
    "ViT-B pruned 30% + int8": BELOW,
    "ViT-B int8": (-8, -3, "right"),
    "ViT-B bf16": ABOVE,
    "Swin-B int8": BELOW,
    "Swin-B fp32": ABOVE,
}

if __name__ == "__main__":
    plot_bits()
    plot_pruning()
    plot_layer_drop()
    plot_distillation_curves()
    df = summary()
    plot_tradeoff(df, "size_mb", "size of the saved weights (MB, log scale)", "tradeoff_size.png",
                  "Compression vs test accuracy (Food-101, 20 200 test images)",
                  offsets=SIZE_OFFSETS, legend_loc="upper left")
    plot_tradeoff(df, "latency_ms", "latency for 1 image on the CPU (ms, log scale)", "tradeoff_latency.png",
                  "Inference time vs test accuracy (Ryzen 7 7700X, 16 threads)", offsets=LATENCY_OFFSETS)
