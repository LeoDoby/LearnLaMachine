"""
Step 6 - knowledge distillation (Hinton, Vinyals & Dean 2015, "Distilling the Knowledge
in a Neural Network") of the reference network into small CNNs.

Student: a small ImageNet-pretrained CNN (MobileNetV3, Howard et al. 2019) whose
classifier is replaced by a 101-class layer, trained on the 75 750 train images with

    loss = alpha * T^2 * KL( softmax(z_teacher / T) || softmax(z_student / T) )
         + (1 - alpha) * CrossEntropy(z_student, y)

The teacher's soft targets (its full probability vector, softened by the temperature T)
tell the student which wrong classes are "almost right" (e.g. a steak that looks like
filet mignon), more information per image than the one-hot label alone.
alpha = 0 is the ablation "same student, same schedule, no teacher".

Implementation choices, all due to CPU-only training:
  - teacher logits precomputed once (teacher_logits.py), so the teacher cannot see the
    exact random crop the student sees (Beyer et al. 2022 recommend "consistent" teaching,
    which would cost one teacher forward per step here);
  - training at 160x160 (2x cheaper than 224) and evaluation at 160 and 224: a CNN trained
    with random-resized crops at low resolution is often better when tested at a higher
    resolution (Touvron et al. 2019, "Fixing the train-test resolution discrepancy").
    The evaluation resolution is chosen on the validation set;
  - bf16 autocast for the forward / backward (task 2.2: faster on this Zen 4 CPU);
  - AdamW, linear warm-up then cosine decay of the learning rate;
  - the best epoch is selected on the validation accuracy.

Output: results/distillation.csv (one row per student), results/distillation_curves.json,
checkpoints/<run>.pt

usage: uv run distill.py mnv3l_kd mnv3l_ce mnv3s_kd
"""

from __future__ import annotations

import json
import math
import sys
import time

import numpy as np
import torch
import torchvision
from torch import nn
from torch.nn import functional as F

from common import (
    CKPT_DIR,
    DATA_DIR,
    IMG_SIZE,
    RESULTS_DIR,
    evaluate,
    full_report,
    load_split,
    to_tensor,
    val_test_indices,
)

TEACHER = "swin_b"

RUNS = {
    # name: (architecture, alpha, temperature, epochs, lr)
    "mnv3l_kd": ("mobilenet_v3_large", 0.9, 4.0, 4, 1e-3),
    "mnv3l_ce": ("mobilenet_v3_large", 0.0, 1.0, 4, 1e-3),
    "mnv3s_kd": ("mobilenet_v3_small", 0.9, 4.0, 4, 1e-3),
}
TRAIN_SIZE = 160


def build_student(arch: str) -> nn.Module:
    """ImageNet-pretrained torchvision model with a new 101-class output layer."""
    if arch == "mobilenet_v3_large":
        m = torchvision.models.mobilenet_v3_large(weights="IMAGENET1K_V2")
    elif arch == "mobilenet_v3_small":
        m = torchvision.models.mobilenet_v3_small(weights="IMAGENET1K_V1")
    else:
        raise ValueError(arch)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 101)
    return m


def train_images(size: int) -> np.ndarray:
    """Train images at the training resolution (cached as uint8 to avoid resizing at every epoch)."""
    if size == IMG_SIZE:
        return load_split("train")[0]
    path = DATA_DIR / f"train_{size}.npy"
    if not path.exists():
        x224, _ = load_split("train")
        out = np.lib.format.open_memmap(path, "w+", np.uint8, (len(x224), size, size, 3))
        for i in range(0, len(x224), 1000):
            xb = torch.from_numpy(np.ascontiguousarray(x224[i : i + 1000])).permute(0, 3, 1, 2).float()
            xb = F.interpolate(xb, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
            out[i : i + 1000] = xb.round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()
        out.flush()
    return np.load(path, mmap_mode="r")


def augment(x: torch.Tensor, mode: str, gen: torch.Generator) -> torch.Tensor:
    """
    x: float (B, 3, S, S).  "flip": random horizontal flip.
    "crop": random-resized crop (area 50-100%, aspect 3/4-4/3) back to S, + flip.
    """
    b, _, s, _ = x.shape
    flip = torch.rand(b, generator=gen) < 0.5
    x = torch.where(flip.view(b, 1, 1, 1), x.flip(-1), x)
    if mode == "flip":
        return x
    out = torch.empty_like(x)
    area = torch.empty(b).uniform_(0.5, 1.0, generator=gen)
    logr = torch.empty(b).uniform_(math.log(3 / 4), math.log(4 / 3), generator=gen)
    for i in range(b):
        r = math.exp(logr[i])
        w = min(s, int(round(s * math.sqrt(area[i] * r))))
        h = min(s, int(round(s * math.sqrt(area[i] / r))))
        top = int(torch.randint(0, s - h + 1, (1,), generator=gen))
        left = int(torch.randint(0, s - w + 1, (1,), generator=gen))
        crop = x[i : i + 1, :, top : top + h, left : left + w]
        out[i] = F.interpolate(crop, size=(s, s), mode="bilinear", align_corners=False)[0]
    return out


def kd_loss(student_logits, teacher_logits, labels, alpha: float, T: float):
    ce = F.cross_entropy(student_logits, labels)
    if alpha == 0:
        return ce
    kl = F.kl_div(
        F.log_softmax(student_logits / T, dim=1),
        F.log_softmax(teacher_logits / T, dim=1),
        log_target=True,
        reduction="batchmean",
    )
    return alpha * T * T * kl + (1 - alpha) * ce


def train_student(
    run: str,
    student: nn.Module,
    norm: str,
    train_size: int,
    eval_size: int,
    alpha: float,
    T: float,
    epochs: int,
    lr: float,
    weight_decay: float = 0.05,
    batch_size: int = 64,
    aug: str = "crop",
    train_indices: np.ndarray | None = None,
    teacher: str = TEACHER,
    seed: int = 0,
) -> dict:
    """Train with knowledge distillation; keep the epoch with the best validation accuracy."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    x_train = train_images(train_size)
    _, y_all = load_split("train")
    t_all = np.load(DATA_DIR / "logits" / f"{teacher}_train.npy")
    idx_all = np.arange(len(y_all)) if train_indices is None else train_indices
    val_idx, _ = val_test_indices()

    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = len(idx_all) // batch_size
    total = epochs * steps_per_epoch
    warmup = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total - warmup))),
    )

    curve = {"epoch": [], "train_loss": [], "val_acc": [], "seconds": []}
    best = (-1.0, None)
    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        student.train()
        perm = idx_all[torch.randperm(len(idx_all), generator=gen).numpy()]
        losses = []
        for step in range(steps_per_epoch):
            idx = np.sort(perm[step * batch_size : (step + 1) * batch_size])  # sorted: faster memmap reads
            xb = augment(to_tensor(x_train[idx], norm, train_size), aug, gen)
            yb = torch.from_numpy(y_all[idx])
            tb = torch.from_numpy(t_all[idx].astype(np.float32))
            with torch.autocast("cpu", dtype=torch.bfloat16):
                out = student(xb)
            loss = kd_loss(out.float(), tb, yb, alpha, T)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
            if step % 100 == 0:
                el = time.perf_counter() - t_start
                print(f"  [{run}] epoch {epoch} step {step}/{steps_per_epoch} loss {np.mean(losses[-100:]):.3f}  {el / 60:.1f} min", flush=True)
        val_acc = evaluate(student, "test", val_idx, norm, size=eval_size, autocast_bf16=True, verbose=False)
        curve["epoch"].append(epoch)
        curve["train_loss"].append(float(np.mean(losses)))
        curve["val_acc"].append(val_acc)
        curve["seconds"].append(time.perf_counter() - t_start)
        print(f"  [{run}] epoch {epoch}: train loss {np.mean(losses):.3f}, validation accuracy {val_acc:.4f}", flush=True)
        if val_acc > best[0]:
            best = (val_acc, {k: v.detach().clone() for k, v in student.state_dict().items()})
    student.load_state_dict(best[1])
    torch.save(best[1], CKPT_DIR / f"{run}.pt")

    curves_path = RESULTS_DIR / "distillation_curves.json"
    all_curves = json.loads(curves_path.read_text()) if curves_path.exists() else {}
    all_curves[run] = curve
    curves_path.write_text(json.dumps(all_curves, indent=1))
    return {"train_minutes": (time.perf_counter() - t_start) / 60, "best_epoch": int(np.argmax(curve["val_acc"]) + 1)}


def quantize_cnn_int8(model: nn.Module, arch: str, norm: str, n_calib: int = 512) -> nn.Module:
    """
    Static int8 quantization of a CNN: weights AND activations in int8. The activation ranges
    are calibrated on n_calib train images. FX graph mode: the model is traced, conv+bn(+relu)
    are fused, and quantize / dequantize ops are inserted around the supported layers.
    """
    import copy

    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

    torch.backends.quantized.engine = "onednn"
    x, _ = load_split("train")
    calib = np.sort(np.random.default_rng(0).choice(len(x), n_calib, replace=False))
    example = to_tensor(x[calib[:2]], norm, IMG_SIZE)
    qm = prepare_fx(copy.deepcopy(model).eval(), get_default_qconfig_mapping("onednn"), (example,))
    with torch.inference_mode():
        for i in range(0, n_calib, 64):
            qm(to_tensor(x[calib[i : i + 64]], norm, IMG_SIZE))
    return convert_fx(qm)


if __name__ == "__main__":
    for run in sys.argv[1:] or RUNS:
        arch, alpha, T, epochs, lr = RUNS[run]
        print(f"=== {run}: {arch}, alpha={alpha}, T={T}, {epochs} epochs, lr={lr}")
        student = build_student(arch)
        info = train_student(run, student, "imagenet", TRAIN_SIZE, TRAIN_SIZE, alpha, T, epochs, lr)

        # evaluation resolution chosen on the validation set
        val_idx, _ = val_test_indices()
        val_by_size = {s: evaluate(student, "test", val_idx, "imagenet", size=s, verbose=False) for s in (160, 192, 224)}
        eval_size = max(val_by_size, key=val_by_size.get)
        print(f"  validation accuracy by test resolution: {val_by_size} -> {eval_size}")

        row = {"model": run, "arch": arch, "alpha": alpha, "T": T, "epochs": epochs, "lr": lr, "eval_size": eval_size}
        row |= info | {f"val_acc_{s}": a for s, a in val_by_size.items()}
        full_report("distillation.csv", student.eval(), "imagenet", row | {"method": "distilled fp32"}, size=eval_size)
        try:
            qs = quantize_cnn_int8(student, arch, "imagenet")
            full_report("distillation.csv", qs, "imagenet", row | {"method": "distilled + int8 static"}, size=eval_size)
        except Exception as e:  # quantized kernels are platform dependent
            print("  int8 static quantization failed:", repr(e))
