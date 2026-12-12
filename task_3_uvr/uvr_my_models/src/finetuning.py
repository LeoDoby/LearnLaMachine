"""Fine-tune a pre-trained UVR MDX-Net model on degraded audio (2.3.3).

Starting point: an MDX-Net ONNX file of UVR's model folder (default
UVR-MDX-NET-Inst_HQ_3). onnx2torch turns it into a PyTorch module whose
outputs match the ONNX file (relative difference ~2e-5, checked by
load_pretrained). onnx2torch keeps the weights of the MatMul layers (the
frequency-mixing "TDF" layers of MDX-Net, 6.3 M of the 16.7 M weights of
HQ_3) as constant buffers: make_initializers_trainable turns them back into
parameters, so the whole network can be trained.

The model keeps its contract with UVR: input = spectrogram of a mixture chunk
[batch, 4, dim_f, frames] with the base model's STFT (n_fft 6144, dim_f 3072
for HQ_3), output = spectrogram of its primary stem (Instrumental for HQ_3).
The loss compares the output with the spectrogram of that stem (Config.loss):
    mse  mean squared error (default). The spectrogram holds the real and
         imaginary parts, so by Parseval it is proportional to the squared
         error of the waveform, i.e. the denominator of the SDR.
    l1   mean absolute error. Not aligned with the SDR: every bin weighs the
         same, and most bins are quiet high frequencies. On training crops,
         untouched HQ_3 has a higher L1 than returning the mixture itself
         (0.47 vs 0.27 on phone audio) while its MSE is 4x lower; the first
         fine-tuning runs (ft_*) used it and all made HQ_3 worse.

Same data, split, sampler and live logs as src/training.py (2.3.2): 80
training songs, 14 validation songs separated with UVR's pipeline every
eval_every steps, scored on both stems (plain SDR, median), on the clean and
the phone versions. Step 0 is the base model itself, so the kept checkpoint
is never worse than the base model on the validation songs.

Fine-tuning choices (Config):
    lr        small (1e-5 by default): start from the pre-trained minimum and
              move a little, instead of re-learning (and forgetting)
    freeze    "encoder": train only the layers from the first upsampling on
              (decoder and output), keep the encoder's features
    BatchNorm always in eval mode: its running statistics, estimated on
              HQ_3's large training set, are kept; batches of 4 crops are too
              small to re-estimate them
"""

import csv
import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf
import torch
from onnx2torch import convert
from torch import nn

from src.data_preparation import DATA_DIR
from src.metrics import plain_sdr
from src.model_saving import MDX_DIR, export_onnx, install_in_uvr, load_settings
from src.spectrograms import HOP, stft
from src.training import (
    CHECKPOINTS_DIR, RUNS_DIR, SMOOTHING_WINDOW, VALIDATION_SETS, BatchSampler, TorchSession,
    format_duration, load_training_clips, smooth, split_songs, write_history,
)
from src.uvr_inference import N_LOW_BINS_ZEROED, MdxSettings, demix

STEMS = ("instr", "vocals")


LOSSES = {"mse": nn.functional.mse_loss, "l1": nn.functional.l1_loss}


@dataclass
class Config:
    name: str = "HQ3_FT_Phone"
    base_model: str = "UVR-MDX-NET-Inst_HQ_3"
    dataset: str = "musdb7_phone"  # musdb7, musdb7_phone or both (src/training.DATASETS)
    n_train_clips: int | None = None
    steps: int = 300
    batch_size: int = 4
    lr: float = 1e-5
    crop_frames: int = 64  # must be a multiple of 32 for HQ_3 (5 halvings of the time axis)
    remix: bool = True
    gain: bool = False
    channel_swap: bool = False
    freeze: str = "none"  # none or encoder
    loss: str = "mse"  # mse or l1 (LOSSES)
    eval_every: int = 50
    log_every: int = 5
    seed: int = 0
    threads: int = 0
    export: bool = True
    notes: dict = field(default_factory=dict)


def make_initializers_trainable(model: nn.Module):
    """onnx2torch stores the ONNX initializers that are not weights of a
    torch layer (here the MatMul matrices) as buffers: make them parameters."""
    initializers = getattr(model, "initializers", None)
    if initializers is None:
        return
    for name in list(initializers._buffers):
        tensor = initializers._buffers.pop(name)
        initializers.register_parameter(name, nn.Parameter(tensor.clone()))


def load_pretrained(base_model: str):
    """UVR's <base_model>.onnx -> (trainable PyTorch module, its UVR settings dict)."""
    onnx_path = MDX_DIR / f"{base_model}.onnx"
    # an in-memory ModelProto: with a path, onnx2torch writes a temporary file
    # next to the model, which fails on Windows
    model = convert(onnx.load(str(onnx_path)))
    make_initializers_trainable(model)
    return model, load_settings(onnx_path)


def freeze_encoder(model: nn.Module):
    """Freeze every weight used before the first ConvTranspose2d (the first
    upsampling of the U-Net) in the graph's execution order."""
    frozen = 0
    for node in model.graph.nodes:
        if node.op == "call_module":
            module = model.get_submodule(node.target)
            if isinstance(module, nn.ConvTranspose2d):
                break
            for p in module.parameters():
                p.requires_grad_(False)
                frozen += p.numel()
        elif node.op == "get_attr":
            attribute = model.get_parameter(node.target) if "initializers" in node.target else None
            if attribute is not None:
                attribute.requires_grad_(False)
                frozen += attribute.numel()
    return frozen


def set_train_mode(model: nn.Module):
    """model.train() with every BatchNorm kept in eval mode (frozen statistics)."""
    model.train()
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def to_input(wave: torch.Tensor, settings: MdxSettings):
    spectrogram = stft(wave, settings.n_fft, settings.dim_f)
    spectrogram[:, :, :N_LOW_BINS_ZEROED] = 0  # as UVR does before the model
    return spectrogram


def load_validation_stems(songs):
    """{dataset: [(mixture [2, n], vocals [n, 2], accompaniment [n, 2])]}"""
    clips = {}
    for name in VALIDATION_SETS:
        clips[name] = []
        for song in songs:
            folder = DATA_DIR / name / "train" / song
            stems = [sf.read(str(folder / f"{stem}.wav"), dtype="float32")[0]
                     for stem in ("mixture", "vocals", "accompaniment")]
            clips[name].append((np.ascontiguousarray(stems[0].T), stems[1], stems[2]))
    return clips


def validation_scores(session, clips, settings: MdxSettings):
    """Median plain SDR of both stems over the clips, separated as UVR would
    (primary stem x compensate, secondary = mixture - primary)."""
    scores = {stem: [] for stem in STEMS}
    for mixture, vocals, accompaniment in clips:
        primary = demix(mixture, settings, session) * settings.compensate
        stems = {settings.primary_stem: primary, settings.secondary_stem: mixture - primary}
        n = len(vocals)
        scores["instr"].append(plain_sdr(accompaniment, stems["Instrumental"].T[:n]))
        scores["vocals"].append(plain_sdr(vocals, stems["Vocals"].T[:n]))
    return {stem: float(np.median(values)) for stem, values in scores.items()}


def selection_score(row, dataset):
    """Instrumental SDR (the output of a vocal remover) on the data trained on."""
    if dataset == "both":
        return (row["val_instr_musdb7"] + row["val_instr_musdb7_phone"]) / 2
    return row[f"val_instr_{dataset}"]


def plot_history(step_losses, history, config: Config, path: Path):
    fig, (ax_loss, ax_sdr) = plt.subplots(1, 2, figsize=(11, 4))
    if step_losses:
        steps, losses = zip(*step_losses)
        ax_loss.plot(steps, losses, color="0.8", linewidth=0.8, label="per step")
        ax_loss.plot(steps, smooth(losses), color="#2a78d6",
                     label=f"moving average ({SMOOTHING_WINDOW} steps)")
        ax_loss.set_yscale("log")
        ax_loss.legend(fontsize=8)
    ax_loss.set_xlabel("training step")
    ax_loss.set_ylabel(f"train {config.loss.upper()} loss on the output spectrogram")
    ax_loss.set_title(f"{config.name}: {config.base_model} fine-tuned on {config.dataset}",
                      fontsize=10, loc="left")
    for name, color in zip(VALIDATION_SETS, ("#2a78d6", "#eb6834")):
        ax_sdr.plot([r["step"] for r in history], [r[f"val_instr_{name}"] for r in history],
                    marker="o", color=color, label=f"{name} instrumental")
        ax_sdr.plot([r["step"] for r in history], [r[f"val_vocals_{name}"] for r in history],
                    marker="x", linestyle="--", color=color, label=f"{name} vocals")
    ax_sdr.set_xlabel("training step")
    ax_sdr.set_ylabel("median plain SDR, 14 validation clips (dB)")
    ax_sdr.legend(fontsize=8)
    for ax in (ax_loss, ax_sdr):
        ax.grid(color="0.9")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def finetune(config: Config):
    if config.threads:
        torch.set_num_threads(config.threads)
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    rng = random.Random(config.seed)

    model, settings_dict = load_pretrained(config.base_model)
    settings = MdxSettings(
        n_fft=settings_dict["mdx_n_fft_scale_set"], dim_f=settings_dict["mdx_dim_f_set"],
        dim_t=2 ** settings_dict["mdx_dim_t_set"], primary_stem=settings_dict["primary_stem"],
        compensate=settings_dict["compensate"],
    )
    target_stem = "accompaniment" if settings.primary_stem == "Instrumental" else "vocals"
    frozen = freeze_encoder(model) if config.freeze == "encoder" else 0
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_parameters = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in trainable)

    train_songs, validation_songs = split_songs()
    if config.n_train_clips:
        train_songs = sorted(random.Random(1234).sample(train_songs, config.n_train_clips))
    sampler = BatchSampler(load_training_clips(config.dataset, train_songs), config, rng)
    validation_clips = load_validation_stems(validation_songs)
    print(f"{config.name}: {config.base_model} ({n_parameters} weights, {n_trainable} trained, "
          f"{frozen} frozen), {len(train_songs)} training songs ({config.dataset}), "
          f"primary stem {settings.primary_stem}", flush=True)
    optimizer = torch.optim.Adam(trainable, lr=config.lr)
    loss_fn = LOSSES[config.loss]

    run_dir = RUNS_DIR / config.name
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = CHECKPOINTS_DIR / config.name / "best.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({**asdict(config), "kind": "finetune"}, indent=2))

    def evaluate(step, train_loss, s_per_step):
        model.eval()
        session = TorchSession(model)
        eval_start = time.perf_counter()
        row = {"step": step, "train_loss": train_loss, "s_per_step": s_per_step}
        for name in VALIDATION_SETS:
            scores = validation_scores(session, validation_clips[name], settings)
            for stem in STEMS:
                row[f"val_{stem}_{name}"] = round(scores[stem], 3)
        row["eval_s"] = round(time.perf_counter() - eval_start, 1)
        row["time_s"] = round(time.perf_counter() - start, 1)
        set_train_mode(model)
        print(f"[{config.name}] validation at step {step}: " + ", ".join(
            f"{name} instr {row[f'val_instr_{name}']:.2f} / vocals {row[f'val_vocals_{name}']:.2f} dB"
            for name in VALIDATION_SETS) + f" ({row['eval_s']:.0f} s)", flush=True)
        return row

    (run_dir / "summary.json").unlink(missing_ok=True)
    steps_file = open(run_dir / "steps.csv", "w", newline="")
    steps_writer = csv.writer(steps_file)
    steps_writer.writerow(["step", "loss", "step_s", "time_s"])
    n_evaluations = config.steps // config.eval_every + 1

    start = time.perf_counter()
    history = [evaluate(0, None, None)]
    write_history(history, run_dir / "history.csv")
    best, best_step = selection_score(history[0], config.dataset), 0
    torch.save(model.state_dict(), checkpoint)
    losses, step_losses = [], []
    steps_start = time.perf_counter()
    for step in range(1, config.steps + 1):
        step_start = time.perf_counter()
        mixtures, vocals = sampler()
        target = vocals if target_stem == "vocals" else mixtures - vocals
        loss = loss_fn(model(to_input(mixtures, settings)), to_input(target, settings))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        step_losses.append((step, loss.item()))
        steps_writer.writerow([step, f"{loss.item():.5f}", f"{time.perf_counter() - step_start:.3f}",
                               f"{time.perf_counter() - start:.1f}"])
        steps_file.flush()

        if step % config.log_every == 0:
            s_per_step = (time.perf_counter() - steps_start) / len(losses)
            eta = ((config.steps - step) * s_per_step
                   + (n_evaluations - len(history)) * history[-1]["eval_s"])
            print(f"[{config.name}] step {step}/{config.steps} ({100 * step / config.steps:.0f}%)"
                  f" | loss {loss.item():.4f} (avg {smooth([l for _, l in step_losses])[-1]:.4f})"
                  f" | {s_per_step:.2f} s/step | elapsed {format_duration(time.perf_counter() - start)}"
                  f" | ETA {format_duration(eta)} | best val {best:.2f} dB @ step {best_step}",
                  flush=True)

        if step % config.eval_every == 0 or step == config.steps:
            s_per_step = round((time.perf_counter() - steps_start) / len(losses), 2)
            row = evaluate(step, round(float(np.mean(losses)), 5), s_per_step)
            losses = []
            history.append(row)
            if selection_score(row, config.dataset) > best:
                best, best_step = selection_score(row, config.dataset), step
                torch.save(model.state_dict(), checkpoint)
                print(f"[{config.name}] new best checkpoint: {best:.2f} dB", flush=True)
            write_history(history, run_dir / "history.csv")
            plot_history(step_losses, history, config, run_dir / "curves.png")
            steps_start = time.perf_counter()
    steps_file.close()

    best_row = next(row for row in history if row["step"] == best_step)
    summary = {
        "name": config.name, "base_model": config.base_model, "dataset": config.dataset,
        "lr": config.lr, "freeze": config.freeze, "n_train_songs": len(train_songs),
        "n_parameters": n_parameters, "n_trained": n_trainable, "best_step": best_step,
        "best_selection_sdr": round(best, 3),
        **{k: v for k, v in best_row.items() if k.startswith("val_")},
        **{f"base_{k}": v for k, v in history[0].items() if k.startswith("val_")},
        "train_time_s": round(time.perf_counter() - start),
    }
    if config.export:
        summary["onnx"] = str(export_run(config))
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def load_run(name: str):
    config = Config(**{k: v for k, v in json.loads((RUNS_DIR / name / "config.json").read_text()).items()
                       if k != "kind"})
    model, settings = load_pretrained(config.base_model)
    model.load_state_dict(torch.load(CHECKPOINTS_DIR / name / "best.pt"))
    return config, model.eval(), settings


def export_run(config: Config):
    """Best checkpoint -> <UVR>/models/MDX_Net_Models/<name>.onnx, with the
    base model's settings (same STFT, primary stem and compensate), so it
    appears in the GUI next to the base model. Checks onnxruntime vs PyTorch."""
    _, model, settings = load_run(config.name)
    onnx_path = MDX_DIR / f"{config.name}.onnx"
    export_onnx(model, onnx_path, dim_f=settings["mdx_dim_f_set"])
    install_in_uvr(onnx_path, settings)
    n_samples = HOP * (2 ** settings["mdx_dim_t_set"] - 1)
    x = stft(torch.randn(1, 2, n_samples) * 0.1, settings["mdx_n_fft_scale_set"],
             settings["mdx_dim_f_set"])
    with torch.no_grad():
        expected = model(x).numpy()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = session.run(None, {"input": x.numpy()})[0]
    error = float(np.abs(got - expected).max() / (np.abs(expected).max() + 1e-12))
    print(f"ONNX vs PyTorch, relative max difference: {error:.2e}")
    assert error < 1e-3, "the exported ONNX file does not match the PyTorch model"
    return onnx_path
