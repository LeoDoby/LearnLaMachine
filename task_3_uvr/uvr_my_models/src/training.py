"""Train a small separation network from scratch, validate it as UVR would run it (2.3.2).

Data: the 94 MUSDB18-7 training clips, split by song into 80 for training and
14 for validation (fixed split, seeded independently of the run). The 50 test
clips are never used here: they are scored afterwards by 6_evaluate.py.

Training step: a batch of random audio crops -> STFT (src/spectrograms.py, the
3 lowest bins zeroed as UVR does) -> model -> L1 loss against the vocals'
spectrogram. The crops are shorter than a UVR chunk (crop_frames frames
instead of 256) to make a step cheaper on CPU; the networks are fully
convolutional, so they accept 256 frames at inference.

Validation: every eval_every steps, the model separates the full validation
clips with UVR's own pipeline (src/uvr_inference.demix: same padding,
chunking, cross-fade, 256-frame chunks), and the vocals are scored with plain
SDR (median over the clips). The checkpoint with the best validation SDR is
kept, then exported to ONNX for UVR.
"""

import csv
import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch

from src.data_preparation import DATA_DIR
from src.metrics import plain_sdr
from src.model_saving import MDX_DIR, export_onnx, install_in_uvr
from src.models import build_model, count_parameters
from src.spectrograms import DIM_F, DIM_T, HOP, stft
from src.uvr_inference import N_LOW_BINS_ZEROED, MdxSettings, demix

TASK_DIR = Path(__file__).resolve().parents[2]
RUNS_DIR = TASK_DIR / "results" / "runs"
CHECKPOINTS_DIR = Path(__file__).resolve().parents[1] / "checkpoints"  # git-ignored

N_VALIDATION_CLIPS = 14
SPLIT_SEED = 1234  # fixed: every run has the same train / validation songs
# Training data -> datasets the clips are read from
DATASETS = {
    "musdb7": ["musdb7"],
    "musdb7_phone": ["musdb7_phone"],
    "both": ["musdb7", "musdb7_phone"],  # clean and degraded versions of the same songs
}
VALIDATION_SETS = ("musdb7", "musdb7_phone")
GAIN_RANGE_DB = 6.0
SMOOTHING_WINDOW = 20  # steps, for the moving average of the train loss
# Same settings as the benchmark: our STFT, 256 frames, primary stem Vocals
SETTINGS = MdxSettings(n_fft=4096, dim_f=DIM_F, dim_t=DIM_T, primary_stem="Vocals", compensate=1.0)


@dataclass
class Config:
    name: str = "SmallNN_UnetMask"
    architecture: str = "unet_mask"
    width: int = 16
    depth: int = 4  # conv_mask
    levels: int = 3  # unet_*
    dataset: str = "musdb7"
    n_train_clips: int | None = None  # None: the 80 training songs
    steps: int = 600
    batch_size: int = 8
    lr: float = 1e-3
    crop_frames: int = 64
    remix: bool = True
    gain: bool = False
    channel_swap: bool = False
    eval_every: int = 100
    log_every: int = 10  # a progress line every log_every steps
    seed: int = 0
    threads: int = 0  # torch CPU threads; 0 = torch's default (all cores)
    export: bool = True
    notes: dict = field(default_factory=dict)


def split_songs():
    """Training-clip names -> (train songs, validation songs), same for every run."""
    songs = sorted(p.name for p in (DATA_DIR / "musdb7" / "train").iterdir())
    random.Random(SPLIT_SEED).shuffle(songs)
    return sorted(songs[N_VALIDATION_CLIPS:]), sorted(songs[:N_VALIDATION_CLIPS])


def read(path: Path):
    return torch.from_numpy(sf.read(str(path), dtype="float32")[0].T.copy())  # [2, n]


def load_training_clips(dataset: str, songs: list[str]):
    """(vocals, accompaniment) waveforms of the songs, from each dataset of the choice."""
    return [
        (read(DATA_DIR / name / "train" / song / "vocals.wav"),
         read(DATA_DIR / name / "train" / song / "accompaniment.wav"))
        for name in DATASETS[dataset] for song in songs
    ]


class BatchSampler:
    """Random crops of crop_frames frames, with the chosen data augmentation:
    remix          vocals of one clip + accompaniment of another (new "songs")
    gain           random gain of +-6 dB on each stem
    channel_swap   left and right swapped, independently for each stem
    """

    def __init__(self, clips, config: Config, rng: random.Random):
        self.clips, self.config, self.rng = clips, config, rng
        self.n_samples = HOP * (config.crop_frames - 1)

    def crop(self, wave):
        start = self.rng.randint(0, wave.shape[1] - self.n_samples)
        wave = wave[:, start:start + self.n_samples]
        if self.config.gain:
            wave = wave * 10 ** (self.rng.uniform(-GAIN_RANGE_DB, GAIN_RANGE_DB) / 20)
        if self.config.channel_swap and self.rng.random() < 0.5:
            wave = wave.flip(0)
        return wave

    def __call__(self):
        mixtures, vocals = [], []
        for _ in range(self.config.batch_size):
            v, a = self.rng.choice(self.clips)
            if self.config.remix:
                a = self.rng.choice(self.clips)[1]
            v, a = self.crop(v), self.crop(a)
            mixtures.append(v + a)
            vocals.append(v)
        return torch.stack(mixtures), torch.stack(vocals)


def to_model_input(wave: torch.Tensor):
    spectrogram = stft(wave)
    spectrogram[:, :, :N_LOW_BINS_ZEROED] = 0  # as UVR does before the model
    return spectrogram


class TorchSession:
    """Stand-in for onnxruntime.InferenceSession, so that src/uvr_inference.demix
    runs the PyTorch model during training exactly as UVR runs the ONNX file."""

    def __init__(self, model):
        self.model = model

    def run(self, _output_names, inputs):
        with torch.no_grad():
            return [self.model(torch.from_numpy(inputs["input"])).numpy()]


def load_validation_clips(songs):
    """{dataset: [(mixture [2, n] numpy, vocals [n, 2] numpy)]}"""
    clips = {}
    for name in VALIDATION_SETS:
        clips[name] = []
        for song in songs:
            folder = DATA_DIR / name / "train" / song
            mixture = sf.read(str(folder / "mixture.wav"), dtype="float32")[0]
            vocals = sf.read(str(folder / "vocals.wav"), dtype="float32")[0]
            clips[name].append((np.ascontiguousarray(mixture.T), vocals))
    return clips


def validation_sdr(session, clips):
    """Median plain SDR of the vocals over the clips, separated as UVR would."""
    scores = [plain_sdr(vocals, demix(mixture, SETTINGS, session).T[: len(vocals)])
              for mixture, vocals in clips]
    return float(np.median(scores))


def selection_score(row, dataset):
    """The validation score used to pick the best checkpoint: on the data the model is trained on."""
    if dataset == "both":
        return (row["val_sdr_musdb7"] + row["val_sdr_musdb7_phone"]) / 2
    return row[f"val_sdr_{dataset}"]


def smooth(values, window: int = SMOOTHING_WINDOW):
    """Moving average over the last `window` values (shorter at the start)."""
    values = np.asarray(values, dtype=float)
    cumulative = np.cumsum(np.insert(values, 0, 0.0))
    counts = np.minimum(np.arange(1, len(values) + 1), window)
    return (cumulative[1:] - cumulative[np.arange(1, len(values) + 1) - counts]) / counts


def plot_training(step_losses, history, title, axes):
    """Draw the per-step train loss (raw and smoothed) and the validation SDR on 2 axes."""
    ax_loss, ax_sdr = axes
    if step_losses:
        steps, losses = zip(*step_losses)
        ax_loss.plot(steps, losses, color="0.8", linewidth=0.8, label="per step")
        ax_loss.plot(steps, smooth(losses), color="#2a78d6",
                     label=f"moving average ({SMOOTHING_WINDOW} steps)")
        ax_loss.set_yscale("log")
        ax_loss.legend(fontsize=8)
    ax_loss.set_xlabel("training step")
    ax_loss.set_ylabel("train L1 loss on the spectrogram")
    for name, color in zip(VALIDATION_SETS, ("#2a78d6", "#eb6834")):
        ax_sdr.plot([row["step"] for row in history], [row[f"val_sdr_{name}"] for row in history],
                    marker="o", color=color, label=f"{name} validation")
    ax_sdr.set_xlabel("training step")
    ax_sdr.set_ylabel("median vocals SDR, 14 validation clips (dB)")
    ax_sdr.legend(fontsize=8)
    for ax in axes:
        ax.grid(color="0.9")
    ax_loss.set_title(title, fontsize=10, loc="left")


def plot_history(step_losses, history, config, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    plot_training(step_losses, history, f"{config.name}: {config.architecture}, "
                  f"trained on {config.dataset}", axes)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_history(history, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def format_duration(seconds: float):
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m" if hours else f"{minutes}m{seconds:02d}s"


def train(config: Config):
    if config.threads:
        torch.set_num_threads(config.threads)
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    rng = random.Random(config.seed)

    train_songs, validation_songs = split_songs()
    if config.n_train_clips:
        train_songs = sorted(random.Random(SPLIT_SEED).sample(train_songs, config.n_train_clips))
    sampler = BatchSampler(load_training_clips(config.dataset, train_songs), config, rng)
    validation_clips = load_validation_clips(validation_songs)

    model = build_model(config.architecture, config.width, config.depth, config.levels)
    n_parameters = count_parameters(model)
    print(f"{config.name}: {config.architecture}, {n_parameters} parameters, "
          f"{len(train_songs)} training songs ({config.dataset})", flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)

    run_dir = RUNS_DIR / config.name
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = CHECKPOINTS_DIR / config.name / "best.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(config), indent=2))

    def evaluate(step, train_loss, s_per_step):
        model.eval()
        session = TorchSession(model)
        eval_start = time.perf_counter()
        row = {"step": step, "train_loss": train_loss, "s_per_step": s_per_step}
        for name in VALIDATION_SETS:
            row[f"val_sdr_{name}"] = round(validation_sdr(session, validation_clips[name]), 3)
        row["eval_s"] = round(time.perf_counter() - eval_start, 1)
        row["time_s"] = round(time.perf_counter() - start, 1)
        model.train()
        print(f"[{config.name}] validation at step {step}: "
              + ", ".join(f"{name} {row[f'val_sdr_{name}']:.2f} dB" for name in VALIDATION_SETS)
              + f" ({row['eval_s']:.0f} s)", flush=True)
        return row

    # Live logs, rewritten while training (read by 3c_watch_training.py):
    #   steps.csv    one line per step: loss and duration
    #   history.csv  one line per validation; curves.png redrawn at each one
    (run_dir / "summary.json").unlink(missing_ok=True)  # the run is in progress
    steps_file = open(run_dir / "steps.csv", "w", newline="")
    steps_writer = csv.writer(steps_file)
    steps_writer.writerow(["step", "loss", "step_s", "time_s"])
    n_evaluations = config.steps // config.eval_every + 1

    start = time.perf_counter()
    history = [evaluate(0, None, None)]
    write_history(history, run_dir / "history.csv")
    best = selection_score(history[0], config.dataset)
    best_step = 0
    torch.save(model.state_dict(), checkpoint)
    losses, step_losses = [], []
    steps_start = time.perf_counter()
    for step in range(1, config.steps + 1):
        step_start = time.perf_counter()
        mixtures, vocals = sampler()
        estimate = model(to_model_input(mixtures))
        target = to_model_input(vocals)
        loss = torch.nn.functional.l1_loss(estimate, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        step_losses.append((step, loss.item()))
        step_s = time.perf_counter() - step_start
        steps_writer.writerow([step, f"{loss.item():.5f}", f"{step_s:.3f}",
                               f"{time.perf_counter() - start:.1f}"])
        steps_file.flush()

        if step % config.log_every == 0:
            # ETA: remaining steps at the recent speed + remaining validations
            s_per_step = (time.perf_counter() - steps_start) / len(losses)
            n_evals_left = n_evaluations - len(history)
            eta = (config.steps - step) * s_per_step + n_evals_left * history[-1]["eval_s"]
            recent = smooth([l for _, l in step_losses])[-1]
            print(f"[{config.name}] step {step}/{config.steps} ({100 * step / config.steps:.0f}%)"
                  f" | loss {loss.item():.4f} (avg {recent:.4f}) | {s_per_step:.2f} s/step"
                  f" | elapsed {format_duration(time.perf_counter() - start)}"
                  f" | ETA {format_duration(eta)}"
                  f" | best val {best:.2f} dB @ step {best_step}", flush=True)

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
    train_time = time.perf_counter() - start

    best_row = next(row for row in history if row["step"] == best_step)
    summary = {
        "name": config.name, "architecture": config.architecture,
        "dataset": config.dataset, "n_train_songs": len(train_songs),
        "n_parameters": n_parameters, "best_step": best_step,
        "best_selection_sdr": round(best, 3),
        **{k: v for k, v in best_row.items() if k.startswith("val_sdr")},
        "initial_selection_sdr": round(selection_score(history[0], config.dataset), 3),
        "train_time_s": round(train_time),
    }
    if config.export:
        summary["onnx"] = str(export_run(config))
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def load_run(name: str):
    config = Config(**json.loads((RUNS_DIR / name / "config.json").read_text()))
    model = build_model(config.architecture, config.width, config.depth, config.levels)
    model.load_state_dict(torch.load(CHECKPOINTS_DIR / name / "best.pt"))
    return config, model.eval()


def export_run(config: Config):
    """Best checkpoint of the run -> <UVR>/models/MDX_Net_Models/<name>.onnx and
    its settings JSON (same settings as the benchmark), so it appears in the
    GUI. Checks that onnxruntime gives the same output as PyTorch."""
    _, model = load_run(config.name)
    onnx_path = MDX_DIR / f"{config.name}.onnx"
    export_onnx(model, onnx_path)
    install_in_uvr(onnx_path)
    x = to_model_input(torch.randn(1, 2, HOP * (DIM_T - 1)) * 0.1)
    with torch.no_grad():
        expected = model(x).numpy()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = session.run(None, {"input": x.numpy()})[0]
    error = float(np.abs(got - expected).max() / (np.abs(expected).max() + 1e-12))
    print(f"ONNX vs PyTorch, relative max difference: {error:.2e}")
    assert error < 1e-3, "the exported ONNX file does not match the PyTorch model"
    return onnx_path
