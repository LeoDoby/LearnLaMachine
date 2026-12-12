"""Step 1c: show what an MDX-Net model actually receives as input.

Usage (from task_3_uvr/uvr_my_models):  uv run 1c_plot_input_format.py
Needs: 0_download_data.py (test clips).

UVR never gives audio to an MDX-Net model. For each chunk of the song it
computes an STFT and passes a tensor of shape [batch, 4, dim_f, dim_t]:
    4      = Left-real, Left-imag, Right-real, Right-imag
    dim_f  = number of frequency bins kept (rows)
    dim_t  = number of STFT frames per chunk (columns), the GUI "Segment Size"

This script:
1. prints the input format of our models and of UVR-MDX-NET-Inst_HQ_3,
   with the values read from UVR's own settings files;
2. plots the mixture / vocals / accompaniment spectrograms of one chunk,
   exactly as the model sees them (figures/input_spectrograms.png);
3. compares our STFT (n_fft 4096) with HQ_3's (n_fft 6144) on the same audio,
   and draws how UVR cuts a song into chunks (figures/input_format.png).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle

from src.data_preparation import TEST_DIR, load
from src.model_saving import MDX_DIR, load_settings
from src.spectrograms import DIM_F, DIM_T, HOP, N_SAMPLES_IN_CHUNK, N_SAMPLES_IN_WINDOW, stft

TASK_DIR = Path(__file__).resolve().parents[1]
FIGURES_DIR = TASK_DIR / "figures"
SAMPLE_RATE = 44100
HQ3_PATH = MDX_DIR / "UVR-MDX-NET-Inst_HQ_3.onnx"
STEMS = ("mixture", "vocals", "accompaniment")
EPS = 1e-10


def input_format(name: str, n_fft: int, dim_f: int, dim_t: int, settings: dict):
    """Every quantity derived from the 3 STFT settings, as UVR computes them
    (separate.py, SeperateMDX.initialize_model_settings and demix)."""
    chunk = HOP * (dim_t - 1)
    trim = n_fft // 2
    return {
        "model": name,
        "n_fft (window, samples)": n_fft,
        "window duration (ms)": round(n_fft / SAMPLE_RATE * 1000, 1),
        "hop (samples)": HOP,
        "hop duration (ms)": round(HOP / SAMPLE_RATE * 1000, 1),
        "frequency bins n_fft/2+1": n_fft // 2 + 1,
        "dim_f (bins kept)": dim_f,
        "bin spacing (Hz)": round(SAMPLE_RATE / n_fft, 2),
        "highest bin kept (Hz)": round((dim_f - 1) * SAMPLE_RATE / n_fft),
        "dim_t (frames per chunk)": dim_t,
        "chunk (samples)": chunk,
        "chunk duration (s)": round(chunk / SAMPLE_RATE, 2),
        "trim per side (samples)": trim,
        "step between chunks (samples)": chunk - n_fft,
        "input tensor": f"[batch, 4, {dim_f}, {dim_t}]",
        "primary stem": settings["primary_stem"],
        "compensate": settings["compensate"],
    }


def magnitude_db(spectrogram: torch.Tensor):
    """[4, F, T] model input -> left-channel magnitude in dB, [F, T]."""
    left = torch.complex(spectrogram[0], spectrogram[1])
    return 20 * torch.log10(left.abs() + EPS).numpy()


def pick_clip():
    """The test clip whose vocals are loudest relative to the accompaniment,
    so that the vocal harmonics are visible in the figure."""

    def vocals_ratio(clip_dir: Path):
        vocals = load(clip_dir / "vocals.wav")[:, :N_SAMPLES_IN_CHUNK]
        accompaniment = load(clip_dir / "accompaniment.wav")[:, :N_SAMPLES_IN_CHUNK]
        return float((vocals**2).sum() / ((accompaniment**2).sum() + EPS))

    return max(sorted(TEST_DIR.iterdir()), key=vocals_ratio)


def plot_spectrograms(clip_dir: Path):
    waves = {stem: load(clip_dir / f"{stem}.wav")[:, :N_SAMPLES_IN_CHUNK] for stem in STEMS}
    spectrograms = {stem: stft(wave[None])[0] for stem, wave in waves.items()}
    print("Model input shape for one chunk:", tuple(stft(waves["mixture"][None]).shape))

    bin_hz = SAMPLE_RATE / N_SAMPLES_IN_WINDOW
    frame_s = HOP / SAMPLE_RATE
    # pcolormesh edges: one cell per (frame, bin); bin 0 (0 Hz) is left out
    # because the frequency axis is logarithmic
    time_edges = (np.arange(DIM_T + 1) - 0.5) * frame_s
    freq_edges = (np.arange(1, DIM_F + 1) - 0.5) * bin_hz

    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    for ax, stem in zip(axes, STEMS):
        image = ax.pcolormesh(
            time_edges,
            freq_edges,
            magnitude_db(spectrograms[stem])[1:],
            vmin=-60,
            vmax=40,
            cmap="magma",
        )
        ax.set_yscale("log")
        ax.set_ylim(30, SAMPLE_RATE / 2)
        ax.set_ylabel("Frequency (Hz)")
        ax.set_title(f"{stem.capitalize()}: left channel, |STFT| in dB")
        # second axes: the same plot in the model's units (bin / frame index)
        bins_axis = ax.secondary_yaxis(
            "right", functions=(lambda f: f / bin_hz, lambda b: b * bin_hz)
        )
        bins_axis.set_ylabel("Bin index (0 to dim_f - 1)")
        fig.colorbar(image, ax=ax, pad=0.08, label="Magnitude (dB)")

    axes[-1].set_xlabel("Time (s)")
    frames_axis = axes[0].secondary_xaxis(
        "top", functions=(lambda t: t / frame_s, lambda f: f * frame_s)
    )
    frames_axis.set_xlabel("Frame index (0 to dim_t - 1)")
    fig.suptitle(
        f"One chunk of '{clip_dir.name}' as the model sees it\n"
        f"n_fft = {N_SAMPLES_IN_WINDOW}, hop = {HOP}, "
        f"input [batch, 4, dim_f = {DIM_F}, dim_t = {DIM_T}]"
    )
    fig.tight_layout()
    path = FIGURES_DIR / "input_spectrograms.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("Figure saved in:", path)
    return waves["mixture"]


def plot_resolution(ax, mixture: torch.Tensor, n_fft: int, dim_f: int, title: str):
    """Same audio, zoom on 0-1000 Hz and the first 1.5 s: the cells show the
    size of one bin (height) and one frame (width)."""
    spectrogram = stft(mixture[None], n_samples_in_window=n_fft, dim_f=dim_f)[0]
    bin_hz = SAMPLE_RATE / n_fft
    frame_s = HOP / SAMPLE_RATE
    n_frames = spectrogram.shape[-1]
    time_edges = (np.arange(n_frames + 1) - 0.5) * frame_s
    freq_edges = (np.arange(dim_f + 1) - 0.5) * bin_hz
    ax.pcolormesh(
        time_edges, freq_edges, magnitude_db(spectrogram), vmin=-40, vmax=40, cmap="magma"
    )
    ax.set_xlim(0, 1.5)
    ax.set_ylim(0, 1000)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(f"{title}\nbins every {bin_hz:.1f} Hz, window {n_fft / SAMPLE_RATE * 1000:.0f} ms")


def plot_chunking(ax, n_fft: int, song_seconds: float = 20.0):
    """Reproduce UVR's chunk positions (separate.py, SeperateMDX.demix, with
    the default overlap) for a song of song_seconds."""
    chunk = HOP * (DIM_T - 1)
    trim = n_fft // 2
    gen_size = chunk - 2 * trim
    n_samples = int(song_seconds * SAMPLE_RATE)
    pad = gen_size + trim - n_samples % gen_size
    padded = trim + n_samples + pad
    step = chunk - n_fft

    to_s = 1 / SAMPLE_RATE
    ax.add_patch(Rectangle((0, -0.6), padded * to_s, 0.4, color="lightgrey"))
    ax.add_patch(Rectangle((trim * to_s, -0.6), n_samples * to_s, 0.4, color="tab:green"))
    ax.text(0, -0.85, "song (green) with zero padding (grey)", fontsize=9)
    # same loop as UVR: a chunk starts every `step` samples while the start is
    # inside the padded song; the last one is completed with zeros
    starts = list(range(0, padded, step))
    for index, start in enumerate(starts):
        y = index % 2  # alternate rows so the overlaps are visible
        ax.add_patch(Rectangle((start * to_s, y), chunk * to_s, 0.7, color="tab:blue", alpha=0.5))
        ax.text((start + chunk / 2) * to_s, y + 0.35, f"chunk {index}", ha="center", va="center")
    ax.set_xlim(-0.5, (starts[-1] + chunk) * to_s + 0.5)
    ax.set_ylim(-1, 2)
    ax.set_yticks([])
    ax.set_xlabel("Time in the padded song (s)")
    ax.set_title(
        f"How UVR cuts a {song_seconds:.0f} s song: chunks of {chunk} samples ({chunk / SAMPLE_RATE:.2f} s), "
        f"one every {step} samples\nconsecutive chunks overlap by n_fft = {n_fft} samples "
        f"({n_fft / SAMPLE_RATE * 1000:.0f} ms, cross-faded with a Hann window); "
        f"{trim} samples are trimmed at each end of the song"
    )


def main():
    FIGURES_DIR.mkdir(exist_ok=True)

    hq3_settings = load_settings(HQ3_PATH)
    hq3_n_fft = hq3_settings["mdx_n_fft_scale_set"]
    hq3_dim_f = hq3_settings["mdx_dim_f_set"]
    hq3_dim_t = 2 ** hq3_settings["mdx_dim_t_set"]
    ours = input_format("Our models", N_SAMPLES_IN_WINDOW, DIM_F, DIM_T,
                        {"primary_stem": "Vocals", "compensate": 1.0})
    hq3 = input_format("UVR-MDX-NET-Inst_HQ_3", hq3_n_fft, hq3_dim_f, hq3_dim_t, hq3_settings)
    print("1. Input format (HQ_3 values read from UVR's model_data.json)\n")
    print(f"{'':32}{'Our models':>16}{'Inst_HQ_3':>24}")
    for key in list(ours)[1:]:
        print(f"{key:32}{str(ours[key]):>16}{str(hq3[key]):>24}")

    print("\n2. Spectrograms of one chunk")
    clip_dir = pick_clip()
    print("Clip:", clip_dir.name)
    mixture = plot_spectrograms(clip_dir)

    print("\n3. Resolution and chunking")
    fig = plt.figure(figsize=(13, 9))
    grid = fig.add_gridspec(2, 2, height_ratios=[2, 1])
    plot_resolution(fig.add_subplot(grid[0, 0]), mixture, N_SAMPLES_IN_WINDOW, DIM_F,
                    f"Our models: n_fft {N_SAMPLES_IN_WINDOW}, dim_f {DIM_F}")
    plot_resolution(fig.add_subplot(grid[0, 1]), mixture, hq3_n_fft, hq3_dim_f,
                    f"Inst_HQ_3: n_fft {hq3_n_fft}, dim_f {hq3_dim_f}")
    plot_chunking(fig.add_subplot(grid[1, :]), N_SAMPLES_IN_WINDOW)
    fig.suptitle(f"Mixture of '{clip_dir.name}', left channel, zoom on 0-1000 Hz")
    fig.tight_layout()
    path = FIGURES_DIR / "input_format.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("Figure saved in:", path)


if __name__ == "__main__":
    main()
