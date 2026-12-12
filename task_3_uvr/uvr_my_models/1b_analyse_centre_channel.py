"""Step 1b: check the CentreChannel benchmark and measure why (L+R)/2 approximates the vocals.

Usage (from task_3_uvr/uvr_my_models):  uv run 1b_analyse_centre_channel.py
Needs: 0_download_data.py (test clips) and 1_create_benchmark_model.py (ONNX file).

Any stereo signal can be split into a centre part and a side part:
    M = (L + R) / 2   (mid: what both channels share)
    S = (L - R) / 2   (side: what differs between them)
    L = M + S, R = M - S

The benchmark returns M as the vocals, and UVR then outputs the instrumental
mixture - vocals = (S, -S). Since the mixture is vocals + accompaniment:
    vocals estimate       = M_vocals + M_accompaniment
    instrumental estimate = S_vocals + S_accompaniment
So the benchmark works only as far as the vocals sit in M and the
accompaniment sits in S. This script measures both on the 50 test clips.

1. Sanity check: run the ONNX file with onnxruntime on one chunk and compare
   its output, turned back into audio, with (L+R)/2 computed directly.
2. For each test clip: share of the energy of each stem in the centre,
   |M|^2 / (|M|^2 + |S|^2), and the vocals-to-accompaniment ratio (dB)
   in the mixture and in both outputs of the benchmark.
3. Same centre share, frequency by frequency.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch

from src.data_preparation import TEST_DIR, load
from src.model_saving import MDX_DIR
from src.spectrograms import N_SAMPLES_IN_CHUNK, N_SAMPLES_IN_WINDOW, istft, stft

TASK_DIR = Path(__file__).resolve().parents[1]
FIGURES_DIR = TASK_DIR / "figures"
RESULTS_DIR = TASK_DIR / "results"
ONNX_PATH = MDX_DIR / "Benchmark_CentreChannel.onnx"
SAMPLE_RATE = 44100

# Clips whose vocals are quieter than this (RMS, dB full scale) have almost no
# singing: their vocal ratios mean little, so they are flagged and left out of
# the medians.
SILENT_VOCALS_DB = -40.0
EPS = 1e-12


def db(ratio):
    return 10 * np.log10(ratio + EPS)


def mid_side(wave: torch.Tensor):
    """wave: [2, n_samples] (L, R) -> (M, S), each [n_samples]."""
    left, right = wave[0], wave[1]
    return (left + right) / 2, (left - right) / 2


def energy(signal: torch.Tensor):
    return float((signal.double() ** 2).sum())


def check_onnx_model(mixture: torch.Tensor):
    """Run the exported ONNX file on one chunk, the way UVR feeds it, and
    compare its output with (L+R)/2 computed in the time domain."""
    chunk = mixture[:, :N_SAMPLES_IN_CHUNK][None]  # [1, 2, N_SAMPLES_IN_CHUNK]
    spectrogram = stft(chunk)  # [1, 4, DIM_F, DIM_T]

    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    output = session.run(None, {"input": spectrogram.numpy()})[0]
    vocals_from_onnx = istft(torch.from_numpy(output))[0]  # [2, n]

    mid, _ = mid_side(chunk[0])
    expected = torch.stack([mid, mid])
    n = min(vocals_from_onnx.shape[1], expected.shape[1])
    max_error = float((vocals_from_onnx[:, :n] - expected[:, :n]).abs().max())
    print(f"ONNX input shape:  {tuple(spectrogram.shape)}")
    print(f"ONNX output shape: {tuple(output.shape)}")
    print(f"Max |ONNX output - (L+R)/2| on one chunk: {max_error:.2e}")
    return max_error


def clip_statistics(clip_dir: Path):
    vocals = load(clip_dir / "vocals.wav")
    accompaniment = load(clip_dir / "accompaniment.wav")
    m_voc, s_voc = mid_side(vocals)
    m_acc, s_acc = mid_side(accompaniment)

    # 10 * log10(mean square) = RMS level in dB full scale
    vocals_rms_db = db(energy(vocals) / vocals.numel())
    # vocals-to-accompaniment ratio (dB): in the mixture, in the vocals
    # output (M of the mixture) and in the instrumental output (S)
    var_mixture = db(energy(vocals) / (energy(accompaniment) + EPS))
    var_vocals_output = db(energy(m_voc) / (energy(m_acc) + EPS))
    var_instrumental_output = db(energy(s_voc) / (energy(s_acc) + EPS))
    return {
        "clip": clip_dir.name,
        "vocals_rms_db": round(vocals_rms_db, 1),
        "silent_vocals": vocals_rms_db < SILENT_VOCALS_DB,
        # share of each stem's energy that lies in the centre M
        "vocals_centre_share": energy(m_voc) / (energy(m_voc) + energy(s_voc) + EPS),
        "accomp_centre_share": energy(m_acc) / (energy(m_acc) + energy(s_acc) + EPS),
        "var_mixture_db": var_mixture,
        "var_vocals_output_db": var_vocals_output,
        "var_instrumental_output_db": var_instrumental_output,
        # paired change, same clip: > 0 means the vocals output is "more
        # vocal" than the mixture; < 0 means the instrumental output has
        # less vocals than the mixture. Both are what we want.
        "vocals_output_gain_db": var_vocals_output - var_mixture,
        "instrumental_output_gain_db": var_instrumental_output - var_mixture,
    }


def centre_share_per_frequency(clip_dirs: list[Path], stem: str):
    """Energy of M and S in each frequency bin, summed over all clips and
    frames, then centre share per bin."""
    mid_energy, side_energy = 0.0, 0.0
    for clip_dir in clip_dirs:
        mid, side = mid_side(load(clip_dir / f"{stem}.wav"))
        # stft() takes stereo input: give it M and S as the two "channels"
        spectrogram = stft(torch.stack([mid, side])[None])[0]  # [4, F, T]
        power = spectrogram.double() ** 2
        mid_energy = mid_energy + (power[0] + power[1]).sum(dim=1)
        side_energy = side_energy + (power[2] + power[3]).sum(dim=1)
    share = mid_energy / (mid_energy + side_energy + EPS)
    frequencies = np.arange(len(share)) * SAMPLE_RATE / N_SAMPLES_IN_WINDOW
    return frequencies, share.numpy()


def plot_results(stats: pd.DataFrame, frequency_curves: dict):
    singing = stats[~stats["silent_vocals"]]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    ax = axes[0]
    ax.scatter(singing["accomp_centre_share"] * 100, singing["vocals_centre_share"] * 100)
    ax.plot([0, 100], [0, 100], "--", color="grey", label="same share")
    ax.set_xlim(20, 100)
    ax.set_ylim(20, 100)
    ax.set_xlabel("Accompaniment energy in the centre (%)")
    ax.set_ylabel("Vocals energy in the centre (%)")
    ax.set_title("Centre share per test clip")
    ax.legend()

    ax = axes[1]
    columns = ["vocals_output_gain_db", "instrumental_output_gain_db"]
    labels = ["Vocals output\n(L+R)/2", "Instrumental output\n(L-R)/2"]
    ax.boxplot([singing[c] for c in columns], tick_labels=labels)
    ax.axhline(0, color="grey", linewidth=0.8, label="no change vs mixture")
    # One clip with perfectly mono vocals reaches about -113 dB: clip the axis
    # so the other 49 stay readable, and say so on the plot.
    ax.set_ylim(-30, 12)
    hidden = int((singing["instrumental_output_gain_db"] < -30).sum())
    if hidden:
        ax.annotate(f"{hidden} clip(s) below -30 dB", xy=(2, -29), ha="center")
    ax.set_ylabel("Vocals-to-accompaniment ratio\nminus that of the mixture (dB)")
    ax.set_title("Separation gain per clip")
    ax.legend()

    ax = axes[2]
    for stem, (frequencies, share) in frequency_curves.items():
        ax.semilogx(frequencies[1:], share[1:] * 100, label=stem)
    ax.set_xlim(20, SAMPLE_RATE / 2)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Frequency (Hz, log scale)")
    ax.set_ylabel("Energy in the centre (%)")
    ax.set_title("Centre share per frequency (50 test clips)")
    ax.legend()

    fig.suptitle("CentreChannel benchmark: vocals estimate = (L+R)/2")
    fig.tight_layout()
    FIGURES_DIR.mkdir(exist_ok=True)
    path = FIGURES_DIR / "centre_channel_analysis.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("Figure saved in:", path)


def main():
    clip_dirs = sorted(TEST_DIR.iterdir())
    print(f"Test clips: {len(clip_dirs)}\n")

    print("1. Sanity check of the ONNX model")
    check_onnx_model(load(clip_dirs[0] / "mixture.wav"))

    print("\n2. Centre share and vocals-to-accompaniment ratio per clip")
    stats = pd.DataFrame([clip_statistics(clip_dir) for clip_dir in clip_dirs])
    RESULTS_DIR.mkdir(exist_ok=True)
    stats.round(4).to_csv(RESULTS_DIR / "centre_channel_stats.csv", index=False)
    singing = stats[~stats["silent_vocals"]]
    print(f"Clips with almost silent vocals (< {SILENT_VOCALS_DB} dBFS): "
          f"{int(stats['silent_vocals'].sum())}, left out of the medians")
    summary = singing.drop(columns=["clip", "silent_vocals"]).describe()
    print(summary.loc[["min", "50%", "max"]].T.round(3).to_string())
    for column in ("vocals_output_gain_db", "instrumental_output_gain_db"):
        better = int((singing[column] > 0).sum() if "vocals" in column else (singing[column] < 0).sum())
        print(f"{column}: improves on the mixture for {better}/{len(singing)} clips")

    print("\n3. Centre share per frequency")
    frequency_curves = {
        stem: centre_share_per_frequency(clip_dirs, stem)
        for stem in ("vocals", "accompaniment")
    }
    for stem, (frequencies, share) in frequency_curves.items():
        for low, high in [(20, 250), (250, 4000), (4000, 22050)]:
            band = (frequencies >= low) & (frequencies < high)
            print(f"{stem:>13} {low:>5}-{high:<5} Hz: {share[band].mean() * 100:.1f} % in the centre")

    plot_results(stats, frequency_curves)


if __name__ == "__main__":
    main()
