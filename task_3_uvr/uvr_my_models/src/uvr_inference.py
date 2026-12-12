"""Separate a song with an MDX-Net ONNX model the way UVR's GUI does, from a script.

Reproduces separate.py, SeperateMDX (UVR v5.6, commit 4e2f28e) with the GUI's
default options (Segment Size = dim_t, Overlap = Default, Spectral Inversion
off, no denoise, no pitch shift, no normalisation):

1. demix(): pad the song, cut it into overlapping chunks, run each chunk,
   cross-fade the outputs with a Hann window, remove the padding.
2. run_chunk(): STFT -> zero the 3 lowest bins -> ONNX model -> inverse STFT.
3. separate(): primary stem = demix output * compensate; secondary stem =
   mixture - primary stem, in the time domain.

UVR also runs a "Match Freq Cut-off" pass on the mixture (separate.py:476),
but uses its result only when Spectral Inversion is on, so it is left out.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch

from src.model_saving import load_settings
from src.spectrograms import HOP, istft, stft

SAMPLE_RATE = 44100
# run_model zeroes the lowest 3 bins (0 Hz to ~21 Hz) of every input:
# spek[:, :, :3, :] *= 0  (separate.py:590)
N_LOW_BINS_ZEROED = 3


@dataclass
class MdxSettings:
    """The 5 values UVR reads from model_data/<hash>.json or model_data.json."""

    n_fft: int
    dim_f: int
    dim_t: int
    primary_stem: str
    compensate: float

    @classmethod
    def of(cls, onnx_path: Path):
        settings = load_settings(onnx_path)
        return cls(
            n_fft=settings["mdx_n_fft_scale_set"],
            dim_f=settings["mdx_dim_f_set"],
            dim_t=2 ** settings["mdx_dim_t_set"],
            primary_stem=settings["primary_stem"],
            compensate=settings["compensate"],
        )

    @property
    def secondary_stem(self):
        return "Instrumental" if self.primary_stem == "Vocals" else "Vocals"

    @property
    def chunk_size(self):
        """Samples per chunk: dim_t frames, one every HOP samples."""
        return HOP * (self.dim_t - 1)


def run_chunk(
    chunk: np.ndarray, settings: MdxSettings, session: ort.InferenceSession, zero_low_bins: bool = True
):
    """[1, 2, chunk_size] audio -> [1, 2, chunk_size] audio (separate.py, run_model).

    zero_low_bins=False skips UVR's zeroing of the 3 lowest bins (for analysis only)."""
    spectrogram = stft(torch.from_numpy(chunk), settings.n_fft, settings.dim_f)
    if zero_low_bins:
        spectrogram[:, :, :N_LOW_BINS_ZEROED, :] = 0
    output = session.run(None, {"input": spectrogram.numpy()})[0]
    return istft(torch.from_numpy(output), settings.n_fft).numpy()


def demix(
    mix: np.ndarray,
    settings: MdxSettings,
    session: ort.InferenceSession,
    overlap: float | None = None,
    zero_low_bins: bool = True,
):
    """[2, n] song -> [2, n] primary stem before compensate (separate.py, SeperateMDX.demix).

    overlap=None is the GUI's "Default": consecutive chunks overlap by n_fft
    samples. Otherwise (GUI values 0.25 to 0.99) they overlap by
    overlap * chunk_size samples."""
    chunk_size = settings.chunk_size
    n_samples = mix.shape[-1]
    # trim samples of silence before the song and enough after it to fill the
    # last chunk; this padding is cut off at the end
    trim = settings.n_fft // 2
    gen_size = chunk_size - 2 * trim
    pad = gen_size + trim - n_samples % gen_size
    padded = np.concatenate(
        [np.zeros((2, trim), np.float32), mix, np.zeros((2, pad), np.float32)], axis=1
    )
    step = chunk_size - settings.n_fft if overlap is None else int((1 - overlap) * chunk_size)

    result = np.zeros((1, 2, padded.shape[-1]), np.float32)
    divider = np.zeros((1, 2, padded.shape[-1]), np.float32)
    for start in range(0, padded.shape[-1], step):
        end = min(start + chunk_size, padded.shape[-1])
        n_valid = end - start
        # the last chunk runs past the end of the padded song: complete it with zeros
        chunk = padded[:, start:end]
        if n_valid < chunk_size:
            chunk = np.concatenate([chunk, np.zeros((2, chunk_size - n_valid), np.float32)], axis=1)
        output = run_chunk(chunk[None], settings, session, zero_low_bins)
        # cross-fade: weight each chunk with a Hann window, then divide by the
        # sum of the weights
        window = np.tile(np.hanning(n_valid)[None, None, :], (1, 2, 1))
        output[..., :n_valid] *= window
        divider[..., start:end] += window
        result[..., start:end] += output[..., :n_valid]

    # np.hanning is 0 at both ends, so divider is 0 at the first and last
    # padded samples: they fall in the padding removed just below
    with np.errstate(divide="ignore", invalid="ignore"):
        stem = result / divider
    return stem[0, :, trim:-trim][:, :n_samples]


def make_separator(onnx_path: Path, overlap: float | None = None, zero_low_bins: bool = True):
    """Load the model once and return a function: [2, n] float32 song ->
    {primary stem name: [2, n], secondary stem name: [2, n]}
    (separate.py, SeperateMDX.seperate). For separating many songs."""
    settings = MdxSettings.of(onnx_path)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    def separate_mix(mix: np.ndarray):
        primary = demix(mix, settings, session, overlap, zero_low_bins) * settings.compensate
        # secondary_source = mix.T - source.T  (separate.py:477)
        return {settings.primary_stem: primary, settings.secondary_stem: mix - primary}

    return separate_mix


def separate(
    mix: np.ndarray, onnx_path: Path, overlap: float | None = None, zero_low_bins: bool = True
):
    """[2, n] float32 song -> {primary stem name: [2, n], secondary stem name: [2, n]}
    (separate.py, SeperateMDX.seperate)."""
    return make_separator(onnx_path, overlap, zero_low_bins)(mix)


def load_mix(path: Path):
    """Audio file -> [2, n] float32 at 44.1 kHz (UVR's prepare_mix; a mono file
    is duplicated to stereo). Only 44.1 kHz files are supported: UVR resamples
    other rates with librosa, which this project does not install."""
    wave, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"{path}: {sample_rate} Hz, expected {SAMPLE_RATE} Hz")
    wave = wave.T
    if wave.shape[0] == 1:
        wave = np.concatenate([wave, wave])
    return np.ascontiguousarray(wave)


def save_stem(path: Path, stem: np.ndarray, subtype: str = "PCM_16"):
    """Write [2, n] audio with the GUI's defaults: WAV, 16-bit PCM, no normalisation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), stem.T, SAMPLE_RATE, subtype=subtype)
