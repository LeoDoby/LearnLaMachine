"""Separation scores: plain SDR and BSSEval v4 SDR (museval).

Both are in dB; higher is better. For a reference stem s and its estimate ŝ
(arrays [n_samples, 2]):

- plain SDR (the "new SDR" of the Music Demixing Challenge 2021), on the whole
  clip, both channels together:  10 log10( sum(s^2) / sum((s - ŝ)^2) ).
  It only counts the energy of the error: a gain error is an error.

- BSSEval v4 SDR (museval.evaluate, SiSEC 2018, the MUSDB18 standard), in
  "images" mode: the error is split with 512-tap FIR filters into spatial
  distortion (e_spat: what a filter of the reference explains, e.g. a gain or
  an EQ), interference from the other sources (e_interf) and artefacts
  (e_artif). SDR = 10 log10( sum(s^2) / sum((e_spat + e_interf + e_artif)^2) ):
  all three count, so a gain error is still an error (the split appears in
  ISR, SIR and SAR, not computed here).
  Computed on 1 s windows without overlap; the clip score is the median over
  the windows, windows where the reference is silent (NaN) being ignored.
  The difference with plain SDR comes mostly from these windows: a loud,
  well-separated second does not hide a badly separated quiet one.
"""

import sys
from unittest import mock

import numpy as np

# museval imports musdb, which imports stempeg, which raises at import time
# when ffmpeg/ffprobe are not on the PATH (here ffmpeg comes from
# imageio-ffmpeg, not the PATH). Only museval.evaluate is used, which is pure
# numpy: a stand-in musdb module is enough.
sys.modules.setdefault("musdb", mock.MagicMock(name="musdb"))
import museval  # noqa: E402

# Avoids log(0) and division by 0 on silent references or perfect estimates
EPS = 1e-10


def plain_sdr(reference: np.ndarray, estimate: np.ndarray):
    """reference, estimate: [n_samples, channels] -> SDR in dB."""
    signal_energy = np.sum(reference.astype(np.float64) ** 2) + EPS
    error_energy = np.sum((reference.astype(np.float64) - estimate) ** 2) + EPS
    return float(10 * np.log10(signal_energy / error_energy))


def bss_sdr(references: list[np.ndarray], estimates: list[np.ndarray]):
    """BSSEval v4 SDR of each source, median over 1 s windows.

    references, estimates: one [n_samples, channels] array per source. All the
    sources of a clip are evaluated together, as museval does for a track.
    Returns one value per source, NaN if every window of the source is silent.
    """
    sdr, _isr, _sir, _sar = museval.evaluate(
        references=np.stack(references), estimates=np.stack(estimates)
    )
    return [float(np.nanmedian(s)) if np.isfinite(s).any() else np.nan for s in sdr]
