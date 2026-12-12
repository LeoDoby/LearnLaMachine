"""Simulate a song recorded with a phone in a room: room reverb, then a band-pass.

Both effects are linear: degrade(a + b) = degrade(a) + degrade(b). So applying
the same chain (same random settings) to the vocals and the accompaniment of a
clip, then summing them, gives exactly the degraded mixture.
"""

import numpy as np
from scipy import signal

SAMPLE_RATE = 44100

# Ranges of the random degradation settings (one draw per clip)
PARAM_RANGES = {
    "rt60": (0.3, 1.0),  # reverb decay time in seconds (small room -> large room)
    "wet": (0.2, 0.5),  # share of reverberated sound
    "low_cut": (100.0, 300.0),  # Hz, phone microphones lose the low bass
    "high_cut": (3000.0, 5000.0),  # Hz, and the high frequencies
}
FILTER_ORDER = 4
# Length of the impulse response, in multiples of rt60: the tail is then
# 60 * 1.5 = 90 dB below the start, inaudible
IR_LENGTH_IN_RT60 = 1.5
# exp(-6.91) = 1e-3 in amplitude = -60 dB: the definition of rt60
LN_1000 = np.log(1000)


def draw_params(rng: np.random.Generator, ranges: dict | None = None):
    """One random value per setting. ranges: {name: (low, high)}, default PARAM_RANGES."""
    return {
        name: float(rng.uniform(low=low, high=high))
        for name, (low, high) in (ranges or PARAM_RANGES).items()
    }


def make_impulse_response(rt60: float, rng: np.random.Generator, channels: int = 2):
    """Synthetic room: exponentially decaying noise, independent per channel,
    unit energy per channel. Shape [n_samples, channels]."""
    length = int(rt60 * IR_LENGTH_IN_RT60 * SAMPLE_RATE)
    t = np.arange(length) / SAMPLE_RATE
    decay = np.exp(-LN_1000 * t / rt60)
    ir = rng.standard_normal((length, channels)) * decay[:, None]
    ir /= np.sqrt(np.sum(ir**2, axis=0, keepdims=True))
    return ir.astype(np.float32)


def degrade(audio: np.ndarray, params: dict[str, float], ir: np.ndarray):
    """Reverb then band-pass. audio: [n_samples, channels] -> same shape.

    The reverb tail that goes past the end of the clip is cut, so the output
    keeps the input's length."""
    n_samples, n_channels = audio.shape
    reverberated = np.stack(
        [signal.fftconvolve(audio[:, c], ir[:, c])[:n_samples] for c in range(n_channels)],
        axis=1,
    )
    # blend the dry signal with the reverberated (wet) one
    out = (1 - params["wet"]) * audio + params["wet"] * reverberated
    # Butterworth band-pass, as second-order sections (numerically stable)
    sos = signal.butter(
        N=FILTER_ORDER,
        Wn=[params["low_cut"], params["high_cut"]],
        btype="band",
        fs=SAMPLE_RATE,
        output="sos",
    )
    return np.asarray(signal.sosfilt(sos, out, axis=0), dtype=np.float32)
