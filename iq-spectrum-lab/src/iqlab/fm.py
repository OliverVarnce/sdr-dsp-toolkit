"""Narrow channel extraction and wideband FM demodulation from IQ."""
from __future__ import annotations

import numpy as np
from scipy import signal as sps


def shift(x: np.ndarray, fs: float, freq: float) -> np.ndarray:
    """Frequency-shift so that `freq` ends up at DC."""
    n = np.arange(len(x))
    return (x * np.exp(-2j * np.pi * freq * n / fs)).astype(np.complex64)


def channelize(x: np.ndarray, fs: float, freq: float, bw: float, decim: int, numtaps: int = 255):
    """Mix `freq` to DC, low-pass to `bw` (FIR, Kaiser window), decimate by `decim`."""
    y = shift(x, fs, freq)
    taps = sps.firwin(numtaps, bw / 2, fs=fs, window=("kaiser", 8.0))
    # scipy.signal.decimate-like but with an explicit FIR; upfirdn does filter+decimate in one pass
    y = sps.upfirdn(taps, y, up=1, down=decim)
    return y.astype(np.complex64), fs / decim


def fm_discriminator(x: np.ndarray, fs: float, deviation: float) -> np.ndarray:
    """Quadrature demodulator: instantaneous frequency = angle(x[n] * conj(x[n-1])).

    Output is scaled so that +-deviation Hz maps to +-1.
    """
    d = x[1:] * np.conj(x[:-1])
    inst_freq = np.angle(d) * fs / (2 * np.pi)
    return (inst_freq / deviation).astype(np.float32)


def deemphasis(a: np.ndarray, fs: float, tau: float = 50e-6) -> np.ndarray:
    """Single-pole de-emphasis (50 us in EU/UA, 75 us in US)."""
    alpha = 1.0 - np.exp(-1.0 / (fs * tau))
    return sps.lfilter([alpha], [1, alpha - 1], a).astype(np.float32)


def demod_fm(x: np.ndarray, fs: float, freq: float, bw: float = 200e3, deviation: float = 50e3,
             audio_fs: float = 50e3, do_deemph: bool = False):
    """IQ -> mono audio. Returns (audio, audio_fs_actual)."""
    decim = max(1, int(fs // bw))
    ch, fs_ch = channelize(x, fs, freq, bw, decim)
    audio = fm_discriminator(ch, fs_ch, deviation)
    if do_deemph:
        audio = deemphasis(audio, fs_ch)
    # resample to the audio rate with a rational polyphase resampler
    from math import gcd
    g = gcd(int(fs_ch), int(audio_fs))
    audio = sps.resample_poly(audio, int(audio_fs) // g, int(fs_ch) // g).astype(np.float32)
    return audio, audio_fs
