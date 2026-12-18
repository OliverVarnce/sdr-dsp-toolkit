"""Synthetic IQ generator, so the project works without any SDR hardware."""
from __future__ import annotations

import numpy as np


def awgn(n: int, power: float, rng: np.random.Generator) -> np.ndarray:
    """Complex white Gaussian noise with total power `power` (linear)."""
    s = np.sqrt(power / 2.0)
    return (rng.normal(0, s, n) + 1j * rng.normal(0, s, n)).astype(np.complex64)


def tone(n: int, fs: float, freq: float, amp: float = 1.0) -> np.ndarray:
    t = np.arange(n) / fs
    return (amp * np.exp(2j * np.pi * freq * t)).astype(np.complex64)


def fm_signal(audio: np.ndarray, fs: float, freq: float, deviation: float, amp: float = 1.0) -> np.ndarray:
    """FM-modulate `audio` (|audio| <= 1, sampled at fs) onto a carrier at `freq` Hz offset."""
    phase = 2 * np.pi * deviation * np.cumsum(audio) / fs + 2 * np.pi * freq * np.arange(len(audio)) / fs
    return (amp * np.exp(1j * phase)).astype(np.complex64)


def make_scene(fs: float = 1.0e6, seconds: float = 1.0, snr_db: float = 20.0, seed: int = 0):
    """A band with noise, one CW tone, and one wideband FM station.

    Returns (iq, truth) where truth lists the injected signals.
    """
    rng = np.random.default_rng(seed)
    n = int(fs * seconds)
    t = np.arange(n) / fs
    noise_power = 1e-3
    sig_amp = np.sqrt(noise_power * 10 ** (snr_db / 10))

    audio = 0.6 * np.sin(2 * np.pi * 1000 * t) + 0.3 * np.sin(2 * np.pi * 2500 * t)
    fm_off, dev = 150e3, 50e3
    iq = awgn(n, noise_power, rng)
    iq += tone(n, fs, -220e3, sig_amp * 0.5)
    iq += fm_signal(audio, fs, fm_off, dev, sig_amp)
    truth = {
        "noise_power": noise_power,
        "signals": [
            {"type": "cw", "freq_hz": -220e3},
            {"type": "fm", "freq_hz": fm_off, "deviation_hz": dev, "audio_hz": [1000, 2500]},
        ],
    }
    return iq.astype(np.complex64), truth
