"""PSD estimation, noise floor estimation and signal detection."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal as sps


def welch_psd(x: np.ndarray, fs: float, nfft: int = 4096, overlap: float = 0.5, window: str = "hann"):
    """Welch PSD, implemented by hand (average of windowed, overlapped periodograms).

    Returns (freqs_hz, psd) with freqs in [-fs/2, fs/2) and PSD in power/Hz (two-sided,
    complex input), fftshift-ed so it plots left to right.
    """
    if len(x) < nfft:
        raise ValueError("need at least nfft samples")
    w = sps.get_window(window, nfft).astype(np.float64)
    step = max(1, int(nfft * (1 - overlap)))
    n_seg = 1 + (len(x) - nfft) // step
    acc = np.zeros(nfft)
    for k in range(n_seg):
        seg = x[k * step : k * step + nfft] * w
        acc += np.abs(np.fft.fft(seg)) ** 2
    psd = acc / (n_seg * fs * np.sum(w ** 2))
    return np.fft.fftshift(np.fft.fftfreq(nfft, 1 / fs)), np.fft.fftshift(psd)


def to_db(p: np.ndarray, floor: float = 1e-20) -> np.ndarray:
    return 10 * np.log10(np.maximum(p, floor))


def noise_floor_db(psd_db: np.ndarray) -> float:
    """Robust noise floor: the median of the PSD in dB, corrected for the bias of
    the log of an averaged chi-square estimate being tiny for large Welch averaging.

    Median is insensitive to a few strong narrow signals, which is exactly what
    we want when estimating the floor of a band that also contains carriers.
    """
    return float(np.median(psd_db))


@dataclass
class Detection:
    center_hz: float
    bandwidth_hz: float
    peak_db: float
    snr_db: float


def detect_signals(freqs: np.ndarray, psd_db: np.ndarray, threshold_db: float = 8.0, min_bins: int = 2):
    """Threshold detector: contiguous bins above noise_floor + threshold_db are one signal."""
    floor = noise_floor_db(psd_db)
    above = psd_db > floor + threshold_db
    df = freqs[1] - freqs[0]
    out: list[Detection] = []
    i, n = 0, len(above)
    while i < n:
        if not above[i]:
            i += 1
            continue
        j = i
        while j < n and above[j]:
            j += 1
        if j - i >= min_bins:
            seg = psd_db[i:j]
            lin = 10 ** (seg / 10)
            center = float(np.sum(freqs[i:j] * lin) / np.sum(lin))  # power-weighted centroid
            out.append(Detection(center, (j - i) * df, float(seg.max()), float(seg.max() - floor)))
        i = j
    return out, floor


def spectrogram(x: np.ndarray, fs: float, nfft: int = 1024, overlap: float = 0.5, window: str = "hann"):
    """STFT power in dB. Returns (freqs_hz, times_s, S_db) with S_db shaped (time, freq)."""
    w = sps.get_window(window, nfft)
    step = max(1, int(nfft * (1 - overlap)))
    n_seg = 1 + (len(x) - nfft) // step
    idx = np.arange(nfft)[None, :] + step * np.arange(n_seg)[:, None]
    spec = np.fft.fftshift(np.fft.fft(x[idx] * w, axis=1), axes=1)
    s = np.abs(spec) ** 2 / (fs * np.sum(w ** 2))
    freqs = np.fft.fftshift(np.fft.fftfreq(nfft, 1 / fs))
    times = (np.arange(n_seg) * step + nfft / 2) / fs
    return freqs, times, to_db(s)


def ca_cfar(psd_db: np.ndarray, guard: int = 4, train: int = 16, pfa: float = 1e-4):
    """Cell-averaging CFAR on a linear PSD, circular over frequency.

    For each cell under test, the noise level is the mean of `train` cells on each side,
    skipping `guard` cells next to it. The threshold factor for a given false-alarm
    probability with N training cells (exponential power statistics) is
    alpha = N * (pfa**(-1/N) - 1). Averaging only makes sense when the PSD is a single
    periodogram, or a Welch average, in which case pfa is approximate.

    Returns (mask, threshold_db).
    """
    lin = 10 ** (psd_db / 10)
    n_train = 2 * train
    alpha = n_train * (pfa ** (-1.0 / n_train) - 1.0)
    kernel = np.zeros(2 * (guard + train) + 1)
    kernel[:train] = 1.0
    kernel[-train:] = 1.0
    kernel /= n_train
    padded = np.concatenate([lin[-(guard + train):], lin, lin[: guard + train]])
    noise = np.convolve(padded, kernel, mode="valid")
    thr = alpha * noise
    return lin > thr, 10 * np.log10(thr)


def close_gaps(mask: np.ndarray, max_gap: int) -> np.ndarray:
    """Fill runs of False up to `max_gap` bins long that sit between True bins."""
    m = mask.copy()
    idx = np.flatnonzero(m)
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= max_gap + 1:
            m[a:b] = True
    return m


def mask_to_detections(freqs: np.ndarray, psd_db: np.ndarray, mask: np.ndarray, floor_db: float,
                       min_bins: int = 2, merge_gap: int = 0):
    """Group contiguous True bins of `mask` into Detection objects.

    `merge_gap` joins detections separated by up to that many bins, which keeps a
    line-structured wideband signal (e.g. FM) in one piece.
    """
    mask = close_gaps(mask, merge_gap) if merge_gap else mask
    df = freqs[1] - freqs[0]
    out, i, n = [], 0, len(mask)
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < n and mask[j]:
            j += 1
        if j - i >= min_bins:
            seg = psd_db[i:j]
            lin = 10 ** (seg / 10)
            out.append(Detection(float(np.sum(freqs[i:j] * lin) / np.sum(lin)), (j - i) * df,
                                 float(seg.max()), float(seg.max() - floor_db)))
        i = j
    return out
