"""Reading and writing raw IQ files.

Supported formats:
  cf32  - interleaved float32 I,Q (GNU Radio / SigMF "cf32_le")
  ci16  - interleaved int16 I,Q (PlutoSDR / many SDR capture tools), scaled to +-1
  cu8   - interleaved uint8 I,Q (rtl_sdr), centered at 127.5
"""
from __future__ import annotations

import numpy as np

FORMATS = ("cf32", "ci16", "cu8")


def read_iq(path: str, fmt: str = "cf32", count: int = -1) -> np.ndarray:
    """Read IQ samples as complex64. `count` is the number of complex samples."""
    n = -1 if count < 0 else 2 * count
    if fmt == "cf32":
        raw = np.fromfile(path, dtype=np.float32, count=n)
    elif fmt == "ci16":
        raw = np.fromfile(path, dtype=np.int16, count=n).astype(np.float32) / 32768.0
    elif fmt == "cu8":
        raw = (np.fromfile(path, dtype=np.uint8, count=n).astype(np.float32) - 127.5) / 127.5
    else:
        raise ValueError(f"unknown format {fmt!r}, expected one of {FORMATS}")
    raw = raw[: len(raw) // 2 * 2]
    return (raw[0::2] + 1j * raw[1::2]).astype(np.complex64)


def write_iq(path: str, x: np.ndarray, fmt: str = "cf32") -> None:
    """Write complex samples to `path` in the given interleaved format."""
    x = np.asarray(x)
    inter = np.empty(2 * len(x), dtype=np.float32)
    inter[0::2], inter[1::2] = x.real, x.imag
    if fmt == "cf32":
        inter.tofile(path)
    elif fmt == "ci16":
        np.clip(np.round(inter * 32767.0), -32768, 32767).astype(np.int16).tofile(path)
    elif fmt == "cu8":
        np.clip(np.round(inter * 127.5 + 127.5), 0, 255).astype(np.uint8).tofile(path)
    else:
        raise ValueError(f"unknown format {fmt!r}, expected one of {FORMATS}")
