from __future__ import annotations

import argparse
import json
import wave

import numpy as np

from . import fm, iqio, spectrum, synth


def _plot(freqs, psd_db, floor, dets, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(freqs / 1e3, psd_db, lw=0.8)
    ax.axhline(floor, color="gray", ls="--", label=f"noise floor {floor:.1f} dB")
    for d in dets:
        ax.axvspan((d.center_hz - d.bandwidth_hz / 2) / 1e3, (d.center_hz + d.bandwidth_hz / 2) / 1e3,
                   color="red", alpha=0.2)
        ax.annotate(f"{d.center_hz/1e3:.0f} kHz\nSNR {d.snr_db:.0f} dB", (d.center_hz / 1e3, d.peak_db),
                    ha="center", fontsize=8)
    ax.set_xlabel("Frequency offset, kHz")
    ax.set_ylabel("PSD, dB/Hz")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def cmd_synth(a):
    iq, truth = synth.make_scene(a.fs, a.seconds, a.snr, a.seed)
    iqio.write_iq(a.out, iq, a.format)
    print(f"wrote {len(iq)} samples to {a.out} ({a.format}); truth:")
    print(json.dumps(truth, indent=2))


def cmd_analyze(a):
    x = iqio.read_iq(a.input, a.format)
    f, p = spectrum.welch_psd(x, a.fs, a.nfft)
    pdb = spectrum.to_db(p)
    if a.cfar:
        floor = spectrum.noise_floor_db(pdb)
        mask, _ = spectrum.ca_cfar(pdb, guard=a.guard, train=a.train, pfa=a.pfa)
        dets = spectrum.mask_to_detections(f, pdb, mask, floor, merge_gap=a.merge)
    else:
        dets, floor = spectrum.detect_signals(f, pdb, a.threshold)
    print(f"samples: {len(x)}  fs: {a.fs/1e6:.3f} MS/s  noise floor: {floor:.1f} dB/Hz")
    for d in dets:
        print(f"  signal @ {d.center_hz/1e3:9.1f} kHz  BW {d.bandwidth_hz/1e3:7.1f} kHz  SNR {d.snr_db:5.1f} dB")
    if a.plot:
        _plot(f, pdb, floor, dets, a.plot, a.input)
        print(f"plot saved to {a.plot}")


def cmd_waterfall(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = iqio.read_iq(a.input, a.format)
    f, t, s = spectrum.spectrogram(x, a.fs, a.nfft)
    floor = np.median(s)
    fig, ax = plt.subplots(figsize=(9, 5))
    im = ax.imshow(s, aspect="auto", origin="lower", cmap="viridis", vmin=floor - 5, vmax=s.max(),
                   extent=[f[0] / 1e3, f[-1] / 1e3, t[0], t[-1]])
    ax.set_xlabel("Frequency offset, kHz"); ax.set_ylabel("Time, s")
    fig.colorbar(im, label="dB/Hz"); fig.tight_layout(); fig.savefig(a.out, dpi=130)
    print(f"waterfall saved to {a.out}")


def cmd_demod(a):
    x = iqio.read_iq(a.input, a.format)
    audio, afs = fm.demod_fm(x, a.fs, a.freq, a.bw, a.deviation, a.audio_fs, a.deemph)
    audio = audio - audio.mean()
    peak = np.max(np.abs(audio)) or 1.0
    pcm = np.int16(audio / peak * 0.9 * 32767)
    with wave.open(a.out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(afs))
        w.writeframes(pcm.tobytes())
    print(f"wrote {len(pcm)/afs:.2f} s of audio to {a.out}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="iqlab")
    sub = p.add_subparsers(required=True)

    s = sub.add_parser("synth", help="generate a synthetic IQ capture")
    s.add_argument("out"); s.add_argument("--fs", type=float, default=1e6)
    s.add_argument("--seconds", type=float, default=1.0); s.add_argument("--snr", type=float, default=20)
    s.add_argument("--seed", type=int, default=0); s.add_argument("--format", default="cf32", choices=iqio.FORMATS)
    s.set_defaults(fn=cmd_synth)

    s = sub.add_parser("analyze", help="PSD, noise floor, signal detection")
    s.add_argument("input"); s.add_argument("--fs", type=float, required=True)
    s.add_argument("--format", default="cf32", choices=iqio.FORMATS)
    s.add_argument("--nfft", type=int, default=4096); s.add_argument("--threshold", type=float, default=8.0)
    s.add_argument("--plot", help="save PNG here")
    s.add_argument("--cfar", action="store_true", help="use CA-CFAR instead of fixed threshold")
    s.add_argument("--pfa", type=float, default=1e-6, help="CFAR false-alarm probability")
    s.add_argument("--guard", type=int, default=4, help="CFAR guard cells per side (> half signal width in bins)")
    s.add_argument("--train", type=int, default=16, help="CFAR training cells per side")
    s.add_argument("--merge", type=int, default=0, help="CFAR: merge detections closer than N bins")
    s.set_defaults(fn=cmd_analyze)

    s = sub.add_parser("waterfall", help="spectrogram PNG")
    s.add_argument("input"); s.add_argument("out"); s.add_argument("--fs", type=float, required=True)
    s.add_argument("--format", default="cf32", choices=iqio.FORMATS); s.add_argument("--nfft", type=int, default=1024)
    s.set_defaults(fn=cmd_waterfall)

    s = sub.add_parser("demod", help="FM demodulate one channel to WAV")
    s.add_argument("input"); s.add_argument("out"); s.add_argument("--fs", type=float, required=True)
    s.add_argument("--freq", type=float, required=True, help="channel offset from center, Hz")
    s.add_argument("--format", default="cf32", choices=iqio.FORMATS)
    s.add_argument("--bw", type=float, default=200e3); s.add_argument("--deviation", type=float, default=50e3)
    s.add_argument("--audio-fs", type=float, default=50e3); s.add_argument("--deemph", action="store_true")
    s.set_defaults(fn=cmd_demod)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
