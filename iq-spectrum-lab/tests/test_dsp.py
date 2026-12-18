import numpy as np

from iqlab import fm, iqio, spectrum, synth


def test_psd_integrates_to_power():
    rng = np.random.default_rng(1)
    x = synth.awgn(200_000, 2.0, rng)
    f, p = spectrum.welch_psd(x, 1e6, 2048)
    total = np.sum(p) * (f[1] - f[0])
    assert abs(total - 2.0) / 2.0 < 0.05


def test_detects_injected_signals():
    iq, _ = synth.make_scene(fs=1e6, seconds=0.5, snr_db=25)
    f, p = spectrum.welch_psd(iq, 1e6, 4096)
    dets, floor = spectrum.detect_signals(f, spectrum.to_db(p), 8.0)
    centers = sorted(d.center_hz for d in dets)
    assert any(abs(c - (-220e3)) < 2e3 for c in centers)
    assert any(abs(c - 150e3) < 5e3 for c in centers)


def test_noise_floor_matches_theory():
    rng = np.random.default_rng(2)
    fs, power = 1e6, 1e-3
    x = synth.awgn(500_000, power, rng)
    f, p = spectrum.welch_psd(x, fs, 2048)
    expected_db = 10 * np.log10(power / fs)
    assert abs(spectrum.noise_floor_db(spectrum.to_db(p)) - expected_db) < 0.5


def test_fm_roundtrip_recovers_tone():
    fs, n = 1e6, 500_000
    t = np.arange(n) / fs
    audio = 0.7 * np.sin(2 * np.pi * 1000 * t)
    iq = synth.fm_signal(audio, fs, 100e3, 50e3)
    out, afs = fm.demod_fm(iq, fs, 100e3)
    out = out[2000:]  # skip filter transient
    spec = np.abs(np.fft.rfft(out * np.hanning(len(out))))
    peak_hz = np.argmax(spec) * afs / len(out)
    assert abs(peak_hz - 1000) < 20


def test_iq_formats_roundtrip(tmp_path):
    x = (0.5 * np.exp(2j * np.pi * 0.01 * np.arange(1000))).astype(np.complex64)
    for fmt, tol in (("cf32", 1e-6), ("ci16", 1e-3), ("cu8", 1e-2)):
        p = str(tmp_path / f"t.{fmt}")
        iqio.write_iq(p, x, fmt)
        y = iqio.read_iq(p, fmt)
        assert np.max(np.abs(x - y)) < tol


def test_cfar_false_alarm_rate_and_detection():
    rng = np.random.default_rng(5)
    fs, n = 1e6, 4096
    # single periodograms of pure noise: exponential statistics, so pfa is exact
    x = synth.awgn(n * 400, 1.0, rng).reshape(400, n)
    fa, cells = 0, 0
    for seg in x:
        p = np.abs(np.fft.fft(seg * np.hanning(n))) ** 2
        mask, _ = spectrum.ca_cfar(10 * np.log10(p), pfa=1e-3)
        fa += mask.sum(); cells += mask.size
    assert fa / cells < 3e-3  # target 1e-3

    iq, _ = synth.make_scene(fs=1e6, seconds=0.5, snr_db=25)
    f, p = spectrum.welch_psd(iq, 1e6, 4096)
    db = spectrum.to_db(p)
    mask, _ = spectrum.ca_cfar(db, pfa=1e-6)
    dets = spectrum.mask_to_detections(f, db, mask, spectrum.noise_floor_db(db))
    assert any(abs(d.center_hz + 220e3) < 3e3 for d in dets)


def test_spectrogram_tracks_tone_over_time():
    fs, n = 1e6, 200_000
    x = synth.tone(n, fs, 100e3)
    f, t, s = spectrum.spectrogram(x, fs, 1024)
    assert s.shape[1] == 1024 and abs(f[np.argmax(s[10])] - 100e3) < 1e3


def test_close_gaps_merges_close_runs_only():
    m = np.array([1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1], dtype=bool)
    out = spectrum.close_gaps(m, 2)
    assert out[:5].all() and not out[5:10].any() and out[10]
