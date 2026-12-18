# sdr-dsp-toolkit

IQ spectrum analysis, signal detection and FM demodulation, implemented twice:
a **Python** prototype for fast experiments and a **Rust** scanner for throughput.
Both read the same raw IQ files (cf32, ci16, cu8) and give identical results on the same capture.

| Project | Language | What it does |
|---|---|---|
| [`iq-spectrum-lab`](iq-spectrum-lab/) | Python (NumPy, SciPy) | Welch PSD, noise floor, threshold and CA-CFAR detection, waterfall, FM demodulation to WAV, synthetic IQ generator |
| [`sdr-scan`](sdr-scan/) | Rust (`rustfft`) | Streaming Welch PSD in constant memory, noise floor, detection, multi-threaded FFT pipeline, CSV export |

## DSP implemented by hand
- Welch PSD with correct power/Hz normalisation (checked against Parseval's theorem in tests)
- Robust noise floor estimate (median of the PSD in dB) and a contiguous-bin signal detector
  reporting power-weighted centre frequency, bandwidth and SNR
- CA-CFAR detector with threshold factor `alpha = N (pfa^(-1/N) - 1)`
- Channelizer: mix to DC, Kaiser-window FIR low-pass, polyphase decimation
- FM quadrature discriminator, de-emphasis, rational resampling to the audio rate

## Quick start
Python:
```bash
cd iq-spectrum-lab
uv venv && uv pip install -e ".[dev]"
.venv/bin/iqlab synth scene.cf32 --fs 1e6 --snr 20
.venv/bin/iqlab analyze scene.cf32 --fs 1e6 --plot spectrum.png
.venv/bin/iqlab waterfall scene.cf32 waterfall.png --fs 1e6
.venv/bin/iqlab demod scene.cf32 out.wav --fs 1e6 --freq 150e3
.venv/bin/pytest
```

Rust:
```bash
cd sdr-scan
cargo run --release -- ../iq-spectrum-lab/scene.cf32 --fs 1e6 --threads 4
cargo test
```

Real captures work the same way, for example from an RTL-SDR:
```bash
rtl_sdr -f 100e6 -s 2.4e6 -n 24000000 cap.cu8
iqlab analyze cap.cu8 --format cu8 --fs 2.4e6
sdr-scan cap.cu8 --format cu8 --fs 2.4e6
```

## Results
Test scene: 1 s of noise (floor -90 dB/Hz), one CW tone at -220 kHz and one wideband FM
station at +150 kHz (50 kHz deviation). Both tools find both signals at the right frequencies.

Performance on a 40 M-sample cf32 capture (2 MS/s, 4096-point FFT, 50% overlap), measured on a 14-core Mac:

| Tool | Time | Throughput |
|---|---|---|
| Python (`iqlab analyze`, includes file read) | ~3.0 s | ~13 MS/s |
| Rust, 1 thread | 0.40 s | ~99 MS/s |

Rust thread scaling on 100 M samples:

| Threads | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| MS/s | 147 | 269 | 288 | 296 |

Scaling stops at about 2 threads because the single reader/decoder thread becomes the
bottleneck rather than the FFT. Splitting the file by offset for parallel decoding is the next step.

## Known limits
- CA-CFAR misses wide signals if the guard window is narrower than half the signal width in
  bins, because the signal inflates its own noise estimate. Use `--guard` and `--train`
  accordingly; `--merge` joins the line spectrum of an FM signal into one detection.
- The multi-threaded Rust pipeline drops up to `nfft - 1` samples at each block end.
  This is negligible for large blocks.
- Validation so far uses synthetic scenes with known ground truth.

## Ideas to extend
Live source via SoapySDR or `pyadi-iio` (PlutoSDR), OS-CFAR, SigMF metadata support,
AM/FSK demodulators, SIMD windowing and decoding in Rust.
