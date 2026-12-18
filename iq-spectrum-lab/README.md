# iqlab: IQ spectrum analysis and FM demodulation (Python)

Small DSP toolkit that works on raw IQ captures (cf32 / ci16 / cu8) or on a built-in
synthetic generator, so no SDR hardware is needed to try it.

## What is implemented by hand
- Welch PSD (Hann window, 50% overlap, correct power/Hz normalisation)
- Robust noise-floor estimate (median of the PSD in dB) and a threshold signal detector
  with power-weighted centre frequency, bandwidth and SNR
- Channelizer: mix to DC, Kaiser-window FIR low-pass, polyphase decimation
- FM quadrature discriminator, de-emphasis, rational resampling to audio rate

## Usage
```bash
pip install -e ".[dev]"
iqlab synth scene.cf32 --fs 1e6 --snr 20
iqlab analyze scene.cf32 --fs 1e6 --plot spectrum.png
iqlab demod scene.cf32 out.wav --fs 1e6 --freq 150e3
iqlab waterfall scene.cf32 waterfall.png --fs 1e6
iqlab analyze scene.cf32 --fs 1e6 --cfar --guard 250 --train 300 --merge 40
pytest
```
Real captures: `rtl_sdr -f 100e6 -s 2.4e6 cap.cu8` then `iqlab analyze cap.cu8 --format cu8 --fs 2.4e6`.

## CA-CFAR detector
Cell-averaging CFAR with threshold factor `alpha = N (pfa^(-1/N) - 1)`. Measured
false-alarm rate on noise-only periodograms is checked against the target pfa in a test.
Known limit: the guard window must exceed half the signal width in bins, otherwise a wide
signal inflates its own noise estimate and is missed (a narrow default window finds the
CW tone but misses the 100 kHz FM). `--merge` joins the line spectrum of FM into one detection.

## Verified by tests
PSD integrates to the injected noise power (Parseval), noise floor matches
`10*log10(P/fs)`, injected CW and FM signals are detected at the right frequency,
FM round trip recovers a 1 kHz tone, IQ format round trips.

## Ideas to extend
OS-CFAR (robust to wide signals), PlutoSDR live source via `pyadi-iio`,
SigMF metadata, AM/FSK demodulators.
