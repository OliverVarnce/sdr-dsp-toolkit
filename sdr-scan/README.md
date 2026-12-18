# sdr-scan: streaming IQ spectrum scanner (Rust)

Reads IQ captures in chunks (constant memory, any file size), computes a Welch PSD
with `rustfft`, estimates the noise floor and reports detected signals.
Companion to the Python `iqlab` project: both give identical results on the same capture,
Rust is ~7x faster than Python on the same file.

## Usage
```bash
cargo run --release -- capture.cf32 --fs 2e6 --nfft 4096 --threshold 8 --threads 4 --csv psd.csv
cargo test
```
Formats: `--format cf32 | ci16 | cu8`.

## Multi-threaded pipeline
`pipeline.rs`: the main thread reads and decodes blocks and sends them through a bounded
channel (back-pressure keeps memory flat) to N FFT workers; per-worker Welch sums are
merged at the end. A test checks that 1 and 4 workers give identical PSDs.

Measured on 100 M samples (cf32, file in page cache, 14-core Mac):

| threads | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| MS/s | 147 | 269 | 288 | 296 |

Scaling stops at ~2 threads because the single reader/decoder thread becomes the
bottleneck, not the FFT. Next step: parallel decoding (split the file by offsets) or a
SIMD decoder. Block ends drop up to nfft-1 samples, which is negligible for large blocks.

## Design
- `iq.rs`: chunked reader, format decoding
- `psd.rs`: streaming Welch (push samples in any chunk size, result independent of chunking)
- `pipeline.rs`: reader + worker pool + merge
- `detect.rs`: median noise floor, contiguous-bin detector

## Ideas to extend
Live source via `soapysdr`/`libiio`, parallel decoding, SIMD windowing, decimating FIR, real-time waterfall over WebSocket.
