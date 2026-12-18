//! Chunked IQ file reader. Never loads the whole capture into memory.
use num_complex::Complex32;
use std::io::{self, Read};

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Format {
    /// interleaved float32 I,Q
    Cf32,
    /// interleaved int16 I,Q
    Ci16,
    /// interleaved uint8 I,Q (rtl_sdr)
    Cu8,
}

impl Format {
    pub fn bytes_per_sample(self) -> usize {
        match self {
            Format::Cf32 => 8,
            Format::Ci16 => 4,
            Format::Cu8 => 2,
        }
    }

    fn decode(self, b: &[u8]) -> Complex32 {
        match self {
            Format::Cf32 => Complex32::new(
                f32::from_le_bytes(b[0..4].try_into().unwrap()),
                f32::from_le_bytes(b[4..8].try_into().unwrap()),
            ),
            Format::Ci16 => Complex32::new(
                i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0,
                i16::from_le_bytes([b[2], b[3]]) as f32 / 32768.0,
            ),
            Format::Cu8 => Complex32::new((b[0] as f32 - 127.5) / 127.5, (b[1] as f32 - 127.5) / 127.5),
        }
    }
}

pub struct IqReader<R: Read> {
    inner: R,
    fmt: Format,
    raw: Vec<u8>,
}

impl<R: Read> IqReader<R> {
    pub fn new(inner: R, fmt: Format, chunk_samples: usize) -> Self {
        Self { inner, fmt, raw: vec![0; chunk_samples * fmt.bytes_per_sample()] }
    }

    /// Fill `out` with the next chunk. Returns false at end of stream.
    pub fn next_chunk(&mut self, out: &mut Vec<Complex32>) -> io::Result<bool> {
        let bps = self.fmt.bytes_per_sample();
        let mut filled = 0;
        while filled < self.raw.len() {
            let n = self.inner.read(&mut self.raw[filled..])?;
            if n == 0 {
                break;
            }
            filled += n;
        }
        out.clear();
        out.extend(self.raw[..filled / bps * bps].chunks_exact(bps).map(|c| self.fmt.decode(c)));
        Ok(!out.is_empty())
    }
}
