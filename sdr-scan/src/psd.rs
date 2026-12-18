//! Streaming Welch PSD estimator.
use num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use std::f32::consts::PI;
use std::sync::Arc;

pub struct Welch {
    nfft: usize,
    step: usize,
    window: Vec<f32>,
    win_energy: f32,
    fft: Arc<dyn Fft<f32>>,
    pending: Vec<Complex32>,
    scratch: Vec<Complex32>,
    acc: Vec<f64>,
    segments: u64,
}

impl Welch {
    /// `overlap` in [0, 1). Hann window.
    pub fn new(nfft: usize, overlap: f32) -> Self {
        assert!(nfft.is_power_of_two() && nfft >= 8, "nfft must be a power of two >= 8");
        assert!((0.0..1.0).contains(&overlap));
        let window: Vec<f32> =
            (0..nfft).map(|n| 0.5 - 0.5 * (2.0 * PI * n as f32 / nfft as f32).cos()).collect();
        let win_energy = window.iter().map(|w| w * w).sum();
        Self {
            nfft,
            step: ((nfft as f32 * (1.0 - overlap)) as usize).max(1),
            window,
            win_energy,
            fft: FftPlanner::new().plan_fft_forward(nfft),
            pending: Vec::new(),
            scratch: vec![Complex32::default(); nfft],
            acc: vec![0.0; nfft],
            segments: 0,
        }
    }

    /// Feed any number of samples; complete segments are processed immediately.
    pub fn push(&mut self, samples: &[Complex32]) {
        self.pending.extend_from_slice(samples);
        let mut start = 0;
        while self.pending.len() - start >= self.nfft {
            for (i, s) in self.scratch.iter_mut().enumerate() {
                *s = self.pending[start + i] * self.window[i];
            }
            self.fft.process(&mut self.scratch);
            for (a, s) in self.acc.iter_mut().zip(&self.scratch) {
                *a += s.norm_sqr() as f64;
            }
            self.segments += 1;
            start += self.step;
        }
        self.pending.drain(..start);
    }

    /// Drop the unfinished tail. Call between independent blocks so segments never span them.
    pub fn end_block(&mut self) {
        self.pending.clear();
    }

    /// Add another estimator's accumulated spectra (same nfft and overlap) into this one.
    pub fn merge(&mut self, other: &Welch) {
        assert_eq!(self.nfft, other.nfft);
        for (a, b) in self.acc.iter_mut().zip(&other.acc) {
            *a += *b;
        }
        self.segments += other.segments;
    }

    pub fn segments(&self) -> u64 {
        self.segments
    }

    /// Returns (freqs_hz, psd_linear) for sample rate `fs`, fftshift-ed (-fs/2 .. fs/2).
    pub fn finish(&self, fs: f64) -> (Vec<f64>, Vec<f64>) {
        assert!(self.segments > 0, "not enough samples for a single segment");
        let scale = 1.0 / (self.segments as f64 * fs * self.win_energy as f64);
        let n = self.nfft;
        let half = n / 2;
        let mut freqs = Vec::with_capacity(n);
        let mut psd = Vec::with_capacity(n);
        for k in 0..n {
            let src = (k + half) % n; // fftshift
            let bin = if src < half { src as f64 } else { src as f64 - n as f64 };
            freqs.push(bin * fs / n as f64);
            psd.push(self.acc[src] * scale);
        }
        (freqs, psd)
    }
}
