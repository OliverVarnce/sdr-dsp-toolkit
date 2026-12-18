use num_complex::Complex32;
use sdr_scan::{detect, psd::Welch};
use std::f32::consts::PI;

/// Tiny deterministic PRNG so tests need no extra crates.
struct Lcg(u64);
impl Lcg {
    fn uniform(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / (1u64 << 24) as f32
    }
    /// Box-Muller
    fn gauss(&mut self) -> f32 {
        let (u1, u2) = (self.uniform().max(1e-9), self.uniform());
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

fn noise(n: usize, power: f32, rng: &mut Lcg) -> Vec<Complex32> {
    let s = (power / 2.0).sqrt();
    (0..n).map(|_| Complex32::new(rng.gauss() * s, rng.gauss() * s)).collect()
}

#[test]
fn psd_integrates_to_signal_power() {
    let mut rng = Lcg(1);
    let x = noise(200_000, 2.0, &mut rng);
    let mut w = Welch::new(2048, 0.5);
    w.push(&x);
    let (f, p) = w.finish(1e6);
    let total: f64 = p.iter().sum::<f64>() * (f[1] - f[0]);
    assert!((total - 2.0).abs() / 2.0 < 0.05, "total power {total}");
}

#[test]
fn chunked_push_equals_single_push() {
    let mut rng = Lcg(2);
    let x = noise(50_000, 1.0, &mut rng);
    let (mut a, mut b) = (Welch::new(1024, 0.5), Welch::new(1024, 0.5));
    a.push(&x);
    for c in x.chunks(777) {
        b.push(c);
    }
    assert_eq!(a.segments(), b.segments());
    let (_, pa) = a.finish(1.0);
    let (_, pb) = b.finish(1.0);
    for (u, v) in pa.iter().zip(&pb) {
        assert!((u - v).abs() <= 1e-9 * u.abs().max(1e-12));
    }
}

#[test]
fn detects_tone_at_right_frequency() {
    let (fs, f0) = (1e6f32, -220e3f32);
    let mut rng = Lcg(3);
    let mut x = noise(300_000, 1e-3, &mut rng);
    for (n, s) in x.iter_mut().enumerate() {
        let ph = 2.0 * PI * f0 * n as f32 / fs;
        *s += Complex32::new(ph.cos(), ph.sin()) * 0.5;
    }
    let mut w = Welch::new(4096, 0.5);
    w.push(&x);
    let (f, p) = w.finish(fs as f64);
    let db: Vec<f64> = p.iter().map(|&v| detect::to_db(v)).collect();
    let (dets, _) = detect::detect(&f, &db, 8.0, 2);
    assert_eq!(dets.len(), 1);
    assert!((dets[0].center_hz - f0 as f64).abs() < 1e3, "{:?}", dets[0]);
}

#[test]
fn threaded_pipeline_matches_single_thread() {
    use sdr_scan::{iq::Format, pipeline};
    let mut rng = Lcg(4);
    let x = noise(1 << 19, 1.0, &mut rng);
    let mut bytes = Vec::new();
    for s in &x {
        bytes.extend_from_slice(&s.re.to_le_bytes());
        bytes.extend_from_slice(&s.im.to_le_bytes());
    }
    // block size is a multiple of the hop, so 1 vs 4 workers see identical segments
    let one = pipeline::run(&bytes[..], Format::Cf32, 1024, 1, 1 << 16).unwrap();
    let four = pipeline::run(&bytes[..], Format::Cf32, 1024, 4, 1 << 16).unwrap();
    assert_eq!(one.samples, four.samples);
    assert_eq!(one.welch.segments(), four.welch.segments());
    let (_, a) = one.welch.finish(1.0);
    let (_, b) = four.welch.finish(1.0);
    for (u, v) in a.iter().zip(&b) {
        assert!((u - v).abs() <= 1e-9 * u.abs().max(1e-12));
    }
}
