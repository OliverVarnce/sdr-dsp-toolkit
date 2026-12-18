use clap::Parser;
use sdr_scan::{detect, iq::Format, pipeline};
use std::{fs::File, io::BufReader, time::Instant};

/// Streaming spectrum scanner: PSD, noise floor and signal detection for raw IQ captures.
#[derive(Parser)]
struct Args {
    /// IQ capture file
    input: String,
    /// Sample rate, Hz
    #[arg(long)]
    fs: f64,
    #[arg(long, value_enum, default_value = "cf32")]
    format: Format,
    #[arg(long, default_value_t = 4096)]
    nfft: usize,
    /// Detection threshold above noise floor, dB
    #[arg(long, default_value_t = 8.0)]
    threshold: f64,
    /// Worker threads for FFT processing
    #[arg(long, default_value_t = 1)]
    threads: usize,
    /// Samples per block handed to a worker
    #[arg(long, default_value_t = 1 << 20)]
    block: usize,
    /// Write full PSD as CSV (freq_hz,psd_db)
    #[arg(long)]
    csv: Option<String>,
}

fn main() -> std::io::Result<()> {
    let a = Args::parse();
    let file = BufReader::with_capacity(1 << 20, File::open(&a.input)?);
    let t0 = Instant::now();
    let out = pipeline::run(file, a.format, a.nfft, a.threads, a.block)?;
    let (welch, total) = (out.welch, out.samples);
    if welch.segments() == 0 {
        eprintln!("error: capture has fewer than nfft={} samples", a.nfft);
        std::process::exit(1);
    }
    let secs = t0.elapsed().as_secs_f64();
    let (freqs, psd) = welch.finish(a.fs);
    let psd_db: Vec<f64> = psd.iter().map(|&p| detect::to_db(p)).collect();
    let (dets, floor) = detect::detect(&freqs, &psd_db, a.threshold, 2);

    println!("samples: {total}  fs: {:.3} MS/s  segments: {}  threads: {}  noise floor: {floor:.1} dB/Hz", a.fs / 1e6, welch.segments(), a.threads);
    for d in &dets {
        println!("  signal @ {:9.1} kHz  BW {:7.1} kHz  SNR {:5.1} dB", d.center_hz / 1e3, d.bandwidth_hz / 1e3, d.snr_db);
    }
    println!("processed at {:.1} MS/s ({:.3} s)", total as f64 / secs / 1e6, secs);

    if let Some(path) = a.csv {
        let mut s = String::from("freq_hz,psd_db\n");
        for (f, p) in freqs.iter().zip(&psd_db) {
            s.push_str(&format!("{f:.1},{p:.3}\n"));
        }
        std::fs::write(path, s)?;
    }
    Ok(())
}
