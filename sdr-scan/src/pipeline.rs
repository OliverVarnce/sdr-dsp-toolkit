//! Multi-threaded pipeline: one reader feeds blocks to N FFT workers through a bounded
//! channel (back-pressure keeps memory flat), results are merged at the end.
use crate::iq::{Format, IqReader};
use crate::psd::Welch;
use num_complex::Complex32;
use std::io::Read;
use std::sync::{mpsc, Arc, Mutex};
use std::thread;

pub struct Output {
    pub welch: Welch,
    pub samples: usize,
}

/// Process `input` with `threads` workers. Each block of `block` samples is analysed
/// independently, so up to nfft-1 samples at each block end are dropped (negligible for
/// large blocks) in exchange for lock-free parallel FFTs.
pub fn run<R: Read>(input: R, fmt: Format, nfft: usize, threads: usize, block: usize) -> std::io::Result<Output> {
    let threads = threads.max(1);
    let (tx, rx) = mpsc::sync_channel::<Vec<Complex32>>(threads * 2);
    let rx = Arc::new(Mutex::new(rx));

    let workers: Vec<_> = (0..threads)
        .map(|_| {
            let rx = Arc::clone(&rx);
            thread::spawn(move || {
                let mut w = Welch::new(nfft, 0.5);
                loop {
                    let blk = match rx.lock().unwrap().recv() {
                        Ok(b) => b,
                        Err(_) => break, // sender dropped: end of stream
                    };
                    w.push(&blk);
                    w.end_block();
                }
                w
            })
        })
        .collect();

    let mut reader = IqReader::new(input, fmt, block);
    let mut samples = 0;
    let mut chunk = Vec::new();
    while reader.next_chunk(&mut chunk)? {
        samples += chunk.len();
        if tx.send(std::mem::take(&mut chunk)).is_err() {
            break;
        }
    }
    drop(tx);

    let mut total = Welch::new(nfft, 0.5);
    for w in workers {
        total.merge(&w.join().expect("worker panicked"));
    }
    Ok(Output { welch: total, samples })
}
