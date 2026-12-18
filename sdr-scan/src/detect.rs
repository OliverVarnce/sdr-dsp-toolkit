//! Noise floor estimation and threshold-based signal detection.

pub fn to_db(p: f64) -> f64 {
    10.0 * p.max(1e-30).log10()
}

/// Median of the PSD in dB. Robust to a few strong narrowband signals.
pub fn noise_floor_db(psd_db: &[f64]) -> f64 {
    let mut v = psd_db.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

#[derive(Debug, Clone, PartialEq)]
pub struct Detection {
    pub center_hz: f64,
    pub bandwidth_hz: f64,
    pub peak_db: f64,
    pub snr_db: f64,
}

/// Contiguous bins above `floor + threshold_db` form one detection (min `min_bins` wide).
pub fn detect(freqs: &[f64], psd_db: &[f64], threshold_db: f64, min_bins: usize) -> (Vec<Detection>, f64) {
    let floor = noise_floor_db(psd_db);
    let df = freqs[1] - freqs[0];
    let mut out = Vec::new();
    let mut i = 0;
    while i < psd_db.len() {
        if psd_db[i] <= floor + threshold_db {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < psd_db.len() && psd_db[j] > floor + threshold_db {
            j += 1;
        }
        if j - i >= min_bins {
            let (mut num, mut den, mut peak) = (0.0, 0.0, f64::MIN);
            for k in i..j {
                let lin = 10f64.powf(psd_db[k] / 10.0);
                num += freqs[k] * lin;
                den += lin;
                peak = peak.max(psd_db[k]);
            }
            out.push(Detection { center_hz: num / den, bandwidth_hz: (j - i) as f64 * df, peak_db: peak, snr_db: peak - floor });
        }
        i = j;
    }
    (out, floor)
}
