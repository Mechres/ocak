//! Keeps each GPU submission of a batched prefill short. Drivers reset the GPU when one submission runs too long (2 s on
//! Linux amdgpu and on Windows), and the same layers over the same rows take ten times as long at 50K tokens of context
//! as at the start. The pacer measures the submissions and predicts how many layers fit in the next one.
use std::cell::Cell;
use std::time::Duration;

/// Aimed at per submission; the prediction may be off by a few times before the driver's limit is reached.
const TARGET_NS: f64 = 400e6;
/// Shorter target on integrated GPUs driving the desktop compositor directly (keeps Wayland/X11 responsive).
const TARGET_NS_IGPU: f64 = 150e6;
/// A single layer may take this long before the batch itself is cut. Kept high because another batch size can change
/// the rounding of the results.
const LAYER_MAX_NS: f64 = 1000e6;
/// Lower per-layer cap on integrated GPUs so a single heavy prefill layer does not stall the desktop.
const LAYER_MAX_NS_IGPU: f64 = 250e6;
/// Work of a row besides attention, in keys. On the low side: too low only makes the submissions at larger depths
/// shorter than needed.
const BASE_KEYS: usize = 2048;
/// Assumed cost before the first measurement (ns per row, key and layer): that of a slow GPU. It only sizes the first
/// batch; the first submission is always a single layer, to measure.
const START_NS: f64 = 40.0;
/// Batches below this many rows are too small to measure or to cut.
pub(crate) const MIN_ROWS: usize = 64;

pub(crate) struct SubmitPacer {
    ns: Cell<f64>,
    measured: Cell<bool>,
    max_layers: usize,
    target_ns: f64,
    layer_max_ns: f64,
}

impl SubmitPacer {
    #[cfg(test)]
    pub(crate) fn new(max_layers: usize) -> Self {
        Self::for_device(max_layers, false)
    }

    pub(crate) fn for_device(max_layers: usize, integrated: bool) -> Self {
        Self {
            ns: Cell::new(START_NS),
            measured: Cell::new(false),
            max_layers,
            target_ns: if integrated { TARGET_NS_IGPU } else { TARGET_NS },
            layer_max_ns: if integrated { LAYER_MAX_NS_IGPU } else { LAYER_MAX_NS },
        }
    }

    fn layer_ns(&self, rows: usize, keys: usize) -> f64 {
        self.ns.get() * rows as f64 * (keys + BASE_KEYS) as f64
    }

    /// Layers for the next submission of `rows` tokens that attend over `keys` tokens. Executors pass more rows than
    /// there are where a small batch costs as much as a larger one.
    pub(crate) fn layers(&self, rows: usize, keys: usize) -> usize {
        self.layers_up_to(rows, keys, self.max_layers)
    }

    pub(crate) fn layers_up_to(&self, rows: usize, keys: usize, max_layers: usize) -> usize {
        if !self.measured.get() && rows >= MIN_ROWS {
            return 1;
        }
        ((self.target_ns / self.layer_ns(rows, keys)) as usize).clamp(1, max_layers.max(1))
    }

    /// Rows for the next batch: `max`, halved while one layer over them would take too long.
    pub(crate) fn rows(&self, max: usize, pos: usize) -> usize {
        let mut rows = max;
        while rows >= 2 * MIN_ROWS && self.layer_ns(rows, pos + rows) > self.layer_max_ns {
            rows /= 2;
        }
        rows
    }

    /// A submission of `layers` layers took `t`.
    pub(crate) fn record(&self, layers: usize, rows: usize, keys: usize, t: Duration) {
        if rows < MIN_ROWS || layers == 0 {
            return;
        }
        let ns = t.as_nanos() as f64 / (layers * rows * (keys + BASE_KEYS)) as f64;
        // Slower than thought counts at once, faster only gradually (sliding-window layers are cheaper than full ones).
        let old = if self.measured.replace(true) { self.ns.get() } else { ns };
        self.ns.set(ns.max((ns + old) / 2.0));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A prompt of `n` tokens on a GPU that needs `ns` per key and `base` keys' worth of other work.
    fn longest_submit(n: usize, start: usize, ns: f64, base: usize) -> f64 {
        let p = SubmitPacer::new(8);
        let (mut pos, mut longest) = (start, 0f64);
        while pos < n {
            let rows = p.rows(1024, pos).min(n - pos);
            let mut l = 0;
            while l < 48 {
                let k = p.layers(rows, pos + rows).min(48 - l);
                let t = ns * (k * rows * (pos + rows + base)) as f64;
                longest = longest.max(t);
                p.record(k, rows, pos + rows, Duration::from_nanos(t as u64));
                l += k;
            }
            pos += rows;
        }
        longest / 1e9
    }

    #[test]
    fn submissions_stay_short_at_every_depth() {
        // 4 ns: GLM-4.7-Flash on an RX 6700 XT; 40 ns: ten times slower.
        for ns in [1.0, 4.0, 40.0] {
            for base in [500, 5700, 20000] {
                for start in [0, 60_000] {
                    let t = longest_submit(120_000, start, ns, base);
                    assert!(t < 1.7, "{ns} ns, base {base}, from {start}: {t:.2} s");
                }
            }
        }
    }

    #[test]
    fn a_fast_gpu_keeps_full_batches() {
        let p = SubmitPacer::new(8);
        for _ in 0..12 {
            p.record(4, 1024, 2048, Duration::from_millis(20));
        }
        assert_eq!((p.layers(1024, 4096), p.rows(1024, 100_000)), (8, 1024));
    }

    #[test]
    fn integrated_gpu_uses_shorter_submissions() {
        let disc = SubmitPacer::for_device(8, false);
        let igpu = SubmitPacer::for_device(8, true);
        disc.record(1, 512, 2048, Duration::from_millis(50));
        igpu.record(1, 512, 2048, Duration::from_millis(50));
        assert!(igpu.layers(512, 2048) < disc.layers(512, 2048));
        assert_eq!(igpu.layers(512, 2048), 3);
        assert_eq!(disc.layers(512, 2048), 8);
    }
}
