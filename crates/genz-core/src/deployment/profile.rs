use crate::{
    Result,
    analysis::GIB,
    config::{Npu, tensor_precision_with_compute},
};
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Default)]
pub(super) struct CardWork {
    pub ms: f64,
    pub bytes: f64,
    pub flops: f64,
}

impl CardWork {
    fn add(&mut self, other: &Self, factor: f64) {
        self.ms += other.ms * factor;
        self.bytes += other.bytes * factor;
        self.flops += other.flops * factor;
    }
}

#[derive(Clone, Default)]
pub(super) struct Execution {
    pub total: CardWork,
    operators: BTreeMap<String, CardWork>,
}

impl Execution {
    pub fn record(&mut self, name: &str, ms: f64, bytes: f64, flops: f64) {
        let op = CardWork { ms, bytes, flops };
        self.total.add(&op, 1.);
        if ms > 0. {
            self.operators
                .entry(name.to_owned())
                .or_default()
                .add(&op, 1.);
        }
    }

    pub fn add(&mut self, other: &Self, factor: f64) {
        if factor > 0. {
            self.total.add(&other.total, factor);
            for (name, op) in &other.operators {
                self.operators
                    .entry(name.clone())
                    .or_default()
                    .add(op, factor);
            }
        }
    }

    pub fn record_transfer(&mut self, name: &str, ms: f64) {
        self.record(name, ms, 0., 0.);
    }

    fn roofline(&self, tokens: f64, peak: f64, slope: f64) -> Value {
        self.operators
            .iter()
            .filter(|(_, op)| op.flops > 0. && op.bytes > 0.)
            .map(|(name, op)| {
                let intensity = op.flops / op.bytes;
                let effective = op.flops / (op.ms * 1e9);
                let ceiling = peak.min(intensity * slope);
                let work = json!({
                    "intensity_flop_per_byte": intensity,
                    "effective_tflops": effective,
                    "ceiling_tflops": ceiling,
                    "roofline_utilization_pct": 100. * effective / ceiling,
                    "flops": op.flops / tokens,
                    "hbm_bytes": op.bytes / tokens,
                    "ms": op.ms / tokens,
                });
                (name.clone(), work)
            })
            .collect()
    }

    pub fn prefix(&mut self, prefix: &str) {
        self.operators = std::mem::take(&mut self.operators)
            .into_iter()
            .map(|(name, op)| (format!("{prefix} · {name}"), op))
            .collect();
    }
}

#[derive(Default)]
pub(super) struct StageResult {
    pub work: Execution,
    pub cards: Vec<Execution>, // representative critical rank of each PP stage
    pub weights_mib: f64,
    pub kv_mib: f64,
}

impl StageResult {
    pub fn latency_ms(&self) -> f64 {
        self.work.total.ms
    }

    pub fn record_capacity(&mut self, weights: f64, kv: f64) {
        if weights + kv > self.weights_mib + self.kv_mib {
            (self.weights_mib, self.kv_mib) = (weights, kv);
        }
    }

    pub fn add_sample(&mut self, sample: &Self, rounds: f64) {
        self.record_capacity(sample.weights_mib, sample.kv_mib);
        self.work.add(&sample.work, rounds);
        self.cards
            .resize_with(sample.cards.len(), Execution::default);
        for (total, card) in self.cards.iter_mut().zip(&sample.cards) {
            total.add(card, rounds);
        }
    }

    pub fn capacity_error(&self, system: &Npu, stage: &str) -> Option<String> {
        system.off_chip_mem_size.filter(|limit| self.weights_mib + self.kv_mib > *limit)
            .map(|limit| format!("{stage} 显存不足 · All params would not fit: weights {:.2} MiB + KV {:.2} MiB > {limit} MiB", self.weights_mib, self.kv_mib))
    }

    pub fn report(&self, system: &Npu, tokens: u64, feasible: bool) -> Result<Value> {
        let precision = tensor_precision_with_compute(&system.bits, system.w4a8c8_compute_dtype)?;
        let peak_tflops = precision.peak_tflops(system.flops);
        let slope = system.offchip_mem_bw * GIB / 1e12;
        let mut result = json!({
            "roofline_slope_tflops_per_flop_per_byte":slope,
            "ridge_flop_per_byte":peak_tflops / slope,
            "weights_gib":self.weights_mib / 1024., "kv_gib":self.kv_mib / 1024.,
            "hbm_gib":(self.weights_mib + self.kv_mib) / 1024.,
            "capacity_gib":system.off_chip_mem_size.map(|mib| mib / 1024.),
            "peak_bandwidth_gib_s":system.offchip_mem_bw,
            "peak_compute_tflops":peak_tflops,
        });
        if feasible {
            let mut bandwidth = 0_f64;
            let mut tflops = 0_f64;
            for card in self.cards.iter().map(|c| &c.total).filter(|c| c.ms > 0.) {
                bandwidth = bandwidth.max(1000. * card.bytes / (GIB * card.ms));
                tflops = tflops.max(card.flops / (1e9 * card.ms));
            }
            result["hbm_bandwidth_gib_s"] = json!(bandwidth);
            result["compute_tflops"] = json!(tflops);
            result["compute_utilization_pct"] = json!(100. * tflops / peak_tflops);
            let tokens = tokens as f64;
            result["operators_ms"] = self
                .work
                .operators
                .iter()
                .map(|(name, op)| (name.clone(), json!(op.ms / tokens)))
                .collect();
            result["roofline_by_pp"] = Value::Array(
                self.cards
                    .iter()
                    .map(|c| c.roofline(tokens, peak_tflops, slope))
                    .collect(),
            );
        }
        Ok(result)
    }
}
