//! Operator execution times in seconds. The caller owns external resources.
use crate::{Result, analysis::collective_seconds, config::Npu, graph::Layer};
use serde_json::Value;

pub trait Timing {
    fn validate(&self, system: &Npu) -> Result<()> {
        system.validate()
    }

    /// Some measured compute times already include memory access.
    fn includes_memory_time(&self, _system: &Npu) -> bool {
        false
    }

    fn compute(
        &self,
        _system: &Npu,
        _layer: &Layer,
        _batch: u64,
        ideal_seconds: f64,
        _dimensions: &Value,
    ) -> Result<f64> {
        Ok(ideal_seconds)
    }

    fn communication(
        &self,
        system: &Npu,
        layer: &Layer,
        batch: u64,
        element_bytes: f64,
    ) -> Result<f64> {
        let nodes = *layer.dims.last().ok_or("Missing node count")?;
        let bytes = batch as f64 * layer.dims[0] as f64 * layer.dims[1] as f64 * element_bytes;
        self.transfer(system, layer.residency, bytes, nodes)
    }

    /// Transfers introduced by parallel placement can have non-tensor payloads.
    fn transfer(&self, system: &Npu, op: u64, bytes: f64, nodes: u64) -> Result<f64> {
        collective_seconds(op, bytes, nodes, system)
    }
}

pub struct Analytical;
impl Timing for Analytical {}
