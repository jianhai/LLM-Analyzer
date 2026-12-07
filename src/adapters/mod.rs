//! Process, filesystem and SDK adapters behind the core timing interface.
pub(crate) mod astra;
pub(crate) mod compute;

use genz_core::{Result, config::Npu, graph::Layer, timing::Timing};
use serde_json::Value;
pub struct Backends;

impl Timing for Backends {
    fn validate(&self, s: &Npu) -> Result<()> {
        if !["genz", "scale-sim", "profiled-ops", "real-hw"]
            .contains(&s.compute_engine.to_ascii_lowercase().as_str())
        {
            return Err(format!("Unknown compute engine {}", s.compute_engine));
        }
        if !["GenZ", "ASTRA-SIM", "profiled-ops"].contains(&s.collective_strategy.as_str()) {
            return Err(format!(
                "Unknown collective strategy {}",
                s.collective_strategy
            ));
        }
        s.validate()
    }

    fn includes_memory_time(&self, s: &Npu) -> bool {
        s.compute_engine == "profiled-ops"
    }

    fn compute(&self, s: &Npu, l: &Layer, b: u64, ideal: f64, dimension: &Value) -> Result<f64> {
        compute::compute(s, l, b, ideal, dimension)
    }

    fn communication(&self, s: &Npu, l: &Layer, b: u64, element: f64) -> Result<f64> {
        compute::communication(s, l, b, element)
    }
}
