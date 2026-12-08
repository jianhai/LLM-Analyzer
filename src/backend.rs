//! Compatibility entry points for optional characterization backends.
use crate::{Result, adapters::compute as adapter, config::Npu, graph::Layer};
pub use adapter::sdk;
use serde_json::Value;
pub fn configure(s: &mut Npu) -> Result<()> {
    if s.compute_engine.eq_ignore_ascii_case("profiled-ops") {
        let mut device = s.clone().into();
        adapter::configure(&mut device)?;
        *s = device.into();
    }
    Ok(())
}
pub fn compute(s: &Npu, l: &Layer, b: u64, ideal: f64, dimension: &Value) -> Result<f64> {
    adapter::compute(&s.clone().into(), l, b, ideal, dimension)
}
pub fn communication(s: &Npu, l: &Layer, b: u64, element: f64) -> Result<f64> {
    adapter::communication(&s.clone().into(), l, b, element)
}
