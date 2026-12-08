use crate::{Result, adapters::astra, config::Npu};
pub use astra::{run_astra, run_workload};
pub use genz_core::network::{Division, divide, hierarchy, merge, select};
use serde_json::Value;
pub fn default_network(s: &Npu) -> Value {
    astra::default_network(&s.clone().into())
}
pub fn astra_seconds(s: &Npu, op: u64, bytes: f64, nodes: u64) -> Result<f64> {
    astra::astra_seconds(&s.clone().into(), op, bytes, nodes)
}
