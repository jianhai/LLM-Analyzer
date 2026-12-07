//! Public analysis interface with application backend selection.
use crate::{Result, adapters::Backends, config::Npu, graph::Layer};
pub(crate) use genz_core::analysis::number;
pub use genz_core::analysis::{
    DATA, GIB, LATENCY, OPS, OperatorDescription, Options, Table, WEIGHT, breakdown,
    collective_on_link, describe, energy, kind_name, operator_description, simplify, summary,
};
use serde_json::Value;

pub fn analyze(layers: &[Layer], s: &Npu, opt: Options) -> Result<Table> {
    genz_core::analysis::analyze(layers, &s.clone().into(), opt, &Backends)
}

pub fn operator_row(
    l: &Layer,
    b: u64,
    s: &Npu,
    opt: Options,
    tensors: Option<&[Vec<u64>; 3]>,
    pins: Option<[bool; 3]>,
) -> Result<Value> {
    genz_core::analysis::operator_row(l, b, &s.clone().into(), opt, tensors, pins, &Backends)
}

pub fn collective_seconds(op: u64, bytes: f64, nodes: u64, s: &Npu) -> Result<f64> {
    collective_on_link(
        op,
        bytes,
        nodes,
        s.interchip_link_latency * 1e-6,
        s.interchip_link_bw * GIB,
    )
}
