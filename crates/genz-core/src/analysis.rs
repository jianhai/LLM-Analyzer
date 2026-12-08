//! Operator shapes, roofline evaluation and repeat-aware reports.
use crate::{
    Result,
    config::{Npu, precision, tensor_precision_with_compute},
    graph::Layer,
    timing::Timing,
};
use serde_json::{Value, json};
use std::collections::BTreeSet;

pub const OPS: &str = "Num ops (MFLOP)";
pub const LATENCY: &str = "Latency (msec)";
pub const WEIGHT: &str = "Input_w (MB)";
pub const DATA: &str = "Total Data (MB)";
const MIB: f64 = 1048576.;
pub const GIB: f64 = 1073741824.;
pub type Table = Vec<Value>;

pub fn kind_name(kind: u64) -> Result<&'static str> {
    Ok(match kind {
        0 => "FC",
        1 => "CONV2D",
        2 => "DWCONV",
        3 => "GEMM",
        4 | 9 => "Logit",
        5 | 10 => "Attend",
        6 => "Sync",
        11 => "CONV1D",
        12 => "Einsum",
        13 => "Repeat",
        14 => "EndRepeat",
        _ => return Err(format!("Unsupported CSV operator {kind}")),
    })
}
fn product(dims: &[u64]) -> f64 {
    dims.iter().map(|x| *x as f64).product()
}

struct Shape {
    tensors: [Vec<u64>; 3],
    dimension: Value,
    macs: f64,
}
fn shape(l: &Layer, b: u64) -> Result<Shape> {
    let dims = l.dims.as_slice();
    let (tensors, macs) = match (l.kind, dims) {
        (0, [o, i, ..]) => (
            [vec![b, *i], vec![*o, *i], vec![b, *o]],
            product(&[b, *o, *i]),
        ),
        (1 | 2, [k, c, y, x, r, s, ..]) => {
            let a = vec![b, *c, *y, *x];
            if l.kind == 1 {
                (
                    [a, vec![*k, *c, *r, *s], vec![b, *k, *y, *x]],
                    product(&[b, *k, *c, *y, *x, *r, *s]),
                )
            } else {
                (
                    [a.clone(), vec![*c, *r, *s], a],
                    product(&[b, *c, *y, *x, *r, *s]),
                )
            }
        }
        (3, [m, n, k, ..]) => (
            [vec![b, *n, *k], vec![*m, *k], vec![b, *n, *m]],
            product(&[b, *m, *n, *k]),
        ),
        (4 | 5 | 9 | 10, [h, m, n, d, kv, ..]) => {
            if *kv == 0 || h % kv != 0 {
                return Err(format!(
                    "attention heads {h} must be divisible by KV heads {kv}"
                ));
            }
            let query = vec![b, *h, *m, *d];
            let key = vec![b, *kv, *n, *d];
            let logits = vec![b, *h, *m, *n];
            (
                if matches!(l.kind, 4 | 9) {
                    [query, key, logits]
                } else {
                    [logits, key, query]
                },
                product(&[b, *h, *m, *n, *d]),
            )
        }
        (11, [o, i, n, c, ..]) => (
            [vec![b, *n, *i], vec![*o, 1, *c], vec![b, *n, *o]],
            product(&[b, *o, *n, *c]),
        ),
        (6 | 13 | 14, _) => {
            let dimension = match dims {
                [m, n, .., nodes] if l.kind == 6 => {
                    if *nodes != 1 || l.residency == 5 {
                        json!([b, m, n])
                    } else {
                        Value::Null
                    }
                }
                [count, ..] if l.kind != 6 => json!(count),
                _ => return Err(format!("Invalid dimensions of {}", l.name)),
            };
            return Ok(Shape {
                dimension,
                tensors: [vec![0], vec![0], vec![0]],
                macs: 0.,
            });
        }
        (12, _) => {
            let (eq, vars) = l.einsum.as_ref().ok_or("Missing einsum equation")?;
            let (inputs, out) = eq
                .split_once("->")
                .ok_or("Expected explicit einsum output")?;
            let mut items = inputs.split(',');
            let get = |c: char| -> Result<u64> {
                let value = vars
                    .get(&c)
                    .ok_or_else(|| format!("Missing einsum dimension {c}"))?;
                if value == "b" {
                    Ok(b)
                } else {
                    value
                        .as_u64()
                        .or_else(|| value.as_f64().filter(|x| *x >= 0.).map(|x| x as u64))
                        .ok_or_else(|| format!("Invalid einsum dimension {c}"))
                }
            };
            let dims = |s: &str| s.chars().map(get).collect::<Result<Vec<_>>>();
            let tensors = [
                dims(items.next().ok_or("Missing input A")?)?,
                dims(items.next().ok_or("Missing input B")?)?,
                dims(out)?,
            ];
            let labels: BTreeSet<char> = inputs.chars().filter(|c| *c != ',').collect();
            let macs = product(&labels.into_iter().map(get).collect::<Result<Vec<_>>>()?);
            (tensors, macs)
        }
        _ => return Err(format!("Invalid dimensions {:?} for {}", l.dims, l.name)),
    };
    let dimension = if l.kind == 3 {
        json!([tensors])
    } else {
        json!(tensors)
    };
    Ok(Shape {
        tensors,
        dimension,
        macs,
    })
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

#[inline]
pub fn collective_on_link(op: u64, bytes: f64, nodes: u64, link: f64, bw: f64) -> Result<f64> {
    if bytes == 0. || nodes == 1 && op != 5 {
        return Ok(0.);
    }
    if nodes == 0 {
        return Err("collective nodes must be positive".into());
    }
    let step = (nodes - 1) as f64 * (link + bytes / nodes as f64 / bw);
    Ok(match op {
        1 => 5e-6 + 2. * step,
        2 | 3 => 5e-6 + step,
        5 => link + bytes / bw,
        _ => return Err(format!("Unknown analytical collective {op}")),
    })
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Options {
    pub batch: u64,
    pub beam: u64,
    pub merge: bool,
    pub on_chip: bool,
    pub profile: bool,
}
pub fn analyze(layers: &[Layer], s: &Npu, opt: Options, timing: &dyn Timing) -> Result<Table> {
    analyze_rows(layers, s, opt, false, timing)
}

pub(crate) fn analyze_with_hbm(
    layers: &[Layer],
    s: &Npu,
    opt: Options,
    timing: &dyn Timing,
) -> Result<Table> {
    analyze_rows(layers, s, opt, true, timing)
}

fn analyze_rows(
    layers: &[Layer],
    s: &Npu,
    opt: Options,
    report_hbm: bool,
    timing: &dyn Timing,
) -> Result<Table> {
    if layers.is_empty() || opt.batch == 0 || opt.beam == 0 {
        return Err("Expected nonempty graph and positive batch/beam sizes".into());
    }
    timing.validate(s)?;
    let mut stack = Vec::new();
    let mut rows = Vec::with_capacity(layers.len());
    for l in layers {
        match l.kind {
            13 => stack.push(*l.dims.first().ok_or("Repeat requires a count")?),
            14 if stack.pop().as_ref() != l.dims.first() => {
                return Err("Unmatched EndRepeat".into());
            }
            _ => {}
        }
        let b = if opt.merge && matches!(l.kind, 9 | 10) {
            opt.batch / opt.beam
        } else {
            opt.batch
        };
        let (mut row, hbm_bytes) = operator_metrics(l, b, s, opt, None, None, timing)?;
        if report_hbm {
            row["HBM bytes"] = json!(hbm_bytes);
        }
        rows.push(row);
    }
    if !stack.is_empty() {
        return Err("Unmatched Repeat".into());
    }
    Ok(rows)
}

pub fn operator_row(
    l: &Layer,
    b: u64,
    s: &Npu,
    opt: Options,
    tensor_override: Option<&[Vec<u64>; 3]>,
    pins: Option<[bool; 3]>,
    timing: &dyn Timing,
) -> Result<Value> {
    Ok(operator_metrics(l, b, s, opt, tensor_override, pins, timing)?.0)
}

fn operator_metrics(
    l: &Layer,
    b: u64,
    s: &Npu,
    opt: Options,
    tensor_override: Option<&[Vec<u64>; 3]>,
    pins: Option<[bool; 3]>,
    timing: &dyn Timing,
) -> Result<(Value, f64)> {
    let mut shape = shape(l, b)?;
    if let Some(tensors) = tensor_override {
        shape.tensors = tensors.clone();
    }
    let p = tensor_precision_with_compute(&s.bits, s.w4a8c8_compute_dtype)?;
    let bytes = p.activation_bytes;
    let elements = shape.tensors.each_ref().map(|dims| product(dims));
    let mut sizes = elements.map(|e| e * bytes);
    sizes[1] = elements[1]
        * match l.kind {
            0..=3 | 11 => p.weight_bytes,
            4 | 5 | 9 | 10 => p.kv_bytes,
            _ => bytes,
        };
    let uncompressed_total = sizes.iter().sum::<f64>();
    let kind = kind_name(l.kind)?;
    if let (Some(gear), "Logit" | "Attend") = (&s.gear_params, kind) {
        let dims = &shape.tensors[1];
        let [.., n, d] = dims.as_slice() else {
            return Err("GEAR needs two final dimensions".into());
        };
        let (n, d) = (*n as f64, *d as f64);
        if n * d > 0. {
            sizes[1] = elements[1]
                * (precision(&gear.b)?.1
                    + gear.s / 100. * bytes
                    + (n + d) * gear.r * bytes / (n * d))
        }
    }
    let total = sizes.iter().sum::<f64>();
    let macs = shape.macs;
    let ops = if opt.profile { macs } else { macs * 2. };
    let mut row = json!({"Layer Name":l.name,"Op Type":kind,"Dimension":shape.dimension});
    let intensity = if total > 0. { ops / total } else { 0. };
    let mut hbm_bytes = 0.;
    if !opt.profile {
        let ideal = macs * 2. / (p.peak_tflops(s.flops) * 1e12);
        let compute = timing.compute(s, l, b, ideal, &shape.dimension)? / s.compute_efficiency;
        let mut on = match l.residency {
            0 => [false; 3],
            1 => [true, false, false],
            2 => [false, true, false],
            3 => [false, false, true],
            4 => [true, true, false],
            5 => [true, false, true],
            6 => [false, true, true],
            7 => [true; 3],
            _ => return Err("Unknown residency".into()),
        };
        if let Some(pins) = pins {
            on = pins;
        }
        if opt.on_chip && kind == "Logit" {
            on[2] = true
        }
        if opt.on_chip && kind == "Attend" {
            on[0] = true
        }
        let memory = if compute == 0. || timing.includes_memory_time(s) {
            0.
        } else {
            hbm_bytes = sizes
                .iter()
                .zip(on)
                .filter(|(_, resident)| !resident)
                .map(|(size, _)| size)
                .sum();
            (0..3)
                .map(|i| {
                    sizes[i]
                        / (GIB
                            * if on[i] {
                                s.onchip_mem_bw
                            } else {
                                s.offchip_mem_bw
                            })
                })
                .sum::<f64>()
                / s.memory_efficiency
        };
        let comm = if l.kind == 6 {
            timing.communication(s, l, b, bytes)? / s.comm_efficiency
        } else {
            0.
        };
        let time = compute.max(memory).max(comm);
        let ratio = if memory == 0. { 0. } else { compute / memory };
        row["Bound"] = json!(if ratio == 0. {
            "Collective"
        } else if ratio > 1. {
            "Compute"
        } else {
            "Memory"
        });
        row["C/M ratio"] = json!(ratio);
        row["Op Intensity"] = json!(intensity);
        row[LATENCY] = json!(time * 1000.);
        row["Cycles"] = json!(time * s.frequency * 1e6);
        row["C Effcy"] = json!(s.compute_efficiency);
        put_sizes(&mut row, ops, sizes);
        let frac = |v: f64| if time > 0. { v / time } else { 0. };
        row["Throughput (Tflops)"] = json!(frac(ops) / 1e12);
        for (name, seconds) in [
            ("Compute", compute),
            ("Memory", memory),
            ("Communication", comm),
        ] {
            row[format!("{name} time (msec)")] = json!(seconds * 1000.);
        }
        for (name, seconds) in [
            ("Compute", compute),
            ("Memory", memory),
            ("Communication", comm),
        ] {
            row[format!("{name} cycle")] = json!(seconds * s.frequency * 1e6);
        }
        row["Compute Utilization"] = json!(frac(ideal));
        row["Memory Utilization"] = json!(frac(uncompressed_total / (s.offchip_mem_bw * GIB)));
        row["Communication Utilization"] = json!(frac(comm));
    } else {
        row["Op Intensity"] = json!(intensity);
        put_sizes(&mut row, ops, sizes)
    }
    Ok((row, hbm_bytes))
}

#[derive(serde::Serialize)]
pub struct OperatorDescription {
    pub dimension: Value,
    pub tensors: [Vec<u64>; 3],
    pub macs: f64,
    pub length: usize,
    pub gemms: Option<[u64; 4]>,
    pub communication_data: f64,
}
pub fn describe(l: &Layer, b: u64) -> Result<Value> {
    serde_json::to_value(operator_description(l, b)?).map_err(|e| e.to_string())
}
pub fn operator_description(l: &Layer, b: u64) -> Result<OperatorDescription> {
    let shape = shape(l, b)?;
    let (length, gemms) = match (l.kind, l.dims.as_slice()) {
        (0, [o, i, ..]) => (3, Some([b, *o, *i, 1])),
        (1 | 2, [k, c, y, x, r, s, ..]) => (
            7,
            Some([b * y * x, if l.kind == 1 { *k } else { 1 }, c * r * s, 1]),
        ),
        (11, [o, i, n, c, ..]) => (5, Some([b * i * n, *o, c * o, 1])),
        (3, [m, n, k, ..]) => (4, Some([*n, *m, *k, b])),
        (4 | 9, [h, m, n, d, ..]) => (6, Some([*m, *n, *d, b * h])),
        (5 | 10, [h, m, n, d, ..]) => (6, Some([*m, *d, *n, b * h])),
        (6 | 13 | 14, _) => (3, Some([0; 4])),
        _ => (0, None),
    };
    let communication_data = if l.kind == 6 && !shape.dimension.is_null() {
        product(&[b, l.dims[0], l.dims[1]])
    } else {
        0.
    };
    Ok(OperatorDescription {
        dimension: shape.dimension,
        tensors: shape.tensors,
        macs: shape.macs,
        gemms,
        length,
        communication_data,
    })
}

fn put_sizes(row: &mut Value, ops: f64, sizes: [f64; 3]) {
    row[OPS] = json!(ops / 1e6);
    for (key, v) in ["Input_a (MB)", WEIGHT, "Output (MB)"]
        .into_iter()
        .zip(sizes)
    {
        row[key] = json!(v / MIB)
    }
    row[DATA] = json!(sizes.iter().sum::<f64>() / MIB);
}
pub fn number(row: &Value, key: &str) -> Result<f64> {
    row[key]
        .as_f64()
        .ok_or_else(|| format!("Missing or non-numeric column {key}"))
}
pub(crate) fn visit(rows: &[Value], mut f: impl FnMut(&Value, f64) -> Result<()>) -> Result<()> {
    let mut stack = vec![];
    let mut mul = 1.;
    for row in rows {
        let kind = row["Op Type"].as_str().ok_or("Missing Op Type")?;
        match kind {
            "Repeat" => {
                let n = number(row, "Dimension")?;
                stack.push((n, mul));
                mul *= n
            }
            "EndRepeat" => {
                let (n, m) = stack.pop().ok_or("Unexpected EndRepeat")?;
                if n != number(row, "Dimension")? {
                    return Err("Unmatched repeat count".into());
                }
                mul = m
            }
            _ => f(row, mul)?,
        }
    }
    if !stack.is_empty() {
        return Err("Missing EndRepeat".into());
    }
    Ok(())
}
pub fn summary(rows: &[Value], profile: bool) -> Result<Value> {
    let (mut ops, mut data, mut weights, mut unused, mut kv, mut peak) = (0., 0., 0., 0., 0., 0f64);
    let (mut has_kv, mut has_linear, mut has_unused, mut has_attn, mut has_comm) =
        (false, false, false, false, false);
    let (mut latency, mut cycles, mut attn, mut linear, mut comm) = (0., 0., 0., 0., 0.);
    visit(rows, |row, m| {
        let kind = row["Op Type"].as_str().unwrap();
        let count = number(row, OPS)?;
        let w = number(row, WEIGHT)? * m;
        ops += count * m;
        let size =
            number(row, "Input_a (MB)")? + number(row, WEIGHT)? + number(row, "Output (MB)")?;
        data += size * m;
        peak = peak.max(size);
        match kind {
            "Logit" | "Attend" | "CONV1D" => {
                has_kv = true;
                kv += w
            }
            "Einsum" if row["Layer Name"] == "x calc" => {
                has_kv = true;
                kv += w / row["Dimension"][0][0]
                    .as_f64()
                    .ok_or("Invalid x calc shape")?
            }
            "GEMM" => {
                has_linear = true;
                weights += w;
                if count == 0. {
                    has_unused = true;
                    unused += w
                }
            }
            _ => {}
        }
        if !profile {
            let t = number(row, LATENCY)? * m;
            latency += t;
            cycles += number(row, "Cycles")? * m;
            match kind {
                "Logit" | "Attend" => {
                    has_attn = true;
                    attn += t
                }
                "GEMM" => linear += t,
                "Sync" => {
                    has_comm = true;
                    comm += t
                }
                _ => {}
            }
        }
        Ok(())
    })?;
    let mut s = json!({"MACs (MFLOP)":ops,"Total Data (MB)":data,"Total Weights (MB)":weights,
        "Unused Weights (MB)":unused,"KV Cache (MB)":kv,"On-chip Memory Footprint (MB)":peak});
    if !profile {
        for (name, val) in [
            (LATENCY, latency),
            ("Cycles", cycles),
            ("Attn Latency (msec)", attn),
            ("Linear Latency (msec)", linear),
            ("Comm Latency (msec)", comm),
        ] {
            s[name] = json!(val);
        }
    }
    // Pandas keeps the initial integer zero in categories with no matching rows.
    for (key, present) in [
        ("Total Weights (MB)", has_linear),
        ("Unused Weights (MB)", has_unused),
        ("KV Cache (MB)", has_kv),
        ("Attn Latency (msec)", has_attn),
        ("Linear Latency (msec)", has_linear),
        ("Comm Latency (msec)", has_comm),
    ] {
        if !present && s.get(key).is_some() {
            s[key] = json!(0)
        }
    }
    Ok(s)
}
pub fn simplify(rows: &[Value]) -> Result<Table> {
    let mut result = vec![];
    visit(rows, |r, m| {
        let mut row = r.clone();
        for k in [
            LATENCY,
            "Compute time (msec)",
            "Memory time (msec)",
            "Communication time (msec)",
            "Cycles",
            "Compute cycle",
            "Memory cycle",
            "Communication cycle",
            OPS,
            "Input_a (MB)",
            WEIGHT,
            "Output (MB)",
            DATA,
        ] {
            if let Some(value) = row[k].as_f64() {
                row[k] = json!(value * m)
            }
        }
        result.push(row);
        Ok(())
    })?;
    Ok(result)
}
pub fn breakdown(rows: &[Value]) -> Result<Value> {
    let keys = [
        "Embedding",
        "MHA",
        "FFN",
        "Collective",
        "LA_layers",
        "QKVO_layers",
        "FFN_layers",
        "Softmax",
        "AR_time",
        "A2A_time",
        "Send_Recv_time",
        "Mamba_time",
    ];
    let mut values = [0.; 12];
    visit(rows, |r, m| {
        let name = r["Layer Name"].as_str().ok_or("Missing Layer Name")?;
        let indices: &[usize] = match name {
            "embeddings" | "classifier" => &[0],
            "QKV" | "Out Proj" => &[1, 5],
            "Logit" | "Attend" | "Logit Pre" | "Logit Suf" | "Attend Pre" | "Attend Suf"
            | "Logit Dec" | "Attend Dec" => &[1, 4],
            "Gate" | "up+gate" | "down" | "shared up+gate" | "shared down" => &[2, 6],
            "Message Pass" => &[3, 10],
            "MHA AR" | "Mamba AR" => &[1, 3, 8],
            "Gate AR" | "FFN AR" => &[2, 3, 8],
            "Dispatch A2A" | "Collect A2A" => &[3, 9, 2],
            "Emb_AR" | "classifier_AG" => &[8, 0, 3],
            "Inproj" | "Conv" | "BC proj" | "xt proj" | "deltaA" | "deltaB" | "deltaBu"
            | "x calc" | "y calc" | "D addition" | "out mult z" | "Out proj" => &[11],
            _ => return Err(format!("Unknown layer {name} in runtime breakdown")),
        };
        let t = number(r, LATENCY)? * m;
        for i in indices {
            values[*i] += t
        }
        Ok(())
    })?;
    Ok(keys.into_iter().zip(values.map(|x| json!(x))).collect())
}
pub fn energy(rows: &[Value], power: f64, shares: [f64; 4]) -> Result<f64> {
    let mut sum = 0.;
    visit(rows, |r, m| {
        sum += number(r, LATENCY)?
            * m
            * power
            * (shares[0]
                + shares[1] * number(r, "Compute Utilization")?
                + shares[2] * number(r, "Memory Utilization")?
                + shares[3] * number(r, "Communication Utilization")?);
        Ok(())
    })?;
    Ok(sum / 3.6e9)
}

#[cfg(test)]
mod hbm_tests {
    use super::*;

    #[test]
    fn hbm_counts_only_transferred_tensors_with_their_own_precision() {
        let s = Npu {
            bits: "w4a8c8".into(),
            ..Default::default()
        };
        let layers = [
            Layer::gemm("all tensors off chip", 4, 3, 8, 0),
            Layer::gemm("weights off chip", 4, 3, 8, 5),
            Layer::gemm("inactive", 4, 0, 8, 5),
            Layer::sync("AR", 3, 8, 2, 1),
        ];
        let rows = analyze_with_hbm(
            &layers,
            &s,
            Options {
                batch: 2,
                beam: 1,
                ..Default::default()
            },
            &crate::timing::Analytical,
        )
        .unwrap();
        let traffic: Vec<_> = rows
            .iter()
            .map(|row| row["HBM bytes"].as_f64().unwrap())
            .collect();
        assert_eq!(traffic, [48. + 16. + 24., 16., 0., 0.]);
    }
}
