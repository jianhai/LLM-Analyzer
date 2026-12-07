use crate::{
    Result,
    analysis::{self as a, LATENCY, Options},
    config::{Model, Npu, Request},
    graph::{generate, generate_with_stage_ends},
};
use serde_json::{Value, json};
use std::collections::BTreeSet;

fn footprint(summary: &Value) -> Result<f64> {
    Ok(a::number(summary, "Total Weights (MB)")? + a::number(summary, "KV Cache (MB)")?)
}
fn capacity(s: &mut Npu, required: f64, allow: bool, profiling: bool) -> Result<bool> {
    if required <= s.off_chip_mem_size.unwrap_or(f64::INFINITY) {
        return Ok(false);
    }
    if allow {
        s.offload(required);
        return Ok(true);
    }
    if profiling {
        return Ok(false);
    }
    Err(format!(
        "All params would not fit on chip: required {required} MB, capacity {:?} MB",
        s.off_chip_mem_size
    ))
}
fn options(batch: u64, beam: u64, profile: bool) -> Options {
    Options {
        batch: batch * beam,
        merge: beam > 1,
        beam,
        on_chip: true,
        profile,
    }
}
fn micro_batch(r: &Request) -> u64 {
    (r.batch_size / r.pipeline_parallel).max(1)
}
fn result_with_system(
    r: &Request,
    s: &Npu,
    required_mb: f64,
    offload: bool,
    mut out: Value,
) -> Value {
    if r.return_system_state {
        out["system_state"] = json!({"offchip_mem_bw":s.offchip_mem_bw,"capacity_mb":s.off_chip_mem_size,"required_mb":required_mb,"offloaded":offload})
    }
    out
}
pub fn model(r: &Request) -> Result<Value> {
    r.validate()?;
    let batch = if r.stage == "chunked" {
        1
    } else {
        micro_batch(r)
    };
    model_at_batch(r, batch)
}

pub(crate) fn model_at_batch(r: &Request, batch: u64) -> Result<Value> {
    let (layers, stage_ends) = generate_with_stage_ends(r, "full")?;
    let mut s = r.system()?;
    crate::backend::configure(&mut s)?;
    let beam = if r.stage == "decode" { r.beam_size } else { 1 };
    let mut opt = options(batch, beam, r.model_profiling);
    // Weight and KV bytes do not depend on execution time, so a timing run can
    // reuse its table unless offload changes the memory bandwidth.
    opt.profile = r.model_profiling
        || r.model_offload
        || s.compute_engine != "GenZ"
        || s.collective_strategy != "GenZ";
    let mut rows = a::analyze(&layers, &s, opt)?;
    let mut summary = a::summary(&rows, opt.profile)?;
    let mut weights = a::number(&summary, "Total Weights (MB)")? / r.pipeline_parallel as f64;
    let mut kv = a::number(&summary, "KV Cache (MB)")? / r.pipeline_parallel as f64;
    if !stage_ends.is_empty() {
        let mut start = 0;
        (weights, kv) = (0., 0.);
        for end in stage_ends.into_iter().chain([rows.len()]) {
            let stage = a::summary(&rows[start..end], true)?;
            let w = a::number(&stage, "Total Weights (MB)")?;
            let k = a::number(&stage, "KV Cache (MB)")?;
            if w + k > weights + kv {
                (weights, kv) = (w, k);
            }
            start = end;
        }
    }
    let required = weights + kv;
    let offload = capacity(&mut s, required, r.model_offload, r.model_profiling).map_err(|e| {
        format!(
            "{e} (weights {weights:.2} MiB + KV {kv:.2} MiB, {})",
            r.bits
        )
    })?;
    if opt.profile && !r.model_profiling {
        opt.profile = false;
        rows = a::analyze(&layers, &s, opt)?;
        summary = a::summary(&rows, false)?
    }
    let result = if r.model_profiling {
        json!({"model_df":rows,"summary_table":[summary]})
    } else {
        let t = a::number(&summary, LATENCY)?;
        let count = if r.stage == "chunked" {
            r.prefill_kv_sizes.iter().map(|x| x[1]).sum::<u64>() + r.decode_kv_sizes.len() as u64
        } else {
            r.batch_size
        };
        json!({"Latency":t,"Throughput":1000.*count as f64/t,"Runtime_breakdown":a::breakdown(&rows)?,"is_offload":offload,"model_df":rows,"summary_table":[summary]})
    };
    let mut out = result_with_system(r, &s, required, offload, result);
    if r.return_system_state {
        out["system_state"]["weights_mb"] = json!(weights);
        out["system_state"]["kv_mb"] = json!(kv);
    }
    Ok(out)
}

pub fn expected_tokens(n: u64, x: f64) -> Result<f64> {
    if n == 0 || !(0.0..=1.0).contains(&x) {
        return Err("Expected positive proposal count and acceptance probability in [0,1]".into());
    }
    let mut p = 1.;
    let mut expected = 1.;
    for i in 1..n {
        p *= x;
        expected += i as f64 * p * (1. - x)
    }
    Ok((expected + n as f64 * p * x).min(n as f64))
}

pub fn speculative(
    r: &Request,
    draft_model: &Value,
    proposal: u64,
    acceptance: f64,
    draft_cfg: &Value,
) -> Result<Value> {
    r.validate()?;
    let decode = r.stage == "decode";
    if decode && proposal < 2 {
        return Err("spec decode requires at least two proposals".into());
    }
    let mut s = r.system()?;
    crate::backend::configure(&mut s)?;
    let ub = micro_batch(r);
    let full_layers = generate(r, "full")?;
    let mut draft = r.clone();
    draft.model = draft_model.clone();
    let dtp = draft_cfg["tp"].as_u64().unwrap_or(r.tensor_parallel);
    let dpp = draft_cfg["pp"].as_u64().unwrap_or(r.pipeline_parallel);
    let dub = draft_cfg["ub"].as_u64().unwrap_or(ub);
    if decode {
        draft.tensor_parallel = dtp
    }
    let mut draft_layers = generate(&draft, "full")?;
    let mut full_rows = a::analyze(&full_layers, &s, options(ub, 1, true))?;
    let mut draft_rows = a::analyze(
        &draft_layers,
        &s,
        options(if decode { ub.min(dub) } else { ub }, 1, true),
    )?;
    let full_profile = a::summary(&full_rows, true)?;
    let draft_profile = a::summary(&draft_rows, true)?;
    let full_mem = footprint(&full_profile)?;
    let draft_mem = footprint(&draft_profile)?;
    let separate = decode && !draft_cfg["system"].is_null();
    let required = if separate {
        full_mem
    } else {
        full_mem + draft_mem
    };
    let mut draft_system = if separate {
        let mut ds = Npu::resolve(&draft_cfg["system"])?;
        crate::backend::configure(&mut ds)?;
        capacity(&mut ds, draft_mem / dpp as f64, false, false)?;
        Some(ds)
    } else {
        None
    };
    let mut offload = false;
    if required > s.off_chip_mem_size.unwrap_or(f64::INFINITY) * r.pipeline_parallel as f64 {
        offload = capacity(&mut s, required, r.model_offload, r.model_profiling)?
    }
    if r.model_profiling {
        full_rows.append(&mut draft_rows);
        return Ok(result_with_system(
            r,
            &s,
            required / r.pipeline_parallel as f64,
            offload,
            json!({"model_df":full_rows,"summary_table":[full_profile,draft_profile]}),
        ));
    }
    let timed_full = if decode {
        let mut verify = r.clone();
        verify.stage = "chunked".into();
        verify.prefill_kv_sizes = vec![[r.input_tokens + r.output_tokens, proposal]];
        verify.decode_kv_sizes.clear();
        generate(&verify, "full")?
    } else {
        full_layers
    };
    if decode {
        draft.pipeline_parallel = dpp;
        draft.expert_parallel = 1;
        draft_layers = generate(&draft, "full")?
    }
    full_rows = a::analyze(&timed_full, &s, options(ub, 1, false))?;
    let draft_npu = draft_system.as_mut().unwrap_or(&mut s);
    draft_npu.apply_model_compute_dtype(&draft.model)?;
    draft_rows = a::analyze(
        &draft_layers,
        draft_npu,
        options(if decode { dub } else { ub }, 1, false),
    )?;
    let full_summary = a::summary(&full_rows, false)?;
    let mut summary = a::summary(&draft_rows, false)?;
    let single = a::number(&full_summary, LATENCY)?
        + a::number(&summary, LATENCY)? * if decode { proposal as f64 } else { 1. };
    let pipeline = single + (r.batch_size / ub - 1) as f64 * (single / r.pipeline_parallel as f64);
    let tokens = if decode {
        expected_tokens(proposal, acceptance)?
    } else {
        1.
    };
    let rows = if decode {
        for (key, value) in full_summary.as_object().unwrap() {
            if !(summary[key].is_i64() && value.is_i64()) {
                summary[key] = json!(a::number(&summary, key)? + value.as_f64().unwrap());
            }
        }
        full_rows
    } else {
        draft_rows
    };
    let mut out = json!({"Latency":if decode{pipeline}else{single},"Throughput":1000.*r.batch_size as f64*tokens/pipeline,
        "Runtime_breakdown":a::breakdown(&rows)?,"is_offload":offload,"model_df":rows,"summary_table":[summary]});
    if decode {
        out["tokens_generated"] = json!(tokens)
    }
    Ok(result_with_system(
        r,
        &s,
        required / r.pipeline_parallel as f64,
        offload,
        out,
    ))
}

pub fn factors(n: u64) -> Vec<u64> {
    let mut result = vec![];
    for i in 1..=n.isqrt() {
        if n.is_multiple_of(i) {
            result.extend([i, n / i])
        }
    }
    result
}
pub fn combinations(m: &Model, nodes: u64) -> Result<BTreeSet<(u64, u64)>> {
    parallelism_candidates(m.num_attention_heads, m.num_decoder_layers, nodes)
}
pub fn parallelism_candidates(heads: u64, layers: u64, nodes: u64) -> Result<BTreeSet<(u64, u64)>> {
    if nodes == 0 {
        return Err("total_nodes must be positive".into());
    }
    if nodes == 1 {
        return Ok([(1, 1)].into());
    }
    let mut pairs = BTreeSet::new();
    let pp_factors = factors(layers);
    for tp in factors(heads) {
        for &pp in &pp_factors {
            if (nodes / 2..nodes).contains(&(tp * pp)) {
                pairs.insert((tp, pp));
            }
        }
    }
    Ok(pairs)
}
pub fn search(r: &Request, nodes: u64, batches: &[u64], pareto: bool) -> Result<Vec<Value>> {
    let pairs: Vec<_> = combinations(&Model::resolve(&r.model)?, nodes)?
        .into_iter()
        .collect();
    search_ordered(r, &pairs, batches, pareto, false)
}
pub fn search_ordered(
    r: &Request,
    pairs: &[(u64, u64)],
    batches: &[u64],
    pareto: bool,
    indexed: bool,
) -> Result<Vec<Value>> {
    let mut points = vec![];
    for &batch in batches {
        for &(tp, pp) in pairs {
            if pp == 0 || tp == 0 {
                return Err("parallelism must be positive".into());
            }
            if pp <= batch {
                let mut req = r.clone();
                req.batch_size = batch / pp;
                req.tensor_parallel = tp;
                req.pipeline_parallel = pp;
                req.model_profiling = false;
                let out = model(&req)?;
                let mut row = json!({});
                if pareto {
                    row["batch"] = json!(batch)
                }
                row["micro batch"] = json!(req.batch_size);
                row["TP"] = json!(tp);
                row["PP"] = json!(pp);
                row["Latency(ms)"] = out["Latency"].clone();
                row["Tokens/s"] = out["Throughput"].clone();
                if indexed {
                    row["_index"] = json!(points.len())
                }
                points.push(row);
            }
        }
    }
    if !pareto {
        points.sort_by(|a, b| {
            b["Tokens/s"]
                .as_f64()
                .unwrap()
                .total_cmp(&a["Tokens/s"].as_f64().unwrap())
        });
        points.truncate(1);
        return Ok(points);
    }
    let mut kept = vec![];
    for (i, p) in points.iter().enumerate() {
        let (lat, rate) = (a::number(p, "Latency(ms)")?, a::number(p, "Tokens/s")?);
        if !points.iter().enumerate().any(|(j, q)| {
            let t = q["Latency(ms)"].as_f64().unwrap();
            let r = q["Tokens/s"].as_f64().unwrap();
            t <= lat && r >= rate && (t < lat || r > rate || j < i)
        }) {
            kept.push(p.clone())
        }
    }
    Ok(kept)
}
pub fn minimum(r: &Request) -> Result<u64> {
    let mut base = r.clone();
    base.tensor_parallel = 1;
    base.pipeline_parallel = 1;
    base.model_profiling = true;
    let out = model(&base)?;
    let required = footprint(&out["summary_table"][0])?;
    let capacity = r.system()?.off_chip_mem_size.unwrap_or(f64::INFINITY);
    if capacity <= 0. {
        return Err("Memory capacity must be positive".into());
    }
    let mut n = (required / capacity).ceil().max(1.) as u64;
    n = n.checked_next_power_of_two().ok_or("node count overflow")?;
    loop {
        match search(r, n, &[r.batch_size], false) {
            Ok(_) => return Ok(n),
            Err(e) if e.starts_with("All params would not fit") => {
                n = n.checked_mul(2).ok_or("node count overflow")?
            }
            Err(e) => return Err(e),
        }
    }
}
