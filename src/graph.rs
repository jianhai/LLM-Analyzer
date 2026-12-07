//! GenZ model CSV intermediate representation and graph construction.
use crate::{
    Result,
    config::{DecodeContext, Model, Request},
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    io::{Read, Write},
};

#[derive(Clone, Debug)]
pub struct Layer {
    pub name: String,
    pub dims: Vec<u64>,
    pub residency: u64,
    pub kind: u64,
    pub einsum: Option<(String, BTreeMap<char, Value>)>,
}
impl Layer {
    pub fn new(name: &str, dims: [u64; 5], residency: u64, kind: u64) -> Self {
        Self {
            name: name.into(),
            dims: dims.into(),
            residency,
            kind,
            einsum: None,
        }
    }
    pub(crate) fn gemm(name: &str, m: u64, n: u64, k: u64, res: u64) -> Self {
        Self::new(name, [m, n, k, 1, 1], res, 3)
    }
    pub(crate) fn sync(name: &str, length: u64, width: u64, nodes: u64, collective: u64) -> Self {
        Self::new(name, [length, width, 1, 1, nodes], collective, 6)
    }
    fn repeat(count: u64, end: bool) -> Self {
        Self::new(
            if end { "End Repeat" } else { "Repeat" },
            [count, 1, 1, 1, 1],
            1,
            if end { 14 } else { 13 },
        )
    }
}

pub fn write_csv(layers: &[Layer], writer: impl Write) -> Result<()> {
    let mut w = csv::WriterBuilder::new().flexible(true).from_writer(writer);
    w.write_record(["Name", "M", "N", "D", "H", "Z", "Z", "T"])
        .map_err(|e| e.to_string())?;
    for l in layers {
        let mut fields = vec![l.name.clone()];
        if let Some((eq, vars)) = &l.einsum {
            fields.push(eq.clone());
            fields.push(serde_json::to_string(vars).unwrap());
            fields.extend(["1", "1", "1"].map(str::to_owned));
        } else {
            fields.extend(l.dims.iter().map(u64::to_string))
        }
        fields.push(l.residency.to_string());
        fields.push(l.kind.to_string());
        w.write_record(fields).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}
pub fn read_csv(reader: impl Read) -> Result<Vec<Layer>> {
    let mut r = csv::ReaderBuilder::new().flexible(true).from_reader(reader);
    let mut layers = vec![];
    for rec in r.records() {
        let rec = rec.map_err(|e| e.to_string())?;
        let n = rec.len();
        if n < 5 {
            return Err("model row needs name, dimensions, residency, type".into());
        }
        let integer = |s: &str| {
            s.parse::<u64>()
                .or_else(|_| {
                    s.parse::<f64>()
                        .ok()
                        .filter(|x| x.is_finite() && *x >= 0. && *x < u64::MAX as f64)
                        .map(|x| x as u64)
                        .ok_or(())
                })
                .map_err(|_| format!("Invalid dimension {s}"))
        };
        let kind = integer(&rec[n - 1])?;
        let mut l = Layer {
            name: rec[0].into(),
            kind,
            residency: integer(&rec[n - 2])?,
            dims: vec![],
            einsum: None,
        };
        if kind == 12 {
            // Python CSV files serialize this mapping with single-quoted ASCII subscripts.
            let vars = serde_json::from_str(&rec[2].replace('\'', "\""))
                .map_err(|e| format!("Invalid einsum dimensions: {e}"))?;
            l.einsum = Some((rec[1].into(), vars));
        } else {
            l.dims = rec
                .iter()
                .skip(1)
                .take(n - 3)
                .map(integer)
                .collect::<Result<_>>()?
        }
        layers.push(l)
    }
    Ok(layers)
}

/// An embedding row can be consumed directly by language bindings or stored in a graph.
pub struct EmbeddingRow {
    pub name: &'static str,
    pub dims: [u64; 5],
    pub residency: u64,
    pub kind: u64,
}
pub fn embedding_rows(
    hidden: u64,
    vocab_size: u64,
    tp: u64,
    sp: u64,
    tokens: u64,
    output: bool,
) -> impl Iterator<Item = EmbeddingRow> {
    let length = if tokens == 0 { 0 } else { (tokens / sp).max(1) };
    let vocab = vocab_size / tp;
    let (name, m, k) = if output {
        ("classifier", vocab, hidden)
    } else {
        ("embeddings", hidden, vocab)
    };
    let gemm = EmbeddingRow {
        name,
        dims: [m, length, k, 1, 1],
        residency: 0,
        kind: 3,
    };
    let sync = (tp > 1).then(|| {
        let (name, width, collective) = if output {
            ("classifier_AG", vocab_size, 3)
        } else {
            ("Emb_AR", hidden, 1)
        };
        EmbeddingRow {
            name,
            dims: [length, width, 1, 1, tp],
            residency: collective,
            kind: 6,
        }
    });
    std::iter::once(gemm).chain(sync)
}
pub(crate) fn embedding(m: &Model, r: &Request, tokens: u64, output: bool) -> Vec<Layer> {
    embedding_rows(
        m.hidden_size,
        m.vocab_size,
        r.tensor_parallel * r.expert_parallel,
        r.sequence_parallel,
        tokens,
        output,
    )
    .map(|row| Layer::new(row.name, row.dims, row.residency, row.kind))
    .collect()
}

pub(crate) fn attention(m: &Model, r: &Request, tokens: u64) -> Vec<Layer> {
    let tp = r.tensor_parallel * r.expert_parallel;
    let sp = r.sequence_parallel;
    let h = m.num_attention_heads.div_ceil(tp).max(1);
    let kv = m.num_key_value_heads.div_ceil(tp).max(1);
    let d = m.head_dim;
    let seq = if r.stage == "prefill" {
        tokens / sp
    } else {
        tokens
    };
    let residency = if r.stage == "prefill" { 0 } else { 5 };
    let mut layers = vec![Layer::gemm(
        "QKV",
        (h + 2 * kv) * d,
        seq,
        m.hidden_size,
        residency,
    )];
    let mut add = |name, heads, q, k, kv_heads, res, kind| {
        layers.push(Layer::new(name, [heads, q, k, d, kv_heads], res, kind))
    };
    match r.stage.as_str() {
        "prefill" => {
            add("Logit", h, tokens, seq, kv, 3, 4);
            add("Attend", h, tokens, seq, kv, 1, 5);
        }
        "decode" => {
            for (name, k, kind) in [
                ("Logit Pre", r.input_tokens / sp, 9),
                ("Logit Suf", r.output_tokens, 4),
                ("Attend Pre", r.input_tokens / sp, 10),
                ("Attend Suf", r.output_tokens, 5),
            ] {
                add(name, h, tokens, k, kv, 5, kind);
            }
        }
        _ => {
            for &[past, q] in &r.prefill_kv_sizes {
                add("Logit Pre", h, q, past + q, kv, 3, 4);
                add("Attend Pre", h, q, past + q, kv, 1, 5);
            }
            for ctx in &r.decode_kv_sizes {
                match *ctx {
                    DecodeContext::Beam([p, b, context, suffix]) => {
                        for (query, value, heads, k) in [
                            ("Logit Pre", "Attend Pre", p * h, context / sp),
                            ("Logit Suf", "Attend Suf", b * h, suffix),
                        ] {
                            add(query, heads, 1, k, kv, 5, 4);
                            add(value, heads, 1, k, kv, 5, 5);
                        }
                    }
                    _ => {
                        let (b, k) = match *ctx {
                            DecodeContext::Single(k) => (1, k),
                            DecodeContext::Group([b, k]) => (b, k),
                            _ => unreachable!(),
                        };
                        add("Logit Dec", b * h, 1, k, b * kv, 5, 4);
                        add("Attend Dec", b * h, 1, k, b * kv, 5, 5);
                    }
                }
            }
        }
    }
    layers.push(Layer::gemm(
        "Out Proj",
        m.hidden_size,
        seq,
        h * d,
        residency,
    ));
    if tp > 1 {
        layers.push(Layer::sync("MHA AR", seq, m.hidden_size, tp, 1))
    }
    layers
}

fn ffn(m: &Model, r: &Request, tokens: u64) -> Result<Vec<Layer>> {
    let (tp, ep, sp) = (r.tensor_parallel, r.expert_parallel, r.sequence_parallel);
    let (d, k, e) = (m.hidden_size, m.expert_top_k, m.num_experts);
    if e == 0 || e % ep != 0 {
        return Err(format!("expert count {e} must be divisible by EP {ep}"));
    }
    let decode = r.stage == "decode";
    let seq = if decode { 1 } else { tokens / sp };
    let res = if decode { 5 } else { 0 };
    let deep = m.ffn_implementation == "deepseek";
    if r.stage == "chunked" && !deep && m.ffn_implementation != "default" {
        return Err(format!("Unknown FFN {}", m.ffn_implementation));
    }
    let width = if e > 1 {
        m.moe_intermediate_size
    } else {
        m.intermediate_size
    }
    .div_ceil(tp)
    .max(1);
    let mut v = vec![];
    let pair = |v: &mut Vec<Layer>, slots: u64, t: u64, res: u64| {
        v.push(Layer::gemm("up+gate", slots * width * m.num_ffi, t, d, res));
        v.push(Layer::gemm("down", d, t, slots * width, res));
    };
    if e == 1 {
        pair(&mut v, 1, seq, res)
    } else {
        v.push(Layer::gemm("Gate", e, seq, d / tp, 0));
        if tp > 1 {
            v.push(Layer::sync(
                "Gate AR",
                seq,
                if decode { d } else { e },
                tp,
                1,
            ))
        }
        if ep > 1 {
            v.push(Layer::sync("Dispatch A2A", seq, k * d, ep, 2))
        }
        let active = if decode {
            k
        } else if deep {
            k.saturating_mul(seq).min(e)
        } else {
            e
        };
        let slots = active.div_ceil(ep).max(1);
        let per_expert = if decode {
            1
        } else {
            (seq * k).checked_div(active).unwrap_or(0)
        };
        pair(&mut v, slots, per_expert, res);
        let unused = (e / ep)
            .checked_sub(slots)
            .ok_or("active experts exceed available slots")?;
        if decode || deep && unused > 0 {
            pair(&mut v, unused, 0, 0)
        }
        if ep > 1 {
            v.push(Layer::sync("Collect A2A", seq, k * d, ep, 2))
        }
        if m.n_shared_experts > 0 {
            let shared = m.shared_expert_intermediate_size.div_ceil(tp).max(1) * m.n_shared_experts;
            v.push(Layer::gemm("shared up+gate", shared * m.num_ffi, seq, d, 0));
            v.push(Layer::gemm("shared down", d, seq, shared, 0));
        }
    }
    if tp > 1 {
        v.push(Layer::sync("FFN AR", seq, d, tp, 1))
    }
    Ok(v)
}

fn repeated(out: &mut Vec<Layer>, body: &[Layer], count: u64) {
    if count > 0 {
        out.push(Layer::repeat(count, false));
        out.extend_from_slice(body);
        out.push(Layer::repeat(count, true));
    }
}

// Build a pipeline stage using global, zero-based layer indices. Compact the
// recurring MoE + dense pattern so large models need only a few graph blocks.
fn scheduled_stage(
    out: &mut Vec<Layer>,
    layers: std::ops::Range<u64>,
    prefix: u64,
    freq: u64,
    dense: &[Layer],
    moe: &[Layer],
) {
    let start = layers.start.max(prefix);
    let first_moe = start
        .saturating_add((freq - start % freq) % freq)
        .min(layers.end);
    repeated(out, dense, first_moe - layers.start);
    let remaining = layers.end - first_moe;
    if freq == 1 {
        repeated(out, moe, remaining);
        return;
    }
    if remaining >= freq {
        let mut period = moe.to_vec();
        repeated(&mut period, dense, freq - 1);
        repeated(out, &period, remaining / freq);
    }
    let tail = remaining % freq;
    if tail > 0 {
        out.extend_from_slice(moe);
        repeated(out, dense, tail - 1);
    }
}

fn mamba(m: &Model, r: &Request, l: u64) -> Result<Vec<Layer>> {
    let tp = r.tensor_parallel * r.expert_parallel;
    let d = (m.hidden_size as f64 / tp as f64).round_ties_even() as u64;
    let f = d * m.mamba_expand;
    let full = m.hidden_size * m.mamba_expand;
    let state = m.mamba_d_state.ok_or("Mamba requires mamba_d_state")?;
    let conv = m.mamba_d_conv.ok_or("Mamba requires mamba_d_conv")?;
    let rank = m.mamba_dt_rank;
    let mut v = vec![
        Layer::gemm("Inproj", 2 * f, l, d, 0),
        Layer::new("Conv", [f, f, l, conv, 1], 0, 11),
        Layer::gemm("BC proj", rank + 2 * state, l, f, 0),
        Layer::gemm("xt proj", f, l, rank, 0),
    ];
    for (name, eq, res) in [
        ("deltaA", "bdl,dn->bdln", 6),
        ("deltaB", "bdl,bls->bdls", 3),
        ("deltaBu", "bdls,bdl->bdls", 0),
        ("x calc", "lbfs,lbfs->lbfs", 7),
        ("y calc", "lbfs,lbs->lbf", 7),
        ("D addition", "blf,blf->blf", 7),
        ("out mult z", "blf,blf->blf", 7),
    ] {
        let mut vars = BTreeMap::new();
        for c in eq.chars().filter(char::is_ascii_alphabetic) {
            vars.insert(
                c,
                match c {
                    'b' => json!("b"),
                    'n' | 's' => json!(state),
                    'd' | 'f' => json!(full),
                    'l' => json!(l),
                    _ => unreachable!(),
                },
            );
        }
        if matches!(name, "x calc" | "y calc") {
            vars.insert('x', json!((l as f64).log10().round_ties_even() as u64));
        }
        let mut layer = Layer::new(name, [1; 5], res, 12);
        layer.einsum = Some((eq.into(), vars));
        v.push(layer)
    }
    v.push(Layer::gemm("Out proj", d, l, f, 0));
    if tp > 1 {
        v.push(Layer::sync(
            "Mamba AR",
            if r.stage == "decode" {
                1
            } else {
                l / r.sequence_parallel
            },
            d,
            tp,
            1,
        ))
    }
    Ok(v)
}

/// scope: full transformer, attention+FFN layer, or Mamba+FFN layer.
pub fn generate(r: &Request, scope: &str) -> Result<Vec<Layer>> {
    Ok(generate_with_stage_ends(r, scope)?.0)
}

/// Mixed FFN stages have different resident weights. Record their boundaries
/// as they are emitted so the capacity check can use the heaviest stage.
pub(crate) fn generate_with_stage_ends(
    r: &Request,
    scope: &str,
) -> Result<(Vec<Layer>, Vec<usize>)> {
    r.validate()?;
    let m = Model::resolve(&r.model)?;
    let prefill: u64 = if r.stage == "chunked" {
        r.prefill_kv_sizes.iter().map(|x| x[1]).sum()
    } else {
        r.input_tokens
    };
    let tokens = match r.stage.as_str() {
        "decode" => 1,
        "prefill" => prefill,
        _ => {
            prefill
                + r.decode_kv_sizes
                    .iter()
                    .map(|x| match x {
                        DecodeContext::Single(_) => 1,
                        DecodeContext::Group([b, _]) | DecodeContext::Beam([_, b, _, _]) => *b,
                    })
                    .sum::<u64>()
        }
    };
    let full = scope == "full";
    if !matches!(scope, "full" | "layer" | "mamba") {
        return Err(format!("Unknown model scope {scope}"));
    }
    if full && m.unique_layers != 1 && r.stage != "chunked" {
        return Err("More than one unique layer in full model is unsupported by GenZ".into());
    }
    let mut body = if scope == "mamba" || full && m.mamba_d_state.is_some() && r.stage != "chunked"
    {
        mamba(&m, r, tokens)?
    } else {
        attention(&m, r, tokens)
    };
    let attention_len = body.len();
    body.extend(ffn(&m, r, tokens)?);
    if !full {
        return Ok((body, vec![]));
    }
    let mut v = if r.stage == "decode" {
        vec![]
    } else {
        embedding(&m, r, prefill, false)
    };
    let pp = r.pipeline_parallel;
    let mut stage_ends = Vec::new();
    let count = m.num_decoder_layers.div_ceil(pp);
    let last = count
        .checked_mul(pp - 1)
        .and_then(|used| m.num_decoder_layers.checked_sub(used))
        .filter(|n| *n > 0)
        .ok_or("empty or negative final pipeline stage")?;
    let message = || {
        Layer::sync(
            "Message Pass",
            if r.stage == "decode" {
                1
            } else {
                tokens / r.sequence_parallel
            },
            m.hidden_size,
            1,
            5,
        )
    };
    let prefix = m.first_k_dense_replace.unwrap_or(0);
    let freq = m.moe_layer_freq.unwrap_or(1);
    if freq == 0 || prefix > m.num_decoder_layers {
        return Err("Invalid dense prefix or MoE layer frequency".into());
    }
    if m.num_experts > 1 && (prefix > 0 || freq > 1) {
        let mut dense = body[..attention_len].to_vec();
        // Dense FFNs are TP-sharded and replicated across expert groups.
        let dense_model = Model {
            num_experts: 1,
            ..m.clone()
        };
        let dense_request = Request {
            expert_parallel: 1,
            ..r.clone()
        };
        dense.extend(ffn(&dense_model, &dense_request, tokens)?);
        for stage in 0..pp {
            let start = stage * count;
            scheduled_stage(
                &mut v,
                start..(start + count).min(m.num_decoder_layers),
                prefix,
                freq,
                &dense,
                &body,
            );
            if stage + 1 < pp {
                v.push(message());
                stage_ends.push(v.len());
            }
        }
    } else if pp > 1 {
        v.push(Layer::repeat(pp - 1, false));
        repeated(&mut v, &body, count);
        v.push(message());
        v.push(Layer::repeat(pp - 1, true));
        repeated(&mut v, &body, last);
    } else {
        repeated(&mut v, &body, m.num_decoder_layers);
    }
    v.extend(embedding(&m, r, tokens, true));
    Ok((v, stage_ends))
}

/// Construct one block in isolation, as used by custom model profilers.
pub fn component(r: &Request, name: &str) -> Result<Vec<Layer>> {
    r.validate()?;
    let m = Model::resolve(&r.model)?;
    component_for_model(&m, r, name)
}

pub fn component_for_model(m: &Model, r: &Request, name: &str) -> Result<Vec<Layer>> {
    let n = if r.stage == "decode" {
        1
    } else {
        r.input_tokens
    };
    match name {
        "attention" => Ok(attention(m, r, n)),
        "ffn" => ffn(m, r, n),
        "deepseek_ffn" => {
            let mut req = r.clone();
            req.stage = "chunked".into();
            let mut m = m.clone();
            m.ffn_implementation = "deepseek".into();
            ffn(&m, &req, n)
        }
        "mamba" => mamba(m, r, n),
        "input_embedding" => Ok(embedding(m, r, n, false)),
        "output_embedding" => Ok(embedding(m, r, n, true)),
        _ => Err(format!("Unknown component {name}")),
    }
}
