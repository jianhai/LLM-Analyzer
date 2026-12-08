//! Built-in presets and normalization of configuration values in memory.
use crate::Result;
use serde_json::{Value, json};
use std::sync::LazyLock;

pub static CATALOG: LazyLock<Value> =
    LazyLock::new(|| serde_json::from_str(include_str!("../data/catalog.json")).unwrap());
pub static SYSTEMS: LazyLock<Value> =
    LazyLock::new(|| serde_json::from_str(include_str!("../data/systems.json")).unwrap());

pub(crate) fn apply_legacy_glm_defaults(cfg: &mut Value) {
    if cfg["model"] == "GLM-5.3 (W4A8C8 目标，仅结构)" {
        let fields = cfg.as_object_mut().unwrap();
        fields.entry("default_precision").or_insert(json!("w4a8c8"));
        fields
            .entry("w4a8c8_compute_dtype")
            .or_insert(json!("fp16"));
    }
}

pub(crate) fn normalize_model(input: &Value) -> Result<Value> {
    let mut cfg = json!({"model":"dummy","vocab_size":32000,"max_model_len":128000,"hidden_size":4096,
        "intermediate_size":11008,"num_ffi":1,"num_decoder_layers":32,"num_encoder_layers":0,"num_attention_heads":32,
        "expert_top_k":1,"num_experts":1,"n_shared_experts":0,"ffn_implementation":"default","mamba_expand":1,
        "expert_layer_period":1,"expert_layer_offset":0,"mamba_layer_period":1,"attn_layer_period":1,"attn_layer_offset":0,
        "hidden_act":"silu","sliding_window":null,"model_quality":null,"first_k_dense_replace":null,"moe_layer_freq":null,
        "mamba_d_state":null,"mamba_d_conv":null,"mamba_conv_bias":true,"mamba_proj_bias":false});
    cfg.as_object_mut().unwrap().extend(
        input
            .as_object()
            .ok_or("model must be a name or config object")?
            .clone(),
    );
    let dim = positive(&cfg, "hidden_size")?;
    let heads = positive(&cfg, "num_attention_heads")?;
    for (key, value) in [
        ("head_dim", dim / heads),
        ("num_key_value_heads", heads),
        ("moe_intermediate_size", integer(&cfg, "intermediate_size")?),
        (
            "shared_expert_intermediate_size",
            integer(&cfg, "intermediate_size")?,
        ),
        ("mamba_expand", 1),
    ] {
        if cfg[key].is_null() {
            cfg[key] = json!(value)
        }
    }
    if cfg["mamba_dt_rank"].is_null() || cfg["mamba_dt_rank"] == "auto" {
        cfg["mamba_dt_rank"] = json!(dim.div_ceil(16));
    }
    let moe = positive(&cfg, "num_experts")? > 1;
    let mamba = !cfg["mamba_d_state"].is_null();
    let ep = positive(&cfg, "expert_layer_period")?;
    let mp = positive(&cfg, "mamba_layer_period")?;
    let ap = positive(&cfg, "attn_layer_period")?;
    fn lcm(a: u64, b: u64) -> Result<u64> {
        let (mut x, mut y) = (a, b);
        while y > 0 {
            (x, y) = (y, x % y)
        }
        (a / x)
            .checked_mul(b)
            .ok_or_else(|| "layer period overflow".into())
    }
    let unique = match (mamba, moe) {
        (true, true) => lcm(lcm(mp, ep)?, ap)?,
        (true, false) => mp,
        (false, true) => ep,
        _ => 1,
    };
    if positive(&cfg, "num_decoder_layers")? % unique != 0 {
        return Err("decoder layers must be divisible by the unique layers".into());
    }
    cfg["unique_layers"] = json!(unique);
    cfg["is_mamba"] = json!(mamba);
    cfg["is_moe"] = json!(moe);
    cfg["layer_type"] = json!(
        (0..unique)
            .map(|i| [
                if mamba && i % mp == 0 {
                    "Mamba"
                } else {
                    "MHA-global"
                },
                if moe && Some(i % ep) == cfg["expert_layer_offset"].as_u64() {
                    "MoE"
                } else {
                    "Dense"
                }
            ])
            .collect::<Vec<_>>()
    );
    apply_legacy_glm_defaults(&mut cfg);
    Ok(cfg)
}

pub(crate) fn integer(v: &Value, key: &str) -> Result<u64> {
    v[key]
        .as_u64()
        .or_else(|| {
            v[key]
                .as_f64()
                .filter(|n| n.is_finite() && n.fract() == 0. && *n >= 0. && *n < u64::MAX as f64)
                .map(|n| n as u64)
        })
        .ok_or_else(|| format!("{key} must be a nonnegative integer"))
}
fn positive(v: &Value, key: &str) -> Result<u64> {
    let n = integer(v, key)?;
    if n == 0 {
        return Err(format!("{key} must be a positive integer"));
    }
    Ok(n)
}

/// Decode a fully populated preset, including older integral float dimensions.
pub(crate) fn decode_model(mut config: Value) -> Result<genz_core::config::Model> {
    // A few original catalog entries use division for integral dimensions.
    for v in config.as_object_mut().unwrap().values_mut() {
        if let Some(n) = v
            .as_f64()
            .filter(|x| v.is_f64() && *x >= 0. && x.fract() == 0.)
        {
            *v = json!(n as u64);
        }
    }
    serde_json::from_value(config).map_err(|e| e.to_string())
}
