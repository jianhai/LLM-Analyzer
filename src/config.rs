use crate::Result;
use serde::{Deserialize, Serialize};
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

pub fn model_config(input: &Value) -> Result<Value> {
    if let Some(name) = input.as_str() {
        let folded = name.to_lowercase();
        if let Some(key) = CATALOG["aliases"][&folded].as_str() {
            return Ok(CATALOG["configs"][key].clone());
        }
        return crate::registry::extensions()?.model(name).cloned();
    }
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

#[derive(Clone, Debug, Deserialize)]
pub struct Model {
    pub model: String,
    pub w4a8c8_compute_dtype: Option<W4a8c8ComputeDtype>,
    pub vocab_size: u64,
    pub hidden_size: u64,
    pub intermediate_size: u64,
    pub num_ffi: u64,
    pub num_decoder_layers: u64,
    pub num_attention_heads: u64,
    pub head_dim: u64,
    pub num_key_value_heads: u64,
    pub num_experts: u64,
    pub expert_top_k: u64,
    pub n_shared_experts: u64,
    pub first_k_dense_replace: Option<u64>,
    pub moe_layer_freq: Option<u64>,
    pub moe_intermediate_size: u64,
    pub shared_expert_intermediate_size: u64,
    pub ffn_implementation: String,
    pub unique_layers: u64,
    pub mamba_d_state: Option<u64>,
    pub mamba_d_conv: Option<u64>,
    pub mamba_expand: u64,
    pub mamba_dt_rank: u64,
}
impl Model {
    pub fn resolve(input: &Value) -> Result<Self> {
        let mut config = model_config(input)?;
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
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Npu {
    pub flops: f64,
    pub frequency: f64,
    pub onchip_mem_bw: f64,
    pub offchip_mem_bw: f64,
    pub off_chip_mem_size: Option<f64>,
    pub on_chip_mem_size: Option<f64>,
    pub external_mem_bw: f64,
    pub compute_efficiency: f64,
    pub memory_efficiency: f64,
    pub comm_efficiency: f64,
    pub interchip_link_bw: f64,
    pub interchip_link_latency: f64,
    pub bits: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub w4a8c8_compute_dtype: Option<W4a8c8ComputeDtype>,
    pub profiled_bits: Option<String>,
    pub gear_params: Option<Gear>,
    pub compute_engine: String,
    pub collective_strategy: String,
    pub mxu_shape: Vec<u64>,
    pub system_name: Option<String>,
    pub num_nodes: u64,
    pub topology: String,
    pub parallelism_hierarchy: String,
    pub network_config: Value,
    pub scale_sim_csv: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Gear {
    pub r: f64,
    pub s: f64,
    pub b: String,
}

impl Default for Npu {
    fn default() -> Self {
        Self {
            flops: 123.,
            frequency: 940.,
            onchip_mem_bw: 18000.,
            offchip_mem_bw: 900.,
            off_chip_mem_size: None,
            on_chip_mem_size: None,
            external_mem_bw: 0.,
            compute_efficiency: 1.,
            memory_efficiency: 1.,
            comm_efficiency: 1.,
            interchip_link_bw: 25.,
            interchip_link_latency: 1.9,
            bits: "bf16".into(),
            w4a8c8_compute_dtype: None,
            profiled_bits: None,
            gear_params: None,
            compute_engine: "GenZ".into(),
            collective_strategy: "GenZ".into(),
            mxu_shape: vec![],
            system_name: None,
            num_nodes: 1,
            topology: "FullyConnected".into(),
            parallelism_hierarchy: "TP{1}_EP{1}_PP{1}".into(),
            network_config: Value::Null,
            scale_sim_csv: None,
        }
    }
}

impl Npu {
    pub fn apply_model_compute_dtype(&mut self, model: &Value) -> Result<()> {
        if self.bits.eq_ignore_ascii_case("w4a8c8") {
            self.w4a8c8_compute_dtype = Model::resolve(model)?.w4a8c8_compute_dtype;
        }
        Ok(())
    }

    pub fn resolve(input: &Value) -> Result<Self> {
        let imported;
        let config = if let Some(name) = input.as_str() {
            if let Some(spec) = SYSTEMS.get(name) {
                spec
            } else {
                imported = crate::registry::extensions()?;
                imported.system(name)?
            }
        } else {
            input
        };
        let npu: Self = if config["real_values"] == true {
            Self {
                flops: config["Flops"].as_f64().unwrap_or(320.),
                frequency: 1000.,
                offchip_mem_bw: config["Memory_BW"].as_f64().unwrap_or(40.),
                off_chip_mem_size: Some(config["Memory_size"].as_f64().unwrap_or(2000.) * 1024.),
                external_mem_bw: 128.,
                interchip_link_bw: config["ICN"].as_f64().unwrap_or(150.),
                interchip_link_latency: config["ICN_LL"].as_f64().unwrap_or(1.),
                ..Self::default()
            }
        } else {
            serde_json::from_value(config.clone()).map_err(|e| e.to_string())?
        };
        npu.validate()?;
        Ok(npu)
    }
    pub fn validate(&self) -> Result<()> {
        if !["genz", "scale-sim", "profiled-ops", "real-hw"]
            .contains(&self.compute_engine.to_ascii_lowercase().as_str())
        {
            return Err(format!("Unknown compute engine {}", self.compute_engine));
        }
        if !["GenZ", "ASTRA-SIM", "profiled-ops"].contains(&self.collective_strategy.as_str()) {
            return Err(format!(
                "Unknown collective strategy {}",
                self.collective_strategy
            ));
        }
        precision(&self.bits)?;
        if [
            self.flops,
            self.frequency,
            self.onchip_mem_bw,
            self.offchip_mem_bw,
            self.compute_efficiency,
            self.memory_efficiency,
            self.comm_efficiency,
            self.interchip_link_bw,
        ]
        .iter()
        .any(|x| !x.is_finite() || *x <= 0.)
        {
            return Err("NPU rates and efficiencies must be positive".into());
        }
        Ok(())
    }
    pub fn offload(&mut self, required_mb: f64) {
        let capacity = self.off_chip_mem_size.unwrap_or(f64::INFINITY);
        self.offchip_mem_bw = offload_bandwidth(
            required_mb,
            capacity,
            self.offchip_mem_bw,
            self.external_mem_bw,
        );
    }
}

pub fn offload_bandwidth(required: f64, capacity: f64, bandwidth: f64, external: f64) -> f64 {
    if required <= capacity {
        return bandwidth;
    }
    let external = if external == 0. { 128. } else { external };
    required / (capacity / bandwidth).max((required - capacity) / external)
}

/// Roofline cost relative to BF16 and packed bytes per tensor element.
pub struct TensorPrecision {
    pub compute_cost: f64,
    pub weight_bytes: f64,
    pub activation_bytes: f64,
    pub kv_bytes: f64,
}

impl TensorPrecision {
    pub fn peak_tflops(&self, base_tflops: f64) -> f64 {
        base_tflops / self.compute_cost
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum W4a8c8ComputeDtype {
    Int8,
    Fp16,
}

pub fn tensor_precision(bits: &str) -> Result<TensorPrecision> {
    tensor_precision_with_compute(bits, None)
}

pub fn tensor_precision_with_compute(
    bits: &str,
    compute: Option<W4a8c8ComputeDtype>,
) -> Result<TensorPrecision> {
    if bits.eq_ignore_ascii_case("w4a8c8") {
        return Ok(TensorPrecision {
            compute_cost: match compute.unwrap_or(W4a8c8ComputeDtype::Int8) {
                W4a8c8ComputeDtype::Fp16 => 1.,
                W4a8c8ComputeDtype::Int8 => 0.5,
            },
            weight_bytes: 0.5,
            activation_bytes: 1.,
            kv_bytes: 1.,
        });
    }
    let (compute_cost, bytes) = match bits {
        "bf16" => (1., 2.),
        "f32" | "fp32" => (2., 4.),
        "int8" | "fp8" => (0.5, 1.),
        "fp6" => (0.5, 0.75),
        "int4" | "fp4" => (0.25, 0.5),
        "int2" => (0.125, 0.25),
        _ => return Err(format!("Unknown precision {bits}")),
    };
    Ok(TensorPrecision {
        compute_cost,
        weight_bytes: bytes,
        activation_bytes: bytes,
        kv_bytes: bytes,
    })
}

// Preserve the pair returned by the original precision API.
pub fn precision(bits: &str) -> Result<(f64, f64)> {
    let p = tensor_precision(bits)?;
    Ok((p.compute_cost, p.activation_bytes))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Request {
    pub model: Value,
    pub system_name: Value,
    pub stage: String,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub batch_size: u64,
    #[serde(rename = "Bb", alias = "beam_size")]
    pub beam_size: u64,
    pub tensor_parallel: u64,
    pub expert_parallel: u64,
    pub pipeline_parallel: u64,
    pub sequence_parallel: u64,
    pub data_parallel: u64,
    pub prefill_kv_sizes: Vec<[u64; 2]>,
    pub decode_kv_sizes: Vec<DecodeContext>,
    pub model_offload: bool,
    pub return_system_state: bool,
    #[serde(alias = "model_profilling")]
    pub model_profiling: bool,
    pub bits: String,
    pub system_eff: f64,
    pub collective_strategy: String,
    pub network_config: Value,
    pub parallelism_hierarchy: String,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum DecodeContext {
    Single(u64),
    Group([u64; 2]),
    Beam([u64; 4]),
}
impl Default for Request {
    fn default() -> Self {
        Self {
            model: json!("BERT"),
            system_name: json!("A100_40GB_GPU"),
            stage: "prefill".into(),
            input_tokens: 4096,
            output_tokens: 0,
            batch_size: 1,
            beam_size: 4,
            tensor_parallel: 1,
            expert_parallel: 1,
            pipeline_parallel: 1,
            sequence_parallel: 1,
            data_parallel: 1,
            prefill_kv_sizes: vec![[1024, 511]],
            decode_kv_sizes: vec![
                DecodeContext::Single(1600),
                DecodeContext::Single(1601),
                DecodeContext::Single(1602),
            ],
            model_offload: false,
            return_system_state: false,
            model_profiling: false,
            bits: "bf16".into(),
            system_eff: 1.,
            collective_strategy: "GenZ".into(),
            network_config: Value::Null,
            parallelism_hierarchy: "TP{1}_EP{1}_PP{1}".into(),
        }
    }
}
impl Request {
    pub fn validate(&self) -> Result<()> {
        if [
            self.batch_size,
            self.beam_size,
            self.tensor_parallel,
            self.pipeline_parallel,
            self.expert_parallel,
            self.sequence_parallel,
            self.data_parallel,
        ]
        .contains(&0)
        {
            return Err("batch, beam and parallelism degrees must be positive".into());
        }
        if !matches!(self.stage.as_str(), "prefill" | "decode" | "chunked") {
            return Err(format!("Unknown stage {}", self.stage));
        }
        Ok(())
    }
    pub fn system(&self) -> Result<Npu> {
        let mut s = Npu::resolve(&self.system_name)?;
        if s.profiled_bits.is_none() && s.compute_engine == "profiled-ops" {
            s.profiled_bits = Some(s.bits.clone());
        }
        s.bits = self.bits.clone();
        s.apply_model_compute_dtype(&self.model)?;
        s.compute_efficiency = self.system_eff;
        s.memory_efficiency = self.system_eff;
        s.collective_strategy = self.collective_strategy.clone();
        s.network_config = self.network_config.clone();
        s.parallelism_hierarchy = self.parallelism_hierarchy.clone();
        s.validate()?;
        Ok(s)
    }
}
