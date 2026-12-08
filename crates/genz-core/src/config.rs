use crate::Result;
use serde::{Deserialize, Serialize};
use serde_json::Value;

macro_rules! descriptor {
    ($item:item) => {
        $item
    };
}
crate::genz_config_types!(descriptor);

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
    /// Decode an inline device descriptor. Call validate after applying request overrides.
    pub fn from_config(config: &Value) -> Result<Self> {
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
        Ok(npu)
    }
    pub fn validate(&self) -> Result<()> {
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
#[serde(untagged)]
pub enum DecodeContext {
    Single(u64),
    Group([u64; 2]),
    Beam([u64; 4]),
}
/// Parameters that determine operator shapes and graph placement.
#[derive(Clone, Debug)]
pub struct GraphOptions {
    pub stage: String,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub tensor_parallel: u64,
    pub expert_parallel: u64,
    pub pipeline_parallel: u64,
    pub sequence_parallel: u64,
    pub prefill_kv_sizes: Vec<[u64; 2]>,
    pub decode_kv_sizes: Vec<DecodeContext>,
}
impl Default for GraphOptions {
    fn default() -> Self {
        Self {
            stage: "prefill".into(),
            input_tokens: 1,
            output_tokens: 0,
            tensor_parallel: 1,
            expert_parallel: 1,
            pipeline_parallel: 1,
            sequence_parallel: 1,
            prefill_kv_sizes: vec![],
            decode_kv_sizes: vec![],
        }
    }
}
impl GraphOptions {
    pub fn validate(&self) -> Result<()> {
        if [
            self.tensor_parallel,
            self.expert_parallel,
            self.pipeline_parallel,
            self.sequence_parallel,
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
}
