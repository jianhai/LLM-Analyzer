use crate::{Result, adapters::Backends};
use genz_core::timing::Timing;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub use genz_core::config::{
    DecodeContext, Gear, TensorPrecision, W4a8c8ComputeDtype, offload_bandwidth, precision,
    tensor_precision, tensor_precision_with_compute,
};

// Old Rust callers can still construct these structs literally and call their
// name-based methods. Only resolved, owned fields cross into the core.
macro_rules! facade {
    ($(#[$meta:meta])* pub struct $name:ident {
        $($(#[$attr:meta])* pub $field:ident: $ty:ty,)*
    }) => {
        $(#[$meta])* pub struct $name {
            $($(#[$attr])* pub $field: $ty,)*
        }
        impl From<$name> for genz_core::config::$name {
            fn from(value: $name) -> Self {
                Self { $($field: value.$field,)* }
            }
        }
        impl From<genz_core::config::$name> for $name {
            fn from(value: genz_core::config::$name) -> Self {
                Self { $($field: value.$field,)* }
            }
        }
    };
}
genz_core::genz_config_types!(facade);
use crate::presets::normalize_model;
pub use crate::presets::{CATALOG, SYSTEMS};

pub fn model_config(input: &Value) -> Result<Value> {
    if let Some(name) = input.as_str() {
        let folded = name.to_lowercase();
        if let Some(key) = CATALOG["aliases"][&folded].as_str() {
            return Ok(CATALOG["configs"][key].clone());
        }
        return crate::registry::extensions()?.model(name).cloned();
    }
    normalize_model(input)
}

impl Model {
    pub fn resolve(input: &Value) -> Result<Self> {
        crate::presets::decode_model(model_config(input)?).map(Into::into)
    }
}

impl Default for Npu {
    fn default() -> Self {
        genz_core::config::Npu::default().into()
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
        let device = genz_core::config::Npu::from_config(config)?;
        Backends.validate(&device)?;
        Ok(device.into())
    }
    pub fn validate(&self) -> Result<()> {
        Backends.validate(&self.clone().into())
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
    pub(crate) fn graph_options(&self) -> genz_core::config::GraphOptions {
        genz_core::config::GraphOptions {
            stage: self.stage.clone(),
            input_tokens: self.input_tokens,
            output_tokens: self.output_tokens,
            tensor_parallel: self.tensor_parallel,
            expert_parallel: self.expert_parallel,
            pipeline_parallel: self.pipeline_parallel,
            sequence_parallel: self.sequence_parallel,
            prefill_kv_sizes: self.prefill_kv_sizes.clone(),
            decode_kv_sizes: self.decode_kv_sizes.clone(),
        }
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
