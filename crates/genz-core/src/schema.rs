//! The application facade keeps its original public struct fields and inherent
//! lookup methods. Declare both sets of fields here so conversions are exhaustive.
#[doc(hidden)]
#[macro_export]
macro_rules! genz_config_types {
    ($declare:ident) => {
        $declare! {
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
        }
        $declare! {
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
        }
    };
}
