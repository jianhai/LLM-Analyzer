use genz_core::{
    Result,
    config::{Model, Npu, W4a8c8ComputeDtype},
    deployment::{Pool, Sweep, Workload},
    graph::Layer,
    timing::{Analytical, Timing},
};
use serde_json::Value;
use std::cell::Cell;

#[derive(Default)]
struct Measured {
    compute_calls: Cell<usize>,
    transfers: Cell<usize>,
}

impl Timing for Measured {
    fn compute(&self, _: &Npu, _: &Layer, _: u64, ideal: f64, _: &Value) -> Result<f64> {
        self.compute_calls.set(self.compute_calls.get() + 1);
        Ok(if ideal > 0. { 0.001 } else { 0. })
    }

    fn transfer(&self, _: &Npu, _: u64, _: f64, _: u64) -> Result<f64> {
        self.transfers.set(self.transfers.get() + 1);
        Ok(0.002)
    }
}

fn sweep() -> Sweep {
    let model = Model {
        model: "in-memory".into(),
        hidden_size: 32,
        vocab_size: 64,
        num_decoder_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 8,
        intermediate_size: 64,
        num_experts: 1,
        expert_top_k: 1,
        n_shared_experts: 0,
        num_ffi: 1,
        unique_layers: 1,
        ffn_implementation: "default".into(),
        first_k_dense_replace: None,
        moe_layer_freq: None,
        moe_intermediate_size: 64,
        shared_expert_intermediate_size: 64,
        mamba_d_state: None,
        mamba_d_conv: None,
        mamba_dt_rank: 2,
        mamba_expand: 1,
        w4a8c8_compute_dtype: Some(W4a8c8ComputeDtype::Fp16),
    };
    let pool = || Pool {
        system: Npu {
            flops: 313.,
            ..Default::default()
        },
        tp: 2,
        cp: 2,
        ep: 1,
        pp: 2,
        moe_tp: None,
        attention_dp: None,
    };
    Sweep {
        model,
        bits: "w4a8c8".into(),
        max_model_len: 1024,
        prefill: pool(),
        decode: Some(pool()),
        workload: Workload {
            input_tokens: 8,
            output_tokens: 4,
            concurrency: vec![2, 1],
            mtp: None,
            link_gib_s: Some(50.),
        },
    }
}

#[test]
fn resolved_split_sweep_uses_injected_timing_and_reports_card_rooflines() {
    let measured = Measured::default();
    let reference = sweep().estimate(&Analytical).unwrap();
    let result = sweep().estimate(&measured).unwrap();
    assert!(measured.compute_calls.get() > 0 && measured.transfers.get() > 0);
    for (index, row) in result.as_array().unwrap().iter().enumerate() {
        assert_eq!(row["concurrency"], index + 1);
        assert!(row["ttft_ms"].as_f64().unwrap() > reference[index]["ttft_ms"].as_f64().unwrap());
        assert!(row["tpot_ms"].as_f64().unwrap() > reference[index]["tpot_ms"].as_f64().unwrap());
        for stage in ["prefill", "decode"] {
            let profile = &row["stages"][stage];
            assert_eq!(profile["operators_ms"]["PP transfer"], 2.);
            let peak = profile["peak_compute_tflops"].as_f64().unwrap();
            assert_eq!(peak, 313.);
            let slope = 900. * (1u64 << 30) as f64 / 1e12;
            assert_eq!(profile["ridge_flop_per_byte"], peak / slope);
            let cards = profile["roofline_by_pp"].as_array().unwrap();
            assert_eq!(cards.len(), 2);
            for card in cards {
                assert!(card.get("QKV").is_some());
                for op in card.as_object().unwrap().values() {
                    let flops = op["flops"].as_f64().unwrap();
                    let intensity = flops / op["hbm_bytes"].as_f64().unwrap();
                    let effective = flops / (op["ms"].as_f64().unwrap() * 1e9);
                    let ceiling = (intensity * slope).min(peak);
                    for (key, expected) in [
                        ("intensity_flop_per_byte", intensity),
                        ("effective_tflops", effective),
                        ("ceiling_tflops", ceiling),
                        ("roofline_utilization_pct", 100. * effective / ceiling),
                    ] {
                        let actual = op[key].as_f64().unwrap();
                        assert!(
                            (actual - expected).abs() <= 1e-12 * expected,
                            "{stage}/{key}"
                        );
                    }
                }
            }
        }
    }
}
