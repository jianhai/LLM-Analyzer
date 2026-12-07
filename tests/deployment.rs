use llm_analyzer::api::execute;
use serde_json::{Value, json};

fn pool(system: &str) -> Value {
    json!({"system":system, "tp":1,"ep":1,"pp":1,"cp":1})
}

fn workload() -> Value {
    json!({"command":"deployment_sweep", "model":"meta-llama/Llama-3.1-8B", "bits":"bf16",
        "input_tokens":1024,"output_tokens":3,"concurrency":[4,1,4],"prefill":pool("H100_GPU")})
}

fn value(row: &Value, field: &str) -> f64 {
    row[field].as_f64().unwrap()
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-9 * b.abs().max(1.), "{a} != {b}");
}

fn single_step(stage: &str, system: &str, batch: u64, suffix: u64) -> f64 {
    let out = execute(&json!({"model":"meta-llama/Llama-3.1-8B", "stage":stage,
        "batch_size":batch,"Bb":1,"system_name":system,"input_tokens":1024,
        "output_tokens":suffix}))
    .unwrap();
    value(&out, "Latency")
}

#[test]
fn sweep_matches_stage_latencies_and_counts_only_output_tokens() {
    let rows = execute(&workload()).unwrap();
    assert_eq!(rows.as_array().unwrap().len(), 2);
    for (i, batch) in [1, 4].into_iter().enumerate() {
        let row = &rows[i];
        let ttft = single_step("prefill", "H100_GPU", batch, 0);
        let tpot = (single_step("decode", "H100_GPU", batch, 1)
            + single_step("decode", "H100_GPU", batch, 2))
            / 2.;
        assert_eq!(row["concurrency"], batch);
        close(value(row, "ttft_ms"), ttft);
        close(value(row, "tpot_ms"), tpot);
        close(
            value(row, "throughput_tok_s"),
            3000. * batch as f64 / (ttft + 2. * tpot),
        );
        assert_eq!(row["kv_transfer_ms"], 0.);
    }
}

#[test]
fn disaggregated_pools_charge_one_logical_kv_transfer_after_first_token() {
    let mut q = workload();
    q["decode"] = pool("A100_80GB_GPU");
    q["link_gib_s"] = json!(16);
    let rows = execute(&q).unwrap();
    let row = &rows[0];
    // 1024 tokens, 32 layers, two bf16 KV tensors with 8 heads of width 128.
    let transfer = 1000. * (1024. * 32. * 2. * 2. * 8. * 128.) / (16. * 1073741824.);
    close(value(row, "kv_transfer_ms"), transfer);
    close(
        value(row, "ttft_ms"),
        single_step("prefill", "H100_GPU", 1, 0),
    );
    let tail =
        single_step("decode", "A100_80GB_GPU", 1, 1) + single_step("decode", "A100_80GB_GPU", 1, 2);
    close(value(row, "tpot_ms"), (tail + transfer) / 2.);
    q["output_tokens"] = json!(1);
    let one = execute(&q).unwrap();
    assert!(one[0]["tpot_ms"].is_null());
    assert_eq!(one[0]["kv_transfer_ms"], 0.);
    close(value(&one[0], "elapsed_ms"), value(row, "ttft_ms"));
    close(
        value(&one[0], "throughput_tok_s"),
        1000. / value(row, "ttft_ms"),
    );
}

#[test]
fn shared_pool_keeps_the_partial_context_shard_and_balances_pipeline_stages() {
    let mut q = workload();
    q["model"] = json!("mixtral_8x7b");
    q["input_tokens"] = json!(1025);
    q["prefill"] = json!({"system":"H100_GPU","tp":2,"ep":2,"pp":2,"cp":2});
    q["concurrency"] = json!([3]);
    let sweep = execute(&q).unwrap();
    let row = &sweep[0];
    assert_eq!(
        row["prefill_layout"],
        json!({"cards":8,"attention_dp":1,"moe_dp":2,"moe_tp":1})
    );
    // Critical CP rank owns 513 tokens and 4 KV heads in its 16 layers.
    let kv_bytes = 3 * 16 * 513 * 4 * 128 * 2 * 2;
    close(
        value(row, "prefill_kv_gib"),
        kv_bytes as f64 / 2_f64.powi(30),
    );
    assert!(value(row, "tpot_ms") > 0.);
    q["prefill"]["pp"] = json!(31);
    let uneven = execute(&q).unwrap();
    assert_eq!(uneven[0]["prefill_layout"]["cards"], 124);
    assert!(value(&uneven[0], "prefill_weights_gib") < value(row, "prefill_weights_gib"));
}

#[test]
fn mtp_charges_draft_and_verification_and_shortens_the_final_round() {
    let mut q = workload();
    q["concurrency"] = json!([4]);
    q["output_tokens"] = json!(8);
    q["decode"] = pool("A100_80GB_GPU");
    q["link_gib_s"] = json!(16);
    let run = |q: &Value| execute(q).unwrap()[0].clone();
    let base = run(&q);
    q["mtp"] = json!({"draft_tokens":2,"acceptance_rate":0.0});
    let rejected = run(&q);
    assert_eq!(rejected["mtp_expected_rounds"], 7.);
    assert_eq!(rejected["mtp_tokens_per_round"], 1.);
    assert!(value(&rejected, "tpot_ms") > value(&base, "tpot_ms"));
    assert!(value(&rejected, "prefill_weights_gib") > value(&base, "prefill_weights_gib"));
    close(
        value(&rejected, "prefill_kv_gib"),
        value(&base, "prefill_kv_gib") * 33. / 32.,
    );
    let hidden_transfer = 1000. * (4. * 4096. * 2.) / (16. * 2_f64.powi(30));
    close(
        value(&rejected, "kv_transfer_ms"),
        value(&base, "kv_transfer_ms") * 33. / 32. + hidden_transfer,
    );

    q["mtp"]["acceptance_rate"] = json!(1.);
    let accepted = run(&q);
    assert_eq!(accepted["mtp_expected_rounds"], 3.); // 3 + 3 + 1 tokens
    close(value(&accepted, "mtp_tokens_per_round"), 7. / 3.);
    assert_eq!(accepted["ttft_ms"], rejected["ttft_ms"]);
    assert!(value(&accepted, "tpot_ms") < value(&rejected, "tpot_ms"));
    close(
        value(&accepted, "post_first_token_tok_s"),
        4000. / value(&accepted, "tpot_ms"),
    );
    for output in [1, 2] {
        q["output_tokens"] = json!(output);
        let short = run(&q);
        assert_eq!(short["mtp_expected_rounds"], (output - 1) as f64);
        assert_eq!(
            short["prefill_weights_gib"],
            accepted["prefill_weights_gib"]
        );
        let mut off = q.clone();
        off["mtp"] = Value::Null;
        let ordinary = run(&off);
        for key in [
            "ttft_ms",
            "tpot_ms",
            "post_first_token_tok_s",
            "kv_transfer_ms",
            "prefill_kv_gib",
        ] {
            assert_eq!(short[key], ordinary[key]);
        }
    }
    for (k, p) in [(0, 0.5), (9, 0.5), (1, -0.1), (1, 1.1)] {
        q["mtp"] = json!({"draft_tokens":k,"acceptance_rate":p});
        assert!(execute(&q).unwrap_err().contains("MTP"));
    }
}

#[test]
fn capacity_failure_is_local_to_one_point_and_bad_configs_are_rejected() {
    let mut q = workload();
    q["concurrency"] = json!([1, 65536]);
    let rows = execute(&q).unwrap();
    assert!(rows[0].get("ttft_ms").is_some());
    assert!(rows[1]["error"].as_str().unwrap().contains("fit"));
    assert!(rows[1].get("throughput_tok_s").is_none());
    let failed = &rows[1]["stages"]["prefill"];
    assert!(value(failed, "hbm_gib") > value(failed, "capacity_gib"));
    assert!(failed.get("operators_ms").is_none());
    assert!(failed.get("roofline_by_pp").is_none());
    assert!(failed.get("hbm_bandwidth_gib_s").is_none());
    q["prefill"]["ep"] = json!(2);
    assert!(execute(&q).is_err());
    q["prefill"]["ep"] = json!(1);
    q["decode"] = pool("H100_GPU");
    assert!(execute(&q).is_err());
    q["link_gib_s"] = json!(50);
    q["input_tokens"] = json!(131072);
    assert!(execute(&q).is_err());
}

#[test]
fn per_card_tflops_matches_timed_operator_flops() {
    let mut q = workload();
    q["concurrency"] = json!([4]);
    q["output_tokens"] = json!(2);
    q["decode"] = pool("A100_80GB_GPU");
    q["link_gib_s"] = json!(10);
    let rows = execute(&q).unwrap();
    for (stage, system) in [("prefill", "H100_GPU"), ("decode", "A100_80GB_GPU")] {
        let reference = execute(
            &json!({"model":q["model"],"stage":stage,"batch_size":4,"Bb":1,
            "system_name":system,"input_tokens":1024,"output_tokens":1}),
        )
        .unwrap();
        let timed_mflop = value(&reference["summary_table"][0], "MACs (MFLOP)");
        let expected = timed_mflop / (1000. * value(&reference, "Latency"));
        close(value(&rows[0]["stages"][stage], "compute_tflops"), expected);
    }
}

#[test]
fn phase_profiles_reconcile_with_latency_and_track_the_correct_device() {
    let mut q = workload();
    q["prefill"] = json!({"system":"H100_GPU","tp":2,"pp":2,"ep":1,"cp":2});
    q["decode"] = pool("A100_40GB_GPU");
    q["link_gib_s"] = json!(1200);
    q["mtp"] = json!({"draft_tokens":2,"acceptance_rate":0.8});
    q["output_tokens"] = json!(17);
    q["concurrency"] = json!([1, 4, 256]);
    let rows = execute(&q).unwrap();
    for row in &rows.as_array().unwrap()[..2] {
        for (stage, metric) in [("prefill", "ttft_ms"), ("decode", "tpot_ms")] {
            let profile = &row["stages"][stage];
            let ops = profile["operators_ms"].as_object().unwrap();
            close(
                ops.values().map(|v| v.as_f64().unwrap()).sum(),
                value(row, metric),
            );
            close(
                value(profile, "hbm_gib"),
                value(profile, "weights_gib") + value(profile, "kv_gib"),
            );
            let bw = value(profile, "hbm_bandwidth_gib_s");
            assert!(bw > 0. && bw <= value(profile, "peak_bandwidth_gib_s"));
            let rate = value(profile, "compute_tflops");
            let peak = value(profile, "peak_compute_tflops");
            assert!(rate > 0. && rate <= peak);
            close(
                value(profile, "compute_utilization_pct"),
                100. * rate / peak,
            );
            assert!(ops.keys().any(|k| k.starts_with("MTP · ")));
        }
        assert!(
            row["stages"]["prefill"]["operators_ms"]["PP transfer"]
                .as_f64()
                .unwrap()
                > 0.
        );
        assert!(
            row["stages"]["prefill"]["operators_ms"]["CP AllGather"]
                .as_f64()
                .unwrap()
                > 0.
        );
        let prefill = &row["stages"]["prefill"];
        let cards = prefill["roofline_by_pp"].as_array().unwrap();
        assert_eq!(cards.len(), 2);
        let batch = value(row, "concurrency");
        // Local QKV GEMM: 512 prompt tokens, 4096 input and 3072 output channels, 16 layers.
        let flops = 16. * 2. * batch * 512. * 4096. * 3072.;
        let bytes = 16. * 2. * (batch * 512. * (4096. + 3072.) + 4096. * 3072.);
        for card in cards {
            close(value(&card["QKV"], "flops"), flops);
            close(value(&card["QKV"], "hbm_bytes"), bytes);
            close(
                value(&card["QKV"], "ms"),
                value(&prefill["operators_ms"], "QKV") / 2.,
            );
            assert!(card.get("CP AllGather").is_none());
        }
        assert!(cards[0].get("MTP · QKV").is_none());
        assert!(cards[1]["MTP · QKV"]["flops"].as_f64().unwrap() > 0.);
        let decode = &row["stages"]["decode"];
        let card = &decode["roofline_by_pp"][0];
        assert!(card.get("P→D KV transfer").is_none());
        let draft = &card["MTP · QKV"];
        close(
            value(draft, "ms"),
            value(&decode["operators_ms"], "MTP · QKV"),
        );
        // In each round, main QKV verifies one more position than draft QKV proposes.
        let one_position_flops = 2. * batch * 4096. * 6144.;
        close(
            value(&card["QKV"], "flops") / 32. - value(draft, "flops"),
            one_position_flops * value(row, "mtp_expected_rounds") / 16.,
        );
        close(
            value(&row["stages"]["decode"]["operators_ms"], "P→D KV transfer"),
            value(row, "kv_transfer_ms") / 16.,
        );
        close(
            value(row, "pd_average_gib_s"),
            value(row, "kv_transfer_gib") * 1000. / (16. * value(row, "tpot_ms")),
        );
    }
    let failed = &rows[2]["stages"];
    assert!(failed["prefill"]["hbm_bandwidth_gib_s"].is_number());
    assert!(value(&failed["decode"], "hbm_gib") > value(&failed["decode"], "capacity_gib"));
    assert!(failed["decode"].get("hbm_bandwidth_gib_s").is_none());
    assert!(failed["decode"].get("compute_tflops").is_none());
    assert!(failed["decode"].get("compute_utilization_pct").is_none());
    assert!(failed["decode"].get("roofline_by_pp").is_none());
    q["output_tokens"] = json!(1);
    let single = execute(&q).unwrap();
    assert!(single[0]["stages"].get("decode").is_none());
    assert!(single[0]["pd_average_gib_s"].is_null());
}

#[test]
fn mixed_ffn_schedule_crosses_pipeline_boundaries_and_checks_the_heaviest_rank() {
    let cfg = json!({"model":"mixed","num_decoder_layers":9,"hidden_size":128,"vocab_size":128,
        "num_attention_heads":4,"num_key_value_heads":4,"intermediate_size":256,
        "num_experts":8,"expert_top_k":2,"num_ffi":2,"moe_intermediate_size":64,
        "first_k_dense_replace":2,"moe_layer_freq":3,"n_shared_experts":1,
        "shared_expert_intermediate_size":32});
    let mut req = json!({"model":cfg,"stage":"prefill","pipeline_parallel":3,"tensor_parallel":2,
        "expert_parallel":2,"input_tokens":4,"Bb":1,"bits":"w4a8c8","return_system_state":true,"model_profiling":true});
    let out = execute(&req).unwrap();
    // Stages 0..2, 3..5, 6..8 contain respectively zero, one and one MoE layers.
    // The last stage has the classifier in addition to its three decoder layers.
    let attention = 4 * 32 * 128;
    let dense = 3 * 128 * 128;
    let moe = 3 * 128 * (4 * 32 + 16) + 8 * 64;
    let embedding = 32 * 128;
    let w = (embedding + 3 * attention + 2 * dense + moe) as f64 * 0.5 / 1048576.;
    let kv = (3 * 2 * 4 * 32) as f64 / 1048576.;
    close(value(&out["system_state"], "weights_mb"), w);
    close(value(&out["system_state"], "required_mb"), w + kv);
    let avg = (value(&out["summary_table"][0], "Total Weights (MB)")
        + value(&out["summary_table"][0], "KV Cache (MB)"))
        / 3.;
    assert!(avg < w + kv);
    req["model_profiling"] = json!(false);
    req["system_name"] = json!({"off_chip_mem_size":(avg + w + kv) / 2.});
    assert!(
        execute(&req)
            .unwrap_err()
            .contains("All params would not fit")
    );
}
