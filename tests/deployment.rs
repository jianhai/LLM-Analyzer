use rust_genz::api::execute;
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
fn moe_pipeline_and_context_shards_keep_a_partial_final_rank_and_charge_communication() {
    let mut q = workload();
    q["model"] = json!("mixtral_8x7b");
    q["input_tokens"] = json!(1025);
    q["prefill"] = json!({"system":"H100_GPU","tp":2,"ep":2,"pp":2,"cp":2});
    q["concurrency"] = json!([3]);
    let sweep = execute(&q).unwrap();
    // On the critical CP rank GenZ sees 513 local tokens. The normal PP API
    // divides its batch by PP, so a batch of 6 models our full batch of 3.
    let padded = execute(
        &json!({"model":"mixtral_8x7b","stage":"prefill","input_tokens":1026,
        "tensor_parallel":2,"expert_parallel":2,"pipeline_parallel":2,"sequence_parallel":2,
        "batch_size":6,"system_name":"H100_GPU"}),
    )
    .unwrap();
    let query_vectors = 3 * 1026 * (32 / (2 * 2));
    let q_bytes = query_vectors * 128 * 2;
    let partial_bytes = q_bytes + query_vectors * 8;
    let ring_ms = |bytes: u64| {
        execute(&json!({"command":"collective","op":3,"bytes":bytes,
        "nodes":2,"system_name":"H100_GPU"}))
        .unwrap()
        .as_f64()
        .unwrap()
    };
    close(
        value(&sweep[0], "ttft_ms"),
        value(&padded, "Latency") + 32. * (ring_ms(q_bytes) + ring_ms(partial_bytes)),
    );
    assert!(value(&sweep[0], "tpot_ms") > 0.);
}

#[test]
fn capacity_failure_is_local_to_one_point_and_bad_configs_are_rejected() {
    let mut q = workload();
    q["concurrency"] = json!([1, 65536]);
    let rows = execute(&q).unwrap();
    assert!(rows[0].get("ttft_ms").is_some());
    assert!(rows[1]["error"].as_str().unwrap().contains("fit"));
    assert!(rows[1].get("throughput_tok_s").is_none());
    q["prefill"]["ep"] = json!(2);
    assert!(execute(&q).is_err());
    q["prefill"]["ep"] = json!(1);
    q["decode"] = pool("H100_GPU");
    assert!(execute(&q).is_err());
    q["link_gib_s"] = json!(50);
    q["input_tokens"] = json!(131072);
    assert!(execute(&q).is_err());
}
