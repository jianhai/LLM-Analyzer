use serde_json::{Value, json};
use std::{path::Path, process::Command};
use tempfile::tempdir;

const EXAMPLE: &str = include_str!("../data/import-example.json");
const GLM: &str = include_str!("../data/glm-5.3-w4a8c8-ascend-910b3.json");

fn run(dir: &Path, args: &[&str]) -> Result<Value, String> {
    let output = Command::new(env!("CARGO_BIN_EXE_genz"))
        .env("GENZ_CATALOG_DIR", dir)
        .args(args)
        .output()
        .unwrap();
    if output.status.success() {
        Ok(serde_json::from_slice(&output.stdout).unwrap())
    } else {
        Err(String::from_utf8(output.stderr).unwrap())
    }
}

fn query(dir: &Path, q: Value) -> Result<Value, String> {
    run(dir, &["--json", &q.to_string()])
}

#[test]
fn glm_legacy_import_and_mixed_precision_on_910b3() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    let bundle: Value = serde_json::from_str(GLM).unwrap();
    let name = bundle["models"][0]["model"].as_str().unwrap();
    let hw = bundle["systems"][0]["name"].as_str().unwrap();
    import(dir, bundle.clone()).unwrap();
    // A registry saved by the first importer has no precision metadata.
    let mut old = run(dir, &["--list-imported"]).unwrap();
    let old_glm = old["models"][name].as_object_mut().unwrap();
    old_glm.remove("default_precision");
    old_glm.remove("w4a8c8_compute_dtype");
    std::fs::write(dir.join("catalog.json"), old.to_string()).unwrap();
    assert_eq!(
        query(dir, json!({"command":"config","model":name})).unwrap()["w4a8c8_compute_dtype"],
        "fp16"
    );
    assert_eq!(import(dir, bundle.clone()).unwrap()["skipped"], 2);
    let pool = json!({"system":hw, "tp":4, "ep":16, "pp":1, "cp":1});
    let mut sweep = json!({"command":"deployment_sweep","model":name,"prefill":pool,
        "input_tokens":1024,"output_tokens":128,"concurrency":[1,4,16,64,65536]});
    let mixed = query(dir, sweep.clone()).unwrap();
    // Per rank: embeddings + classifier, attention in 78 layers, 3 dense FFNs,
    // and 75 MoE FFNs with 16 whole routed experts each. Attention uses TP4.
    let embed = 2 * (154880 / 4) * 6144_u64;
    let attention = 78 * 4 * (64 / 4) * 192 * 6144;
    let dense = 3 * 3 * (12288 / 4) * 6144;
    let routed_shared_gate = 75 * (3 * (16 * 2048 + 2048 / 4) * 6144 + 256 * (6144 / 4));
    let weights_gib =
        (embed + attention + dense + routed_shared_gate) as f64 * 0.5 / 2_f64.powi(30);
    let kv_gib = (78 * 2 * (64 / 4) * 192 * 1024) as f64 / 2_f64.powi(30);
    for (i, batch) in [1_u64, 4, 16, 64].into_iter().enumerate() {
        assert_eq!(
            mixed[i]["prefill_layout"],
            json!({"cards":16,"attention_dp":4,"moe_dp":1,"moe_tp":1})
        );
        assert_eq!(mixed[i]["prefill_weights_gib"], weights_gib);
        assert_eq!(
            mixed[i]["prefill_kv_gib"],
            kv_gib * batch.div_ceil(4) as f64
        );
        for key in ["ttft_ms", "tpot_ms", "throughput_tok_s"] {
            assert!(mixed[i][key].as_f64().unwrap() > 0.);
        }
    }
    assert!(
        mixed[4]["error"]
            .as_str()
            .unwrap()
            .contains("prefill 显存不足")
    );
    sweep["concurrency"] = json!([1]);
    sweep["decode"] = pool.clone();
    sweep["link_gib_s"] = json!(50);
    for (bits, weight_factor, kv_factor) in
        [("int8", 2., 1.), ("W4A8C8", 1., 1.), ("int4", 1., 0.5)]
    {
        sweep["bits"] = json!(bits);
        let rows = query(dir, sweep.clone()).unwrap();
        assert_eq!(rows[0]["prefill_weights_gib"], weights_gib * weight_factor);
        assert_eq!(rows[0]["prefill_kv_gib"], kv_gib * kv_factor);
        // KV handoff uses the whole replica (all 64 KV heads).
        assert_eq!(
            rows[0]["kv_transfer_ms"],
            kv_gib * kv_factor * 4. / 50. * 1000.
        );
    }
    sweep["bits"] = json!("bf16");
    assert!(
        query(dir, sweep.clone()).unwrap()[0]["error"]
            .as_str()
            .unwrap()
            .contains("prefill 显存不足")
    );
    sweep["bits"] = json!("w4a8c8");
    sweep["prefill"]["moe_tp"] = json!(4);
    let wider = &query(dir, sweep.clone()).unwrap()[0];
    assert_eq!(wider["prefill_layout"]["cards"], 64);
    assert_eq!(wider["decode_layout"]["cards"], 16);
    let routed = 75 * 16 * 3 * 2048 * 6144_u64;
    assert_eq!(
        wider["prefill_weights_gib"],
        weights_gib - 0.5 * (routed - routed / 4) as f64 / 2_f64.powi(30)
    );
    sweep["prefill"] = pool;
    sweep["prefill"]["cp"] = json!(2);
    let context = &query(dir, sweep.clone()).unwrap()[0];
    assert_eq!(context["prefill_layout"]["cards"], 16);
    assert_eq!(context["prefill_layout"]["attention_dp"], 2);
    assert_eq!(context["prefill_kv_gib"], kv_gib / 2.);
    sweep["prefill"]["attention_dp"] = json!(1);
    assert!(query(dir, sweep).unwrap_err().contains("整除"));

    let mut req = json!({"model":name,"system_name":hw,"tensor_parallel":4,"expert_parallel":16,
        "stage":"decode","input_tokens":1024,"output_tokens":1,"Bb":1,"model_profiling":true,"return_system_state":true});
    let result = query(dir, req.clone()).unwrap();
    // Only one routed expert is active per rank here, but the other 15 remain resident.
    assert_eq!(
        result["summary_table"][0]["Unused Weights (MB)"],
        75. * 15. * 4.5
    );
    req["bits"] = json!("int4");
    let uniform = query(dir, req).unwrap();
    let shared = |v: &Value| {
        v["model_df"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["Layer Name"] == "shared up+gate")
            .unwrap()
            .clone()
    };
    assert_eq!(
        shared(&result)["Input_w (MB)"],
        shared(&uniform)["Input_w (MB)"]
    );
    assert_eq!(
        shared(&result)["Input_a (MB)"].as_f64().unwrap(),
        2. * shared(&uniform)["Input_a (MB)"].as_f64().unwrap()
    );
}

fn import(dir: &Path, bundle: Value) -> Result<Value, String> {
    query(dir, json!({"command":"import_catalog", "bundle":bundle}))
}

#[test]
fn glm_uses_fp16_compute_with_quantized_memory_in_model_and_deployment() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    let mut bundle: Value = serde_json::from_str(GLM).unwrap();
    let glm = bundle["models"][0]["model"].as_str().unwrap().to_owned();
    let mut control = bundle["models"][0].clone();
    control["model"] = json!("same-shape-int8-compute");
    control
        .as_object_mut()
        .unwrap()
        .remove("w4a8c8_compute_dtype");
    bundle["models"].as_array_mut().unwrap().push(control);
    let hw = bundle["systems"][0]["name"].clone();
    // Make decoding compute-bound as well, to exercise the timing of both pools.
    let mut slow = bundle["systems"][0].clone();
    slow["name"] = json!("compute-bound");
    slow["Flops"] = json!(0.1);
    bundle["systems"].as_array_mut().unwrap().push(slow);
    import(dir, bundle).unwrap();
    for stage in ["prefill", "decode"] {
        let mut q = json!({"model":glm,"stage":stage,"system_name":hw,"input_tokens":1024,"output_tokens":32,
            "tensor_parallel":4,"expert_parallel":16,"Bb":1});
        let fp16 = query(dir, q.clone()).unwrap();
        q["model"] = json!("same-shape-int8-compute");
        let int8 = query(dir, q).unwrap();
        for (f, i) in fp16["model_df"]
            .as_array()
            .unwrap()
            .iter()
            .zip(int8["model_df"].as_array().unwrap())
        {
            for key in [
                "Memory time (msec)",
                "Communication time (msec)",
                "Total Data (MB)",
            ] {
                assert_eq!(f[key], i[key]);
            }
            if let Some(ms) = f["Compute time (msec)"].as_f64() {
                assert!((ms - 2. * i["Compute time (msec)"].as_f64().unwrap()).abs() < 1e-10);
                let expected = f["Num ops (MFLOP)"].as_f64().unwrap() / (313. * 1000.);
                assert!((ms - expected).abs() < 1e-10);
            }
        }
    }
    let pool = json!({"system":"compute-bound","tp":4,"ep":16,"pp":1,"cp":1});
    for mtp in [Value::Null, json!({"draft_tokens":1,"acceptance_rate":0.8})] {
        let mut q = json!({"command":"deployment_sweep","model":glm,"bits":"W4A8C8","prefill":pool,"decode":pool,
            "link_gib_s":1200,"input_tokens":1024,"output_tokens":128,"concurrency":[16],"mtp":mtp});
        let fp16 = query(dir, q.clone()).unwrap();
        q["model"] = json!("same-shape-int8-compute");
        let int8 = query(dir, q).unwrap();
        for stage in ["prefill", "decode"] {
            let f = &fp16[0]["stages"][stage];
            let i = &int8[0]["stages"][stage];
            assert_eq!(f["peak_compute_tflops"], 0.1);
            assert_eq!(i["peak_compute_tflops"], 0.2);
            assert!(f["compute_tflops"].as_f64().unwrap() < i["compute_tflops"].as_f64().unwrap());
        }
        for field in ["ttft_ms", "tpot_ms"] {
            assert!(fp16[0][field].as_f64().unwrap() > int8[0][field].as_f64().unwrap());
        }
        for field in ["prefill_weights_gib", "prefill_kv_gib", "kv_transfer_ms"] {
            assert_eq!(fp16[0][field], int8[0][field]);
        }
    }
}

#[test]
fn cli_import_persists_and_named_presets_reach_both_pools() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    let file = dir.join("example.json");
    std::fs::write(&file, EXAMPLE).unwrap();
    let added = run(dir, &["--import", file.to_str().unwrap()]).unwrap();
    assert_eq!(added["models"], json!(["lab/Demo-Decoder"]));
    assert_eq!(added["systems"], json!(["Lab-Accelerator"]));
    let again = run(dir, &["--import", file.to_str().unwrap()]).unwrap();
    assert_eq!(again["skipped"], 2);
    let catalog = query(dir, json!({"command":"catalog"})).unwrap();
    assert_eq!(catalog["names"]["lab/Demo-Decoder"], "lab/Demo-Decoder");
    let cfg = query(dir, json!({"command":"config", "model":"LAB/DEMO-DECODER"})).unwrap();
    assert_eq!(cfg["head_dim"], 64);
    let hw = query(
        dir,
        json!({"command":"npu","system_name":"Lab-Accelerator"}),
    )
    .unwrap();
    assert_eq!(hw["flops"], 300.);
    assert_eq!(hw["off_chip_mem_size"], 48. * 1024.);
    assert_eq!(hw["interchip_link_latency"], 1.5);
    let pool = json!({"system":"Lab-Accelerator", "tp":1, "ep":1, "pp":1, "cp":1});
    let rows = query(dir, json!({"command":"deployment_sweep","model":"lab/Demo-Decoder","bits":"bf16",
        "prefill":pool,"decode":pool,"link_gib_s":25,"input_tokens":512,"output_tokens":32,"concurrency":[1,4]})).unwrap();
    for row in rows.as_array().unwrap() {
        assert!(row["throughput_tok_s"].as_f64().unwrap() > 0.);
        assert!(row["kv_transfer_ms"].as_f64().unwrap() > 0.);
    }
}

#[test]
fn invalid_or_conflicting_bundle_does_not_partially_commit() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    let sample: Value = serde_json::from_str(EXAMPLE).unwrap();
    for (field, value) in [
        ("Flops", json!(0)),
        ("Memory_size", json!(-4)),
        ("Memory_BW", json!("1200")),
    ] {
        let mut invalid = sample.clone();
        invalid["systems"][0][field] = value;
        assert!(import(dir, invalid).unwrap_err().contains(field));
        assert!(query(dir, json!({"command":"config", "model":"lab/Demo-Decoder"})).is_err());
    }
    let mut invalid = sample.clone();
    invalid["models"][0]["num_key_value_heads"] = json!(3);
    assert!(
        import(dir, invalid)
            .unwrap_err()
            .contains("num_key_value_heads")
    );
    let mut invalid = sample.clone();
    invalid["models"][0]["model"] = json!("GpT-2"); // reserved built-in alias
    assert!(import(dir, invalid).is_err());
    import(dir, sample.clone()).unwrap();
    let mut changed = sample;
    changed["models"][0]["model"] = json!("new-model");
    changed["systems"][0]["Flops"] = json!(301);
    assert!(import(dir, changed).unwrap_err().contains("冲突"));
    assert!(query(dir, json!({"command":"config","model":"new-model"})).is_err());
}

#[test]
fn concurrent_model_and_system_imports_preserve_both() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    let mut model = query(dir, json!({"command":"config","model":"mixtral_8x7b"})).unwrap();
    model["model"] = json!("lab/Sparse");
    let example: Value = serde_json::from_str(EXAMPLE).unwrap();
    std::thread::scope(|scope| {
        let a = scope.spawn(|| import(dir, json!({"models":[model]})).unwrap());
        let b = scope.spawn(|| import(dir, json!({"systems":example["systems"]})).unwrap());
        a.join().unwrap();
        b.join().unwrap();
    });
    let sparse = query(dir, json!({"command":"config","model":"lab/sparse"})).unwrap();
    assert_eq!(sparse["expert_top_k"], model["expert_top_k"]);
    assert_eq!(sparse["num_experts"], 8);
    let systems = query(dir, json!({"command":"systems"})).unwrap();
    assert_eq!(systems["Lab-Accelerator"]["Memory_size"], 48.);
}

#[test]
fn exported_genz_models_can_be_used_as_import_templates() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    let catalog = query(dir, json!({"command":"catalog"})).unwrap();
    let mut models = Vec::new();
    for (name, cfg) in catalog["configs"].as_object().unwrap() {
        let mut copy = cfg.clone();
        copy["model"] = json!(format!("copy/{name}"));
        models.push(copy);
    }
    let count = models.len();
    let path = dir.join("copies.json");
    std::fs::write(&path, json!({"models":models}).to_string()).unwrap();
    let result = run(dir, &["--import", path.to_str().unwrap()]).unwrap();
    assert_eq!(result["models"].as_array().unwrap().len(), count);
}

#[test]
fn delete_releases_only_the_named_entry_and_rejects_stale_selections() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    let mut batch: Value = serde_json::from_str(EXAMPLE).unwrap();
    batch["systems"][0]["name"] = batch["models"][0]["model"].clone();
    let name = "lab/Demo-Decoder";
    import(dir, batch.clone()).unwrap();
    let before = run(dir, &["--list-imported"]).unwrap();
    assert_eq!(
        run(dir, &["--delete", "model", "LAB/DEMO-DECODER"]).unwrap()["name"],
        name
    );
    assert!(query(dir, json!({"command":"config", "model":name})).is_err());
    assert!(run(dir, &["--delete", "model", name]).is_err());
    assert_eq!(
        run(dir, &["--list-imported"]).unwrap()["systems"],
        before["systems"]
    );

    batch["models"][0]["num_decoder_layers"] = json!(8);
    import(dir, batch).unwrap();
    let stale = json!({"command":"delete_catalog","kind":"model","name":name,
        "expected":before["models"][name]});
    assert!(query(dir, stale).unwrap_err().contains("更改"));
    assert_eq!(
        query(dir, json!({"command":"config","model":name})).unwrap()["num_decoder_layers"],
        8
    );
    assert!(
        run(dir, &["--delete", "model", "GpT-2"])
            .unwrap_err()
            .contains("内置")
    );
    assert!(
        run(dir, &["--delete", "system", "H100_GPU"])
            .unwrap_err()
            .contains("内置")
    );
    assert!(run(dir, &["--delete", "other", name]).is_err());

    let other =
        json!({"systems":[{"name":"Other","Flops":4,"Memory_size":8,"Memory_BW":9,"ICN":2}]});
    std::thread::scope(|scope| {
        let add = scope.spawn(|| import(dir, other).unwrap());
        let remove = scope.spawn(|| run(dir, &["--delete", "system", name]).unwrap());
        add.join().unwrap();
        remove.join().unwrap();
    });
    assert!(query(dir, json!({"command":"npu","system_name":name})).is_err());
    let current = run(dir, &["--list-imported"]).unwrap();
    assert!(current["models"].get(name).is_some());
    assert!(current["systems"].get("Other").is_some());
}

#[test]
fn renamed_default_catalog_preserves_presets_and_respects_explicit_directory() {
    let tmp = tempdir().unwrap();
    let previous = tmp.path().join("rust-genz");
    let current = tmp.path().join("llm-analyzer");
    let bundle: Value = serde_json::from_str(EXAMPLE).unwrap();
    import(&previous, bundle).unwrap();

    let default_cli = |args: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_genz"))
            .env_remove("GENZ_CATALOG_DIR")
            .env("XDG_DATA_HOME", tmp.path())
            .args(args)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice::<Value>(&output.stdout).unwrap()
    };

    let original = run(&previous, &["--list-imported"]).unwrap();
    assert_eq!(default_cli(&["--list-imported"]), original);
    assert!(
        run(&current, &["--list-imported"]).unwrap()["models"]
            .as_object()
            .unwrap()
            .is_empty()
    );

    default_cli(&["--delete", "model", "lab/Demo-Decoder"]);
    let renamed = default_cli(&["--list-imported"]);
    assert!(renamed["models"].as_object().unwrap().is_empty());
    assert_eq!(renamed["systems"], original["systems"]);
    assert_eq!(run(&current, &["--list-imported"]).unwrap(), renamed);
    assert_eq!(run(&previous, &["--list-imported"]).unwrap(), original);
}
