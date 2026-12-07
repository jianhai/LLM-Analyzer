use serde_json::{Value, json};
use std::{path::Path, process::Command};
use tempfile::tempdir;

const EXAMPLE: &str = include_str!("../data/import-example.json");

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

fn import(dir: &Path, bundle: Value) -> Result<Value, String> {
    query(dir, json!({"command":"import_catalog", "bundle":bundle}))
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
