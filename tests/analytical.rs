use llm_analyzer::{
    analysis::{self, Options},
    api::execute,
    config::{Npu, Request},
    graph, inference, network,
};
use serde_json::{Value, json};
fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-12 + 1e-10 * b.abs(), "{a} != {b}")
}
fn n(v: &Value, k: &str) -> f64 {
    v[k].as_f64().unwrap()
}

#[test]
fn documented_gpt2_graph_and_catalog() {
    let q = json!({"command":"generate","scope":"layer","model":"GpT-2","input_tokens":10});
    let csv = execute(&q).unwrap();
    assert_eq!(
        csv.as_str().unwrap().lines().collect::<Vec<_>>(),
        [
            "Name,M,N,D,H,Z,Z,T",
            "QKV,2304,10,768,1,1,0,3",
            "Logit,12,10,10,64,12,3,4",
            "Attend,12,10,10,64,12,1,5",
            "Out Proj,768,10,768,1,1,0,3",
            "up+gate,3072,10,768,1,1,0,3",
            "down,768,10,3072,1,1,0,3"
        ]
    );
    let model = execute(&json!({"command":"config","model":"facebook/opt-125m"})).unwrap();
    assert_eq!(model["model"], "facebook/opt-125M");
    assert!(execute(&json!({"model":"no-such-model"})).is_err());
}

#[test]
fn nested_repeats_and_zero_token_expert() {
    let defs = "Name,M,N,D,H,Z,Z,T\nRepeat,3,1,1,1,1,1,13\nRepeat,2,1,1,1,1,1,13\nup+gate,7,0,5,1,1,0,3\nEnd Repeat,2,1,1,1,1,1,14\nEnd Repeat,3,1,1,1,1,1,14";
    let layers = graph::read_csv(defs.as_bytes()).unwrap();
    let rows = analysis::analyze(
        &layers,
        &Npu::default(),
        Options {
            batch: 2,
            beam: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let s = analysis::summary(&rows, false).unwrap();
    close(n(&s, "Unused Weights (MB)"), 7. * 5. * 2. * 6. / 1048576.);
    assert_eq!(s["Latency (msec)"], 0.);
    assert_eq!(analysis::simplify(&rows).unwrap().len(), 1);
    assert!(
        analysis::analyze(
            &layers[..4],
            &Npu::default(),
            Options {
                batch: 1,
                beam: 1,
                ..Default::default()
            }
        )
        .is_err()
    );
}
#[test]
fn roofline_scales_with_precision_and_residency() {
    let s = Npu {
        flops: 1.,
        offchip_mem_bw: 1.,
        onchip_mem_bw: 2.,
        frequency: 10.,
        compute_efficiency: 0.5,
        ..Default::default()
    };
    let layer = graph::Layer::new("dense", [3, 4, 5, 1, 1], 5, 3);
    let opt = Options {
        batch: 2,
        beam: 1,
        ..Default::default()
    };
    let rows = analysis::analyze(&[layer], &s, opt).unwrap();
    let r = &rows[0];
    close(n(r, "Num ops (MFLOP)"), 240. / 1e6);
    close(
        n(r, "Memory time (msec)"),
        (40. + 2. * 15. + 24.) / 1073741824. * 1000.,
    );
    close(n(r, "Compute time (msec)"), 240. / 1e12 / 0.5 * 1000.);
    assert_eq!(r["Bound"], "Memory");
}
#[test]
fn supports_all_csv_operator_families() {
    let csv = "Name,M,N,D,H,Z,Z,T\nfc,2,3,0,1,1,0,0\nconv2,4,2,3,5,3,3,0,1\ndwconv,4,2,3,5,3,3,0,2\nconv1,4,3,5,2,1,0,11\ntest,\"ij,jk->ik\",\"{'i':2,'j':3,'k':4}\",1,1,1,0,12";
    let rows = execute(&json!({"command":"analyze","csv":csv,"batch_size":2})).unwrap();
    for (row, ops) in rows
        .as_array()
        .unwrap()
        .iter()
        .zip([12., 2160., 540., 80., 24.])
    {
        close(n(row, "Num ops (MFLOP)"), 2. * ops / 1e6);
    }
}

#[test]
fn beam_merge_changes_only_prefix_attention() {
    let r = Request {
        stage: "decode".into(),
        input_tokens: 32,
        output_tokens: 17,
        model: json!("gpt-2"),
        ..Default::default()
    };
    let layers = graph::generate(&r, "layer").unwrap();
    let opts = Options {
        batch: 8,
        beam: 4,
        merge: true,
        profile: true,
        ..Default::default()
    };
    let rows = analysis::analyze(&layers, &Npu::default(), opts).unwrap();
    assert_eq!(rows[1]["Dimension"][0][0], 2);
    assert_eq!(rows[2]["Dimension"][0][0], 8);
}
#[test]
fn network_splits_and_merges() {
    for (phy, logic, expected) in [
        (
            vec![2, 4, 4],
            vec![4, 4, 2],
            vec![vec![2., 2.], vec![2., 2.], vec![2.]],
        ),
        (
            vec![8, 2, 3],
            vec![8, 2, 3],
            vec![vec![8.], vec![2.], vec![3.]],
        ),
        (
            vec![3, 12, 3],
            vec![9, 4, 3],
            vec![vec![3., 3.], vec![4.], vec![3.]],
        ),
        (
            vec![5, 2, 8],
            vec![10, 4, 2],
            vec![vec![5., 2.], vec![4.], vec![2.]],
        ),
        (
            vec![6, 2, 2],
            vec![3, 2, 4],
            vec![vec![3.], vec![2.], vec![2., 2.]],
        ),
    ] {
        assert_eq!(network::divide(&phy, &logic).unwrap().0, expected);
    }
    assert_eq!(
        network::merge("PP{2}_EP{4}_TP{2}", "EP", "TP").unwrap(),
        "PP{2}_TP{8}"
    );
    let net = json!({"npus_count":[2,4,4],"bandwidth":[90,50,30],"latency":[1,2,4],"topology":["Ring","Switch","Ring"]});
    let selected = network::select(&net, "TP{4}_EP{4}_PP{2}", "EP").unwrap();
    assert_eq!(selected["npus_count"], json!([2, 2]));
    assert_eq!(selected["bandwidth"], json!([50, 30]));
}
#[test]
fn offload_or_profile_insufficient_capacity() {
    let mut q = json!({"model":"gpt-2","stage":"prefill","input_tokens":128,"system_name":{"off_chip_mem_size":1}});
    assert!(execute(&q).is_err());
    q["model_profiling"] = json!(true);
    let p = execute(&q).unwrap();
    assert!(p["summary_table"][0].get("Latency (msec)").is_none());
    q["model_profiling"] = json!(false);
    q["model_offload"] = json!(true);
    let r = execute(&q).unwrap();
    assert_eq!(r["is_offload"], true);
    assert!(n(&r, "Latency") > 0.);
    assert_eq!(inference::expected_tokens(4, 1.).unwrap(), 4.);
    assert_eq!(inference::expected_tokens(4, 0.).unwrap(), 1.);
    assert!(inference::expected_tokens(4, 1.1).is_err());
}
#[test]
fn scale_sim_reads_measured_cycles() {
    use std::io::Write;
    let mut f = tempfile::NamedTempFile::new().unwrap();
    writeln!(f, "B,M,N,K,256,128\n2,4,3,5,300,600").unwrap();
    let s = Npu {
        compute_engine: "scale-sim".into(),
        scale_sim_csv: Some(f.path().to_str().unwrap().into()),
        mxu_shape: vec![256, 256],
        frequency: 300.,
        ..Default::default()
    };
    let layer = graph::Layer::new("dense", [3, 4, 5, 1, 1], 0, 3);
    let rows = analysis::analyze(
        &[layer],
        &s,
        Options {
            batch: 2,
            beam: 1,
            ..Default::default()
        },
    )
    .unwrap();
    close(n(&rows[0], "Compute cycle"), 300.);
}
