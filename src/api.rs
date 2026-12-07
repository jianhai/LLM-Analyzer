//! Stable JSON entry point used by the executable and language bindings.
use crate::{
    Result, analysis,
    config::{self, Model, Npu, Request},
    graph, inference, network,
};
use serde_json::{Value, json};
use std::io::Cursor;

fn val<T: serde::de::DeserializeOwned>(q: &Value, k: &str) -> Result<T> {
    serde_json::from_value(q[k].clone()).map_err(|e| format!("{k}: {e}"))
}
fn table(q: &Value) -> Result<Vec<Value>> {
    let v = &q["model_df"];
    if let Some(rows) = v.as_array() {
        return Ok(rows.clone());
    }
    let cols: Vec<String> = val(v, "columns")?;
    let data = v["records"].as_array().ok_or("Expected table records")?;
    data.iter()
        .map(|r| {
            let row = r
                .as_array()
                .filter(|row| row.len() == cols.len())
                .ok_or("Wrong number of columns")?;
            Ok(cols.iter().cloned().zip(row.iter().cloned()).collect())
        })
        .collect()
}
fn unit(q: &Value) -> Result<crate::unit::Unit> {
    val(q, "unit")
}
fn defaults(q: &mut Value, values: Value) {
    for (k, v) in values.as_object().unwrap() {
        if q.get(k).is_none() {
            q[k] = v.clone()
        }
    }
}
pub const IMPORT_EXAMPLE: &str = include_str!("../data/import-example.json");

pub fn execute(q: &Value) -> Result<Value> {
    if !q.is_object() {
        return Err("Expected JSON request object".into());
    }
    let cmd = q["command"].as_str().unwrap_or("model");
    match cmd {
        "catalog" if q["builtin_only"] == true => return Ok(config::CATALOG.clone()),
        "systems" if q["builtin_only"] == true => return Ok(config::SYSTEMS.clone()),
        "catalog" => return crate::registry::catalog(),
        "systems" => return crate::registry::systems(),
        "import_example" => return Ok(json!(IMPORT_EXAMPLE)),
        "imported_catalog" => return Ok(json!(crate::registry::extensions()?)),
        "import_catalog" => return crate::registry::import(&q["bundle"]),
        "delete_catalog" => {
            return crate::registry::delete(
                q["kind"]
                    .as_str()
                    .ok_or("缺少配置类型 kind（model 或 system）")?,
                q["name"]
                    .as_str()
                    .filter(|s| !s.trim().is_empty())
                    .ok_or("缺少配置名称 name")?,
                q.get("expected"),
            );
        }
        "deployment_sweep" => return crate::deployment::sweep(q),
        "config" => return config::model_config(&q["model"]),
        "npu" => return Ok(json!(Npu::resolve(&q["system_name"])?)),
        "offload" => {
            let mut n = Npu::resolve(&q["system_name"])?;
            n.offload(val(q, "required_mb")?);
            return Ok(json!(n));
        }
        "precision" => {
            let bits = q["bits"].as_str().ok_or("Expected bits")?;
            let compute = if bits.eq_ignore_ascii_case("w4a8c8") && !q["model"].is_null() {
                config::Model::resolve(&q["model"])?.w4a8c8_compute_dtype
            } else {
                None
            };
            let p = config::tensor_precision_with_compute(bits, compute)?;
            return Ok(json!([p.compute_cost, p.activation_bytes]));
        }
        "collective" => {
            let s = Npu::resolve(&q["system_name"])?;
            return Ok(json!(
                analysis::collective_seconds(
                    val(q, "op")?,
                    val(q, "bytes")?,
                    q["nodes"].as_u64().unwrap_or(1),
                    &s
                )? * 1000.
            ));
        }
        "factors" => return Ok(json!(inference::factors(val(q, "n")?))),
        "expected_tokens" => {
            return Ok(json!(inference::expected_tokens(
                val(q, "n")?,
                val(q, "probability")?
            )?));
        }
        "divide_npus_count" => {
            return Ok(json!(network::divide(
                &val::<Vec<u64>>(q, "npus_count")?,
                &val::<Vec<u64>>(q, "sizes")?
            )?));
        }
        "merge_hierarchy" => {
            return Ok(json!(network::merge(
                q["parallelism_hierarchy"]
                    .as_str()
                    .ok_or("Missing hierarchy")?,
                q["merge_dim"].as_str().unwrap_or("EP"),
                q["merge_into"].as_str().unwrap_or("TP")
            )?));
        }
        "network" => {
            return network::select(
                &q["network_config"],
                q["parallelism_hierarchy"]
                    .as_str()
                    .ok_or("Missing hierarchy")?,
                q["parallelism"].as_str().ok_or("Missing parallelism")?,
            );
        }
        "astra" => {
            let net = if q["network_config"].is_null() {
                network::default_network(&Npu::resolve(&q["system_name"])?)
            } else {
                q["network_config"].clone()
            };
            return Ok(json!(network::run_workload(
                &net,
                val(q, "op")?,
                val(q, "bytes")?,
                q.get("load_imbalance")
            )?));
        }
        "operator" => {
            let mut layers = graph::read_csv(Cursor::new(
                q["csv"].as_str().ok_or("Missing operator CSV")?,
            ))?;
            if layers.len() != 1 {
                return Err("Expected one operator row".into());
            }
            let layer = layers.pop().unwrap();
            let b = val(q, "batch_size")?;
            if q["describe"] == true {
                return analysis::describe(&layer, b);
            }
            let mut n = Npu::resolve(&q["system_name"])?;
            crate::backend::configure(&mut n)?;
            let tensors: Option<[Vec<u64>; 3]> = val(q, "tensors")?;
            let mut row = analysis::operator_row(
                &layer,
                b,
                &n,
                analysis::Options {
                    batch: b,
                    beam: 1,
                    profile: q["model_characterstics"] == true,
                    ..Default::default()
                },
                tensors.as_ref(),
                val(q, "pins")?,
            )?;
            if !q["unit"].is_null() {
                unit(q)?.convert(std::slice::from_mut(&mut row), false)?;
            }
            return Ok(row);
        }
        "sdk" => return crate::backend::sdk(q),
        "summary" => {
            let mut rows = table(q)?;
            if !q["unit"].is_null() {
                unit(q)?.convert(&mut rows, true)?
            }
            let mut result = [analysis::summary(&rows, q["model_characterstics"] == true)?];
            if !q["unit"].is_null() {
                unit(q)?.convert(&mut result, false)?
            }
            return Ok(json!(result));
        }
        "simplify" => return Ok(json!(analysis::simplify(&table(q)?)?)),
        "breakdown" => return analysis::breakdown(&table(q)?),
        "energy" => {
            return Ok(json!(analysis::energy(
                &table(q)?,
                q["power"].as_f64().unwrap_or(1000.),
                if q.get("shares").is_some() {
                    val(q, "shares")?
                } else {
                    [30., 40., 20., 10.]
                }
            )?));
        }
        _ => {}
    }
    let mut args = q.clone();
    match cmd {
        "best" | "pareto" | "minimum" | "parallelism" => {
            defaults(
                &mut args,
                json!({"model":"llama2_7b","stage":"decode","input_tokens":2000,"output_tokens":256,
                "system_name":{"real_values":true,"Flops":200,"Memory_size":32,"Memory_BW":1000,"ICN":300}}),
            );
            if q.get("Bb").is_none() && q.get("beam_size").is_none() {
                args["Bb"] = json!(1)
            }
        }
        "generate" | "components" => defaults(
            &mut args,
            json!({"model":"gpt-2","input_tokens":1024,"prefill_kv_sizes":[],"decode_kv_sizes":[]}),
        ),
        "spec_prefill" | "spec_decode" => {
            defaults(
                &mut args,
                json!({"model":"meta-llama/Llama-3.1-70B","input_tokens":1024,"output_tokens":1024}),
            );
            args["stage"] = json!(if cmd == "spec_prefill" {
                "prefill"
            } else {
                "decode"
            });
        }
        _ => {}
    }
    if cmd == "generate" && q["scope"] == "layer" && q["stage"] == "decode" {
        defaults(&mut args, json!({"output_tokens":32}));
    }
    if cmd == "model" && args.get("bits").is_none() && !args["model"].is_null() {
        let model = config::model_config(&args["model"])?;
        if let Some(default) = model.get("default_precision") {
            args["bits"] = default.clone();
        }
    }
    let r: Request = serde_json::from_value(args).map_err(|e| e.to_string())?;
    match cmd {
        "model" => inference::model(&r),
        "spec_prefill" | "spec_decode" => inference::speculative(
            &r,
            q.get("draft_model")
                .unwrap_or(&json!("meta-llama/meta-llama-3.1-8b")),
            q["num_parallel_tokens"].as_u64().unwrap_or(8),
            q["token_acceptance_rate"].as_f64().unwrap_or(0.7),
            &q["draft_system_config"],
        ),
        "generate" | "components" => {
            let layers = if cmd == "generate" {
                graph::generate(&r, q["scope"].as_str().unwrap_or("full"))?
            } else {
                graph::component(&r, q["component"].as_str().ok_or("Missing component")?)?
            };
            let mut buf = vec![];
            graph::write_csv(&layers, &mut buf)?;
            Ok(json!(String::from_utf8(buf).unwrap()))
        }
        "analyze" => {
            let layers = if let Some(csv) = q["csv"].as_str() {
                graph::read_csv(Cursor::new(csv))?
            } else if let Some(file) = q["csv_path"].as_str() {
                graph::read_csv(std::fs::File::open(file).map_err(|e| e.to_string())?)?
            } else {
                graph::generate(&r, q["scope"].as_str().unwrap_or("full"))?
            };
            let mut s = if let Some(v) = q.get("system_name") {
                Npu::resolve(v)?
            } else {
                Npu::default()
            };
            if let Some(bits) = q["bits"].as_str() {
                s.bits = bits.to_owned();
            }
            if !q["model"].is_null() {
                s.apply_model_compute_dtype(&r.model)?;
            }
            crate::backend::configure(&mut s)?;
            let options = analysis::Options {
                batch: r.batch_size,
                beam: q["beam_size"].as_u64().unwrap_or(1),
                merge: q["beam_merge"] == true,
                on_chip: q["intermediate_on_chip"] == true,
                profile: q["model_characterstics"] == true,
            };
            let mut rows = if let Some(value) = q.get("row_batches") {
                let batches: Vec<u64> =
                    serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
                if batches.len() != layers.len() {
                    return Err("Expected one batch size per row".into());
                }
                s.validate()?;
                layers
                    .iter()
                    .zip(batches)
                    .map(|(layer, batch)| {
                        analysis::operator_row(layer, batch, &s, options, None, None)
                    })
                    .collect::<Result<_>>()?
            } else {
                analysis::analyze(&layers, &s, options)?
            };
            if !q["unit"].is_null() {
                unit(q)?.convert(&mut rows, false)?
            }
            Ok(json!(rows))
        }
        "parallelism" => Ok(json!(inference::combinations(
            &Model::resolve(&r.model)?,
            q["total_nodes"].as_u64().unwrap_or(8)
        )?)),
        "best" | "pareto" => {
            let batches = if cmd == "pareto" {
                match &q["batch_list"] {
                    Value::Array(_) => val(q, "batch_list")?,
                    Value::Number(n) => vec![
                        n.as_u64()
                            .ok_or("batch_list must contain positive integers")?,
                    ],
                    _ => vec![r.batch_size],
                }
            } else {
                vec![r.batch_size]
            };
            if q.get("candidate_order").is_some() {
                return Ok(json!(inference::search_ordered(
                    &r,
                    &val::<Vec<(u64, u64)>>(q, "candidate_order")?,
                    &batches,
                    cmd == "pareto",
                    true
                )?));
            }
            Ok(json!(inference::search(
                &r,
                q["total_nodes"].as_u64().unwrap_or(8),
                &batches,
                cmd == "pareto"
            )?))
        }
        "minimum" => Ok(json!(inference::minimum(&r)?)),
        _ => Err(format!("Unknown command {cmd}")),
    }
}
