//! Placement of logical parallelism across the physical network and ASTRA-sim traces.
use crate::{Result, analysis::collective_seconds, config::Npu};
use prost::Message;
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, process::Command};

pub fn hierarchy(s: &str) -> Result<Vec<(String, u64)>> {
    let mut out = vec![];
    for part in s.split('_') {
        let (name, size) = part
            .strip_suffix('}')
            .and_then(|s| s.split_once('{'))
            .ok_or("Invalid parallelism hierarchy")?;
        let n = size.parse::<u64>().map_err(|e| e.to_string())?;
        if n == 0 || name.is_empty() || out.iter().any(|(x, _)| x == name) {
            return Err("Invalid hierarchy dimension".into());
        }
        out.push((name.into(), n))
    }
    Ok(out)
}
pub fn merge(s: &str, dim: &str, into: &str) -> Result<String> {
    let mut dims = hierarchy(s)?;
    let idx = dims
        .iter()
        .position(|(x, _)| x == dim)
        .ok_or("Missing merge dimension")?;
    let (_, n) = dims.remove(idx);
    let dest = dims
        .iter_mut()
        .find(|(x, _)| x == into)
        .ok_or("Missing destination dimension")?;
    dest.1 = dest.1.checked_mul(n).ok_or("hierarchy overflow")?;
    Ok(dims
        .iter()
        .map(|(x, n)| format!("{x}{{{n}}}"))
        .collect::<Vec<_>>()
        .join("_"))
}
pub type Division = (Vec<Vec<f64>>, Vec<Vec<usize>>);
pub fn divide(physical: &[u64], logical: &[u64]) -> Result<Division> {
    if physical.contains(&0) || logical.contains(&0) {
        return Err("node counts must be positive".into());
    }
    let mut remain: Vec<f64> = physical.iter().map(|n| *n as f64).collect();
    let mut i = 0;
    let mut sizes = vec![];
    let mut indexes = vec![];
    for &count in logical {
        let mut used = 1.;
        let (mut part, mut indices) = (vec![], vec![]);
        while used < count as f64 {
            let available = remain
                .get_mut(i)
                .ok_or("insufficient physical dimensions")?;
            let need = count as f64 / used;
            indices.push(i);
            if *available <= need {
                part.push(*available);
                used *= *available;
                i += 1
            } else {
                part.push(need);
                *available /= need;
                break;
            }
        }
        sizes.push(part);
        indexes.push(indices);
    }
    Ok((sizes, indexes))
}
pub fn select(net: &Value, s: &str, dim: &str) -> Result<Value> {
    let dims = hierarchy(s)?;
    let idx = dims
        .iter()
        .position(|(x, _)| x == dim)
        .ok_or("Missing parallelism dimension")?;
    let logical: Vec<_> = dims.iter().map(|x| x.1).collect();
    let physical: Vec<u64> =
        serde_json::from_value(net["npus_count"].clone()).map_err(|e| e.to_string())?;
    if physical.iter().map(|x| *x as u128).product::<u128>()
        != logical.iter().map(|x| *x as u128).product::<u128>()
    {
        return Err("Network and hierarchy node counts differ".into());
    }
    let (sizes, index) = divide(&physical, &logical)?;
    let mut result = json!({});
    for (k, values) in net.as_object().ok_or("Expected network config object")? {
        if k == "dimensions-count" {
            continue;
        }
        result[k] = if k == "npus_count" {
            json!(sizes[idx].iter().map(|x| *x as u64).collect::<Vec<_>>())
        } else {
            let values = values.as_array().ok_or("Expected dimension array")?;
            json!(
                index[idx]
                    .iter()
                    .map(|i| values
                        .get(*i)
                        .cloned()
                        .ok_or_else(|| format!("Missing {k} dimension {i}")))
                    .collect::<Result<Vec<_>>>()?
            )
        }
    }
    result["dimensions-count"] = json!(index[idx].len());
    Ok(result)
}

// Length-delimited Chakra ET records. The protobuf field numbers are defined by
// Chakra schema/protobuf/et_def.proto; MICRO traces contain a single collective.
#[derive(Clone, PartialEq, Message)]
struct Metadata {
    #[prost(string, tag = "1")]
    version: String,
}
#[derive(Clone, PartialEq, Message)]
struct Node {
    #[prost(uint64, tag = "1")]
    id: u64,
    #[prost(string, tag = "2")]
    name: String,
    #[prost(int32, tag = "3")]
    kind: i32,
    #[prost(message, repeated, tag = "10")]
    attrs: Vec<Attribute>,
}
#[derive(Clone, PartialEq, Message)]
struct Attribute {
    #[prost(string, tag = "1")]
    name: String,
    #[prost(oneof = "AttrValue", tags = "9,27")]
    value: Option<AttrValue>,
}
#[derive(Clone, PartialEq, prost::Oneof)]
enum AttrValue {
    #[prost(int64, tag = "9")]
    Integer(i64),
    #[prost(bool, tag = "27")]
    Bool(bool),
}

pub fn run_astra(net: &Value, op: u64, size: f64) -> Result<BTreeMap<String, u64>> {
    run_workload(net, op, size, None)
}
/// Optional nonuniform AllToAll uses the Chakra generator extension used by GenZ.
pub fn run_workload(
    net: &Value,
    op: u64,
    size: f64,
    imbalance: Option<&Value>,
) -> Result<BTreeMap<String, u64>> {
    let (name, code) = match op {
        1 => ("ALLREDUCE", 0),
        2 => ("ALLTOALL", 6),
        3 => ("ALLGATHER", 2),
        4 => ("REDUCESCATTER", 7),
        _ => return Err("Unsupported ASTRA collective".into()),
    };
    let counts: Vec<u64> =
        serde_json::from_value(net["npus_count"].clone()).map_err(|e| e.to_string())?;
    let nodes = counts
        .iter()
        .try_fold(1u64, |a, n| a.checked_mul(*n))
        .ok_or("ASTRA node count overflow")?;
    if counts.is_empty() || counts.contains(&0) {
        return Err("ASTRA requires an active network dimension".into());
    }
    let topology = net["topology"].as_array().ok_or("Missing topology")?;
    let impls = topology
        .iter()
        .map(|t| match t.as_str() {
            Some("Ring") => Ok("ring"),
            Some("FullyConnected") => Ok("direct"),
            Some("Switch") => Ok("halvingDoubling"),
            _ => Err("Invalid topology".to_string()),
        })
        .collect::<Result<Vec<_>>>()?;
    if impls.len() != counts.len()
        || ["bandwidth", "latency"]
            .iter()
            .any(|k| net[*k].as_array().map(Vec::len) != Some(counts.len()))
    {
        return Err("Inconsistent network dimensions".into());
    }
    let dir = tempfile::tempdir().map_err(|e| e.to_string())?;
    let path = dir.path();
    let size = if op == 3 { size / nodes as f64 } else { size } as i64;
    let attrs = vec![
        ("comm_type", AttrValue::Integer(code)),
        ("comm_size", AttrValue::Integer(size)),
        ("is_cpu_op", AttrValue::Bool(false)),
    ];
    let attrs = attrs
        .into_iter()
        .map(|(k, v)| Attribute {
            name: k.into(),
            value: Some(v),
        })
        .collect::<Vec<_>>();
    if op == 2 && imbalance.is_some_and(|v| !v.is_null()) {
        // The upstream imbalance branch always runs its four-rank, 64 MiB
        // fixture, regardless of the supplied payload or weight values.
        let python = std::env::var_os("GENZ_CHAKRA_PYTHON").unwrap_or_else(|| "python3".into());
        fs::create_dir(path.join("raw")).map_err(|e| e.to_string())?;
        let generator = concat!(
            "import runpy, sys\n",
            "sys.argv = ['generator','--output','raw/collective','--num_npus','4',",
            "'--default_comm_size','67108864','--default_load_imbalance','0.1 0.2 0.3 0.4']\n",
            "runpy.run_module('chakra.src.generator.generator',run_name='__main__')\n",
            "sys.argv = ['fix','--input_folder','raw','--output_folder','.']\n",
            include_str!("../python/GenZ/Astra_sim/fix_chakra_traces.py")
        );
        let result = Command::new(python)
            .current_dir(path)
            .args(["-c", generator])
            .output()
            .map_err(|e| format!("start extended Chakra generator: {e}"))?;
        if !result.status.success() {
            return Err(format!(
                "extended Chakra generator failed: {}",
                String::from_utf8_lossy(&result.stderr)
            ));
        }
        for id in 0..nodes {
            if !path.join(format!("collective.{id}.et")).is_file() {
                return Err(format!("Missing generated trace for rank {id}"));
            }
        }
    } else {
        for id in 0..nodes {
            let mut buf = Metadata {
                version: "1.0.2".into(),
            }
            .encode_length_delimited_to_vec();
            Node {
                id,
                name: format!("COMM_COLL_NODE_DUMMYNAME_{name}"),
                kind: 7,
                attrs: attrs.clone(),
            }
            .encode_length_delimited(&mut buf)
            .map_err(|e| e.to_string())?;
            fs::write(path.join(format!("collective.{id}.et")), buf).map_err(|e| e.to_string())?;
        }
    }
    let mut system: Value =
        serde_json::from_str(include_str!("../data/astra_system.json")).unwrap();
    for key in [
        "all-reduce-implementation",
        "all-gather-implementation",
        "reduce-scatter-implementation",
    ] {
        system[key] = json!(impls)
    }
    for (name, config) in [
        ("system.json", system),
        ("memory.json", json!({"memory-type":"NO_MEMORY_EXPANSION"})),
        ("network.yml", net.clone()),
    ] {
        fs::write(path.join(name), config.to_string()).map_err(|e| e.to_string())?;
    }
    let bin = std::env::var_os("GENZ_ASTRA_BIN").unwrap_or_else(|| "AnalyticalAstra".into());
    let output = Command::new(bin)
        .current_dir(path)
        .args([
            "--workload-configuration=collective",
            "--system-configuration=system.json",
            "--network-configuration=network.yml",
            "--remote-memory-configuration=memory.json",
        ])
        .output()
        .map_err(|e| format!("launch ASTRA-sim (GENZ_ASTRA_BIN): {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "ASTRA-sim {}: {} {}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let mut times = BTreeMap::new();
    for line in String::from_utf8_lossy(&output.stdout).lines() {
        if let Some((before, after)) = line.split_once("] finished,")
            && let (Some((_, id)), Some(t)) =
                (before.rsplit_once('['), after.split_whitespace().next())
        {
            times.insert(
                id.to_owned(),
                t.parse().map_err(|_| "Invalid ASTRA cycle count")?,
            );
        }
    }
    if times.len() as u64 != nodes {
        return Err(format!(
            "ASTRA reported {} of {nodes} node completions",
            times.len()
        ));
    }
    Ok(times)
}
pub fn default_network(s: &Npu) -> Value {
    json!({"npus_count":[s.num_nodes],"topology":[s.topology],"bandwidth":[s.interchip_link_bw],"latency":[s.interchip_link_latency*1000.]})
}
pub fn astra_seconds(s: &Npu, op: u64, bytes: f64, nodes: u64) -> Result<f64> {
    let net = if s.network_config.is_null() {
        default_network(s)
    } else {
        let dim = match op {
            1 | 3 => "TP",
            2 => "EP",
            5 => "PP",
            4 => "TP",
            _ => return Err("Unknown ASTRA collective".into()),
        };
        let mut order = s.parallelism_hierarchy.clone();
        if matches!(op, 1 | 3)
            && !hierarchy(&order)?
                .iter()
                .any(|(d, n)| d == "TP" && *n == nodes)
        {
            order = merge(&order, "EP", "TP")?
        }
        select(&s.network_config, &order, dim)?
    };
    if op == 5 {
        let counts: Vec<u64> =
            serde_json::from_value(net["npus_count"].clone()).map_err(|e| e.to_string())?;
        let link = |i: usize| -> Result<f64> {
            let s = Npu {
                interchip_link_bw: net["bandwidth"][i].as_f64().ok_or("Missing bandwidth")?,
                interchip_link_latency: net["latency"][i].as_f64().ok_or("Missing latency")?,
                ..Default::default()
            };
            collective_seconds(5, bytes, 2, &s)
        };
        return match counts.as_slice() {
            [a, b, ..] => Ok(
                (link(0)? * ((*a - 1) * b) as f64 + link(1)? * (*b - 1) as f64)
                    / (*a * b - 1) as f64,
            ),
            [_] => link(0),
            _ => Err("Empty pipeline network".into()),
        };
    }
    if nodes == 1 || bytes == 0. {
        return Ok(0.);
    }
    Ok(*run_astra(&net, op, bytes)?.values().max().unwrap() as f64 / 1e9)
}
