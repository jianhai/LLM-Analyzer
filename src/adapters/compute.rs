//! Optional characterization backends. SDK calls use a persistent worker per thread.
use genz_core::{
    Result,
    analysis::{GIB, collective_seconds},
    config::Npu,
    graph::Layer,
};
use serde_json::{Value, json};
use std::{
    cell::RefCell,
    collections::HashMap,
    io::{BufRead, BufReader, Write},
    path::PathBuf,
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    time::SystemTime,
};

struct Worker {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
}
impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
impl Worker {
    fn new() -> Result<Self> {
        let python = std::env::var_os("GENZ_BACKEND_PYTHON").unwrap_or_else(|| "python3".into());
        let mut child = Command::new(python)
            .args([
                "-u",
                "-c",
                include_str!("../../python/genz_adapters/sdk.py"),
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| format!("launch external SDK worker: {e}"))?;
        Ok(Self {
            input: child.stdin.take().unwrap(),
            output: BufReader::new(child.stdout.take().unwrap()),
            child,
        })
    }
    fn query(&mut self, q: &Value) -> Result<Value> {
        writeln!(self.input, "{q}").map_err(|e| e.to_string())?;
        let mut line = String::new();
        self.output
            .read_line(&mut line)
            .map_err(|e| e.to_string())?;
        let response: Value =
            serde_json::from_str(&line).map_err(|e| format!("invalid SDK response: {e}"))?;
        if let Some(e) = response["error"].as_str() {
            return Err(e.into());
        }
        Ok(response["ok"].clone())
    }
}
thread_local! {static WORKER:RefCell<Option<Worker>>=const {RefCell::new(None)};}
pub fn sdk(q: &Value) -> Result<Value> {
    WORKER.with_borrow_mut(|slot| {
        if let Some(worker) = slot
            && worker
                .child
                .try_wait()
                .map_err(|e| e.to_string())?
                .is_some()
        {
            *slot = None;
        }
        if slot.is_none() {
            *slot = Some(Worker::new()?)
        }
        slot.as_mut().unwrap().query(q)
    })
}
pub fn configure(s: &mut Npu) -> Result<()> {
    if s.compute_engine.eq_ignore_ascii_case("profiled-ops") {
        let gpu = sdk(&json!({"method":"spec","hardware":s.system_name}))?;
        s.offchip_mem_bw = gpu["mem_bw"].as_f64().ok_or("missing mem_bw")? / GIB;
        s.off_chip_mem_size =
            Some(gpu["mem_capacity"].as_f64().ok_or("missing mem_capacity")? / 1048576.);
    }
    Ok(())
}
type Cycles = HashMap<[u64; 4], [f64; 2]>;
thread_local! {static SCALES:RefCell<HashMap<PathBuf,(SystemTime,Cycles)>>=RefCell::default();}
fn scale(s: &Npu, l: &Layer, b: u64, ideal: f64) -> Result<f64> {
    let key = match (l.kind, l.dims.as_slice()) {
        (3, [m, n, k, ..]) => [b, *n, *m, *k],
        (4 | 9, [h, m, n, d, ..]) => [b * h, *m, *n, *d],
        (5 | 10, [h, m, n, d, ..]) => [b * h, *m, *d, *n],
        _ => return Ok(ideal),
    };
    let path = PathBuf::from(
        s.scale_sim_csv
            .clone()
            .or_else(|| std::env::var("GENZ_SCALE_SIM_CSV").ok())
            .ok_or("set scale_sim_csv or GENZ_SCALE_SIM_CSV")?,
    );
    let changed = std::fs::metadata(&path)
        .and_then(|m| m.modified())
        .map_err(|e| e.to_string())?;
    SCALES.with_borrow_mut(|cache| {
        if cache.get(&path).map(|v| v.0) != Some(changed) {
            let mut r = csv::Reader::from_path(&path).map_err(|e| e.to_string())?;
            let mut table = Cycles::new();
            for row in r.deserialize::<HashMap<String, String>>() {
                let row = row.map_err(|e| e.to_string())?;
                let field = |k: &str| {
                    row.get(k)
                        .ok_or_else(|| format!("Missing SCALE-Sim column {k}"))
                };
                let dim = |k: &str| field(k)?.parse::<u64>().map_err(|e| e.to_string());
                let cycles = |k: &str| field(k)?.parse::<f64>().map_err(|e| e.to_string());
                table
                    .entry([dim("B")?, dim("M")?, dim("N")?, dim("K")?])
                    .or_insert([cycles("256")?, cycles("128")?]);
            }
            cache.insert(path.clone(), (changed, table));
        }
        let row = cache[&path]
            .1
            .get(&key)
            .ok_or_else(|| format!("No SCALE-Sim runtime for {key:?}"))?;
        let cycles = match s.mxu_shape.as_slice() {
            [256, 256] => row[0],
            [4, 128, 128] => row[1],
            [16, 64, 64] if l.kind == 3 => row[1],
            [16, 64, 64] => return Ok(ideal * 20.),
            _ => return Err("Unsupported SCALE-Sim MXU shape".into()),
        };
        Ok(cycles / (s.frequency * 1e6))
    })
}
pub fn compute(s: &Npu, l: &Layer, b: u64, ideal: f64, dimension: &Value) -> Result<f64> {
    if s.compute_engine.eq_ignore_ascii_case("genz") {
        return Ok(ideal);
    }
    if s.compute_engine.eq_ignore_ascii_case("scale-sim") {
        return scale(s, l, b, ideal);
    }
    if !matches!(l.kind, 3..=6 | 9 | 10) {
        return Ok(ideal);
    }
    let q = if s.compute_engine.eq_ignore_ascii_case("real-hw") {
        let Some(request) = cuda_request(l, dimension)? else {
            return Ok(ideal);
        };
        request
    } else if s.compute_engine.eq_ignore_ascii_case("profiled-ops") {
        return profiled(s, l, b);
    } else {
        return Err(format!("Unknown compute engine {}", s.compute_engine));
    };
    sdk(&q)?
        .as_f64()
        .ok_or_else(|| "Invalid SDK latency".into())
}
fn cuda_request(l: &Layer, dimension: &Value) -> Result<Option<Value>> {
    let (eq, a, w) = match l.kind {
        3 if l.dims[1] != l.dims[2] => {
            return Err("real-HW GEMM requires matching input and contraction dimensions".into());
        }
        3 => (
            "bik,kj->bij",
            dimension[0][0].clone(),
            json!([l.dims[2], l.dims[0]]),
        ),
        4 | 9 => (
            "bhmd,bknd->bhmn",
            dimension[0].clone(),
            dimension[1].clone(),
        ),
        5 | 10 => (
            "bhmn,bknd->bhmd",
            dimension[0].clone(),
            dimension[1].clone(),
        ),
        _ => return Ok(None),
    };
    Ok(Some(
        json!({"method":"cuda","equation":eq,"a":a,"b":w,"repeats":5}),
    ))
}
fn profiled(s: &Npu, l: &Layer, b: u64) -> Result<f64> {
    let q = json!({"method":"runtime","hardware":s.system_name,"bits":s.profiled_bits.as_ref().unwrap_or(&s.bits),"kind":l.kind,"dims":l.dims,"batch":b,"collective":l.residency});
    sdk(&q)?
        .as_f64()
        .ok_or_else(|| "Invalid SDK latency".into())
}
pub fn communication(s: &Npu, l: &Layer, b: u64, element: f64) -> Result<f64> {
    let nodes = *l.dims.last().ok_or("Missing node count")?;
    let bytes = b as f64 * l.dims[0] as f64 * l.dims[1] as f64 * element;
    match s.collective_strategy.as_str() {
        "GenZ" => collective_seconds(l.residency, bytes, nodes, s),
        "ASTRA-SIM" => super::astra::astra_seconds(s, l.residency, bytes, nodes),
        "profiled-ops" => profiled(s, l, b),
        _ => Err(format!(
            "Unknown collective strategy {}",
            s.collective_strategy
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cuda_einsum_inputs_match_reference_layouts() {
        for (kind, dims, shape, equation, b) in [
            (
                3,
                [8, 16, 16, 1, 1],
                json!([[[2, 16, 16], [8, 16], [2, 16, 8]]]),
                "bik,kj->bij",
                json!([16, 8]),
            ),
            (
                4,
                [8, 4, 9, 16, 2],
                json!([[2, 8, 4, 16], [2, 2, 9, 16], [2, 8, 4, 9]]),
                "bhmd,bknd->bhmn",
                json!([2, 2, 9, 16]),
            ),
            (
                5,
                [8, 4, 9, 16, 2],
                json!([[2, 8, 4, 9], [2, 2, 9, 16], [2, 8, 4, 16]]),
                "bhmn,bknd->bhmd",
                json!([2, 2, 9, 16]),
            ),
        ] {
            let layer = Layer::new("op", dims, 0, kind);
            let q = cuda_request(&layer, &shape).unwrap().unwrap();
            assert_eq!(&q["a"], if kind == 3 { &shape[0][0] } else { &shape[0] });
            assert_eq!(q["b"], b);
            assert_eq!(q["equation"], equation);
            assert_eq!(q["repeats"], 5);
        }
        assert!(cuda_request(&Layer::new("op", [8, 3, 16, 1, 1], 0, 3), &Value::Null).is_err());
    }
}
