//! CPython entry points for sub-microsecond graph and communication operations.
use llm_analyzer::{
    analysis,
    config::{DecodeContext, Model, Npu},
    graph::{self, Layer},
    inference, network,
};
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyList, PyTuple};
use serde_json::Value;

fn error(e: impl ToString) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn py_value(py: Python<'_>, v: Value) -> PyResult<Py<PyAny>> {
    match v {
        Value::Null => Ok(py.None()),
        Value::Number(n) => {
            if let Some(i) = n.as_u64() {
                i.into_py_any(py)
            } else if let Some(i) = n.as_i64() {
                i.into_py_any(py)
            } else {
                n.as_f64().unwrap().into_py_any(py)
            }
        }
        Value::String(s) => s.into_py_any(py),
        Value::Bool(b) => b.into_py_any(py),
        Value::Array(items) => {
            let list = PyList::empty(py);
            for item in items {
                list.append(py_value(py, item)?)?;
            }
            Ok(list.into_any().unbind())
        }
        Value::Object(items) => {
            let dict = PyDict::new(py);
            for (key, value) in items {
                dict.set_item(key, py_value(py, value)?)?;
            }
            Ok(dict.into_any().unbind())
        }
    }
}

#[pyclass]
struct NativeOperator {
    layer: Layer,
    batch: u64,
}
#[pymethods]
impl NativeOperator {
    #[new]
    fn new(name: String, batch: u64, dims: Vec<u64>, residency: u64, kind: u64) -> Self {
        Self {
            layer: Layer {
                name,
                dims,
                residency,
                kind,
                einsum: None,
            },
            batch,
        }
    }
    #[staticmethod]
    fn from_csv(csv: &str, batch: u64) -> PyResult<Self> {
        let mut layers = graph::read_csv(csv.as_bytes()).map_err(error)?;
        if layers.len() != 1 {
            return Err(error("Expected exactly one operator"));
        }
        Ok(Self {
            layer: layers.pop().unwrap(),
            batch,
        })
    }
    fn describe(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let desc = analysis::operator_description(&self.layer, self.batch).map_err(error)?;
        let [a, w, c] = desc.tensors;
        let tensors = (
            PyTuple::new(py, a)?,
            PyTuple::new(py, w)?,
            PyTuple::new(py, c)?,
        );
        let fields = PyDict::new(py);
        fields.set_item("tensors", tensors)?;
        fields.set_item("macs", desc.macs)?;
        fields.set_item("length", desc.length)?;
        fields.set_item("gemms", desc.gemms)?;
        fields.set_item("communication_data", desc.communication_data)?;
        if matches!(self.layer.kind, 6 | 13 | 14) {
            fields.set_item("dimension", py_value(py, desc.dimension)?)?;
        }
        Ok(fields.into_any().unbind())
    }
    fn report(
        &self,
        py: Python<'_>,
        system: &str,
        tensors: [Vec<u64>; 3],
        pins: [bool; 3],
        profile: bool,
        unit: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        let device: Npu = serde_json::from_str(system).map_err(error)?;
        device.validate().map_err(error)?;
        let options = analysis::Options {
            batch: self.batch,
            beam: 1,
            profile,
            ..Default::default()
        };
        let mut row = analysis::operator_row(
            &self.layer,
            self.batch,
            &device,
            options,
            Some(&tensors),
            Some(pins),
        )
        .map_err(error)?;
        if let Some(unit) = unit {
            let unit: llm_analyzer::unit::Unit = serde_json::from_str(unit).map_err(error)?;
            unit.convert(std::slice::from_mut(&mut row), false)
                .map_err(error)?;
        }
        py_value(py, row)
    }
}

#[pyfunction]
fn collective_time(op: u64, data: f64, nodes: u64, link: f64, bw: f64) -> PyResult<f64> {
    Ok(analysis::collective_on_link(op, data, nodes, link, bw).map_err(error)? * 1000.)
}

#[pyfunction]
fn factors(n: u64) -> Vec<u64> {
    inference::factors(n)
}

#[pyfunction]
fn expected_tokens(n: u64, x: f64) -> PyResult<f64> {
    inference::expected_tokens(n, x).map_err(error)
}

#[pyfunction]
fn candidates(heads: u64, layers: u64, nodes: u64) -> PyResult<Vec<(u64, u64)>> {
    Ok(inference::parallelism_candidates(heads, layers, nodes)
        .map_err(error)?
        .into_iter()
        .rev()
        .collect())
}

#[pyfunction]
fn offload_bandwidth(required: f64, capacity: f64, bandwidth: f64, external: f64) -> f64 {
    llm_analyzer::config::offload_bandwidth(required, capacity, bandwidth, external)
}

#[pyfunction]
fn divide_nodes(physical: Vec<u64>, logical: Vec<u64>) -> PyResult<network::Division> {
    network::divide(&physical, &logical).map_err(error)
}

#[pyfunction]
fn merge_hierarchy(hierarchy: &str, dim: &str, into: &str) -> PyResult<String> {
    network::merge(hierarchy, dim, into).map_err(error)
}

#[pyfunction]
fn select_network(py: Python<'_>, config: &str, hierarchy: &str, dim: &str) -> PyResult<Py<PyAny>> {
    let net = serde_json::from_str(config).map_err(error)?;
    py_value(py, network::select(&net, hierarchy, dim).map_err(error)?)
}

#[pyfunction]
fn get_message_pass_time(py: Python<'_>, data: f64, system: &Bound<'_, PyAny>) -> PyResult<f64> {
    if data == 0. {
        return Ok(0.);
    }
    let link = system
        .getattr(pyo3::intern!(py, "interchip_link_latency"))?
        .extract()?;
    let bw = system
        .getattr(pyo3::intern!(py, "interchip_link_bw"))?
        .extract()?;
    Ok(analysis::collective_on_link(5, data, 1, link, bw).map_err(error)? * 1000.)
}

struct Codes {
    ops: Py<PyTuple>,
    residency: Py<PyTuple>,
    collectives: Py<PyTuple>,
}
static CODES: PyOnceLock<Codes> = PyOnceLock::new();
#[pyfunction]
fn set_codes(py: Python<'_>, ops: Py<PyTuple>, residency: Py<PyTuple>, collectives: Py<PyTuple>) {
    let _ = CODES.set(
        py,
        Codes {
            ops,
            residency,
            collectives,
        },
    );
}

fn fixed_row<'py>(
    py: Python<'py>,
    codes: &Codes,
    name: Bound<'py, PyAny>,
    [m, n, d, h, z]: [u64; 5],
    location: u64,
    kind: u64,
) -> PyResult<Bound<'py, PyList>> {
    let residency = if kind == 6 {
        &codes.collectives
    } else {
        &codes.residency
    };
    PyList::new(
        py,
        [
            name,
            m.into_bound_py_any(py)?,
            n.into_bound_py_any(py)?,
            d.into_bound_py_any(py)?,
            h.into_bound_py_any(py)?,
            z.into_bound_py_any(py)?,
            residency.bind(py).get_item(location as usize)?,
            codes.ops.bind(py).get_item(kind as usize)?,
        ],
    )
}

fn py_layers(py: Python<'_>, layers: Vec<Layer>) -> PyResult<Bound<'_, PyList>> {
    let codes = CODES
        .get(py)
        .ok_or_else(|| error("Layer codes are not initialized"))?;
    let result = PyList::empty(py);
    for layer in layers {
        let row = if let Some((equation, vars)) = layer.einsum {
            let row = PyList::empty(py);
            row.append(layer.name)?;
            row.append(equation)?;
            let dimensions = PyDict::new(py);
            for (key, value) in vars {
                dimensions.set_item(key, py_value(py, value)?)?;
            }
            row.append(dimensions)?;
            for _ in 0..3 {
                row.append(1)?;
            }
            row.append(
                codes
                    .residency
                    .bind(py)
                    .get_item(layer.residency as usize)?,
            )?;
            row.append(codes.ops.bind(py).get_item(layer.kind as usize)?)?;
            row
        } else {
            let dims = layer
                .dims
                .as_slice()
                .try_into()
                .map_err(|_| error("Expected five dimensions in a generated component"))?;
            fixed_row(
                py,
                codes,
                layer.name.into_bound_py_any(py)?,
                dims,
                layer.residency,
                layer.kind,
            )?
        };
        result.append(row)?;
    }
    Ok(result)
}
#[pyfunction]
fn embedding(
    py: Python<'_>,
    hidden: u64,
    vocab: u64,
    tp: u64,
    sp: u64,
    tokens: u64,
    output: bool,
) -> PyResult<Bound<'_, PyList>> {
    if tp == 0 || sp == 0 {
        return Err(error("Parallelism must be positive"));
    }
    let codes = CODES
        .get(py)
        .ok_or_else(|| error("Layer codes are not initialized"))?;
    let result = PyList::empty(py);
    for record in graph::embedding_rows(hidden, vocab, tp, sp, tokens, output) {
        let name = match record.name {
            "embeddings" => pyo3::intern!(py, "embeddings"),
            "classifier" => pyo3::intern!(py, "classifier"),
            "Emb_AR" => pyo3::intern!(py, "Emb_AR"),
            "classifier_AG" => pyo3::intern!(py, "classifier_AG"),
            _ => return Err(error("Unknown embedding layer")),
        };
        let row = fixed_row(
            py,
            codes,
            name.clone().into_any(),
            record.dims,
            record.residency,
            record.kind,
        )?;
        result.append(row)?;
    }
    Ok(result)
}

#[pyclass]
struct Blocks {
    model: genz_core::config::Model,
    request: genz_core::config::GraphOptions,
}
#[pymethods]
impl Blocks {
    #[new]
    fn new(config: &str) -> PyResult<Self> {
        let cfg: Value = serde_json::from_str(config).map_err(error)?;
        Ok(Self {
            model: Model::resolve(&cfg).map_err(error)?.into(),
            request: genz_core::config::GraphOptions::default(),
        })
    }
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(name,stage,tp,ep,sp,input,output=0,prefill=None,decode=None))]
    fn rows<'py>(
        &mut self,
        py: Python<'py>,
        name: &str,
        stage: &str,
        tp: u64,
        ep: u64,
        sp: u64,
        input: u64,
        output: u64,
        prefill: Option<Vec<[u64; 2]>>,
        decode: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyList>> {
        let r = &mut self.request;
        r.stage.clear();
        r.stage.push_str(stage);
        r.tensor_parallel = tp;
        r.expert_parallel = ep;
        r.sequence_parallel = sp;
        r.input_tokens = input;
        r.output_tokens = output;
        r.prefill_kv_sizes = prefill.unwrap_or_default();
        r.decode_kv_sizes.clear();
        if let Some(d) = decode {
            for item in d.try_iter()? {
                let obj = item?;
                r.decode_kv_sizes.push(
                    if obj.is_instance_of::<PyTuple>() || obj.is_instance_of::<PyList>() {
                        match obj.len()? {
                            2 => DecodeContext::Group(obj.extract()?),
                            4 => DecodeContext::Beam(obj.extract()?),
                            _ => return Err(error("Expected a pair or four beam dimensions")),
                        }
                    } else {
                        DecodeContext::Single(obj.extract()?)
                    },
                );
            }
        }
        r.validate().map_err(error)?;
        py_layers(
            py,
            genz_core::graph::component_for_model(&self.model, r, name).map_err(error)?,
        )
    }
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(factors, module)?)?;
    module.add_function(wrap_pyfunction!(expected_tokens, module)?)?;
    module.add_function(wrap_pyfunction!(candidates, module)?)?;
    module.add_function(wrap_pyfunction!(offload_bandwidth, module)?)?;
    module.add_function(wrap_pyfunction!(divide_nodes, module)?)?;
    module.add_function(wrap_pyfunction!(merge_hierarchy, module)?)?;
    module.add_function(wrap_pyfunction!(select_network, module)?)?;
    module.add_class::<NativeOperator>()?;
    module.add_function(wrap_pyfunction!(embedding, module)?)?;
    module.add_function(wrap_pyfunction!(collective_time, module)?)?;
    module.add_function(wrap_pyfunction!(get_message_pass_time, module)?)?;
    module.add_function(wrap_pyfunction!(set_codes, module)?)?;
    module.add_class::<Blocks>()?;
    Ok(())
}
