use crate::{
    Result,
    adapters::{Backends, compute},
    presets::{decode_model, normalize_model},
    registry,
};
use genz_core::{
    config::Npu,
    deployment::{Pool, Sweep, Workload},
};
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
struct Request {
    model: Value,
    #[serde(default)]
    bits: String,
    prefill: Pool<Value>,
    decode: Option<Pool<Value>>,
    #[serde(flatten)]
    workload: Workload,
}

pub fn sweep(q: &Value) -> Result<Value> {
    let request: Request = serde_json::from_value(q.clone()).map_err(|e| e.to_string())?;
    let snapshot = registry::extensions()?;
    let config = snapshot.model(request.model.as_str().ok_or("model 须为模型名称")?)?;
    let model = decode_model(normalize_model(config)?)?;
    let bits = if q.get("bits").is_some() {
        request.bits
    } else {
        config["default_precision"]
            .as_str()
            .unwrap_or("bf16")
            .into()
    };
    let resolve = |pool: Pool<Value>| -> Result<Pool> {
        let spec = snapshot.system(pool.system.as_str().ok_or("system 须为设备名称")?)?;
        let mut device = Npu::from_config(spec)?;
        compute::configure(&mut device)?;
        Ok(Pool {
            system: device,
            tp: pool.tp,
            cp: pool.cp,
            ep: pool.ep,
            pp: pool.pp,
            moe_tp: pool.moe_tp,
            attention_dp: pool.attention_dp,
        })
    };
    Sweep {
        model,
        max_model_len: config["max_model_len"]
            .as_u64()
            .ok_or("模型目录缺少上下文长度")?,
        bits,
        workload: request.workload,
        prefill: resolve(request.prefill)?,
        decode: request.decode.map(resolve).transpose()?,
    }
    .estimate(&Backends)
}
