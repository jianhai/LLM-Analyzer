//! User-supplied analytical presets. Built-ins remain available without a registry.
use crate::{
    Result,
    presets::{CATALOG, SYSTEMS, apply_legacy_glm_defaults, integer, normalize_model},
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::{
    env,
    fs::{self, File},
    io::{ErrorKind, Write},
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;

#[derive(Default, Deserialize, Serialize)]
pub(crate) struct Registry {
    pub models: Map<String, Value>,
    pub systems: Map<String, Value>,
}

impl Registry {
    pub fn model(&self, name: &str) -> Result<&Value> {
        let folded = name.to_lowercase();
        if let Some(key) = CATALOG["aliases"][&folded].as_str() {
            return Ok(&CATALOG["configs"][key]);
        }
        self.models
            .iter()
            .find(|(k, _)| k.to_lowercase() == folded)
            .map(|(_, v)| v)
            .ok_or_else(|| format!("Unknown model {name}"))
    }

    pub fn system(&self, name: &str) -> Result<&Value> {
        SYSTEMS
            .get(name)
            .or_else(|| self.systems.get(name))
            .ok_or_else(|| format!("Unknown system {name}"))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Bundle {
    #[serde(default)]
    models: Vec<Value>,
    #[serde(default)]
    systems: Vec<Value>,
}

/// An explicit directory is authoritative. At the default location, older
/// installations supply the initial catalog until the first successful edit.
fn directories() -> (PathBuf, Option<PathBuf>) {
    for key in ["GENZ_CATALOG_DIR", "XDG_DATA_HOME", "LOCALAPPDATA", "HOME"] {
        if let Some(path) = env::var_os(key).filter(|p| !p.is_empty()) {
            let mut base = PathBuf::from(path);
            if key == "GENZ_CATALOG_DIR" {
                return (base, None);
            }
            if key == "HOME" {
                base = base.join(".local/share");
            }
            return (base.join("llm-analyzer"), Some(base.join("rust-genz")));
        }
    }
    (PathBuf::from(".llm-analyzer"), Some(PathBuf::from(".genz")))
}

fn load(dir: &Path, previous: Option<&Path>) -> Result<Registry> {
    let path = dir.join("catalog.json");
    match File::open(&path) {
        Ok(f) => {
            let mut data: Registry =
                serde_json::from_reader(f).map_err(|e| format!("{}: {e}", path.display()))?;
            for config in data.models.values_mut() {
                apply_legacy_glm_defaults(config);
            }
            Ok(data)
        }
        Err(e) if e.kind() == ErrorKind::NotFound => match previous {
            Some(old) => load(old, None),
            None => Ok(Registry::default()),
        },
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

pub fn extensions() -> Result<Registry> {
    let (dir, previous) = directories();
    load(&dir, previous.as_deref())
}

pub fn catalog() -> Result<Value> {
    let mut result = CATALOG.clone();
    for (name, model) in extensions()?.models {
        result["aliases"][name.to_lowercase()] = json!(name);
        result["names"][&name] = json!(name);
        result["configs"][name] = model;
    }
    Ok(result)
}

pub fn systems() -> Result<Value> {
    let mut result = SYSTEMS.clone();
    result
        .as_object_mut()
        .unwrap()
        .extend(extensions()?.systems);
    Ok(result)
}

fn entry_name<'a>(entry: &'a Value, field: &str) -> Result<&'a str> {
    entry[field]
        .as_str()
        .filter(|s| !s.is_empty() && s.trim() == *s && !s.chars().any(char::is_control))
        .ok_or_else(|| format!("{field} 须为非空名称，且无首尾空白或控制字符"))
}

fn model_entry(raw: &Value) -> Result<Value> {
    let fields = raw.as_object().ok_or("模型须为 JSON 对象")?;
    let required = [
        "vocab_size",
        "max_model_len",
        "hidden_size",
        "intermediate_size",
        "num_decoder_layers",
        "num_attention_heads",
    ];
    for key in required {
        if fields.get(key).is_none_or(Value::is_null) {
            return Err(format!("缺少 {key}"));
        }
    }
    let defaults = normalize_model(&json!({}))?;
    let mut input = raw.clone();
    let values = input.as_object_mut().unwrap();
    // Recompute derived fields and keep only the configuration used for performance.
    for key in [
        "layer_type",
        "unique_layers",
        "is_mamba",
        "is_moe",
        "model_quality",
    ] {
        values.remove(key);
    }
    for (key, v) in values {
        if key == "w4a8c8_compute_dtype" {
            let dtype = v.as_str().unwrap_or_default().to_ascii_lowercase();
            if !matches!(dtype.as_str(), "fp16" | "int8") {
                return Err("w4a8c8_compute_dtype 须为 fp16 或 int8".into());
            }
            *v = json!(dtype);
            continue;
        }
        if key == "default_precision" {
            let bits = v
                .as_str()
                .ok_or("default_precision 须为精度名称")?
                .to_ascii_lowercase();
            genz_core::config::tensor_precision(&bits)?;
            *v = json!(if bits == "fp32" { "f32" } else { &bits });
            continue;
        }
        if defaults.get(key).is_none() {
            return Err(format!("未知模型参数 {key}"));
        }
        match key.as_str() {
            "model" => continue,
            "ffn_implementation" if matches!(v.as_str(), Some("default" | "deepseek")) => continue,
            "hidden_act" if v.is_string() => continue,
            "mamba_conv_bias" | "mamba_proj_bias" if v.is_boolean() => continue,
            "mamba_dt_rank" if v == "auto" => continue,
            "ffn_implementation" | "hidden_act" | "mamba_conv_bias" | "mamba_proj_bias" => {
                return Err(format!("无效的 {key}"));
            }
            _ => {}
        }
        if v.is_null()
            && (defaults[key].is_null()
                || matches!(
                    key.as_str(),
                    "head_dim"
                        | "num_key_value_heads"
                        | "moe_intermediate_size"
                        | "shared_expert_intermediate_size"
                        | "mamba_expand"
                        | "mamba_dt_rank"
                ))
        {
            continue;
        }
        let n = integer(raw, key)?;
        let zero_allowed = matches!(
            key.as_str(),
            "num_ffi"
                | "num_encoder_layers"
                | "n_shared_experts"
                | "expert_layer_offset"
                | "attn_layer_offset"
                | "first_k_dense_replace"
        ) || (raw["num_ffi"].as_f64() == Some(0.)
            && matches!(
                key.as_str(),
                "intermediate_size" | "moe_intermediate_size" | "shared_expert_intermediate_size"
            ));
        if n > u32::MAX as u64 || (n == 0 && !zero_allowed) {
            return Err(format!("{key} 须为有效的整型维度"));
        }
        *v = json!(n);
    }
    // model_config materializes one layer descriptor per period in a mixed model.
    if input["num_decoder_layers"].as_u64().unwrap() > 65536 {
        return Err("num_decoder_layers 超过导入上限 65536".into());
    }
    let cfg = normalize_model(&input)?;
    let model: genz_core::config::Model =
        serde_json::from_value(cfg.clone()).map_err(|e| e.to_string())?;
    if model.head_dim == 0
        || (input["head_dim"].is_null()
            && !model.hidden_size.is_multiple_of(model.num_attention_heads))
    {
        return Err("hidden_size 无法均分给注意力头，请指定 head_dim".into());
    }
    if !model
        .num_attention_heads
        .is_multiple_of(model.num_key_value_heads)
    {
        return Err("num_attention_heads 须能被 num_key_value_heads 整除".into());
    }
    if model.expert_top_k > model.num_experts {
        return Err("expert_top_k 超过 num_experts".into());
    }
    if model.first_k_dense_replace.unwrap_or(0) > model.num_decoder_layers {
        return Err("first_k_dense_replace 超过模型层数".into());
    }
    if model.mamba_d_state.is_some() != model.mamba_d_conv.is_some() {
        return Err("Mamba 模型须同时指定 mamba_d_state 和 mamba_d_conv".into());
    }
    Ok(cfg)
}

fn system_entry(raw: &Value) -> Result<Value> {
    let mut fields = raw.as_object().ok_or("设备须为 JSON 对象")?.clone();
    fields.remove("name");
    for key in fields.keys() {
        if ![
            "Flops",
            "Memory_size",
            "Memory_BW",
            "ICN",
            "ICN_LL",
            "real_values",
        ]
        .contains(&key.as_str())
        {
            return Err(format!("未知设备参数 {key}"));
        }
    }
    if fields.get("real_values").is_some_and(|v| v != true) {
        return Err("real_values 须为 true".into());
    }
    for key in ["Flops", "Memory_size", "Memory_BW", "ICN", "ICN_LL"] {
        let value = if key == "ICN_LL" && !fields.contains_key(key) {
            Some(1.)
        } else {
            fields.get(key).and_then(Value::as_f64)
        };
        let n = value
            .filter(|n| n.is_finite() && (*n > 0. || key == "ICN_LL" && *n == 0.))
            .ok_or_else(|| format!("{key} 缺失或数值无效"))?;
        fields.insert(key.into(), json!(n));
    }
    fields.insert("real_values".into(), json!(true));
    let spec = Value::Object(fields);
    genz_core::config::Npu::from_config(&spec)?.validate()?;
    Ok(spec)
}

fn update(edit: impl FnOnce(&mut Registry) -> Result<(Value, bool)>) -> Result<Value> {
    let (dir, previous) = directories();
    let io_error = |e: std::io::Error| format!("扩展目录 {}: {e}", dir.display());
    fs::create_dir_all(&dir).map_err(io_error)?;
    // Lock a separate, stable inode while atomically replacing the data file.
    let lock = File::options()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(dir.join("catalog.lock"))
        .map_err(io_error)?;
    lock.lock().map_err(io_error)?;
    let mut store = load(&dir, previous.as_deref())?;
    let (result, changed) = edit(&mut store)?;
    if changed {
        let mut tmp = NamedTempFile::new_in(&dir).map_err(io_error)?;
        serde_json::to_writer_pretty(&mut tmp, &store).map_err(|e| e.to_string())?;
        tmp.flush().map_err(io_error)?;
        tmp.as_file().sync_all().map_err(io_error)?;
        tmp.persist(dir.join("catalog.json"))
            .map_err(|e| io_error(e.error))?;
    }
    Ok(result)
}

fn is_builtin(is_model: bool, folded: &str) -> bool {
    if is_model {
        CATALOG["aliases"].get(folded).is_some()
    } else {
        SYSTEMS
            .as_object()
            .unwrap()
            .keys()
            .any(|k| k.to_lowercase() == folded)
    }
}

pub fn import(bundle: &Value) -> Result<Value> {
    let batch: Bundle = serde_json::from_value(bundle.clone()).map_err(|e| e.to_string())?;
    if batch.models.is_empty() && batch.systems.is_empty() {
        return Err("请至少提供一个模型或设备".into());
    }
    update(|store| import_into(store, batch))
}

fn import_into(store: &mut Registry, batch: Bundle) -> Result<(Value, bool)> {
    let (mut models, mut systems, mut skipped) = (Vec::new(), Vec::new(), 0_usize);
    for (kind, entries, dest, added) in [
        ("models", batch.models, &mut store.models, &mut models),
        ("systems", batch.systems, &mut store.systems, &mut systems),
    ] {
        let is_model = kind == "models";
        for (i, raw) in entries.iter().enumerate() {
            let name = entry_name(raw, if is_model { "model" } else { "name" })
                .map_err(|e| format!("{kind}[{i}]: {e}"))?;
            let folded = name.to_lowercase();
            if is_builtin(is_model, &folded) {
                return Err(format!("名称 {name} 已被内置目录使用，请修改导入名称"));
            }
            let config = if is_model {
                model_entry(raw)
            } else {
                system_entry(raw)
            }
            .map_err(|e| format!("{kind}[{i}] {name}: {e}"))?;
            if let Some((old_name, old)) = dest.iter().find(|(k, _)| k.to_lowercase() == folded) {
                if old_name != name || old != &config {
                    let category = if is_model { "模型" } else { "设备" };
                    return Err(format!(
                        "{category}「{name}」与「{old_name}」冲突。请检查文件内是否重名。如需替换已导入的配置，请先删除旧条目再导入"
                    ));
                }
                skipped += 1;
            } else {
                dest.insert(name.to_string(), config);
                added.push(name.to_string());
            }
        }
    }
    let changed = !models.is_empty() || !systems.is_empty();
    Ok((
        json!({"models": models, "systems": systems, "skipped": skipped}),
        changed,
    ))
}

pub fn delete(kind: &str, name: &str, expected: Option<&Value>) -> Result<Value> {
    let is_model = match kind {
        "model" => true,
        "system" => false,
        _ => return Err("配置类型须为 model 或 system".into()),
    };
    let folded = name.to_lowercase();
    if is_builtin(is_model, &folded) {
        return Err(format!("{name} 是内置配置或别名，只能删除已导入的配置"));
    }
    update(|store| {
        let entries = if is_model {
            &mut store.models
        } else {
            &mut store.systems
        };
        let (key, current) = entries
            .iter()
            .find(|(key, _)| key.to_lowercase() == folded)
            .ok_or_else(|| format!("找不到已导入的配置 {name}"))?;
        if expected.is_some_and(|v| key != name || v != current) {
            return Err(format!("{name} 已被其他用户更改，请重新选择后删除"));
        }
        let key = key.clone();
        entries.remove(&key);
        Ok((json!({"kind":kind,"name":key}), true))
    })
}
