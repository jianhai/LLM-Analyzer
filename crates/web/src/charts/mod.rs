//! 三张图的 ECharts option 构造:roofline / 逐算子分解 / KV 增长。

use analyzer::analyze::Phase;
use analyzer::Bound;

/// 相位的展示名(图例、tooltip 与明细表共用)。
pub fn phase_label(p: Phase) -> &'static str {
    match p {
        Phase::Prefill => "Prefill",
        Phase::Decode => "Decode",
    }
}

/// 受限类型的中文文案。analyzer 的 `Bound::label()` 给的是英文短名;
/// tooltip 与明细表必须用同一套文案,不要一处「Compute」一处「计算受限」。
pub fn bound_zh(b: Bound) -> &'static str {
    match b {
        Bound::Compute => "计算受限",
        Bound::Memory => "访存受限",
        Bound::Comm => "通信",
    }
}

pub mod breakdown;
pub mod kv_growth;
pub mod roofline;

#[cfg(test)]
mod tests {
    use super::*;
    use analyzer::model::models;
    use analyzer::npu::systems;
    use analyzer::{analyze, Analysis, Bits};
    use serde_json::Value;

    /// `"fn:NAME"` 是跨语言契约:glue.js 的 hydrate 找不到名字时会把字符串原样交给
    /// ECharts,坐标轴每格刻度就会显示字面量 "fn:commaTick" —— 不报错、不失败。
    /// 这里收集三张图 option 里所有 fn: 引用,逐个确认 glue.js 的 FNS 里有同名函数。
    #[test]
    fn every_fn_formatter_is_registered_in_glue() {
        const GLUE: &str = include_str!("../../assets/js/glue.js");
        let sys = systems::get("H100_GPU").unwrap();
        let report = analyze(
            models::get("meta-llama/Llama-3.1-8B").unwrap(),
            &sys,
            &Analysis {
                batch_size: 8,
                input_tokens: 2048,
                output_tokens: 256,
                tp: 8,
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        let options = [
            roofline::option(&report, &sys, Bits::Bf16),
            kv_growth::option(&report, 2048 + 256),
            breakdown::option(&report),
        ];
        let mut names = Vec::new();
        for o in &options {
            collect_fn_names(o, &mut names);
        }
        assert!(!names.is_empty(), "三张图都用到 fn: formatter");
        for name in &names {
            assert!(
                GLUE.contains(&format!("\n  {name}: (")),
                "glue.js 的 FNS 里没有 {name}"
            );
        }
    }

    fn collect_fn_names(v: &Value, out: &mut Vec<String>) {
        match v {
            Value::String(s) => {
                if let Some(name) = s.strip_prefix("fn:") {
                    out.push(name.to_string());
                }
            }
            Value::Array(items) => items.iter().for_each(|i| collect_fn_names(i, out)),
            Value::Object(map) => map.values().for_each(|v| collect_fn_names(v, out)),
            _ => {}
        }
    }
}
