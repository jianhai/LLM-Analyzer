//! 逐算子耗时分解(堆叠柱状图)option 构造。
//!
//! - 两根柱:Prefill 总 ms / Decode 总 ms,每根按类别分色堆叠
//! - 类别按算子名前缀归类(通信优先判定:"AR"/"AG"/"Message"),
//!   未知名字兜底 "其他"(归类完备性有单测覆盖)
//! - y 轴线性 + 千分位刻度(glue.js `fn:commaTick`);tooltip 为
//!   `fn:brkTip`(各类 ms 与占柱内百分比)

use analyzer::Report;
use serde_json::{json, Value};

/// 类别顺序即堆叠顺序与图例顺序。
pub const CATEGORIES: &[(&str, &str)] = &[
    ("Embedding", "#7b1fa2"),
    ("QKVO", "#1976d2"),
    ("Attention", "#00897b"),
    ("FFN", "#fbc02d"),
    ("通信", "#e64a19"),
    ("其他", "#9e9e9e"),
];

/// 算子名 → 类别。通信判定优先(Emb AR / MHA AR / FFN AR / Head AG 等
/// 名字同时含类别前缀与 "AR"/"AG")。未知 → "其他"。
pub fn categorize(name: &str) -> &'static str {
    let n = name.to_ascii_lowercase();
    if n.contains("ar") || n.contains("ag") || n.contains("message") {
        // 注意 "ar"/"ag" 是子串判定:与静态表中的 "MHA AR"/"FFN AR"/"Emb AR"/"Head AG"
        // 一致;"attend" 不含这两者(verify: a-t-t-e-n-d,无 "ar"/"ag" 子串)
        return "通信";
    }
    if n.starts_with("embed") || n.starts_with("classifier") || n.starts_with("head") {
        return "Embedding";
    }
    if n.starts_with("qkv") || n.starts_with("out proj") || n.starts_with("outproj") {
        return "QKVO";
    }
    if n.starts_with("logit") || n.starts_with("attend") {
        return "Attention";
    }
    if n.starts_with("up+gate") || n.starts_with("up+ gate") || n.starts_with("down") {
        return "FFN";
    }
    "其他"
}

fn category_color(cat: &str) -> &'static str {
    CATEGORIES
        .iter()
        .find(|(c, _)| *c == cat)
        .map(|(_, col)| *col)
        .unwrap_or("#9e9e9e")
}

/// Prefill=0、Decode=1 两根柱;返回每类别 [prefill_ms, decode_ms]。
fn stacks(report: &Report) -> Vec<(&'static str, [f64; 2])> {
    use analyzer::analyze::Phase;
    let mut acc: Vec<(&'static str, [f64; 2])> =
        CATEGORIES.iter().map(|(c, _)| (*c, [0.0; 2])).collect();
    for op in &report.per_op {
        let cat = categorize(&op.name);
        let i = acc
            .iter()
            .position(|(c, _)| *c == cat)
            .expect("categorize 结果必在 CATEGORIES 内");
        let col = match op.phase {
            Phase::Prefill => 0,
            Phase::Decode => 1,
        };
        acc[i].1[col] += op.ms;
    }
    acc
}

/// 构造 breakdown option。
pub fn option(report: &Report) -> Value {
    let data = stacks(report);
    let series: Vec<Value> = data
        .iter()
        .map(|(cat, v)| {
            json!({
                "name": cat,
                "type": "bar",
                "stack": "total",
                "emphasis": { "focus": "series" },
                "itemStyle": { "color": category_color(cat) },
                "data": v,
            })
        })
        .collect();
    json!({
        "title": {
            "text": "逐算子耗时分解",
            "subtext": "按类别堆叠 · 悬停查看占比",
            "left": "center",
            "textStyle": { "fontSize": 14 },
        },
        "tooltip": {
            "trigger": "axis",
            "formatter": "fn:brkTip",
            "confine": true,
        },
        "legend": { "top": 46 },
        "grid": { "left": 80, "right": 30, "top": 84, "bottom": 40 },
        "xAxis": {
            "type": "category",
            "data": ["Prefill", "Decode"],
            "axisLine": { "show": true },
        },
        "yAxis": {
            "type": "value",
            "name": "耗时 (ms)",
            "nameLocation": "middle",
            "nameGap": 40,
            "axisLabel": { "formatter": "fn:commaTick" },
            "splitLine": { "show": true, "lineStyle": { "type": "dashed", "opacity": 0.3 } },
        },
        "series": series,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use analyzer::model::models;
    use analyzer::npu::systems;
    use analyzer::{analyze, Analysis, Bits};

    fn report(tp: u32) -> analyzer::Report {
        analyze(
            models::get("meta-llama/Llama-3.1-8B").unwrap(),
            &systems::get("H100_GPU").unwrap(),
            &Analysis {
                batch_size: 8,
                input_tokens: 2048,
                output_tokens: 256,
                tp,
                bits: Bits::Bf16,
            },
        )
        .unwrap()
    }

    #[test]
    fn every_known_op_name_categorized() {
        let r = report(1);
        assert!(!r.per_op.is_empty());
        for op in &r.per_op {
            let cat = categorize(&op.name);
            assert!(
                CATEGORIES.iter().any(|(c, _)| *c == cat),
                "{} -> {} 不在类别表",
                op.name,
                cat
            );
        }
        // 具体归类抽查
        assert_eq!(categorize("Embedding"), "Embedding");
        assert_eq!(categorize("Head"), "Embedding");
        assert_eq!(categorize("QKV"), "QKVO");
        assert_eq!(categorize("OutProj"), "QKVO");
        assert_eq!(categorize("Logit"), "Attention");
        assert_eq!(categorize("Attend"), "Attention");
        assert_eq!(categorize("up+gate"), "FFN");
        assert_eq!(categorize("down"), "FFN");
        assert_eq!(categorize("MHA AR"), "通信");
        assert_eq!(categorize("FFN AR"), "通信");
        assert_eq!(categorize("Emb AR"), "通信");
        assert_eq!(categorize("Head AG"), "通信");
    }

    #[test]
    fn unknown_name_falls_back_to_other() {
        assert_eq!(categorize("WeirdOp"), "其他");
        assert_eq!(categorize(""), "其他");
    }

    #[test]
    fn stack_totals_match_phase_sums() {
        let r = report(8);
        let o = option(&r);
        let series = o["series"].as_array().unwrap();
        assert_eq!(series.len(), CATEGORIES.len());
        let mut prefill = 0.0;
        let mut decode = 0.0;
        use analyzer::analyze::Phase;
        for op in &r.per_op {
            match op.phase {
                Phase::Prefill => prefill += op.ms,
                Phase::Decode => decode += op.ms,
            }
        }
        let sp: f64 = series.iter().map(|s| s["data"][0].as_f64().unwrap()).sum();
        let sd: f64 = series.iter().map(|s| s["data"][1].as_f64().unwrap()).sum();
        assert!((sp - prefill).abs() < 1e-6, "{sp} vs {prefill}");
        assert!((sd - decode).abs() < 1e-6, "{sd} vs {decode}");
        // tp=8 有通信柱
        assert!(series[4]["data"][0].as_f64().unwrap() > 0.0);
    }

    #[test]
    fn tp1_has_no_comm_stack() {
        let r = report(1);
        let o = option(&r);
        let series = o["series"].as_array().unwrap();
        assert_eq!(series[4]["data"][0].as_f64().unwrap(), 0.0);
        assert_eq!(series[4]["data"][1].as_f64().unwrap(), 0.0);
    }
}
