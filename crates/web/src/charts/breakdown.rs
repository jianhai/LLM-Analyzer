//! 逐算子耗时分解(堆叠柱状图)option 构造。
//!
//! - 两根柱:Prefill 总 ms / Decode 总 ms,每根按类别分色堆叠
//! - 类别按算子名归类(通信按精确名集合判定),未知名字兜底
//!   "其他"(归类完备性有单测覆盖)
//! - y 轴线性 + 千分位刻度(glue.js `fn:commaTick`);tooltip 为
//!   `fn:brkTip`(各类 ms 与占柱内百分比)

use analyzer::Report;
use serde_json::{json, Value};

/// 类别顺序即堆叠顺序与图例顺序。
/// 色板与 style.css 变量保持同一视觉体系(深色主题)。
pub const CATEGORIES: &[(&str, &str)] = &[
    ("Embedding", "#9d86c9"),
    ("QKVO", "#4f8ef7"),
    ("Attention", "#3aa89b"),
    ("FFN", "#d4b25e"),
    ("通信", "#ef5350"),
    ("其他", "#8d97a9"),
];

/// TODO(structured-category): category 本质是算子的静态属性,应放进
/// analyzer::OpStat(生成侧归类一次),而非在展示侧按名字猜。迁移后
/// `categorize` 可整体删除。
///
/// 通信算子精确名单(与 model.rs 中 Op::Sync 的 name 一一对应)。
/// 不用子串匹配:避免未来新增含 "ar"/"ag" 的算子名被误归类。
const COMM_OPS: &[&str] = &["MHA AR", "FFN AR", "Emb AR", "Head AG"];

/// 算子名 → 类别。通信按精确名集合判定,其余按前缀归类;未知 → "其他"。
pub fn categorize(name: &str) -> &'static str {
    if COMM_OPS.contains(&name) {
        return "通信";
    }
    let n = name.to_ascii_lowercase();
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
        .unwrap_or("#9aa3b2")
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
///
/// 双面板独立量程:Prefill(整段)与 Decode(单步)耗时量级可差数十倍,
/// 共用量程会把 Decode 的类别结构压成一条线;两个 grid 各自 y 轴,
/// 每面板顶部用透明伪系列标注总量。
pub fn option(report: &Report) -> Value {
    let data = stacks(report);
    let col_totals = data
        .iter()
        .fold([0.0f64; 2], |acc, (_, v)| [acc[0] + v[0], acc[1] + v[1]]);
    const PHASES: [&str; 2] = ["Prefill · 整段", "Decode · 单步"];
    let mut series: Vec<Value> = Vec::with_capacity(CATEGORIES.len() * 2 + 2);
    for (cat, v) in &data {
        for col in 0..2 {
            series.push(json!({
                "name": cat,
                "type": "bar",
                "stack": "total",
                "xAxisIndex": col,
                "yAxisIndex": col,
                "barMinHeight": 2,
                "emphasis": { "focus": "series" },
                "itemStyle": { "color": category_color(cat) },
                "data": [v[col]],
            }));
        }
    }
    // 每面板一个透明"合计"伪系列:只在柱顶标注该相位总耗时
    for col in 0..2 {
        series.push(json!({
            "name": "合计",
            "type": "bar",
            "stack": "total",
            "xAxisIndex": col,
            "yAxisIndex": col,
            "barGap": "-100%",
            "itemStyle": { "color": "transparent" },
            "tooltip": { "show": false },
            "data": [{ "value": 0, "label": { "show": true, "position": "top",
                "formatter": crate::fmt::ms(col_totals[col]) } }],
        }));
    }
    let y_axis = |col: usize| {
        json!({
            "type": "value",
            "gridIndex": col,
            "name": if col == 0 { "耗时 (ms)" } else { "" },
            "nameLocation": "middle",
            "nameGap": 42,
            "axisLabel": { "formatter": "fn:commaTick" },
            "splitLine": { "show": true, "lineStyle": { "type": "dashed", "opacity": 0.3 } },
        })
    };
    json!({
        "title": {
            "text": "逐算子耗时分解",
            "subtext": "双面板独立量程 · 悬停查看各类占比",
            "left": "center",
            "textStyle": { "fontSize": 14 },
        },
        "tooltip": {
            "trigger": "axis",
            "formatter": "fn:brkTip",
            "confine": true,
        },
        "legend": { "top": 46, "data": CATEGORIES.iter().map(|(c, _)| *c).collect::<Vec<_>>() },
        "grid": [
            { "left": 72, "width": "36%", "top": 92, "bottom": 36 },
            { "left": "57%", "width": "36%", "top": 92, "bottom": 36 },
        ],
        "xAxis": PHASES.iter().enumerate().map(|(col, p)| json!({
            "type": "category",
            "data": [p],
            "gridIndex": col,
            "axisLine": { "show": true },
        })).collect::<Vec<_>>(),
        "yAxis": [y_axis(0), y_axis(1)],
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
        // 精确名集合:含 "ar"/"ag" 子串但不在名单内的名字不归类为通信
        assert_eq!(categorize("Garbage"), "其他");
        assert_eq!(categorize("aggregate"), "其他");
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
        // 6 类别 × 2 面板 + 2 个透明"合计"伪系列(每面板一个)
        assert_eq!(series.len(), CATEGORIES.len() * 2 + 2);
        let mut prefill = 0.0;
        let mut decode = 0.0;
        use analyzer::analyze::Phase;
        for op in &r.per_op {
            match op.phase {
                Phase::Prefill => prefill += op.ms,
                Phase::Decode => decode += op.ms,
            }
        }
        // 按面板(gridIndex)分组求和
        let sum_grid = |grid: usize| -> f64 {
            series
                .iter()
                .filter(|s| {
                    s["name"].as_str().unwrap() != "合计"
                        && s["xAxisIndex"].as_u64().unwrap() as usize == grid
                })
                .map(|s| s["data"][0].as_f64().unwrap())
                .sum()
        };
        assert!((sum_grid(0) - prefill).abs() < 1e-6);
        assert!((sum_grid(1) - decode).abs() < 1e-6);
        // tp=8:通信类别在 prefill 面板有量
        let comm_prefill: f64 = series
            .iter()
            .filter(|s| {
                s["name"].as_str().unwrap() == "通信" && s["xAxisIndex"].as_u64().unwrap() == 0
            })
            .map(|s| s["data"][0].as_f64().unwrap())
            .sum();
        assert!(comm_prefill > 0.0);
        // 合计伪系列:透明、不出现在图例
        for s in series
            .iter()
            .filter(|s| s["name"].as_str().unwrap() == "合计")
        {
            assert_eq!(s["itemStyle"]["color"].as_str().unwrap(), "transparent");
        }
        assert!(o["legend"]["data"]
            .as_array()
            .unwrap()
            .iter()
            .all(|d| d.as_str().unwrap() != "合计"));
    }

    #[test]
    fn tp1_has_no_comm_stack() {
        let r = report(1);
        let o = option(&r);
        let series = o["series"].as_array().unwrap();
        // tp=1 无 Sync 算子 → 通信类别两个面板均为 0
        for s in series
            .iter()
            .filter(|s| s["name"].as_str().unwrap() == "通信")
        {
            assert_eq!(s["data"][0].as_f64().unwrap(), 0.0);
        }
    }
}
