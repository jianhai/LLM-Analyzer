//! 逐算子耗时分解(堆叠柱状图)option 构造。
//!
//! - 两根柱:Prefill 总 ms / Decode 总 ms,每根按类别分色堆叠
//! - 类别来自 `analyzer::OpStat::category` —— analyzer 在算子构造时标注一次,
//!   展示层直接消费,不再按算子名猜(旧实现靠名字匹配,新增算子会静默掉进兜底组)
//! - y 轴线性 + 千分位刻度(glue.js `fn:commaTick`);tooltip 为
//!   `fn:brkTip`(各类 ms 与占柱内百分比)

use analyzer::{OpCategory, Report};
use serde_json::{json, Value};

/// 类别顺序即堆叠顺序与图例顺序。
/// 色板与 style.css 变量保持同一视觉体系(深色主题)。
pub const CATEGORIES: &[(OpCategory, &str)] = &[
    (OpCategory::Embedding, "#9d86c9"),
    (OpCategory::QKVO, "#4f8ef7"),
    (OpCategory::Attention, "#3aa89b"),
    (OpCategory::FFN, "#d4b25e"),
    (OpCategory::Comm, "#ef5350"),
];

// 编译期提醒:`OpCategory` 新增变体时,这个 match 不再穷尽、编译失败 —— 改到这里的时候
// 顺手把上面的 CATEGORIES 也补一行。它只保证「会被提醒」,不保证 CATEGORIES 一定被补上;
// 真漏了的话由 `stacks()` 的 expect 在运行时报错,单测 every_op_has_a_known_category 兜底。
const _: () = match OpCategory::Embedding {
    OpCategory::Embedding => (),
    OpCategory::QKVO => (),
    OpCategory::Attention => (),
    OpCategory::FFN => (),
    OpCategory::Comm => (),
};

fn category_color(cat: OpCategory) -> &'static str {
    CATEGORIES
        .iter()
        .find(|(c, _)| *c == cat)
        .map(|(_, col)| *col)
        .unwrap_or("#8d97a9")
}

/// 面板头副标题(HTML 渲染,不画进 canvas)。
pub const SUBTITLE: &str = "双面板独立量程 · 悬停查看各类占比";

/// 柱宽上限(px):单类目面板默认按带宽的七成画柱,整幅图只剩两块巨大的色块。
const BAR_MAX_WIDTH: u32 = 120;

/// 面板 col 的 stack id。每个面板独占一个 —— 共用会让两个面板的段叠成一根柱。
fn stack_id(col: usize) -> String {
    format!("panel{col}")
}

/// Prefill=0、Decode=1 两根柱;返回每类别 [prefill_ms, decode_ms]。
fn stacks(report: &Report) -> Vec<(OpCategory, [f64; 2])> {
    use analyzer::analyze::Phase;
    let mut acc: Vec<(OpCategory, [f64; 2])> =
        CATEGORIES.iter().map(|(c, _)| (*c, [0.0; 2])).collect();
    for op in &report.per_op {
        let i = acc
            .iter()
            .position(|(c, _)| *c == op.category)
            .expect("OpStat::category 必在 CATEGORIES 内");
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
        for (col, value) in v.iter().enumerate() {
            series.push(json!({
                "name": cat.label(),
                "type": "bar",
                // stack id 必须按面板区分。ECharts 按「stack id + 类目索引」堆叠,
                // 与系列挂在哪个 x 轴无关:两个面板的类目索引同为 0,共用一个 id
                // 会把 Decode 的段叠到 Prefill 的值之上(悬空碎条、量程不独立)。
                "stack": stack_id(col),
                "xAxisIndex": col,
                "yAxisIndex": col,
                "barMaxWidth": BAR_MAX_WIDTH,
                // 不设 barMinHeight:它对 0 值也生效,TP=1 时会给恰好为 0 的
                // 「通信」画出一条细线,图例却把它算作通信耗时。
                "emphasis": { "focus": "series" },
                "itemStyle": { "color": category_color(*cat) },
                "data": [value],
            }));
        }
    }
    // 每面板一个透明"合计"伪系列:只在柱顶标注该相位总耗时。
    // 与本面板的类别系列同 stack,才会被顶到该面板堆叠柱的柱顶。
    for (col, total) in col_totals.iter().enumerate() {
        series.push(json!({
            "name": "合计",
            "type": "bar",
            "stack": stack_id(col),
            "xAxisIndex": col,
            "yAxisIndex": col,
            "barGap": "-100%",
            "itemStyle": { "color": "transparent" },
            "tooltip": { "show": false },
            "data": [{ "value": 0, "label": { "show": true, "position": "top", "distance": 6,
                "formatter": crate::fmt::ms(*total) } }],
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
    // 标题/副标题由 HTML 面板头渲染(见 SUBTITLE),canvas 顶部只留图例
    json!({
        "tooltip": {
            "trigger": "axis",
            "formatter": "fn:brkTip",
            "confine": true,
        },
        "legend": { "top": 4, "data": CATEGORIES.iter().map(|(c, _)| c.label()).collect::<Vec<_>>() },
        "grid": [
            { "left": 72, "width": "36%", "top": 44, "bottom": 36 },
            { "left": "57%", "width": "36%", "top": 44, "bottom": 36 },
        ],
        "xAxis": PHASES.iter().enumerate().map(|(col, p)| json!({
            "type": "category",
            "data": [p],
            "gridIndex": col,
            "axisLine": { "show": true },
            // 单类目面板:两端boundary 刻度只是两个孤零零的「+」,不携带信息
            "axisTick": { "show": false },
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

    /// 类别由 analyzer 标注,每个算子都必须落在已定义的类别里 ——
    /// 不存在「其他」兜底组,新增算子必须显式归类。
    #[test]
    fn every_op_has_a_known_category() {
        let r = report(1);
        assert!(!r.per_op.is_empty());
        for op in &r.per_op {
            assert!(
                CATEGORIES.iter().any(|(c, _)| *c == op.category),
                "{} 的类别 {:?} 不在类别表",
                op.name,
                op.category
            );
        }
        // 具体归类抽查
        let cat = |name: &str| r.per_op.iter().find(|o| o.name == name).unwrap().category;
        assert_eq!(cat("Embedding"), OpCategory::Embedding);
        assert_eq!(cat("Head"), OpCategory::Embedding);
        assert_eq!(cat("QKV"), OpCategory::QKVO);
        assert_eq!(cat("OutProj"), OpCategory::QKVO);
        assert_eq!(cat("Logit"), OpCategory::Attention);
        assert_eq!(cat("Attend"), OpCategory::Attention);
        assert_eq!(cat("up+gate"), OpCategory::FFN);
        assert_eq!(cat("down"), OpCategory::FFN);
    }

    #[test]
    fn category_labels_are_distinct() {
        let labels: Vec<&str> = CATEGORIES.iter().map(|(c, _)| c.label()).collect();
        let mut uniq = labels.clone();
        uniq.sort_unstable();
        uniq.dedup();
        assert_eq!(labels.len(), uniq.len(), "类别标签必须唯一");
    }

    #[test]
    fn stack_totals_match_phase_sums() {
        let r = report(8);
        let o = option(&r);
        let series = o["series"].as_array().unwrap();
        // 5 类别 × 2 面板 + 2 个透明"合计"伪系列(每面板一个)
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
                s["name"].as_str().unwrap() == OpCategory::Comm.label()
                    && s["xAxisIndex"].as_u64().unwrap() == 0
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
            .filter(|s| s["name"].as_str().unwrap() == OpCategory::Comm.label())
        {
            assert_eq!(s["data"][0].as_f64().unwrap(), 0.0);
        }
    }

    /// 回归:两个面板的系列曾共用同一个 stack id。
    ///
    /// ECharts 按「stack id + 类目索引」堆叠,与系列挂在哪个 x 轴无关 ——
    /// 两个面板的类目索引同为 0,于是 Decode 的段被叠到 Prefill 的值之上
    /// (底边 34.76 / 79.59 / 98.12 / 285.5 ms,互不相连),y 轴量程也变成
    /// 两面板之和,「双面板独立量程」整个失效。数值全对,错的只是布局,
    /// 所以只校验 data 的测试测不出来。
    #[test]
    fn series_on_different_panels_never_share_a_stack_id() {
        let o = option(&report(8));
        let mut panel_of_stack: std::collections::HashMap<&str, u64> =
            std::collections::HashMap::new();
        for s in o["series"].as_array().unwrap() {
            let stack = s["stack"].as_str().expect("堆叠柱系列必须带 stack");
            let panel = s["xAxisIndex"].as_u64().unwrap();
            let owner = panel_of_stack.entry(stack).or_insert(panel);
            assert_eq!(*owner, panel, "stack id「{stack}」被两个面板共用");
        }
        assert_eq!(panel_of_stack.len(), 2, "两个面板各一个 stack id");
    }

    /// 面板标题/副标题由 HTML(EChart 组件的 panel-head)渲染,option 不内嵌 title。
    #[test]
    fn option_has_no_embedded_title() {
        let o = option(&report(1));
        assert!(o.get("title").is_none(), "标题应由 HTML 面板头渲染");
    }

    /// 回归:通信耗时恰为 0(tp=1)时,`barMinHeight` 仍把 0 值画成一条 2px 红线,
    /// 图例却说那是「通信」;叠在柱顶的合计标注正好被这条线划过。
    #[test]
    fn zero_value_segments_are_not_forced_visible() {
        let o = option(&report(1));
        for s in o["series"].as_array().unwrap() {
            assert!(
                s.get("barMinHeight").is_none(),
                "{} 不应设置 barMinHeight",
                s["name"].as_str().unwrap()
            );
        }
    }
}
