//! KV 显存增长曲线 option 构造(每卡)。
//!
//! - x = 上下文长度 0 → ctx_len(约 64 个均匀点);y = 每卡需求 GiB
//! - 两条线:权重(水平)、权重+KV(线性增长)
//! - 每卡 KV 随上下文线性增长,增长率 = `Report.kv_bytes / ctx_len`(每卡、含 batch、
//!   GenZ 的 ceil 分片口径),与显存卡读数**同源** —— 当前工作点 == `Report.total_bytes`
//! - 容量虚线 + 超出交点后的红色 markArea("超出"注记)
//! - 当前 (ctx_len) 工作点打标记(scatter 单点)

use analyzer::units::GIB;
use analyzer::Report;
use serde_json::{json, Value};

/// 曲线采样点数。
const POINTS: usize = 64;

/// 每上下文每卡 KV 增长率(bytes/token)。
///
/// 直接取 `Report.kv_bytes / ctx_len`:`kv_bytes` 已经是 **TP 分片后每卡、含 batch** 的
/// 逐算子聚合值(GenZ 口径:每卡 ⌈Hkv/tp⌉ 个头),和显存卡同源。
/// 不要用 `kv_bytes_per_seq / tp` 估算 —— 那是按均分算的,TP 不整除 KV 头数时
/// (如 Qwen2.5-7B 的 Hkv=4 配 TP 8)会少算一倍。
fn kv_rate(report: &Report, ctx_len: u64) -> f64 {
    report.kv_bytes as f64 / ctx_len.max(1) as f64
}

/// 每卡需求(bytes)在 ctx 处的值(kv_rate 为每 token 增长率)。
pub fn per_card_bytes(report: &Report, rate: f64, ctx: f64) -> f64 {
    report.weight_bytes as f64 + rate * ctx
}

/// 构造 KV 增长 option。ctx_len = in+out(当前工作点)。
pub fn option(report: &Report, ctx_len: u64) -> Value {
    let x_max = ctx_len.max(1) as f64;
    let weight_gib = report.weight_bytes as f64 / GIB;
    let cap_gib = report.mem_size_bytes as f64 / GIB;
    let rate = kv_rate(report, ctx_len);

    let xs: Vec<f64> = (0..POINTS)
        .map(|i| x_max * i as f64 / (POINTS - 1) as f64)
        .collect();
    let kv_line: Vec<Value> = xs
        .iter()
        .map(|&x| json!([x, per_card_bytes(report, rate, x) / GIB]))
        .collect();
    let weight_line: Vec<Value> = xs.iter().map(|&x| json!([x, weight_gib])).collect();

    // 交点 ctx*:weight + kv_rate·ctx = cap
    let x_cross = if rate > 0.0 {
        Some((report.mem_size_bytes as f64 - report.weight_bytes as f64) / rate)
    } else {
        None
    };

    // markArea:超出容量的区域(从交点到 x_max)标红;y 上界取曲线与容量的较大者再放余量
    let y_top = (per_card_bytes(report, rate, x_max) / GIB)
        .max(cap_gib)
        .max(weight_gib)
        * 1.1;
    let mark_area = match x_cross {
        Some(xc) if xc < x_max => json!([[
            { "xAxis": xc.max(0.0), "yAxis": 0.0 },
            { "xAxis": x_max, "yAxis": y_top },
        ]]),
        _ => json!([]),
    };
    let over_note = match x_cross {
        Some(xc) if xc < x_max => {
            format!("超过容量于 ctx≈{:.0} token 处(红色区域超出)", xc.max(0.0))
        }
        _ => "全区间在容量内".to_string(),
    };

    let cur_y = per_card_bytes(report, rate, x_max) / GIB;

    json!({
        "title": {
            "text": "KV 增长(每卡)",
            "subtext": over_note,
            "left": "center",
            "textStyle": { "fontSize": 14 },
        },
        "tooltip": {
            "trigger": "item",
            "confine": true,
            "valueFormatter": "fn:comma2",
        },
        "legend": { "top": 44, "data": ["权重", "权重+KV", "容量", "当前工作点"] },
        "grid": { "left": 64, "right": 24, "top": 78, "bottom": 44 },
        "xAxis": {
            "type": "value",
            "min": 0.0,
            "max": x_max,
            "name": "上下文长度 (token)",
            "nameLocation": "middle",
            "nameGap": 28,
            "axisLine": { "show": true },
            "splitLine": { "show": false },
            "axisLabel": { "formatter": "fn:commaTick" },
        },
        "yAxis": {
            "type": "value",
            "min": 0.0,
            "name": "显存 (GiB)",
            "nameLocation": "middle",
            "nameGap": 38,
            "axisLabel": { "formatter": "fn:comma2" },
            "splitLine": { "show": true, "lineStyle": { "type": "dashed", "opacity": 0.3 } },
        },
        "series": [
            {
                "name": "权重",
                "type": "line",
                "data": weight_line,
                "symbol": "none",
                "lineStyle": { "color": "#4f8ef7", "width": 2 },
                "itemStyle": { "color": "#4f8ef7" },
                "tooltip": { "valueFormatter": "fn:comma2" },
                "z": 2,
            },
            {
                "name": "权重+KV",
                "type": "line",
                "data": kv_line,
                "symbol": "none",
                "lineStyle": { "color": "#f0954f", "width": 2 },
                "itemStyle": { "color": "#f0954f" },
                "tooltip": { "valueFormatter": "fn:comma2" },
                "z": 2,
                "markLine": {
                    "silent": true,
                    "symbol": "none",
                    "lineStyle": { "color": "#ef5350", "type": "dashed", "width": 2 },
                    "label": {
                        "formatter": "容量 {c} GiB",
                        "position": "insideEndTop",
                        "color": "#ef5350",
                        "fontSize": 10,
                    },
                    "data": [{ "yAxis": cap_gib }],
                },
                "markArea": {
                    "silent": true,
                    "itemStyle": { "color": "rgba(239,83,80,0.14)" },
                    "label": {
                        "formatter": "超出",
                        "position": "insideTopRight",
                        "color": "#ef5350",
                        "fontSize": 10,
                    },
                    "data": mark_area,
                },
            },
            {
                "name": "当前工作点",
                "type": "scatter",
                "data": [[x_max, cur_y]],
                "symbolSize": 10,
                "itemStyle": { "color": "#f0954f", "borderColor": "#fff", "borderWidth": 1 },
                "tooltip": {
                    "formatter": "fn:kvCurTip",
                },
                "z": 3,
            },
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use analyzer::model::models;
    use analyzer::npu::systems;
    use analyzer::{analyze, Analysis, Bits};

    fn case(tp: u32) -> (analyzer::Report, u64) {
        let (batch, input_tokens, output_tokens) = (8, 2048, 256);
        let r = analyze(
            models::get("meta-llama/Llama-3.1-8B").unwrap(),
            &systems::get("H100_GPU").unwrap(),
            &Analysis {
                batch_size: batch,
                input_tokens,
                output_tokens,
                tp,
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        (r, input_tokens + output_tokens)
    }

    #[test]
    fn current_point_matches_total_bytes_tp1() {
        let (r, ctx) = case(1);
        // tp=1:每卡 KV = 每 token 字节·batch·ctx,与逐算子聚合精确一致
        let cur = per_card_bytes(&r, kv_rate(&r, ctx), ctx as f64);
        assert!(
            (cur - r.total_bytes as f64).abs() / (r.total_bytes as f64) < 1e-9,
            "{cur} vs {}",
            r.total_bytes
        );
    }

    #[test]
    fn current_point_matches_total_bytes_tp8() {
        let (r, ctx) = case(8);
        let cur = per_card_bytes(&r, kv_rate(&r, ctx), ctx as f64);
        // Hkv=8 被 TP 8 整除:精确一致(1e-9 相对误差以内)
        assert!(
            (cur - r.total_bytes as f64).abs() / (r.total_bytes as f64) < 1e-9,
            "{cur} vs {}",
            r.total_bytes
        );
    }

    /// 回归:每卡 KV 速率曾按「每序列 KV ÷ tp」均分估算。
    ///
    /// TP 不整除 KV 头数时,GenZ 口径是每卡 ⌈Hkv/tp⌉ 个头 —— Qwen2.5-7B(Hkv=4)
    /// 在 TP 8 下每卡留 1 个头,是均分值的 2 倍。曲线的「当前工作点」因此只有
    /// 显存卡读数的 59%,「超过容量于 ctx≈…」的交点也差 2 倍。
    /// 曲线必须和显存卡同源:工作点 == report.total_bytes。
    #[test]
    fn current_point_is_exact_when_tp_does_not_divide_kv_heads() {
        let (batch, input_tokens, output_tokens, tp) = (64u64, 8192u64, 1024u64, 8u32);
        let r = analyze(
            models::get("Qwen/Qwen2.5-7B").unwrap(),
            &systems::get("H100_GPU").unwrap(),
            &Analysis {
                batch_size: batch,
                input_tokens,
                output_tokens,
                tp,
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        let ctx = input_tokens + output_tokens;
        let cur = per_card_bytes(&r, kv_rate(&r, ctx), ctx as f64);
        assert!(
            (cur - r.total_bytes as f64).abs() / (r.total_bytes as f64) < 1e-9,
            "曲线工作点 {cur} B vs 显存卡 {} B({:.1}%)",
            r.total_bytes,
            cur / r.total_bytes as f64 * 100.0
        );
        // 上一条断言对任何 kv_bytes 都成立(kv_rate 就取自它),只区分得出旧公式;
        // 这里再钉住 kv_bytes **本身**的 ceil 分片口径(独立闭式,不经过 kv_rate):
        // Qwen2.5-7B:L=28、Hkv=4、Dq=128,TP 8 下每卡 ⌈4/8⌉ 个头。
        let per_card_kv_heads: u64 = 1;
        assert_eq!(
            r.kv_bytes,
            2 * 28 * per_card_kv_heads * 128 * ctx * 2 * batch
        );
        // 对照:按「每序列 KV × batch ÷ tp」均分估算只有真实值的一半
        let even_split = r.kv_bytes_per_seq as f64 * batch as f64 / tp as f64;
        assert!(
            (r.kv_bytes as f64 - 2.0 * even_split).abs() < 1.0,
            "ceil 分片应为均分值的 2 倍:{} vs even={even_split}",
            r.kv_bytes
        );
        // 超容量的交点与 fits_in_memory 也必须自洽:曲线末点超容量 ⇔ 报告判 OOM
        let o = option(&r, ctx);
        let overflows = r.total_bytes > r.mem_size_bytes;
        assert_eq!(
            !o["series"][1]["markArea"]["data"]
                .as_array()
                .unwrap()
                .is_empty(),
            overflows,
            "markArea 与 fits_in_memory 不一致"
        );
    }

    #[test]
    fn option_series_and_points() {
        let (r, ctx) = case(1);
        let o = option(&r, ctx);
        let series = o["series"].as_array().unwrap();
        assert_eq!(series.len(), 3);
        assert_eq!(series[0]["data"].as_array().unwrap().len(), POINTS);
        assert_eq!(series[1]["data"].as_array().unwrap().len(), POINTS);
        // 当前工作点单点,且等于曲线末点
        let cur = series[2]["data"][0].as_array().unwrap();
        let last = series[1]["data"][POINTS - 1].as_array().unwrap();
        assert_eq!(cur[0].as_f64().unwrap(), ctx as f64);
        assert!((cur[1].as_f64().unwrap() - last[1].as_f64().unwrap()).abs() < 1e-9);
        // 权重水平线
        for p in series[0]["data"].as_array().unwrap() {
            assert!((p[1].as_f64().unwrap() - r.weight_bytes as f64 / GIB).abs() < 1e-9);
        }
    }

    #[test]
    fn large_out_marks_overflow_area() {
        // H100 80GiB、8B 权重 ~15GiB:batch=8、ctx 足够大时超容量 → markArea 非空
        // (输入/输出取 analyzer 的规模上限,仍足以撑爆 80GiB)
        let (input_tokens, output_tokens) = (65_536, 65_536);
        let r = analyze(
            models::get("meta-llama/Llama-3.1-8B").unwrap(),
            &systems::get("H100_GPU").unwrap(),
            &Analysis {
                batch_size: 8,
                input_tokens,
                output_tokens,
                tp: 1,
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        let o = option(&r, input_tokens + output_tokens);
        let area = o["series"][1]["markArea"]["data"].as_array().unwrap();
        assert!(!area.is_empty(), "应有超出区域");
        assert!(!r.fits_in_memory);
    }

    #[test]
    fn small_case_no_overflow_area() {
        let (r, ctx) = case(1);
        let o = option(&r, ctx);
        let area = o["series"][1]["markArea"]["data"].as_array().unwrap();
        assert!(area.is_empty());
    }
}
