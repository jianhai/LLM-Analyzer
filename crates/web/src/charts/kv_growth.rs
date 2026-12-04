//! KV 显存增长曲线 option 构造(每卡)。
//!
//! - x = 上下文长度 0 → ctx_len(约 64 个均匀点);y = 每卡需求 GiB
//! - 两条线:权重(水平)、权重+KV(线性增长)
//! - 注意 `Report.kv_bytes_per_seq` 已含 (in+out) 因子(闭式值为"整序列"),
//!   每上下文增长率 = kv_bytes_per_seq / ctx_len
//! - KV 每卡 ≈ 每序列每 token 字节 · batch · ctx / tp(Hkv 均匀分片时精确,
//!   ceil 分片时近似;tp=1 精确)
//! - 容量虚线 + 超出交点后的红色 markArea("超出"注记)
//! - 当前 (ctx_len) 工作点打标记(scatter 单点)

use analyzer::units::GIB;
use analyzer::Report;
use serde_json::{json, Value};

/// 曲线采样点数。
const POINTS: usize = 64;

/// 每上下文每卡 KV 增长率(bytes/token):Report.kv_bytes_per_seq 为整序列
/// (含 ctx_len 因子)的未分片闭式值,先除回 ctx_len 再按 batch/tp 放缩。
fn kv_rate(report: &Report, ctx_len: u64, batch: u64, tp: u32) -> f64 {
    report.kv_bytes_per_seq as f64 / ctx_len.max(1) as f64 * batch as f64 / tp as f64
}

/// 每卡需求(bytes)在 ctx 处的值(kv_rate 为每 token 增长率)。
pub fn per_card_bytes(report: &Report, rate: f64, ctx: f64) -> f64 {
    report.weight_bytes as f64 + rate * ctx
}

/// 构造 KV 增长 option。ctx_len = in+out(当前工作点)。
pub fn option(report: &Report, ctx_len: u64, batch: u64, tp: u32) -> Value {
    let x_max = ctx_len.max(1) as f64;
    let weight_gib = report.weight_bytes as f64 / GIB;
    let cap_gib = report.mem_size_bytes as f64 / GIB;
    let rate = kv_rate(report, ctx_len, batch, tp);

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
        "legend": { "bottom": 0, "data": ["权重", "权重+KV", "容量", "当前工作点"] },
        "grid": { "left": 64, "right": 24, "top": 96, "bottom": 44 },
        "xAxis": {
            "type": "value",
            "min": 0.0,
            "max": x_max,
            "name": "上下文长度",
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

    fn case(tp: u32) -> (analyzer::Report, u64, u64, u32) {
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
        (r, input_tokens + output_tokens, batch, tp)
    }

    #[test]
    fn current_point_matches_total_bytes_tp1() {
        let (r, ctx, batch, tp) = case(1);
        // tp=1:每卡 KV = 每 token 字节·batch·ctx,与逐算子聚合精确一致
        let cur = per_card_bytes(&r, kv_rate(&r, ctx, batch, tp), ctx as f64);
        assert!(
            (cur - r.total_bytes as f64).abs() / (r.total_bytes as f64) < 1e-9,
            "{cur} vs {}",
            r.total_bytes
        );
    }

    #[test]
    fn current_point_approx_total_bytes_tp8() {
        let (r, ctx, batch, tp) = case(8);
        let cur = per_card_bytes(&r, kv_rate(&r, ctx, batch, tp), ctx as f64);
        // ceil 分片近似,允许 5% 相对误差
        assert!(
            (cur - r.total_bytes as f64).abs() / (r.total_bytes as f64) < 0.05,
            "{cur} vs {}",
            r.total_bytes
        );
    }

    #[test]
    fn option_series_and_points() {
        let (r, ctx, batch, tp) = case(1);
        let o = option(&r, ctx, batch, tp);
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
        // H100 80GiB、8B 权重 ~15GiB:batch=8、out 足够大时超容量 → markArea 非空
        let r = analyze(
            models::get("meta-llama/Llama-3.1-8B").unwrap(),
            &systems::get("H100_GPU").unwrap(),
            &Analysis {
                batch_size: 8,
                input_tokens: 262144,
                output_tokens: 262144,
                tp: 1,
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        let o = option(&r, 524288, 8, 1);
        let area = o["series"][1]["markArea"]["data"].as_array().unwrap();
        assert!(!area.is_empty(), "应有超出区域");
        assert!(!r.fits_in_memory);
    }

    #[test]
    fn small_case_no_overflow_area() {
        let (r, ctx, batch, tp) = case(1);
        let o = option(&r, ctx, batch, tp);
        let area = o["series"][1]["markArea"]["data"].as_array().unwrap();
        assert!(area.is_empty());
    }
}
