//! 经典 Roofline 图的 ECharts option 构造(log-log)。
//!
//! - x 轴:算子强度 FLOP/Byte(log)
//! - y 轴:可达吞吐 FLOP/s(log)
//! - 屋顶线:y = min(peak_flops, x × BW_eff),按当前系统/精度计算
//! - 算子散点:prefill/decode 两相分色,气泡大小 ∝ ms(平方根映射)
//! - intensity==0 或 attained==0 的算子(纯通信)不画(log 轴无意义)

use analyzer::analyze::Phase;
use analyzer::npu::NpuSpec;
use analyzer::units::{compute_multiplier, GIB, TERA};
use analyzer::{Bits, Report};
use serde_json::{json, Value};

/// 屋顶线绘制点数
const ROOF_POINTS: usize = 200;
/// x 轴默认范围(decade)
const X_MIN: f64 = 0.1;
const X_MAX: f64 = 1e4;
/// 气泡尺寸范围(像素直径)
const BUBBLE_MIN: f64 = 8.0;
const BUBBLE_MAX: f64 = 42.0;

/// 当前精度下的有效峰值 FLOP/s(bf16 峰值 / compute_multiplier × eff_compute)。
pub fn peak_flops(sys: &NpuSpec, bits: Bits) -> f64 {
    sys.flops_tflops * TERA / compute_multiplier(bits) * sys.eff_compute
}

/// 有效片外带宽 B/s。
pub fn bw_eff(sys: &NpuSpec) -> f64 {
    sys.mem_bw_gib * GIB * sys.eff_mem
}

/// 构造 roofline option。sys 为当前生效系统(Report 的算子也按同一系统/精度算出)。
pub fn option(report: &Report, sys: &NpuSpec, bits: Bits) -> Value {
    let peak = peak_flops(sys, bits);
    let bw = bw_eff(sys);

    // 可画算子:强度与吞吐均 > 0(排除纯通信算子)
    let plottable: Vec<_> = report
        .per_op
        .iter()
        .filter(|o| o.intensity > 0.0 && o.attained_flops > 0.0)
        .collect();
    let skipped: String = report
        .per_op
        .iter()
        .filter(|o| o.intensity <= 0.0 || o.attained_flops <= 0.0)
        .map(|o| o.name.as_str())
        .collect::<Vec<_>>()
        .join("、");

    // x 范围:按数据 decade 对齐(pad 整格),保证 log 轴刻度落在 10^k 上
    let mut lo = X_MIN;
    let mut hi = X_MAX;
    if !plottable.is_empty() {
        let d: Vec<_> = plottable.iter().map(|o| o.intensity.log10()).collect();
        let dmin = d.iter().cloned().fold(f64::INFINITY, f64::min);
        let dmax = d.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let lo2 = lo.max(10f64.powf(dmin.floor()));
        let hi2 = hi.min(10f64.powf(dmax.ceil()));
        if hi2 > lo2 {
            lo = lo2;
            hi = hi2;
        }
    }

    // y 范围:散点与屋顶线 min(peak, x·bw) 的下界/上界各 pad 半格
    let roof_min_at = |x: f64| peak.min(x * bw);
    let mut y_lo = roof_min_at(lo);
    let mut y_hi = peak;
    for o in &plottable {
        y_lo = y_lo.min(o.attained_flops);
        y_hi = y_hi.max(o.attained_flops);
    }
    // 同样 decade 对齐,避免 log 轴出现 2.4169… 之类的非整刻度
    y_lo = 10f64.powf((y_lo.log10() - 1.0).floor()).max(1e6);
    y_hi = 10f64.powf(y_hi.min(peak).log10().ceil());

    // 屋顶线:200 点
    let roof: Vec<(f64, f64)> = (0..ROOF_POINTS)
        .map(|i| {
            let x = lo * (hi / lo).powf(i as f64 / (ROOF_POINTS - 1) as f64);
            (x, roof_min_at(x))
        })
        .collect();
    let roof_data: Vec<Value> = roof.iter().map(|(x, y)| json!([x, y])).collect();

    // 散点:气泡 ∝ sqrt(ms),tooltip 内容编码进 name(ECharts 字符串 formatter)
    let max_ms = plottable
        .iter()
        .map(|o| o.ms)
        .fold(0.0f64, f64::max)
        .max(f64::MIN_POSITIVE);
    let scatter = |phase: Phase, color: &str| -> Value {
        let data: Vec<Value> = plottable
            .iter()
            .filter(|o| o.phase == phase)
            .map(|o| {
                let size = (BUBBLE_MIN + (o.ms / max_ms).sqrt() * (BUBBLE_MAX - BUBBLE_MIN))
                    .clamp(BUBBLE_MIN, BUBBLE_MAX);
                let name = format!(
                    "{}\n{} · {} ms · MACs {} · {} B\nintensity {:.1} FLOP/B · {}-bound",
                    o.name,
                    phase_label(phase),
                    crate::fmt::ms(o.ms),
                    crate::fmt::tps(o.macs as f64),
                    crate::fmt::gb(o.bytes as f64),
                    o.intensity,
                    o.bound.label(),
                );
                json!({
                    "value": [o.intensity, o.attained_flops],
                    "name": name,
                    "symbolSize": size,
                })
            })
            .collect();
        json!({
            "name": phase_label(phase),
            "type": "scatter",
            "itemStyle": { "color": color, "opacity": 0.75 },
            "emphasis": { "focus": "series" },
            "data": data,
        })
    };

    // 图例注脚:纯通信算子不参与 roofline(不列名单,避免过长被裁切)
    let subtitle = format!(
        "{} · peak {:.0} TFLOP/s · BW {:.1} TB/s{}",
        bits.label(),
        peak / TERA,
        bw / 1e12,
        if skipped.is_empty() {
            ""
        } else {
            " · 通信算子不参与 roofline"
        }
    );

    json!({
        "title": {
            "text": "Roofline(每卡)",
            "subtext": subtitle,
            "left": "center",
            "textStyle": { "fontSize": 14 },
        },
        "tooltip": {
            "trigger": "item",
            "formatter": "{b}",
            "confine": true,
        },
        "legend": {
            "data": ["Prefill", "Decode", "Roofline"],
            "top": 42,
        },
        "grid": { "left": 70, "right": 30, "top": 80, "bottom": 50 },
        "xAxis": {
            "type": "log",
            "logBase": 10,
            "min": lo,
            "max": hi,
            "name": "算子强度 (FLOP/Byte)",
            "nameLocation": "middle",
            "nameGap": 30,
            "axisLine": { "show": true },
            "splitLine": { "show": true, "lineStyle": { "type": "dashed", "opacity": 0.3 } },
            "axisLabel": { "formatter": "fn:logTick" },
        },
        "yAxis": {
            "type": "log",
            "logBase": 10,
            "min": y_lo,
            "max": y_hi,
            "name": "可达吞吐 (FLOP/s)",
            "nameLocation": "middle",
            "nameGap": 40,
            "axisLine": { "show": true },
            "splitLine": { "show": true, "lineStyle": { "type": "dashed", "opacity": 0.3 } },
            "axisLabel": { "formatter": "fn:logTick" },
        },
        "series": [
            {
                "name": "Roofline",
                "type": "line",
                "data": roof_data,
                "symbol": "none",
                "smooth": false,
                "lineStyle": { "color": "#616161", "width": 2 },
                "itemStyle": { "color": "#616161" },
                "tooltip": { "formatter": "{c}" },
                "z": 1,
            },
            scatter(Phase::Prefill, "#1976d2"),
            scatter(Phase::Decode, "#f57c00"),
        ],
    })
}

fn phase_label(p: Phase) -> &'static str {
    match p {
        Phase::Prefill => "Prefill",
        Phase::Decode => "Decode",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use analyzer::model::models;
    use analyzer::npu::systems;
    use analyzer::{analyze, Analysis};

    fn report() -> analyzer::Report {
        analyze(
            models::get("meta-llama/Llama-3.1-8B").unwrap(),
            &systems::get("H100_GPU").unwrap(),
            &Analysis {
                batch_size: 8,
                input_tokens: 2048,
                output_tokens: 256,
                tp: 1,
                bits: Bits::Bf16,
            },
        )
        .unwrap()
    }

    #[test]
    fn option_has_series_and_axes() {
        let o = option(&report(), &systems::get("H100_GPU").unwrap(), Bits::Bf16);
        assert_eq!(o["series"].as_array().unwrap().len(), 3);
        assert!(o["xAxis"]["min"].as_f64().unwrap() > 0.0);
        assert!(o["yAxis"]["min"].as_f64().unwrap() > 0.0);
        // 屋顶线 200 点,y = min(peak, x*bw)
        let sys = systems::get("H100_GPU").unwrap();
        let peak = peak_flops(&sys, Bits::Bf16);
        let bw = bw_eff(&sys);
        let s0 = &o["series"][0];
        assert_eq!(s0["data"].as_array().unwrap().len(), 200);
        let p = s0["data"].as_array().unwrap()[100].as_array().unwrap();
        let x = p[0].as_f64().unwrap();
        assert!((p[1].as_f64().unwrap() - peak.min(x * bw)).abs() < 1.0);
    }

    #[test]
    fn fp8_peak_is_2x_bf16() {
        let sys = systems::get("H100_GPU").unwrap();
        assert!((peak_flops(&sys, Bits::Fp8) / peak_flops(&sys, Bits::Bf16) - 2.0).abs() < 1e-9);
    }

    #[test]
    fn zero_intensity_ops_excluded() {
        let r = report();
        let o = option(&r, &systems::get("H100_GPU").unwrap(), Bits::Bf16);
        let excluded: Vec<&str> = r
            .per_op
            .iter()
            .filter(|op| op.intensity <= 0.0 || op.attained_flops <= 0.0)
            .map(|op| op.name.as_str())
            .collect();
        let plotted: Vec<String> = o["series"].as_array().unwrap()[1..3]
            .iter()
            .flat_map(|s| {
                s["data"].as_array().unwrap().iter().map(|d| {
                    d["name"]
                        .as_str()
                        .unwrap()
                        .lines()
                        .next()
                        .unwrap()
                        .to_string()
                })
            })
            .collect();
        for ex in excluded {
            assert!(
                !plotted.iter().any(|n| n == ex),
                "{ex} should not be plotted"
            );
        }
    }
}
