//! 结果摘要:把当前配置与关键指标拼成一段可直接粘贴到 issue / 聊天窗口的纯文本。

use analyzer::Report;
use leptos::prelude::*;

use crate::fmt;
use crate::state::AppCtx;

/// 生成摘要文本。
///
/// 格式刻意保持「标签 + 值」两列对齐,便于在纯文本环境里阅读;
/// 数值一律走 `fmt` 统一单位(µs/ms、GiB、千分位)。
pub fn summary_text(ctx: &AppCtx, r: &Report) -> String {
    let model = ctx.model();
    let system = ctx.system();
    let fits = if r.fits_in_memory {
        "✓ 放得下"
    } else {
        "✗ OOM"
    };

    format!(
        "LLM Roofline Analyzer · 结果摘要\n\
         模型    {}\n\
         系统    {}\n\
         配置    {} · TP {} · batch {}\n\
         上下文  输入 {} / 输出 {} token\n\
         TTFT    {}\n\
         TPOT    {}\n\
         吞吐    {} tok/s\n\
         显存    {} 每卡(权重 {} / KV {})\n\
         容量    {} 每卡 · {}\n",
        model.name,
        system.name,
        ctx.bits.get().label(),
        ctx.tp.get(),
        ctx.batch.get(),
        ctx.in_len.get(),
        ctx.out_len.get(),
        fmt::ms(r.ttft_ms),
        fmt::ms(r.tpot_ms),
        fmt::tps(r.decode_throughput_tps),
        fmt::gb(r.total_bytes as f64),
        fmt::gb(r.weight_bytes as f64),
        fmt::gb(r.kv_bytes as f64),
        fmt::gb(r.mem_size_bytes as f64),
        fits,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use analyzer::{analyze, Analysis, Bits};

    #[test]
    fn summary_contains_key_facts() {
        let ctx = AppCtx::new();
        let r = analyze(
            &ctx.model(),
            &ctx.system(),
            &Analysis {
                batch_size: 1,
                input_tokens: 2048,
                output_tokens: 256,
                tp: 1,
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        let s = summary_text(&ctx, &r);
        assert!(s.contains("meta-llama/Llama-3.1-8B"));
        assert!(s.contains("H100_GPU"));
        assert!(s.contains("bf16"));
        assert!(s.contains("TTFT"));
        assert!(s.contains("TPOT"));
        assert!(s.contains("GiB"));
        assert!(s.contains("放得下"));
        // 纯文本:不含制表符或 ANSI 转义
        assert!(!s.contains('\t'));
        assert!(!s.contains('\u{1b}'));
    }
}
