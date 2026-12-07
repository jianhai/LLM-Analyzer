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
    // MoE:每个解码步读到的权重(远小于常驻权重);n-gram 表等主机侧权重
    let moe_line = (r.active_weight_bytes > 0 && model.moe.is_some()).then(|| {
        format!(
            "激活    {} 每卡(batch 1 每个 token 读的权重)\n",
            fmt::bytes(r.active_weight_bytes as f64)
        )
    });
    let host_line = (r.host_weight_bytes > 0).then(|| {
        format!(
            "主机    {}(n-gram 表等,不占加速器显存)\n",
            fmt::bytes(r.host_weight_bytes as f64)
        )
    });
    // 显存拆分:纯 GQA 模型「权重 / KV」,混合注意力模型多一段固定的「状态」
    let (state_part, state) = if r.state_bytes > 0 {
        (
            format!(" / 状态 {}", fmt::bytes(r.state_bytes as f64)),
            format!(
                "状态    {} 每序列(fp32,不随上下文增长)\n",
                fmt::bytes(r.state_bytes_per_seq as f64)
            ),
        )
    } else {
        (String::new(), String::new())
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
         显存    {} 每卡(权重 {}{} / KV {})\n\
         {}{}{}容量    {} 每卡 · {}\n",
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
        fmt::bytes(r.total_bytes as f64),
        fmt::bytes(r.weight_bytes as f64),
        state_part,
        fmt::bytes(r.kv_bytes as f64),
        state,
        moe_line.unwrap_or_default(),
        host_line.unwrap_or_default(),
        fmt::bytes(r.mem_size_bytes as f64),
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

    /// 回归:显存曾固定按 GiB 显示两位小数,极小的自定义模型四处都是「0.00 GiB」
    /// (和「百万级 MACs 显示成 0.00 G」同一类问题)。应跟随 `fmt::bytes` 分档。
    /// 混合注意力模型的摘要把固定的「状态」段单列出来。
    #[test]
    fn summary_lists_state_for_hybrid_models() {
        let ctx = AppCtx::new();
        ctx.model_key.set("Qwen/Qwen3.8-27B");
        let r = analyze(
            &ctx.model(),
            &ctx.system(),
            &Analysis {
                batch_size: 4,
                input_tokens: 2048,
                output_tokens: 256,
                tp: 1,
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        let s = summary_text(&ctx, &r);
        let mem = s.lines().find(|l| l.starts_with("显存")).unwrap();
        assert!(mem.contains("/ 状态 "), "{mem}");
        let state = s.lines().find(|l| l.starts_with("状态")).unwrap();
        assert!(
            state.contains("每序列") && state.contains("146.81 MiB"),
            "{state}"
        );
        // 纯 GQA 模型的摘要不变
        let plain = AppCtx::new();
        let s8 = summary_text(
            &plain,
            &analyze(
                &plain.model(),
                &plain.system(),
                &Analysis {
                    batch_size: 1,
                    input_tokens: 2048,
                    output_tokens: 256,
                    tp: 1,
                    bits: Bits::Bf16,
                },
            )
            .unwrap(),
        );
        assert!(!s8.contains("状态"), "{s8}");
        let mem8 = s8.lines().find(|l| l.starts_with("显存")).unwrap();
        assert!(mem8.contains("(权重 ") && mem8.contains(" / KV "), "{mem8}");
    }

    #[test]
    fn tiny_model_memory_is_not_rounded_to_zero() {
        let ctx = AppCtx::new();
        let mut m = ctx.model();
        m.vocab_size = 1;
        m.hidden_size = 64;
        m.intermediate_size = 1;
        m.num_ffi = 1;
        m.num_decoder_layers = 1;
        m.num_attention_heads = 1;
        m.num_key_value_heads = 1;
        m.head_dim = 1;
        ctx.custom_model.set(Some(m));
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
        assert!(r.total_bytes < 1 << 20, "场景应是不足 1 MiB 的小模型");
        let s = summary_text(&ctx, &r);
        let mem_line = s.lines().find(|l| l.starts_with("显存")).unwrap();
        // 三个读数(总 / 权重 / KV)都不足 1 MiB:单位应是 KiB,整行不出现 GiB
        assert!(
            mem_line.contains("KiB") && !mem_line.contains("GiB"),
            "{mem_line}"
        );
    }
}
