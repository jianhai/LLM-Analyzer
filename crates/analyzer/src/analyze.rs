//! 端到端分析:prefill/decode roofline 计时聚合与内存报告。
//! 对齐 GenZ llm_prefill.py / llm_decode.py + analyse_model.py 的聚合口径。

use crate::comm;
use crate::model::{decode_ops, prefill_ops, ModelConfig};
use crate::npu::NpuSpec;
use crate::ops::Op;
use crate::roofline::{self, Bound};
use crate::units::{mem_gb_to_bytes, mem_multiplier, Bits};

/// 分析请求:并行度与 batch/token 配置
pub struct Analysis {
    pub batch_size: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub tp: u32,
    pub bits: Bits,
}

#[derive(Debug, PartialEq, Eq)]
pub enum AnalysisError {
    InvalidConfig(String),
}

/// 同名算子(prefill+decode 合并)的聚合统计
pub struct OpStat {
    pub name: String,
    pub count: u64,
    pub macs: u64,
    pub bytes: u64,
    pub ms: f64,
    pub bound: Bound,
    pub intensity: f64,
    pub attained_flops: f64,
}

/// 端到端报告
pub struct Report {
    pub ttft_ms: f64,
    pub tpot_ms: f64,
    pub prefill_throughput_tps: f64,
    pub decode_throughput_tps: f64,
    pub weight_bytes: u64,
    pub kv_bytes: u64,
    pub kv_bytes_per_seq: u64,
    pub total_bytes: u64,
    pub mem_size_bytes: u64,
    pub fits_in_memory: bool,
    pub per_op: Vec<OpStat>,
}

impl Analysis {
    fn validate(&self, m: &ModelConfig) -> Result<(), AnalysisError> {
        if self.batch_size < 1 {
            return Err(AnalysisError::InvalidConfig(
                "batch_size must be >= 1".into(),
            ));
        }
        if self.input_tokens < 1 {
            return Err(AnalysisError::InvalidConfig(
                "input_tokens must be >= 1".into(),
            ));
        }
        if self.tp < 1 {
            return Err(AnalysisError::InvalidConfig("tp must be >= 1".into()));
        }
        if m.num_key_value_heads > m.num_attention_heads {
            return Err(AnalysisError::InvalidConfig(
                "num_key_value_heads must be <= num_attention_heads".into(),
            ));
        }
        Ok(())
    }
}

/// 逐算子计时(含 Sync 集合通信),并把结果累加进聚合表与总时延
fn accumulate(ops: &[Op], sys: &NpuSpec, a: &Analysis, total_s: &mut f64, acc: &mut Vec<Acc>) {
    for op in ops {
        let mut c = roofline::cost(op, sys, a.bits, a.batch_size);
        if matches!(op, Op::Sync { .. }) {
            c = c.with_comm(comm::sync_time_s(op, sys, a.bits, a.batch_size));
        }
        *total_s += c.exec_s;
        let t = op.tensors(a.batch_size);
        if !acc.iter().any(|e| e.name == op.name()) {
            acc.push(Acc {
                name: op.name().to_string(),
                count: 0,
                macs: 0,
                bytes: 0,
                ms: 0.0,
                bound: c.bound,
            });
        }
        let entry = acc.iter_mut().find(|e| e.name == op.name()).unwrap();
        entry.count += 1;
        entry.macs += op.macs(a.batch_size);
        entry.bytes += t.total_bytes(a.bits);
        entry.ms += c.exec_s * 1000.0;
        entry.bound = c.bound;
    }
}

struct Acc {
    name: String,
    count: u64,
    macs: u64,
    bytes: u64,
    ms: f64,
    bound: Bound,
}

pub fn analyze(m: &ModelConfig, s: &NpuSpec, a: &Analysis) -> Result<Report, AnalysisError> {
    a.validate(m)?;

    // GenZ 语义:decode 的 KV 窗口至少覆盖 1 个 token(output_gen_tokens >= 1)
    let out = a.output_tokens.max(1);
    let prefill = prefill_ops(m, a.input_tokens, a.tp);
    let decode = decode_ops(m, a.input_tokens, out, a.tp);

    let mut ttft_s = 0.0;
    let mut tpot_s = 0.0;
    let mut acc: Vec<Acc> = Vec::new();
    accumulate(&prefill, s, a, &mut ttft_s, &mut acc);
    accumulate(&decode, s, a, &mut tpot_s, &mut acc);

    // 权重只在 prefill 统计一遍(decode 的 GEMM 权重与 prefill 相同)
    let weight_elems: u64 = prefill.iter().map(|op| op.weight_elems()).sum();
    let weight_bytes = weight_elems
        .checked_mul(mem_multiplier(a.bits) as u64)
        .expect("weight byte overflow");

    let kv_elems: u64 = decode.iter().map(|op| op.kv_elems(a.batch_size)).sum();
    let kv_bytes = kv_elems
        .checked_mul(mem_multiplier(a.bits) as u64)
        .expect("kv byte overflow");
    let kv_bytes_per_seq = (2
        * m.num_decoder_layers
        * m.num_key_value_heads
        * m.head_dim
        * (a.input_tokens + a.output_tokens))
        .checked_mul(mem_multiplier(a.bits) as u64)
        .expect("kv per-seq byte overflow");

    let total_bytes = weight_bytes + kv_bytes;
    let mem_size_bytes = mem_gb_to_bytes(s.mem_size_gb);
    // GenZ 口径:prefill_ops/decode_ops 已按 tp 分片生成算子,weight/kv 字节即每卡需求,
    // 直接与单卡容量比较
    let fits_in_memory = total_bytes as f64 <= mem_size_bytes;

    let per_op = acc
        .into_iter()
        .map(|e| {
            let intensity = if e.bytes > 0 {
                (e.macs as f64 * 2.0) / e.bytes as f64
            } else {
                0.0
            };
            let attained_flops = if e.ms > 0.0 {
                (e.macs as f64 * 2.0) / (e.ms / 1000.0)
            } else {
                0.0
            };
            OpStat {
                name: e.name,
                count: e.count,
                macs: e.macs,
                bytes: e.bytes,
                ms: e.ms,
                bound: e.bound,
                intensity,
                attained_flops,
            }
        })
        .collect();

    let bs = a.batch_size as f64;
    Ok(Report {
        ttft_ms: ttft_s * 1000.0,
        tpot_ms: tpot_s * 1000.0,
        prefill_throughput_tps: 1000.0 * bs / (ttft_s * 1000.0),
        decode_throughput_tps: 1000.0 * bs / (tpot_s * 1000.0),
        weight_bytes,
        kv_bytes,
        kv_bytes_per_seq,
        total_bytes,
        mem_size_bytes: mem_size_bytes as u64,
        fits_in_memory,
        per_op,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::models;
    use crate::npu::systems;
    fn base() -> Analysis {
        Analysis {
            batch_size: 1,
            input_tokens: 8,
            output_tokens: 8,
            tp: 1,
            bits: Bits::Bf16,
        }
    }

    fn h100() -> NpuSpec {
        systems::get("H100_GPU").unwrap()
    }

    fn llama8b() -> &'static ModelConfig {
        models::get("meta-llama/Llama-3.1-8B").unwrap()
    }

    #[test]
    fn llama8b_memory_report() {
        let r = analyze(
            llama8b(),
            &h100(),
            &Analysis {
                batch_size: 1,
                input_tokens: 2048,
                output_tokens: 256,
                tp: 1,
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        // python3: 8,029,995,008 params × 2B = 16,059,990,016
        assert_eq!(r.weight_bytes, 16_059_990_016);
        // python3: 2·32·8·128·(2048+256)·2 = 301,989,888
        assert_eq!(r.kv_bytes_per_seq, 301_989_888);
        assert_eq!(r.kv_bytes, 301_989_888); // 单序列
        assert_eq!(r.total_bytes, r.weight_bytes + r.kv_bytes);
        assert_eq!(r.mem_size_bytes, (80.0 * 1024.0 * 1_048_576.0) as u64);
        assert!(r.fits_in_memory);
        // 粗检防回归(python3 金标准:ttft≈35.48ms, tpot≈4.19ms)
        assert!((1.0..200.0).contains(&r.ttft_ms), "ttft={}", r.ttft_ms);
        assert!((0.5..100.0).contains(&r.tpot_ms), "tpot={}", r.tpot_ms);
        assert!((r.prefill_throughput_tps - 1000.0 / r.ttft_ms).abs() < 1e-9);
        assert!((r.decode_throughput_tps - 1000.0 / r.tpot_ms).abs() < 1e-9);
    }

    #[test]
    fn tp8_shards_memory() {
        let r = analyze(
            llama8b(),
            &h100(),
            &Analysis {
                batch_size: 1,
                input_tokens: 2048,
                output_tokens: 256,
                tp: 8,
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        // 算子序列已按 tp 分片:weight_bytes 即每卡需求 = 全量/8(python3: 16,059,990,016/8)
        assert_eq!(r.weight_bytes, 2_007_498_752);
        // kv 同样分片:2·32·1·128·2304 元素 × 2B = 37,748,736 字节
        assert_eq!(r.kv_bytes, 37_748_736);
        assert!((r.total_bytes as f64) < r.mem_size_bytes as f64);
        assert!(r.fits_in_memory);
        // "MHA AR" 只在 tp>1 时出现
        assert!(r.per_op.iter().any(|o| o.name == "MHA AR"));
    }

    #[test]
    fn oom_detected() {
        let r = analyze(
            llama8b(),
            &systems::get("A100_40GB_GPU").unwrap(),
            &Analysis {
                batch_size: 32,
                input_tokens: 8192,
                output_tokens: 1024,
                tp: 1,
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        // python3: weight=16,059,990,016; kv=32·2·32·8·128·9216·2 = 38,654,705,664
        // total = 54,714,695,680 > 40GiB = 42,949,672,960
        assert_eq!(r.total_bytes, 54_714_695_680);
        assert!(!r.fits_in_memory);
    }

    #[test]
    fn invalid_configs() {
        let bad_kv = ModelConfig {
            name: "bad",
            vocab_size: 8,
            hidden_size: 8,
            intermediate_size: 8,
            num_ffi: 2,
            num_decoder_layers: 1,
            num_attention_heads: 4,
            num_key_value_heads: 8, // > heads
            head_dim: 8,
        };
        assert!(analyze(&bad_kv, &h100(), &base()).is_err());
        let mut t0 = base();
        t0.tp = 0;
        assert!(matches!(
            analyze(llama8b(), &h100(), &t0),
            Err(AnalysisError::InvalidConfig(_))
        ));
        let mut b0 = base();
        b0.batch_size = 0;
        assert!(analyze(llama8b(), &h100(), &b0).is_err());
        let mut i0 = base();
        i0.input_tokens = 0;
        assert!(analyze(llama8b(), &h100(), &i0).is_err());
    }

    #[test]
    fn per_op_aggregation() {
        let r = analyze(
            llama8b(),
            &h100(),
            &Analysis {
                batch_size: 1,
                input_tokens: 2048,
                output_tokens: 256,
                tp: 1,
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        let qkv = r.per_op.iter().find(|o| o.name == "QKV").unwrap();
        assert_eq!(qkv.count, 64); // prefill 32 + decode 32
        let up = r.per_op.iter().find(|o| o.name == "up+gate").unwrap();
        assert_eq!(up.count, 64);
        // tp=1 不应有任何 Sync 聚合项
        assert!(!r.per_op.iter().any(|o| o.name == "MHA AR"));
        // intensity 与 attained 自洽
        assert!((qkv.intensity - qkv.macs as f64 * 2.0 / qkv.bytes as f64).abs() < 1e-9);
        assert!(
            (qkv.attained_flops - qkv.macs as f64 * 2.0 / (qkv.ms / 1000.0)).abs()
                < qkv.attained_flops * 1e-12
        );
    }

    /// 收官 parity:Llama-3.2-1B,in=128,out=16,tp=1,b=1,H100 bf16。
    /// python3 逐算子独立核算(/tmp/dbg.py,独立公式实现):
    /// ttft = Σ max(compute, memory) over [emb, ×16{QKV,Logit,Attend,OutProj,up+gate,down}, head]
    /// = 0.8891513799530222 ms
    /// tpot = Σ ... over ×16{QKV,Logit Pre(128),Logit Suf(16),Attend Pre,Attend Suf,OutProj,up+gate,down} + head
    /// = 0.6783851377325119 ms
    #[test]
    fn hand_computed_small_case() {
        let m = models::get("meta-llama/Llama-3.2-1B").unwrap();
        let r = analyze(
            m,
            &h100(),
            &Analysis {
                batch_size: 1,
                input_tokens: 128,
                output_tokens: 16,
                tp: 1,
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        let ttft = 0.889_151_379_953_022_2;
        let tpot = 0.678_385_137_732_511_9;
        assert!(
            (r.ttft_ms - ttft).abs() < ttft * 1e-9,
            "ttft {} vs {}",
            r.ttft_ms,
            ttft
        );
        assert!(
            (r.tpot_ms - tpot).abs() < tpot * 1e-9,
            "tpot {} vs {}",
            r.tpot_ms,
            tpot
        );
        // python3: params=1,498,415,104 → weight_bytes=2,996,830,208
        assert_eq!(r.weight_bytes, 2_996_830_208);
        // python3: kv_per_seq = 2·16·8·64·(128+16)·2 = 4,718,592
        assert_eq!(r.kv_bytes_per_seq, 4_718_592);
        // python3 聚合抽查:QKV count=32, macs=12,985,565,184, bytes=423,788,544
        let qkv = r.per_op.iter().find(|o| o.name == "QKV").unwrap();
        assert_eq!(qkv.count, 32);
        assert_eq!(qkv.macs, 12_985_565_184);
        assert_eq!(qkv.bytes, 423_788_544);
    }
}
