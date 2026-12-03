//! 端到端分析:prefill/decode roofline 计时聚合与内存报告。
//! 对齐 GenZ llm_prefill.py / llm_decode.py + analyse_model.py 的聚合口径。

use std::collections::HashMap;
use std::fmt;

use crate::comm;
use crate::model::{decode_ops, prefill_ops, ModelConfig};
use crate::npu::NpuSpec;
use crate::ops::Op;
use crate::roofline::{self, Bound};
use crate::units::{mem_gb_to_bytes, mem_multiplier, Bits};

/// 分析请求:并行度与 batch/token 配置
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Analysis {
    pub batch_size: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub tp: u32,
    pub bits: Bits,
}

/// 相位:同名算子在 prefill 与 decode 下分别聚合
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Phase {
    Prefill,
    Decode,
}

#[derive(Debug, PartialEq, Eq, Clone)]
pub enum AnalysisError {
    InvalidConfig { field: &'static str, reason: String },
    Overflow { field: &'static str },
}

impl fmt::Display for AnalysisError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AnalysisError::InvalidConfig { field, reason } => {
                write!(f, "配置无效:字段 {field}:{reason}")
            }
            AnalysisError::Overflow { field } => {
                write!(f, "算术溢出:字段 {field} 超出 u64 范围")
            }
        }
    }
}

impl std::error::Error for AnalysisError {}

/// 同名同相位算子的聚合统计
#[derive(Debug, Clone, PartialEq)]
pub struct OpStat {
    pub name: String,
    pub phase: Phase,
    pub count: u64,
    pub macs: u64,
    pub bytes: u64,
    pub ms: f64,
    pub bound: Bound,
    pub intensity: f64,
    pub attained_flops: f64,
}

/// 端到端报告
#[derive(Debug, Clone, PartialEq)]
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
            return Err(AnalysisError::InvalidConfig {
                field: "batch_size",
                reason: "must be >= 1".into(),
            });
        }
        if self.input_tokens < 1 {
            return Err(AnalysisError::InvalidConfig {
                field: "input_tokens",
                reason: "must be >= 1".into(),
            });
        }
        if self.tp < 1 {
            return Err(AnalysisError::InvalidConfig {
                field: "tp",
                reason: "must be >= 1".into(),
            });
        }
        if m.num_key_value_heads > m.num_attention_heads {
            return Err(AnalysisError::InvalidConfig {
                field: "num_key_value_heads",
                reason: "must be <= num_attention_heads".into(),
            });
        }
        Ok(())
    }
}

/// (name, phase) 聚合累加器:分别累计 compute/memory/comm 时间,
/// 聚合 bound 由累计值按 GenZ 比值规则重导出
struct Acc {
    name: &'static str,
    phase: Phase,
    count: u64,
    macs: u64,
    bytes: u64,
    ms: f64,
    compute_s: f64,
    memory_s: f64,
    comm_s: f64,
}

/// 与 OpCost::finalize 相同的 GenZ 规则,用于从累计值重导出聚合 bound
fn derive_bound(compute_s: f64, memory_s: f64, comm_s: f64) -> Bound {
    if memory_s == 0.0 && compute_s == 0.0 && comm_s > 0.0 {
        Bound::Comm
    } else {
        let ratio = if memory_s > 0.0 {
            compute_s / memory_s
        } else {
            0.0
        };
        if ratio > 1.0 {
            Bound::Compute
        } else {
            Bound::Memory
        }
    }
}

/// 逐算子计时(含 Sync 集合通信),单次扫描累加进 (name, phase) 聚合表与总时延
fn accumulate(
    ops: &[Op],
    phase: Phase,
    sys: &NpuSpec,
    a: &Analysis,
    total_s: &mut f64,
    acc: &mut HashMap<(&'static str, Phase), Acc>,
) -> Result<(), AnalysisError> {
    for op in ops {
        let mut c = roofline::cost(op, sys, a.bits, a.batch_size);
        if matches!(op, Op::Sync { .. }) {
            c = c.with_comm(comm::sync_time_s(op, sys, a.bits, a.batch_size));
        }
        *total_s += c.exec_s;
        let t = op.tensors(a.batch_size);
        let entry = acc.entry((op.name(), phase)).or_insert_with(|| Acc {
            name: op.name(),
            phase,
            count: 0,
            macs: 0,
            bytes: 0,
            ms: 0.0,
            compute_s: 0.0,
            memory_s: 0.0,
            comm_s: 0.0,
        });
        entry.count += 1;
        entry.macs = entry
            .macs
            .checked_add(op.macs(a.batch_size))
            .ok_or(AnalysisError::Overflow { field: "macs" })?;
        entry.bytes = entry
            .bytes
            .checked_add(t.total_bytes(a.bits))
            .ok_or(AnalysisError::Overflow { field: "bytes" })?;
        entry.ms += c.exec_s * 1000.0;
        entry.compute_s += c.compute_s;
        entry.memory_s += c.memory_s;
        entry.comm_s += c.comm_s;
    }
    Ok(())
}

pub fn analyze(m: &ModelConfig, s: &NpuSpec, a: &Analysis) -> Result<Report, AnalysisError> {
    a.validate(m)?;

    // GenZ 语义:decode 的 KV 窗口至少覆盖 1 个 token(output_gen_tokens >= 1)
    let out = a.output_tokens.max(1);
    let prefill = prefill_ops(m, a.input_tokens, a.tp);
    let decode = decode_ops(m, a.input_tokens, out, a.tp);

    let mut ttft_s = 0.0;
    let mut tpot_s = 0.0;
    let mut acc: HashMap<(&'static str, Phase), Acc> = HashMap::new();
    accumulate(&prefill, Phase::Prefill, s, a, &mut ttft_s, &mut acc)?;
    accumulate(&decode, Phase::Decode, s, a, &mut tpot_s, &mut acc)?;

    // 权重只在 prefill 统计一遍(decode 的 GEMM 权重与 prefill 相同)
    let weight_elems: u64 = prefill.iter().map(|op| op.weight_elems()).sum();
    let weight_bytes = weight_elems
        .checked_mul(mem_multiplier(a.bits) as u64)
        .ok_or(AnalysisError::Overflow {
            field: "weight_bytes",
        })?;

    let kv_elems: u64 = decode.iter().map(|op| op.kv_elems(a.batch_size)).sum();
    let kv_bytes = kv_elems
        .checked_mul(mem_multiplier(a.bits) as u64)
        .ok_or(AnalysisError::Overflow { field: "kv_bytes" })?;
    // 闭式公式(每序列):须与 Op::kv_elems 的逐算子求和保持同步,
    // 见 llama8b_memory_report 测试的交叉验证
    let kv_bytes_per_seq = (2u64
        * m.num_decoder_layers
        * m.num_key_value_heads
        * m.head_dim
        * (a.input_tokens + a.output_tokens))
        .checked_mul(mem_multiplier(a.bits) as u64)
        .ok_or(AnalysisError::Overflow {
            field: "kv_bytes_per_seq",
        })?;

    let total_bytes = weight_bytes
        .checked_add(kv_bytes)
        .ok_or(AnalysisError::Overflow {
            field: "total_bytes",
        })?;
    let mem_size_bytes = mem_gb_to_bytes(s.mem_size_gb) as u64;
    // GenZ 口径:prefill_ops/decode_ops 已按 tp 分片生成算子,weight/kv 字节即每卡需求,
    // 直接与单卡容量比较
    let fits_in_memory = total_bytes <= mem_size_bytes;

    let mut per_op: Vec<OpStat> = acc
        .into_values()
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
                name: e.name.to_string(),
                phase: e.phase,
                count: e.count,
                macs: e.macs,
                bytes: e.bytes,
                ms: e.ms,
                bound: derive_bound(e.compute_s, e.memory_s, e.comm_s),
                intensity,
                attained_flops,
            }
        })
        .collect();
    // ms 降序:对 UI 消费者更友好(最耗时算子排最前)
    per_op.sort_by(|x, y| y.ms.total_cmp(&x.ms));

    // 吞吐(GenZ 口径):每秒处理的 token 数 = batch / 相位时长(秒)。
    // 与 ttft_ms/tpot_ms 的换算因子 ×1000 相互抵消,直接用 bs/秒 即可。
    let bs = a.batch_size as f64;
    Ok(Report {
        ttft_ms: ttft_s * 1000.0,
        tpot_ms: tpot_s * 1000.0,
        prefill_throughput_tps: bs / ttft_s,
        decode_throughput_tps: bs / tpot_s,
        weight_bytes,
        kv_bytes,
        kv_bytes_per_seq,
        total_bytes,
        mem_size_bytes,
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
        assert!(matches!(
            analyze(&bad_kv, &h100(), &base()),
            Err(AnalysisError::InvalidConfig {
                field: "num_key_value_heads",
                ..
            })
        ));
        let mut t0 = base();
        t0.tp = 0;
        assert!(matches!(
            analyze(llama8b(), &h100(), &t0),
            Err(AnalysisError::InvalidConfig { field: "tp", .. })
        ));
        let mut b0 = base();
        b0.batch_size = 0;
        assert!(matches!(
            analyze(llama8b(), &h100(), &b0),
            Err(AnalysisError::InvalidConfig {
                field: "batch_size",
                ..
            })
        ));
        let mut i0 = base();
        i0.input_tokens = 0;
        assert!(matches!(
            analyze(llama8b(), &h100(), &i0),
            Err(AnalysisError::InvalidConfig {
                field: "input_tokens",
                ..
            })
        ));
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
        // Fix 8:同名算子按相位拆分,不合并
        let qkv_pre = r
            .per_op
            .iter()
            .find(|o| o.name == "QKV" && o.phase == Phase::Prefill)
            .unwrap();
        let qkv_dec = r
            .per_op
            .iter()
            .find(|o| o.name == "QKV" && o.phase == Phase::Decode)
            .unwrap();
        assert_eq!(qkv_pre.count, 32);
        assert_eq!(qkv_dec.count, 32);
        let up_pre = r
            .per_op
            .iter()
            .find(|o| o.name == "up+gate" && o.phase == Phase::Prefill)
            .unwrap();
        let up_dec = r
            .per_op
            .iter()
            .find(|o| o.name == "up+gate" && o.phase == Phase::Decode)
            .unwrap();
        assert_eq!(up_pre.count, 32);
        assert_eq!(up_dec.count, 32);
        let qkv = qkv_pre; // 下方自洽检查针对单相位条目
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
        // 逐相位拆分后,金标准总量 = prefill + decode 两相位之和
        let qkv_total: (u64, u64, u64) = r
            .per_op
            .iter()
            .filter(|o| o.name == "QKV")
            .map(|o| (o.count, o.macs, o.bytes))
            .fold((0, 0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
        assert_eq!(qkv_total, (32, 12_985_565_184, 423_788_544));
    }
}
