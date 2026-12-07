use crate::ops::{AttnKind, Collective, Op, OpCategory, Residency};
use crate::units::{mem_bytes_ratio, Bits};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelConfig {
    pub name: &'static str,
    pub vocab_size: u64,
    pub hidden_size: u64,
    pub intermediate_size: u64,
    pub num_ffi: u64,
    pub num_decoder_layers: u64,
    pub num_attention_heads: u64,
    pub num_key_value_heads: u64,
    pub head_dim: u64,
}

pub mod models {
    use super::ModelConfig;

    /// 静态模型表(name, V, D, Df, fi, L, H, Hkv, Dq)
    static MODELS: &[ModelConfig] = &[
        cfg(
            "meta-llama/Llama-3.1-8B",
            128256,
            4096,
            14336,
            2,
            32,
            32,
            8,
            128,
        ),
        cfg(
            "meta-llama/Llama-3.1-70B",
            128256,
            8192,
            28672,
            2,
            80,
            64,
            8,
            128,
        ),
        cfg(
            "meta-llama/Llama-3.1-405B",
            128256,
            16384,
            53248,
            2,
            126,
            128,
            8,
            128,
        ),
        cfg(
            "meta-llama/Llama-3.2-1B",
            128256,
            2048,
            8192,
            2,
            16,
            32,
            8,
            64,
        ),
        cfg(
            "meta-llama/Llama-3.2-3B",
            128256,
            3072,
            8192,
            2,
            28,
            24,
            8,
            128,
        ),
        cfg(
            "meta-llama/Llama-2-7B",
            32000,
            4096,
            11008,
            2,
            32,
            32,
            32,
            128,
        ),
        cfg(
            "mistralai/Mistral-7B",
            32000,
            4096,
            14336,
            2,
            32,
            32,
            8,
            128,
        ),
        cfg("Qwen/Qwen2.5-7B", 152064, 3584, 18944, 2, 28, 28, 4, 128),
        cfg("Qwen/Qwen2.5-14B", 152064, 5120, 13824, 2, 48, 40, 8, 128),
        cfg("Qwen/Qwen2.5-32B", 152064, 5120, 27648, 2, 64, 64, 8, 128),
    ];

    #[allow(clippy::too_many_arguments)]
    const fn cfg(
        name: &'static str,
        vocab_size: u64,
        hidden_size: u64,
        intermediate_size: u64,
        num_ffi: u64,
        num_decoder_layers: u64,
        num_attention_heads: u64,
        num_key_value_heads: u64,
        head_dim: u64,
    ) -> ModelConfig {
        ModelConfig {
            name,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_ffi,
            num_decoder_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
        }
    }

    pub fn get(name: &str) -> Option<&'static ModelConfig> {
        MODELS.iter().find(|m| m.name == name)
    }

    pub fn all() -> impl Iterator<Item = &'static ModelConfig> {
        MODELS.iter()
    }
}

impl ModelConfig {
    pub fn total_params(&self) -> u64 {
        // 全部 saturating:裸乘在 release 下会静默回绕,产出「看似合理」的错误参数量。
        let attn = self
            .num_attention_heads
            .saturating_add(self.num_key_value_heads.saturating_mul(2))
            .saturating_mul(self.head_dim)
            .saturating_mul(self.hidden_size);
        let out_proj = self
            .hidden_size
            .saturating_mul(self.num_attention_heads)
            .saturating_mul(self.head_dim);
        let mlp_in = self
            .num_ffi
            .saturating_mul(self.intermediate_size)
            .saturating_mul(self.hidden_size);
        let mlp_out = self.hidden_size.saturating_mul(self.intermediate_size);
        let embed = self.vocab_size.saturating_mul(self.hidden_size);
        embed
            .saturating_add(
                self.num_decoder_layers.saturating_mul(
                    attn.saturating_add(out_proj)
                        .saturating_add(mlp_in)
                        .saturating_add(mlp_out),
                ),
            )
            .saturating_add(embed)
    }

    /// 单序列、单 token 的 KV cache 元素数(K + V,全部层,**未按 TP 分片**)。
    ///
    /// 这是 KV 口径的唯一真源:`analyze` 的闭式公式与 UI 的「每序列 KV」都取自这里,
    /// 避免两处各写一遍公式后漂移。
    pub fn kv_elems_per_token(&self) -> u64 {
        2u64.saturating_mul(self.num_decoder_layers)
            .saturating_mul(self.num_key_value_heads)
            .saturating_mul(self.head_dim)
    }

    /// 每 token 的 KV cache 字节数(未按 TP 分片)。
    ///
    /// sub-byte 精度下每元素字节数小于 1,用有理数换算而非浮点截断。
    pub fn kv_bytes_per_token(&self, bits: Bits) -> f64 {
        let (num, den) = mem_bytes_ratio(bits);
        self.kv_elems_per_token() as f64 * num as f64 / den as f64
    }
}

/// prefill 算子序列(GenZ attention/ffn/embedding.py,TP=tp、sp=1)。
/// 顺序:emb GEMM, [emb AR], ×L{QKV, Logit, Attend, OutProj, [AR], up+gate, down, [AR]},
/// head GEMM, [head AG]
///
/// # Panics
///
/// `tp` 为 0 时 panic(分片要按 tp 取整除)。[`analyze`](crate::analyze) 会先校验 tp,
/// 直接调用本函数的库使用者需自行保证 `tp >= 1`。
/// debug 下的维度守卫:八个字段必须都 ≥ 1。
///
/// `h` / `v` 的分片没有 `.max(1)` 兜底 —— H=0 或 V=0 会静默产出退化算子图
/// (注意力被整体抹掉),既不 panic 也不报错。[`analyze`](crate::analyze) 会先校验,
/// 直接调用 [`prefill_ops`] / [`decode_ops`] 的库使用者靠这个断言发现问题。
/// (早先的断言只查 hkv / df,而那两个字段本就带 `.max(1)`。)
fn debug_assert_dims(m: &ModelConfig) {
    debug_assert!(
        m.vocab_size >= 1
            && m.hidden_size >= 1
            && m.intermediate_size >= 1
            && m.num_ffi >= 1
            && m.num_decoder_layers >= 1
            && m.num_attention_heads >= 1
            && m.num_key_value_heads >= 1
            && m.head_dim >= 1,
        "all model dimensions must be >= 1: {:?}",
        m
    );
}

pub fn prefill_ops(m: &ModelConfig, seq_len: u64, tp: u32) -> Vec<Op> {
    assert!(tp >= 1, "tp must be >= 1, got {tp}");
    debug_assert_dims(m);

    let (tp, s, d, dq, fi) = (tp as u64, seq_len, m.hidden_size, m.head_dim, m.num_ffi);
    let (h, hkv) = (
        m.num_attention_heads.div_ceil(tp),
        m.num_key_value_heads.div_ceil(tp).max(1),
    );
    let (df, v) = (
        m.intermediate_size.div_ceil(tp).max(1),
        m.vocab_size.div_ceil(tp),
    );

    let mut ops = Vec::new();
    ops.push(Op::Gemm {
        name: "Embedding",
        m: d,
        n: s,
        k: v,
        res: Residency::ALL_OFF,
        cat: OpCategory::Embedding,
    });
    if tp > 1 {
        ops.push(Op::Sync {
            name: "Emb AR",
            coll: Collective::AllReduce,
            elems: s.saturating_mul(d),
            nodes: tp as u32,
        });
    }
    for _ in 0..m.num_decoder_layers {
        ops.push(Op::Gemm {
            name: "QKV",
            m: h.saturating_add(hkv.saturating_mul(2)).saturating_mul(dq),
            n: s,
            k: d,
            res: Residency::ALL_OFF,
            cat: OpCategory::QKVO,
        });
        ops.push(Op::Attn {
            name: "Logit",
            kind: AttnKind::Logit,
            h,
            m: s,
            n: s,
            d: dq,
            hkv,
            res: Residency::PREFILL_LOGIT,
        });
        ops.push(Op::Attn {
            name: "Attend",
            kind: AttnKind::Attend,
            h,
            m: s,
            n: s,
            d: dq,
            hkv,
            res: Residency::PREFILL_ATTEND,
        });
        ops.push(Op::Gemm {
            name: "OutProj",
            m: d,
            n: s,
            k: h.saturating_mul(dq),
            res: Residency::ALL_OFF,
            cat: OpCategory::QKVO,
        });
        if tp > 1 {
            ops.push(Op::Sync {
                name: "MHA AR",
                coll: Collective::AllReduce,
                elems: s.saturating_mul(d),
                nodes: tp as u32,
            });
        }
        ops.push(Op::Gemm {
            name: "up+gate",
            m: df.saturating_mul(fi),
            n: s,
            k: d,
            res: Residency::ALL_OFF,
            cat: OpCategory::FFN,
        });
        ops.push(Op::Gemm {
            name: "down",
            m: d,
            n: s,
            k: df,
            res: Residency::ALL_OFF,
            cat: OpCategory::FFN,
        });
        if tp > 1 {
            ops.push(Op::Sync {
                name: "FFN AR",
                coll: Collective::AllReduce,
                elems: s.saturating_mul(d),
                nodes: tp as u32,
            });
        }
    }
    ops.push(Op::Gemm {
        name: "Head",
        m: v,
        n: s,
        k: d,
        res: Residency::ALL_OFF,
        cat: OpCategory::Embedding,
    });
    if tp > 1 {
        ops.push(Op::Sync {
            name: "Head AG",
            coll: Collective::AllGather,
            elems: s.saturating_mul(m.vocab_size),
            nodes: tp as u32,
        });
    }
    ops
}

/// decode 算子序列(每 token)。顺序:×L{QKV, Logit Pre(n=in), Logit Suf(n=out),
/// Attend Pre, Attend Suf, OutProj, [AR], up+gate, down, [AR]}, head GEMM, [head AG]
///
/// # Panics
///
/// `tp` 为 0 时 panic(分片要按 tp 取整除)。[`analyze`](crate::analyze) 会先校验 tp,
/// 直接调用本函数的库使用者需自行保证 `tp >= 1`。
pub fn decode_ops(m: &ModelConfig, input_len: u64, output_len: u64, tp: u32) -> Vec<Op> {
    assert!(tp >= 1, "tp must be >= 1, got {tp}");
    debug_assert_dims(m);

    let (tp, d, dq, fi) = (tp as u64, m.hidden_size, m.head_dim, m.num_ffi);
    let (h, hkv) = (
        m.num_attention_heads.div_ceil(tp),
        m.num_key_value_heads.div_ceil(tp).max(1),
    );
    let (df, v) = (
        m.intermediate_size.div_ceil(tp).max(1),
        m.vocab_size.div_ceil(tp),
    );

    let attn = |name: &'static str, kind: AttnKind, n: u64, res: Residency| -> Op {
        Op::Attn {
            name,
            kind,
            h,
            m: 1,
            n,
            d: dq,
            hkv,
            res,
        }
    };
    let mut ops = Vec::new();
    for _ in 0..m.num_decoder_layers {
        ops.push(Op::Gemm {
            name: "QKV",
            m: h.saturating_add(hkv.saturating_mul(2)).saturating_mul(dq),
            n: 1,
            k: d,
            res: Residency::DECODE,
            cat: OpCategory::QKVO,
        });
        ops.push(attn(
            "Logit Pre",
            AttnKind::Logit,
            input_len,
            Residency::DECODE,
        ));
        ops.push(attn(
            "Logit Suf",
            AttnKind::Logit,
            output_len,
            Residency::DECODE,
        ));
        ops.push(attn(
            "Attend Pre",
            AttnKind::Attend,
            input_len,
            Residency::DECODE,
        ));
        ops.push(attn(
            "Attend Suf",
            AttnKind::Attend,
            output_len,
            Residency::DECODE,
        ));
        ops.push(Op::Gemm {
            name: "OutProj",
            m: d,
            n: 1,
            k: h.saturating_mul(dq),
            res: Residency::DECODE,
            cat: OpCategory::QKVO,
        });
        if tp > 1 {
            ops.push(Op::Sync {
                name: "MHA AR",
                coll: Collective::AllReduce,
                elems: d,
                nodes: tp as u32,
            });
        }
        ops.push(Op::Gemm {
            name: "up+gate",
            m: df.saturating_mul(fi),
            n: 1,
            k: d,
            res: Residency::DECODE,
            cat: OpCategory::FFN,
        });
        ops.push(Op::Gemm {
            name: "down",
            m: d,
            n: 1,
            k: df,
            res: Residency::DECODE,
            cat: OpCategory::FFN,
        });
        if tp > 1 {
            ops.push(Op::Sync {
                name: "FFN AR",
                coll: Collective::AllReduce,
                elems: d,
                nodes: tp as u32,
            });
        }
    }
    ops.push(Op::Gemm {
        name: "Head",
        m: v,
        n: 1,
        k: d,
        res: Residency::DECODE,
        cat: OpCategory::Embedding,
    });
    if tp > 1 {
        ops.push(Op::Sync {
            name: "Head AG",
            coll: Collective::AllGather,
            elems: m.vocab_size,
            nodes: tp as u32,
        });
    }
    ops
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::{Collective, Op};

    #[test]
    fn llama31_8b_param_count() {
        let m = models::get("meta-llama/Llama-3.1-8B").unwrap();
        assert_eq!(m.total_params(), 8_029_995_008);
        assert_eq!(m.kv_bytes_per_token(Bits::Bf16), 131_072.0);
    }

    #[test]
    fn llama31_70b_param_count() {
        let m = models::get("meta-llama/Llama-3.1-70B").unwrap();
        // 8192·128256 + 80·[(64+16)·128·8192 + 8192·64·128
        //   + 2·28672·8192 + 8192·28672] + 8192·128256
        // = 70,552,387,584(表达式的精确求值)
        assert_eq!(m.total_params(), 70_552_387_584);
    }

    #[test]
    fn prefill_op_count() {
        let m = models::get("meta-llama/Llama-3.1-8B").unwrap();
        // tp=1: emb GEMM + L·6(无 AR)+ head GEMM
        assert_eq!(prefill_ops(m, 2048, 1).len(), 1 + 32 * 6 + 1);
        // tp=8: emb GEMM+AR + L·8(每层 2 个 AR)+ head GEMM+AG
        assert_eq!(prefill_ops(m, 2048, 8).len(), 1 + 1 + 32 * 8 + 1 + 1);
    }

    #[test]
    fn prefill_qkv_shape() {
        let m = models::get("meta-llama/Llama-3.1-8B").unwrap();
        // tp=1: m=(H+2·Hkv)·Dq=(32+16)·128=6144
        let ops1 = prefill_ops(m, 8, 1);
        let Op::Gemm { m: mm, k, .. } = ops1.iter().find(|o| o.name() == "QKV").unwrap() else {
            panic!("expected QKV Gemm");
        };
        assert_eq!((*mm, *k), (6144, 4096));
        // tp=8: H'=4, Hkv'=1 → m=(4+2)·128=768
        let ops8 = prefill_ops(m, 8, 8);
        let Op::Gemm { m: mm8, k: k8, .. } = ops8.iter().find(|o| o.name() == "QKV").unwrap()
        else {
            panic!("expected QKV Gemm");
        };
        assert_eq!((*mm8, *k8), (768, 4096));
    }

    #[test]
    fn prefill_ffn_shape() {
        let m = models::get("meta-llama/Llama-3.1-8B").unwrap();
        // tp=1: up m=Df·fi=28672, down k=14336
        let ops1 = prefill_ops(m, 8, 1);
        let Op::Gemm { m: up1, .. } = ops1.iter().find(|o| o.name() == "up+gate").unwrap() else {
            panic!("expected up Gemm");
        };
        let Op::Gemm { k: down_k1, .. } = ops1.iter().find(|o| o.name() == "down").unwrap() else {
            panic!("expected down Gemm");
        };
        assert_eq!((*up1, *down_k1), (28_672, 14_336));
        // tp=8: Df'=⌈14336/8⌉=1792, up m=2·1792=3584, down k=1792
        let ops8 = prefill_ops(m, 8, 8);
        let Op::Gemm { m: up8, .. } = ops8.iter().find(|o| o.name() == "up+gate").unwrap() else {
            panic!("expected up Gemm");
        };
        let Op::Gemm { k: down_k8, .. } = ops8.iter().find(|o| o.name() == "down").unwrap() else {
            panic!("expected down Gemm");
        };
        assert_eq!((*up8, *down_k8), (3_584, 1_792));
    }

    #[test]
    fn prefill_head_ag() {
        let m = models::get("meta-llama/Llama-3.1-8B").unwrap();
        // tp=1:无任何 Sync
        assert!(prefill_ops(m, 2048, 1)
            .iter()
            .all(|op| !matches!(op, Op::Sync { .. })));
        // tp=8:最后一个 Sync 是 head AG,elems=S·V(未分片 V)
        let ops = prefill_ops(m, 2048, 8);
        let last = ops.last().unwrap();
        let Op::Sync {
            coll: Collective::AllGather,
            elems,
            nodes,
            ..
        } = last
        else {
            panic!(
                "expected head AllGather, got {:?}",
                ops.last().map(|o| o.name())
            );
        };
        assert_eq!(*elems, 2048 * 128_256);
        assert_eq!(*nodes, 8);
    }

    #[test]
    fn decode_kv_windows() {
        let m = models::get("meta-llama/Llama-3.1-8B").unwrap();
        let ops = decode_ops(m, 2048, 256, 1);
        // 层首 QKV n=1;全部 DECODE
        let Op::Gemm { n, res, .. } = ops.iter().find(|o| o.name() == "QKV").unwrap() else {
            panic!("expected QKV Gemm");
        };
        assert_eq!(*n, 1);
        assert!(matches!(
            res,
            crate::ops::Residency {
                a_on: true,
                w_on: false,
                o_on: true
            }
        ));
        // Logit Pre n=in 在 Logit Suf n=out 之前
        let (i_pre, _) = ops
            .iter()
            .enumerate()
            .find(|(_, o)| o.name() == "Logit Pre")
            .unwrap();
        let (i_suf, _) = ops
            .iter()
            .enumerate()
            .find(|(_, o)| o.name() == "Logit Suf")
            .unwrap();
        assert!(i_pre < i_suf);
        let Op::Attn { n, .. } = &ops[i_pre] else {
            panic!("expected Logit Pre");
        };
        assert_eq!(*n, 2048);
        let Op::Attn { n, .. } = &ops[i_suf] else {
            panic!("expected Logit Suf");
        };
        assert_eq!(*n, 256);
        // OutProj 与 FFN 的 n=1
        for name in ["OutProj", "up+gate", "down"] {
            let Op::Gemm { n, res, .. } = ops.iter().find(|o| o.name() == name).unwrap() else {
                panic!("expected Gemm {name}");
            };
            assert_eq!(*n, 1, "op {name}");
            assert!(matches!(
                res,
                crate::ops::Residency {
                    a_on: true,
                    w_on: false,
                    o_on: true
                }
            ));
        }
    }

    #[test]
    fn decode_no_embedding() {
        let m = models::get("meta-llama/Llama-3.1-8B").unwrap();
        let ops = decode_ops(m, 2048, 256, 1);
        // 首算子是 QKV GEMM,不是 embedding
        assert_eq!(ops[0].name(), "QKV");
        // 序列长度 = L·8(tp=1 无 AR)+ head GEMM
        assert_eq!(ops.len(), 32 * 8 + 1);
        // head GEMM m=V=128256, n=1
        let Op::Gemm { m: hm, n, k, .. } = ops.last().unwrap() else {
            panic!("expected head Gemm");
        };
        assert_eq!((*hm, *n, *k), (128_256, 1, 4096));
    }

    #[test]
    fn weights_sum_matches_total_params() {
        let m = models::get("meta-llama/Llama-3.1-8B").unwrap();
        let sum: u64 = prefill_ops(m, 8, 1)
            .iter()
            .map(|op| op.weight_elems())
            .sum();
        assert_eq!(sum, m.total_params());
    }

    /// KV 元素数公式是闭式值与逐算子聚合的共同真源,两者必须一致。
    #[test]
    fn kv_elems_per_token_matches_operator_sum() {
        let m = models::get("meta-llama/Llama-3.1-8B").unwrap();
        let (input, output) = (2048u64, 256u64);
        // 逐算子聚合:decode 的 Attn 算子各贡献 K 与 V
        let per_op: u64 = decode_ops(m, input, output, 1)
            .iter()
            .map(|op| op.kv_elems(1))
            .sum();
        // 闭式:每 token 元素数 × 上下文长度
        let closed = m.kv_elems_per_token() * (input + output);
        assert_eq!(per_op, closed);
        // 与 README 表格一致:8B 在 bf16 下 128 KiB/token
        assert_eq!(m.kv_bytes_per_token(Bits::Bf16), 131_072.0);
    }

    /// 参数量与形状计算全程 saturating:裸乘在 release 下会静默回绕。
    #[test]
    fn absurd_model_does_not_wrap_around() {
        let mut m = *models::get("meta-llama/Llama-3.1-8B").unwrap();
        m.num_attention_heads = u64::MAX;
        m.num_key_value_heads = u64::MAX;
        m.head_dim = u64::MAX;
        m.hidden_size = u64::MAX;
        m.intermediate_size = u64::MAX;
        m.vocab_size = u64::MAX;
        // 层数保持小:算子图按层展开,层数失控会吃光内存
        // (层数上限由 analyze::validate 把关)
        m.num_decoder_layers = 4;
        // 饱和到 u64::MAX,而不是回绕成一个小数
        assert_eq!(m.total_params(), u64::MAX);
        assert_eq!(m.kv_elems_per_token(), u64::MAX);
        // 算子图仍能构造出来(形状同样饱和)
        let ops = prefill_ops(&m, 8, 1);
        assert!(!ops.is_empty());
        let Op::Gemm { m: qkv_m, .. } = ops.iter().find(|o| o.name() == "QKV").unwrap() else {
            panic!("expected QKV")
        };
        assert_eq!(*qkv_m, u64::MAX);
    }

    #[test]
    fn kv_sum_formula() {
        let m = models::get("meta-llama/Llama-3.1-8B").unwrap();
        let sum: u64 = decode_ops(m, 2048, 256, 1)
            .iter()
            .map(|op| op.kv_elems(1))
            .sum();
        assert_eq!(sum, 2 * 32 * 8 * 128 * (2048 + 256));
    }

    /// `tp = 0` 是前置条件违例:公开函数要给出点名的 panic 信息并写进文档,
    /// 而不是从 div_ceil 里冒出一句「divisor of zero」。
    /// (`analyze` 自己会先校验 tp,所以 App 不受影响;这是给库使用者的。)
    #[test]
    #[should_panic(expected = "tp must be >= 1")]
    fn prefill_ops_rejects_zero_tp() {
        let m = models::get("meta-llama/Llama-3.1-8B").unwrap();
        let _ = prefill_ops(m, 8, 0);
    }

    #[test]
    #[should_panic(expected = "tp must be >= 1")]
    fn decode_ops_rejects_zero_tp() {
        let m = models::get("meta-llama/Llama-3.1-8B").unwrap();
        let _ = decode_ops(m, 8, 8, 0);
    }
}
