use crate::ops::{AttnKind, Collective, Op, OpCategory, Residency};
use crate::units::{mem_bytes, mem_bytes_ratio, Bits};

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
    /// 混合注意力(Gated DeltaNet + 全注意力)的层排布与线性层参数;
    /// `None` = 纯全注意力(GQA)模型 —— 内置表里除 Qwen3.8-27B 外都是。
    pub hybrid: Option<HybridAttn>,
}

/// 混合注意力模型(依据 Qwen3.8 的 `config.json`,`model_type = qwen3_5`)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HybridAttn {
    /// 每 `full_attention_interval` 层的最后一层是全注意力:层 i(从 0 起)满足
    /// (i + 1) % interval == 0,其余层是线性注意力。
    pub full_attention_interval: u64,
    /// 全注意力层的 Q 投影输出两份(查询 + 输出门)
    pub attn_output_gate: bool,
    pub linear: LinearAttn,
}

/// Gated DeltaNet(线性注意力)层的参数。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinearAttn {
    pub key_heads: u64,
    pub key_dim: u64,
    pub value_heads: u64,
    pub value_dim: u64,
    /// 因果卷积核宽(q、k、v 共用一个卷积;卷积状态保留前 kernel − 1 个 token)
    pub conv_kernel: u64,
    /// 状态矩阵每个元素的字节数(官方 `mamba_ssm_dtype = float32` → 4),不随模型精度缩放
    pub state_elem_bytes: u64,
}

impl LinearAttn {
    /// 卷积通道数 = 2·Hk·Dk + Hv·Dv(q 与 k 各 Hk·Dk,v 为 Hv·Dv)。
    pub fn conv_channels(&self) -> u64 {
        self.key_heads
            .saturating_mul(self.key_dim)
            .saturating_mul(2)
            .saturating_add(self.value_heads.saturating_mul(self.value_dim))
    }

    /// 单层单序列的状态矩阵字节数 = Hv · Dk · Dv · state_elem_bytes。
    pub fn state_matrix_bytes(&self) -> u64 {
        self.value_heads
            .saturating_mul(self.key_dim)
            .saturating_mul(self.value_dim)
            .saturating_mul(self.state_elem_bytes)
    }
}

/// GDN prefill 的分块大小 C(FLA / vLLM 内核的常用值;见 README「建模假设」)。
pub const GDN_CHUNK: u64 = 64;

pub mod models {
    use super::{HybridAttn, LinearAttn, ModelConfig};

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
        // 混合注意力:64 层 = 48 × Gated DeltaNet + 16 × 带输出门的全注意力(每 4 层一个)。
        // 官方 config.json:hidden 5120、Df 17408、H 24 / Hkv 4 / Dq 256、V 248320、
        // full_attention_interval 4、attn_output_gate、linear 16 键头 × 128 / 48 值头 × 128、
        // conv_kernel 4、状态 fp32。文本模型 26.9 B 参数;视觉塔与 MTP 草稿头不计。
        hybrid_cfg(
            "Qwen/Qwen3.8-27B",
            248_320,
            5120,
            17_408,
            2,
            64,
            24,
            4,
            256,
            Some(HybridAttn {
                full_attention_interval: 4,
                attn_output_gate: true,
                linear: LinearAttn {
                    key_heads: 16,
                    key_dim: 128,
                    value_heads: 48,
                    value_dim: 128,
                    conv_kernel: 4,
                    state_elem_bytes: 4,
                },
            }),
        ),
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
        hybrid_cfg(
            name,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_ffi,
            num_decoder_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    const fn hybrid_cfg(
        name: &'static str,
        vocab_size: u64,
        hidden_size: u64,
        intermediate_size: u64,
        num_ffi: u64,
        num_decoder_layers: u64,
        num_attention_heads: u64,
        num_key_value_heads: u64,
        head_dim: u64,
        hybrid: Option<HybridAttn>,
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
            hybrid,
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
    /// 参数量 = 词嵌入 × 2 + Σ_全注意力层(QKV(+ 门)+ 输出投影 + MLP)
    /// + Σ_线性层(in_proj_qkv/z/a/b + out_proj + MLP)。
    pub fn total_params(&self) -> u64 {
        // 全部 saturating:裸乘在 release 下会静默回绕,产出「看似合理」的错误参数量。
        let d = self.hidden_size;
        let mlp = self
            .num_ffi
            .saturating_mul(self.intermediate_size)
            .saturating_mul(d)
            .saturating_add(d.saturating_mul(self.intermediate_size));
        let embed = self.vocab_size.saturating_mul(d);
        // 全注意力层:Q 投影(带输出门时翻倍)+ K/V 投影 + 输出投影 + MLP
        let qkv_cols = self
            .num_attention_heads
            .saturating_mul(self.head_dim)
            // 带输出门时 Q 投影输出两份(查询 + 门)
            .saturating_mul(1 + u64::from(self.attn_output_gate()))
            .saturating_add(
                self.num_key_value_heads
                    .saturating_mul(2)
                    .saturating_mul(self.head_dim),
            );
        let full_layer = qkv_cols
            .saturating_mul(d)
            .saturating_add(
                d.saturating_mul(self.num_attention_heads)
                    .saturating_mul(self.head_dim),
            )
            .saturating_add(mlp);
        let mut total =
            embed.saturating_add(self.full_attention_layers().saturating_mul(full_layer));
        if let Some(l) = self.hybrid.as_ref().map(|h| &h.linear) {
            // 线性层:q、k、v、输出门 z、每头标量 a 与 b
            let gdn_in_cols = l
                .conv_channels()
                .saturating_add(l.value_heads.saturating_mul(l.value_dim))
                .saturating_add(l.value_heads.saturating_mul(2));
            let gdn_layer = gdn_in_cols
                .saturating_mul(d)
                .saturating_add(d.saturating_mul(l.value_heads).saturating_mul(l.value_dim))
                .saturating_add(mlp);
            total = total.saturating_add(self.linear_attention_layers().saturating_mul(gdn_layer));
        }
        total.saturating_add(embed)
    }

    /// 全注意力层的 Q 投影是否带输出门(只有混合模型可能为 true)。
    pub fn attn_output_gate(&self) -> bool {
        self.hybrid.is_some_and(|h| h.attn_output_gate)
    }

    /// 层 `layer`(从 0 起)是否为全注意力层。纯 GQA 模型恒为 true。
    pub fn is_full_attention_layer(&self, layer: u64) -> bool {
        match &self.hybrid {
            None => true,
            Some(h) => layer
                .saturating_add(1)
                .is_multiple_of(h.full_attention_interval.max(1)),
        }
    }

    /// 全注意力层数(持有 KV cache 的层)。纯 GQA 模型 = 全部层。
    pub fn full_attention_layers(&self) -> u64 {
        match &self.hybrid {
            None => self.num_decoder_layers,
            Some(h) => self.num_decoder_layers / h.full_attention_interval.max(1),
        }
    }

    /// 线性注意力层数(持有固定大小状态的层)。纯 GQA 模型为 0。
    pub fn linear_attention_layers(&self) -> u64 {
        self.num_decoder_layers
            .saturating_sub(self.full_attention_layers())
    }

    /// 单序列、单 token 的 KV cache 元素数(K + V,**只有全注意力层**,未按 TP 分片)。
    ///
    /// 这是 KV 口径的唯一真源:`analyze` 的闭式公式与 UI 的「每序列 KV」都取自这里,
    /// 避免两处各写一遍公式后漂移。
    pub fn kv_elems_per_token(&self) -> u64 {
        2u64.saturating_mul(self.full_attention_layers())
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

    /// 单序列的常驻状态字节(**整机口径,未按 TP 分片**,与上下文长度无关):
    /// Σ_线性层 [状态矩阵(fp32)+ 卷积窗口(前 kernel − 1 个 token,按模型精度)]。
    /// 纯 GQA 模型为 0。
    pub fn state_bytes_per_seq(&self, bits: Bits) -> u64 {
        let Some(l) = self.hybrid.as_ref().map(|h| &h.linear) else {
            return 0;
        };
        let conv = mem_bytes(
            l.conv_kernel
                .saturating_sub(1)
                .saturating_mul(l.conv_channels()),
            bits,
        );
        self.linear_attention_layers()
            .saturating_mul(l.state_matrix_bytes().saturating_add(conv))
    }
}

/// prefill 算子序列(GenZ attention/ffn/embedding.py,TP=tp、sp=1)。
/// 顺序:emb GEMM, [emb AR], ×L{注意力部分, [AR], up+gate, down, [AR]},
/// head GEMM, [head AG]
///
/// 注意力部分按层型:全注意力层是 QKV(+ 门), Logit, Attend, OutProj;
/// 混合模型的线性注意力层是 GDN in, GDN core, GDN out(GDN 没有 GenZ parity,公式见 README)。
///
/// # Panics
///
/// `tp` 为 0 时 panic(分片要按 tp 取整除)。[`analyze`](crate::analyze) 会先校验 tp,
/// 直接调用本函数的库使用者需自行保证 `tp >= 1`。
/// debug 下的维度守卫:八个字段与混合注意力的各字段必须都 ≥ 1。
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
    if let Some(h) = &m.hybrid {
        let l = &h.linear;
        debug_assert!(
            h.full_attention_interval >= 1
                && l.key_heads >= 1
                && l.key_dim >= 1
                && l.value_heads >= 1
                && l.value_dim >= 1
                && l.conv_kernel >= 1
                && l.state_elem_bytes >= 1,
            "all hybrid-attention dimensions must be >= 1: {:?}",
            h
        );
    }
}

/// 每卡分片后的层内形状(TP 头数按 ⌈/tp⌉ 分片,GQA 的 Hkv 与线性层的 Hk/Hv 至少留 1 个头)。
enum LayerShape {
    /// 全注意力层:H'、Hkv'、Dq 与 QKV 投影(名称与列数;带输出门时 Q 列翻倍)
    Attn {
        h: u64,
        hkv: u64,
        dq: u64,
        qkv_name: &'static str,
        qkv_cols: u64,
    },
    /// 线性注意力层(TP 分片后)
    Gdn(GdnShape),
}

struct GdnShape {
    hv: u64,
    dk: u64,
    dv: u64,
    /// `GDN in` 的列数:2·Hk·Dk + 2·Hv·Dv + 2·Hv(q、k、v、输出门 z、每头标量 a 与 b)
    in_cols: u64,
    conv_channels: u64,
    conv_kernel: u64,
    state_elem_bytes: u64,
}

/// 两个相位共用的分片前导:校验 tp、维度守卫、逐层形状与 FFN / 词表的分片。
struct Shards {
    tp: u64,
    d: u64,
    df: u64,
    v: u64,
    layers: Vec<LayerShape>,
}

impl Shards {
    fn new(m: &ModelConfig, tp: u32) -> Self {
        assert!(tp >= 1, "tp must be >= 1, got {tp}");
        debug_assert_dims(m);
        let tp = tp as u64;
        let (h, hkv, dq) = (
            m.num_attention_heads.div_ceil(tp),
            m.num_key_value_heads.div_ceil(tp).max(1),
            m.head_dim,
        );
        let gate = m.attn_output_gate();
        let qkv_cols = h
            .saturating_mul(dq)
            .saturating_mul(1 + u64::from(gate))
            .saturating_add(hkv.saturating_mul(2).saturating_mul(dq));
        let gdn = m.hybrid.as_ref().map(|hy| {
            let l = &hy.linear;
            let (hk, hv) = (
                l.key_heads.div_ceil(tp).max(1),
                l.value_heads.div_ceil(tp).max(1),
            );
            GdnShape {
                hv,
                dk: l.key_dim,
                dv: l.value_dim,
                in_cols: hk
                    .saturating_mul(l.key_dim)
                    .saturating_mul(2)
                    .saturating_add(hv.saturating_mul(l.value_dim).saturating_mul(2))
                    .saturating_add(hv.saturating_mul(2)),
                conv_channels: hk
                    .saturating_mul(l.key_dim)
                    .saturating_mul(2)
                    .saturating_add(hv.saturating_mul(l.value_dim)),
                conv_kernel: l.conv_kernel,
                state_elem_bytes: l.state_elem_bytes,
            }
        });
        let layers = (0..m.num_decoder_layers)
            .map(|layer| match (&gdn, m.is_full_attention_layer(layer)) {
                (Some(g), false) => LayerShape::Gdn(GdnShape {
                    in_cols: g.in_cols,
                    conv_channels: g.conv_channels,
                    ..*g
                }),
                _ => LayerShape::Attn {
                    h,
                    hkv,
                    dq,
                    qkv_name: if gate { "QKV+gate" } else { "QKV" },
                    qkv_cols,
                },
            })
            .collect();
        Self {
            tp,
            d: m.hidden_size,
            df: m.intermediate_size.div_ceil(tp).max(1),
            v: m.vocab_size.div_ceil(tp),
            layers,
        }
    }

    /// 本层的注意力输出投影的输入维度(OutProj 的 k):全注意力 H'·Dq,GDN Hv'·Dv。
    fn attn_in(&self, layer: &LayerShape) -> u64 {
        match layer {
            LayerShape::Attn { h, dq, .. } => h.saturating_mul(*dq),
            LayerShape::Gdn(g) => g.hv.saturating_mul(g.dv),
        }
    }
}

pub fn prefill_ops(m: &ModelConfig, seq_len: u64, tp: u32) -> Vec<Op> {
    let sh = Shards::new(m, tp);
    let (tp, s, d, dq, df, v) = (sh.tp, seq_len, sh.d, m.head_dim, sh.df, sh.v);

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
    for layer in &sh.layers {
        match layer {
            LayerShape::Attn {
                h,
                hkv,
                qkv_name,
                qkv_cols,
                ..
            } => {
                ops.push(Op::Gemm {
                    name: qkv_name,
                    m: *qkv_cols,
                    n: s,
                    k: d,
                    res: Residency::ALL_OFF,
                    cat: OpCategory::QKVO,
                });
                ops.push(Op::Attn {
                    name: "Logit",
                    kind: AttnKind::Logit,
                    h: *h,
                    m: s,
                    n: s,
                    d: dq,
                    hkv: *hkv,
                    res: Residency::PREFILL_LOGIT,
                });
                ops.push(Op::Attn {
                    name: "Attend",
                    kind: AttnKind::Attend,
                    h: *h,
                    m: s,
                    n: s,
                    d: dq,
                    hkv: *hkv,
                    res: Residency::PREFILL_ATTEND,
                });
                ops.push(Op::Gemm {
                    name: "OutProj",
                    m: d,
                    n: s,
                    k: sh.attn_in(layer),
                    res: Residency::ALL_OFF,
                    cat: OpCategory::QKVO,
                });
            }
            LayerShape::Gdn(g) => {
                ops.push(Op::Gemm {
                    name: "GDN in",
                    m: g.in_cols,
                    n: s,
                    k: d,
                    res: Residency::ALL_OFF,
                    cat: OpCategory::QKVO,
                });
                // 分块处理整段序列:每块读写一次状态
                ops.push(Op::Gdn {
                    name: "GDN core",
                    hv: g.hv,
                    dk: g.dk,
                    dv: g.dv,
                    m: s,
                    chunk: GDN_CHUNK,
                    conv_channels: g.conv_channels,
                    conv_kernel: g.conv_kernel,
                    state_elem_bytes: g.state_elem_bytes,
                    res: Residency::ALL_OFF,
                });
                ops.push(Op::Gemm {
                    name: "GDN out",
                    m: d,
                    n: s,
                    k: sh.attn_in(layer),
                    res: Residency::ALL_OFF,
                    cat: OpCategory::QKVO,
                });
            }
        }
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
            m: df.saturating_mul(m.num_ffi),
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

/// decode 算子序列(每 token)。顺序:×L{注意力部分, [AR], up+gate, down, [AR]}, head GEMM, [head AG]
///
/// 注意力部分按层型:全注意力层是 QKV(+ 门), Logit Pre(n=in), Logit Suf(n=out),
/// Attend Pre, Attend Suf, OutProj;线性注意力层是 GDN in, GDN core(单步,状态读写一次), GDN out。
///
/// # Panics
///
/// `tp` 为 0 时 panic(分片要按 tp 取整除)。[`analyze`](crate::analyze) 会先校验 tp,
/// 直接调用本函数的库使用者需自行保证 `tp >= 1`。
pub fn decode_ops(m: &ModelConfig, input_len: u64, output_len: u64, tp: u32) -> Vec<Op> {
    let sh = Shards::new(m, tp);
    let (tp, d, dq, df, v) = (sh.tp, sh.d, m.head_dim, sh.df, sh.v);

    let mut ops = Vec::new();
    for layer in &sh.layers {
        match layer {
            LayerShape::Attn {
                h,
                hkv,
                qkv_name,
                qkv_cols,
                ..
            } => {
                ops.push(Op::Gemm {
                    name: qkv_name,
                    m: *qkv_cols,
                    n: 1,
                    k: d,
                    res: Residency::DECODE,
                    cat: OpCategory::QKVO,
                });
                for (name, kind, n) in [
                    ("Logit Pre", AttnKind::Logit, input_len),
                    ("Logit Suf", AttnKind::Logit, output_len),
                    ("Attend Pre", AttnKind::Attend, input_len),
                    ("Attend Suf", AttnKind::Attend, output_len),
                ] {
                    ops.push(Op::Attn {
                        name,
                        kind,
                        h: *h,
                        m: 1,
                        n,
                        d: dq,
                        hkv: *hkv,
                        res: Residency::DECODE,
                    });
                }
                ops.push(Op::Gemm {
                    name: "OutProj",
                    m: d,
                    n: 1,
                    k: sh.attn_in(layer),
                    res: Residency::DECODE,
                    cat: OpCategory::QKVO,
                });
            }
            LayerShape::Gdn(g) => {
                ops.push(Op::Gemm {
                    name: "GDN in",
                    m: g.in_cols,
                    n: 1,
                    k: d,
                    res: Residency::DECODE,
                    cat: OpCategory::QKVO,
                });
                ops.push(Op::Gdn {
                    name: "GDN core",
                    hv: g.hv,
                    dk: g.dk,
                    dv: g.dv,
                    m: 1,
                    chunk: GDN_CHUNK,
                    conv_channels: g.conv_channels,
                    conv_kernel: g.conv_kernel,
                    state_elem_bytes: g.state_elem_bytes,
                    res: Residency::DECODE,
                });
                ops.push(Op::Gemm {
                    name: "GDN out",
                    m: d,
                    n: 1,
                    k: sh.attn_in(layer),
                    res: Residency::DECODE,
                    cat: OpCategory::QKVO,
                });
            }
        }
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
            m: df.saturating_mul(m.num_ffi),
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

    fn qwen38() -> &'static ModelConfig {
        models::get("Qwen/Qwen3.8-27B").unwrap()
    }

    /// 参数量按层型分别累加(官方 config:safetensors 的 in_proj_qkv/z/a/b、out_proj、
    /// 带输出门的 q_proj):2·248320·5120 + 16·372,244,480 + 48·383,221,760 = 26,893,352,960。
    #[test]
    fn qwen38_param_count_kv_and_state() {
        let m = qwen38();
        assert!(m.hybrid.is_some());
        assert_eq!(m.total_params(), 26_893_352_960);
        // KV 只算 16 个全注意力层:2 × 16 × 4 × 256 × 2 B = 64 KiB / token(全算 64 层是 256 KiB)
        assert_eq!(m.kv_elems_per_token(), 2 * 16 * 4 * 256);
        assert_eq!(m.kv_bytes_per_token(Bits::Bf16), 65_536.0);
        // 每序列常驻状态:48 层 × 48 头 × 128 × 128 × 4 B(fp32)+ 卷积窗口 48 × 3 × 10,240 × 2 B
        assert_eq!(m.state_bytes_per_seq(Bits::Bf16), 150_994_944 + 2_949_120);
        // 纯 GQA 模型没有状态
        assert_eq!(
            models::get("meta-llama/Llama-3.1-8B")
                .unwrap()
                .state_bytes_per_seq(Bits::Bf16),
            0
        );
    }

    /// 层排布:层 i(从 0 起)是全注意力 ⇔ (i+1) % 4 == 0,与官方 layer_types 一致。
    #[test]
    fn qwen38_layer_layout() {
        let m = qwen38();
        let full: Vec<u64> = (0..64).filter(|&i| m.is_full_attention_layer(i)).collect();
        assert_eq!(
            full,
            [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63]
        );
        assert_eq!(m.full_attention_layers(), 16);
        assert_eq!(m.linear_attention_layers(), 48);
        // 纯 GQA 模型:每层都是全注意力
        let gqa = models::get("meta-llama/Llama-3.1-8B").unwrap();
        assert!((0..32).all(|i| gqa.is_full_attention_layer(i)));
        assert_eq!(gqa.linear_attention_layers(), 0);
    }

    /// 算子序列:16 个全注意力层各 6 个算子、48 个线性层各 5 个(GDN in / core / out + FFN)。
    #[test]
    fn qwen38_op_sequence() {
        let m = qwen38();
        let pre = prefill_ops(m, 2048, 1);
        assert_eq!(pre.len(), 1 + 16 * 6 + 48 * 5 + 1);
        let count = |ops: &[Op], name: &str| ops.iter().filter(|o| o.name() == name).count();
        for (name, n) in [
            ("QKV+gate", 16),
            ("Logit", 16),
            ("Attend", 16),
            ("OutProj", 16),
            ("GDN in", 48),
            ("GDN core", 48),
            ("GDN out", 48),
            ("up+gate", 64),
            ("down", 64),
            ("Embedding", 1),
            ("Head", 1),
        ] {
            assert_eq!(count(&pre, name), n, "prefill {name}");
        }
        // 不带门的 QKV 不出现
        assert_eq!(count(&pre, "QKV"), 0);
        let dec = decode_ops(m, 2048, 256, 1);
        assert_eq!(dec.len(), 16 * 8 + 48 * 5 + 1);
        assert_eq!(count(&dec, "Logit Pre"), 16);
        assert_eq!(count(&dec, "GDN core"), 48);
        // 层内顺序:第 0 层(线性)GDN in → core → out → up+gate → down;
        // 第 3 层(全注意力)QKV+gate → Logit → Attend → OutProj
        let names: Vec<&str> = pre.iter().map(|o| o.name()).collect();
        assert_eq!(
            &names[1..6],
            &["GDN in", "GDN core", "GDN out", "up+gate", "down"]
        );
        assert_eq!(
            &names[1 + 3 * 5..1 + 3 * 5 + 6],
            &["QKV+gate", "Logit", "Attend", "OutProj", "up+gate", "down"]
        );
        // tp=8:每层多 2 个 AR + 首尾各 1 个
        assert_eq!(prefill_ops(m, 2048, 8).len(), pre.len() + 64 * 2 + 2);
    }

    /// 投影形状:`GDN in` m = 2·16·128 + 2·48·128 + 2·48 = 16,480;`QKV+gate` m = 2·24·256 + 2·4·256 = 14,336。
    #[test]
    fn qwen38_projection_shapes_shard_by_heads() {
        let m = qwen38();
        let shape = |ops: &[Op], name: &str| {
            let Op::Gemm { m, k, .. } = ops.iter().find(|o| o.name() == name).unwrap() else {
                panic!("expected Gemm {name}");
            };
            (*m, *k)
        };
        let (pre1, pre8) = (prefill_ops(m, 8, 1), prefill_ops(m, 8, 8));
        assert_eq!(shape(&pre1, "GDN in"), (16_480, 5120));
        assert_eq!(shape(&pre1, "GDN out"), (5120, 6144));
        assert_eq!(shape(&pre1, "QKV+gate"), (14_336, 5120));
        // tp=8:Hk'=2、Hv'=6、H'=3、Hkv'=1
        assert_eq!(
            shape(&pre8, "GDN in"),
            (2 * 2 * 128 + 2 * 6 * 128 + 2 * 6, 5120)
        );
        assert_eq!(shape(&pre8, "GDN out"), (5120, 6 * 128));
        assert_eq!(shape(&pre8, "QKV+gate"), (2 * 3 * 256 + 2 * 256, 5120));
        let core = |ops: &[Op]| {
            let Op::Gdn { hv, m, chunk, .. } = ops.iter().find(|o| o.name() == "GDN core").unwrap()
            else {
                panic!("expected Gdn");
            };
            (*hv, *m, *chunk)
        };
        assert_eq!(core(&pre1), (48, 8, GDN_CHUNK));
        assert_eq!(core(&pre8), (6, 8, GDN_CHUNK));
        assert_eq!(core(&decode_ops(m, 8, 8, 1)), (48, 1, GDN_CHUNK));
    }

    /// 三个闭式公式都必须等于逐算子聚合:权重、KV(只算全注意力层)、状态(只算线性层)。
    #[test]
    fn qwen38_closed_forms_match_operator_sums() {
        let m = qwen38();
        let (input, output) = (2048u64, 256u64);
        let pre = prefill_ops(m, input, 1);
        let dec = decode_ops(m, input, output, 1);
        let weights: u64 = pre.iter().map(|op| op.weight_elems()).sum();
        assert_eq!(weights, m.total_params());
        let kv: u64 = dec.iter().map(|op| op.kv_elems(1)).sum();
        assert_eq!(kv, m.kv_elems_per_token() * (input + output));
        let state: u64 = dec.iter().map(|op| op.state_bytes(1, Bits::Bf16)).sum();
        assert_eq!(state, m.state_bytes_per_seq(Bits::Bf16));
        // TP 2:Hkv'=2、Hv'=24 → 每卡 KV 精确减半;状态矩阵减半,卷积通道数不整除
        // (⌈16/2⌉·128·2 + ⌈48/2⌉·128 = 10,240,恰好也整除)→ 同样减半
        let dec2 = decode_ops(m, input, output, 2);
        let kv2: u64 = dec2.iter().map(|op| op.kv_elems(1)).sum();
        let state2: u64 = dec2.iter().map(|op| op.state_bytes(1, Bits::Bf16)).sum();
        assert_eq!(kv2 * 2, kv);
        assert_eq!(state2 * 2, state);
    }

    /// 自定义混合模型也必须 saturate,不回绕。
    #[test]
    fn absurd_hybrid_model_does_not_wrap_around() {
        let mut m = *qwen38();
        m.hidden_size = u64::MAX;
        m.num_decoder_layers = 4;
        m.hybrid.as_mut().unwrap().linear.value_heads = u64::MAX;
        assert_eq!(m.total_params(), u64::MAX);
        assert_eq!(m.state_bytes_per_seq(Bits::Bf16), u64::MAX);
        // 算子图仍能构造出来,形状同样饱和
        let ops = prefill_ops(&m, 8, 1);
        let Op::Gemm { m: gdn_in, .. } = ops.iter().find(|o| o.name() == "GDN in").unwrap() else {
            panic!("expected GDN in");
        };
        assert_eq!(*gdn_in, u64::MAX);
        let Op::Gdn { hv, .. } = ops.iter().find(|o| o.name() == "GDN core").unwrap() else {
            panic!("expected GDN core");
        };
        assert_eq!(*hv, u64::MAX);
    }
}
