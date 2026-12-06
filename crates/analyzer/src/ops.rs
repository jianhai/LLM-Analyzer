use crate::units::{mem_bytes, Bits};

/// 三个操作数在芯片上的驻留情况(影响 Task 4 的 roofline 代价)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Residency {
    pub a_on: bool,
    pub w_on: bool,
    pub o_on: bool,
}

impl Residency {
    pub const ALL_OFF: Self = Self {
        a_on: false,
        w_on: false,
        o_on: false,
    };
    /// decode 阶段驻留(GEMM 与 Logit/Attend):激活、输出在片上
    pub const DECODE: Self = Self {
        a_on: true,
        w_on: false,
        o_on: true,
    };
    /// prefill Logit:仅输出(score 矩阵)在片上
    pub const PREFILL_LOGIT: Self = Self {
        a_on: false,
        w_on: false,
        o_on: true,
    };
    /// prefill Attend:仅激活(score 矩阵)在片上
    pub const PREFILL_ATTEND: Self = Self {
        a_on: true,
        w_on: false,
        o_on: false,
    };
}

/// Attn 的两种代数形态
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnKind {
    /// Q·Kᵀ:a=(B,h,m,d) o=(B,h,m,n)
    Logit,
    /// P·V:a=(B,h,m,n) o=(B,h,m,d)
    Attend,
}

/// 算子类别(展示侧分组用)。
///
/// 类别是算子的**静态属性**,在算子构造时标注一次(见 `analyzer::model`),
/// 而不是让展示层按算子名猜 —— 后者会在新增算子时静默掉进兜底分组。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OpCategory {
    /// embedding / lm_head 投影
    Embedding,
    /// QKV 投影与输出投影
    QKVO,
    /// 注意力(Q·Kᵀ 与 P·V)
    Attention,
    /// FFN(up+gate 与 down)
    FFN,
    /// 集合通信
    Comm,
}

impl OpCategory {
    /// 类别展示名(图例与明细表用;英文短名)
    pub fn label(self) -> &'static str {
        match self {
            OpCategory::Embedding => "Embedding",
            OpCategory::QKVO => "QKVO",
            OpCategory::Attention => "Attention",
            OpCategory::FFN => "FFN",
            OpCategory::Comm => "通信",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Gemm {
        name: &'static str,
        m: u64,
        n: u64,
        k: u64,
        res: Residency,
        cat: OpCategory,
    },
    Attn {
        name: &'static str,
        kind: AttnKind,
        h: u64,
        m: u64,
        n: u64,
        d: u64,
        hkv: u64,
        res: Residency,
    },
    /// 集合通信。elems 不含 batch 维。
    Sync {
        name: &'static str,
        coll: Collective,
        elems: u64,
        nodes: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Collective {
    AllReduce,
    AllGather,
}

/// 三张量的元素数(a=输入激活, w=权重/KV, o=输出),均含 batch 维
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tensors {
    pub a: u64,
    pub w: u64,
    pub o: u64,
}

impl Tensors {
    pub fn a_bytes(self, b: Bits) -> u64 {
        mem_bytes(self.a, b)
    }
    pub fn w_bytes(self, b: Bits) -> u64 {
        mem_bytes(self.w, b)
    }
    pub fn o_bytes(self, b: Bits) -> u64 {
        mem_bytes(self.o, b)
    }
    pub fn total_bytes(self, b: Bits) -> u64 {
        let elems = self.a.saturating_add(self.w).saturating_add(self.o);
        mem_bytes(elems, b)
    }
}

impl Op {
    /// MAC 数。Gemm: B·m·n·k;Attn(Logit/Attend 同式): B·h·m·n·d;Sync: 0
    ///
    /// 乘法用 saturating 而非裸乘:release 构建(wasm 发布版)裸乘会**静默回绕**,
    /// 产出完全错误的数字;饱和后由 `analyze` 的 checked 累加转成显式 Overflow 错误。
    pub fn macs(&self, batch: u64) -> u64 {
        match self {
            Op::Gemm { m, n, k, .. } => batch
                .saturating_mul(*m)
                .saturating_mul(*n)
                .saturating_mul(*k),
            Op::Attn { h, m, n, d, .. } => batch
                .saturating_mul(*h)
                .saturating_mul(*m)
                .saturating_mul(*n)
                .saturating_mul(*d),
            Op::Sync { .. } => 0,
        }
    }

    /// 张量元素数(含 batch):
    /// Gemm:   a=(B,n,k) w=(m,k)        o=(B,n,m)
    /// Logit:  a=(B,h,m,d) w=(B,hkv,n,d) o=(B,h,m,n)
    /// Attend: a=(B,h,m,n) w=(B,hkv,n,d) o=(B,h,m,d)
    /// Sync:   0,0,0
    pub fn tensors(&self, batch: u64) -> Tensors {
        match self {
            Op::Gemm { m, n, k, .. } => Tensors {
                a: batch.saturating_mul(*n).saturating_mul(*k),
                w: m.saturating_mul(*k),
                o: batch.saturating_mul(*n).saturating_mul(*m),
            },
            Op::Attn {
                kind,
                h,
                m,
                n,
                d,
                hkv,
                ..
            } => {
                if matches!(kind, AttnKind::Logit) {
                    Tensors {
                        a: batch
                            .saturating_mul(*h)
                            .saturating_mul(*m)
                            .saturating_mul(*d),
                        w: batch
                            .saturating_mul(*hkv)
                            .saturating_mul(*n)
                            .saturating_mul(*d),
                        o: batch
                            .saturating_mul(*h)
                            .saturating_mul(*m)
                            .saturating_mul(*n),
                    }
                } else {
                    Tensors {
                        a: batch
                            .saturating_mul(*h)
                            .saturating_mul(*m)
                            .saturating_mul(*n),
                        w: batch
                            .saturating_mul(*hkv)
                            .saturating_mul(*n)
                            .saturating_mul(*d),
                        o: batch
                            .saturating_mul(*h)
                            .saturating_mul(*m)
                            .saturating_mul(*d),
                    }
                }
            }
            Op::Sync { .. } => Tensors { a: 0, w: 0, o: 0 },
        }
    }

    /// 权重元素数(不含 batch,Weights 统计用):Gemm w=(m,k);其余 0
    pub fn weight_elems(&self) -> u64 {
        match self {
            Op::Gemm { m, k, .. } => m.saturating_mul(*k),
            _ => 0,
        }
    }

    /// KV 元素数(含 batch,KV 统计用):Attn 的 w 张量(Logit 贡献 K,Attend 贡献 V);其余 0
    pub fn kv_elems(&self, batch: u64) -> u64 {
        match self {
            Op::Attn { hkv, n, d, .. } => batch
                .saturating_mul(*hkv)
                .saturating_mul(*n)
                .saturating_mul(*d),
            _ => 0,
        }
    }

    /// 片外流量(字节,含 batch):按驻留规则,只有**不在片上**的张量才经过片外带宽。
    ///
    /// roofline 的横轴(算子强度 = FLOP / 片外字节)用它做分母 —— 驻留片上的激活
    /// 不过片外带宽,计入分母会让算子在图上「跑赢」屋顶线。Sync 没有张量,恒为 0。
    /// 逐张量取整字节再相加,与 `roofline::tensor_time` 的计时口径一致。
    pub fn offchip_bytes(&self, batch: u64, b: Bits) -> u64 {
        let res = match self {
            Op::Gemm { res, .. } | Op::Attn { res, .. } => *res,
            Op::Sync { .. } => return 0,
        };
        let t = self.tensors(batch);
        [(t.a, res.a_on), (t.w, res.w_on), (t.o, res.o_on)]
            .into_iter()
            .filter(|(_, on_chip)| !on_chip)
            .map(|(elems, _)| mem_bytes(elems, b))
            .fold(0u64, u64::saturating_add)
    }

    pub fn name(&self) -> &'static str {
        match self {
            Op::Gemm { name, .. } | Op::Attn { name, .. } | Op::Sync { name, .. } => name,
        }
    }

    /// 算子类别。Attn 恒为 Attention、Sync 恒为 Comm —— 类别由变体本身决定,
    /// 不可能与算子名对不上。
    pub fn category(&self) -> OpCategory {
        match self {
            Op::Gemm { cat, .. } => *cat,
            Op::Attn { .. } => OpCategory::Attention,
            Op::Sync { .. } => OpCategory::Comm,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::ops::*;
    use crate::units::Bits;

    #[test]
    fn gemm_tensor_algebra() {
        // QKV prefill, Llama-3.1-8B, S=2048, B=1: m=6144, n=2048, k=4096
        let op = Op::Gemm {
            name: "QKV",
            m: 6144,
            n: 2048,
            k: 4096,
            res: Residency::ALL_OFF,
            cat: OpCategory::QKVO,
        };
        let t = op.tensors(1);
        assert_eq!(op.macs(1), 51_539_607_552);
        assert_eq!(op.macs(8), 8 * 51_539_607_552); // macs 随 batch 线性缩放
        assert_eq!(op.weight_elems(), 25_165_824); // 6144*4096,不含 batch
        assert_eq!(t.w_bytes(Bits::Bf16), 50_331_648);
        assert_eq!(t.total_bytes(Bits::Bf16), 92_274_688);
    }

    #[test]
    fn attn_tensor_algebra() {
        // h=32, m=8, n=8, d=64, hkv=8, batch=2, bf16=2B
        let op = Op::Attn {
            name: "Logit",
            kind: AttnKind::Logit,
            h: 32,
            m: 8,
            n: 8,
            d: 64,
            hkv: 8,
            res: Residency::PREFILL_LOGIT,
        };
        assert_eq!(op.macs(2), 262_144); // 2*32*8*8*64
                                         // K 张量 (B, Hkv, N, D) = 2*8*8*64 元素 × 2B
        assert_eq!(op.tensors(2).w_bytes(Bits::Bf16), 16_384);
        // o = score 矩阵 (B, H, M, N) = 2*32*8*8 × 2B
        assert_eq!(op.tensors(2).o_bytes(Bits::Bf16), 8_192);
        // Attend: a = score 矩阵 (B, H, M, N); o = (B, H, M, D)
        let at = Op::Attn {
            name: "Attend",
            kind: AttnKind::Attend,
            h: 32,
            m: 8,
            n: 8,
            d: 64,
            hkv: 8,
            res: Residency::PREFILL_ATTEND,
        };
        assert_eq!(at.tensors(2).a_bytes(Bits::Bf16), 8_192);
        assert_eq!(at.tensors(2).o_bytes(Bits::Bf16), 65_536);
        // KV 元素数随 batch 缩放:2*8*8*64 与 8*8*64(元素数,×2B 后即 16_384/8_192 字节)
        assert_eq!(op.kv_elems(2), 8_192);
        assert_eq!(op.kv_elems(1), 4_096);
    }

    #[test]
    fn sync_comm_elems() {
        let op = Op::Sync {
            name: "MHA AR",
            coll: Collective::AllReduce,
            elems: 2048 * 4096,
            nodes: 8,
        };
        assert_eq!(op.macs(1), 0);
        assert_eq!(op.tensors(1).total_bytes(Bits::Bf16), 0); // Sync 无张量
    }

    /// sub-byte 精度下张量字节数不得归零(曾经的阻塞级 bug)。
    #[test]
    fn sub_byte_tensor_bytes_are_nonzero() {
        let op = Op::Gemm {
            name: "QKV",
            m: 6144,
            n: 2048,
            k: 4096,
            res: Residency::ALL_OFF,
            cat: OpCategory::QKVO,
        };
        let t = op.tensors(1);
        assert_eq!(t.w_bytes(Bits::Int4), 6144 * 4096 / 2);
        assert_eq!(t.w_bytes(Bits::Int2), 6144 * 4096 / 4);
        assert!(t.total_bytes(Bits::Int4) > 0);
    }

    /// 片外流量:按驻留规则,只有**不在片上**的张量才出芯片(权重恒在片外)。
    /// roofline 的横轴(算子强度)必须用它做分母 —— 驻留片上的激活不过片外带宽。
    #[test]
    fn offchip_bytes_follow_residency() {
        let gemm = |res: Residency| Op::Gemm {
            name: "QKV",
            m: 6144,
            n: 1,
            k: 4096,
            res,
            cat: OpCategory::QKVO,
        };
        // 全片外:片外流量 == 总流量
        assert_eq!(
            gemm(Residency::ALL_OFF).offchip_bytes(1, Bits::Bf16),
            gemm(Residency::ALL_OFF).tensors(1).total_bytes(Bits::Bf16)
        );
        // decode(a、o 在片上):只有 w 出芯片
        assert_eq!(
            gemm(Residency::DECODE).offchip_bytes(1, Bits::Bf16),
            gemm(Residency::DECODE).tensors(1).w_bytes(Bits::Bf16)
        );
        // a_on 单独生效:只剩 w + o 出芯片
        let a_on = Residency {
            a_on: true,
            w_on: false,
            o_on: false,
        };
        assert_eq!(
            gemm(a_on).offchip_bytes(1, Bits::Bf16),
            gemm(a_on).tensors(1).w_bytes(Bits::Bf16) + gemm(a_on).tensors(1).o_bytes(Bits::Bf16)
        );
        // prefill Logit:仅 o(分数矩阵)在片上 → a + w 出芯片
        let logit = Op::Attn {
            name: "Logit",
            kind: AttnKind::Logit,
            h: 32,
            m: 8,
            n: 8,
            d: 64,
            hkv: 8,
            res: Residency::PREFILL_LOGIT,
        };
        let lt = logit.tensors(2);
        assert_eq!(
            logit.offchip_bytes(2, Bits::Bf16),
            lt.a_bytes(Bits::Bf16) + lt.w_bytes(Bits::Bf16)
        );
        // prefill Attend:仅 a 在片上 → w + o 出芯片
        let attend = Op::Attn {
            name: "Attend",
            kind: AttnKind::Attend,
            h: 32,
            m: 8,
            n: 8,
            d: 64,
            hkv: 8,
            res: Residency::PREFILL_ATTEND,
        };
        let at = attend.tensors(2);
        assert_eq!(
            attend.offchip_bytes(2, Bits::Bf16),
            at.w_bytes(Bits::Bf16) + at.o_bytes(Bits::Bf16)
        );
        // Sync 没有张量:片外流量恒为 0
        let sync = Op::Sync {
            name: "MHA AR",
            coll: Collective::AllReduce,
            elems: 4096,
            nodes: 8,
        };
        assert_eq!(sync.offchip_bytes(4, Bits::Bf16), 0);
        // sub-byte 精度不得归零(整字节四舍五入)
        assert_eq!(
            gemm(Residency::DECODE).offchip_bytes(1, Bits::Int4),
            6144 * 4096 / 2
        );
    }

    /// 类别由变体决定,不可能与算子名对不上。
    #[test]
    fn category_is_structural() {
        let gemm = Op::Gemm {
            name: "down",
            m: 1,
            n: 1,
            k: 1,
            res: Residency::ALL_OFF,
            cat: OpCategory::FFN,
        };
        assert_eq!(gemm.category(), OpCategory::FFN);
        let attn = Op::Attn {
            name: "Attend",
            kind: AttnKind::Attend,
            h: 1,
            m: 1,
            n: 1,
            d: 1,
            hkv: 1,
            res: Residency::PREFILL_ATTEND,
        };
        assert_eq!(attn.category(), OpCategory::Attention);
        let sync = Op::Sync {
            name: "MHA AR",
            coll: Collective::AllReduce,
            elems: 1,
            nodes: 2,
        };
        assert_eq!(sync.category(), OpCategory::Comm);
    }

    /// 裸乘在 release 下会静默回绕;饱和后至少不会产出「看似正常」的错误数。
    #[test]
    fn arithmetic_saturates_instead_of_wrapping() {
        let op = Op::Gemm {
            name: "QKV",
            m: u64::MAX,
            n: 2,
            k: 2,
            res: Residency::ALL_OFF,
            cat: OpCategory::QKVO,
        };
        assert_eq!(op.macs(1), u64::MAX);
        assert_eq!(op.weight_elems(), u64::MAX);
    }
}
