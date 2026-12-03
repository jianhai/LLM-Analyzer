use crate::units::{mem_multiplier, Bits};

/// 三个操作数在芯片上的驻留情况(影响 Task 4 的 roofline 代价)
#[derive(Clone, Copy)]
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
#[derive(Clone, Copy)]
pub enum AttnKind {
    /// Q·Kᵀ:a=(B,h,m,d) o=(B,h,m,n)
    Logit,
    /// P·V:a=(B,h,m,n) o=(B,h,m,d)
    Attend,
}

pub enum Op {
    Gemm {
        name: &'static str,
        m: u64,
        n: u64,
        k: u64,
        res: Residency,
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

pub enum Collective {
    AllReduce,
    AllGather,
}

/// 三张量的元素数(a=输入激活, w=权重/KV, o=输出),均含 batch 维
#[derive(Clone, Copy)]
pub struct Tensors {
    pub a: u64,
    pub w: u64,
    pub o: u64,
}

impl Tensors {
    pub fn a_bytes(self, b: Bits) -> u64 {
        mul_elem(self.a, b)
    }
    pub fn w_bytes(self, b: Bits) -> u64 {
        mul_elem(self.w, b)
    }
    pub fn o_bytes(self, b: Bits) -> u64 {
        mul_elem(self.o, b)
    }
    pub fn total_bytes(self, b: Bits) -> u64 {
        let elems = self
            .a
            .checked_add(self.w)
            .and_then(|s| s.checked_add(self.o))
            .expect("element count overflow");
        mul_elem(elems, b)
    }
}

/// 字节换算(mem_multiplier 均为 2 的幂,走精确整数乘)
fn mul_elem(elems: u64, b: Bits) -> u64 {
    elems
        .checked_mul(mem_multiplier(b) as u64)
        .expect("byte count overflow")
}

impl Op {
    /// MAC 数。Gemm: B·m·n·k;Attn(Logit/Attend 同式): B·h·m·n·d;Sync: 0
    pub fn macs(&self, batch: u64) -> u64 {
        match self {
            Op::Gemm { m, n, k, .. } => batch * m * n * k,
            Op::Attn { h, m, n, d, .. } => batch * h * m * n * d,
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
                a: batch * n * k,
                w: m * k,
                o: batch * n * m,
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
                        a: batch * h * m * d,
                        w: batch * hkv * n * d,
                        o: batch * h * m * n,
                    }
                } else {
                    Tensors {
                        a: batch * h * m * n,
                        w: batch * hkv * n * d,
                        o: batch * h * m * d,
                    }
                }
            }
            Op::Sync { .. } => Tensors { a: 0, w: 0, o: 0 },
        }
    }

    /// 权重元素数(不含 batch,Weights 统计用):Gemm w=(m,k);其余 0
    pub fn weight_elems(&self) -> u64 {
        match self {
            Op::Gemm { m, k, .. } => m * k,
            _ => 0,
        }
    }

    /// KV 元素数(含 batch,KV 统计用):Attn 的 w 张量(Logit 贡献 K,Attend 贡献 V);其余 0
    pub fn kv_elems(&self, batch: u64) -> u64 {
        match self {
            Op::Attn { hkv, n, d, .. } => batch * hkv * n * d,
            _ => 0,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Op::Gemm { name, .. } | Op::Attn { name, .. } | Op::Sync { name, .. } => name,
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
}
