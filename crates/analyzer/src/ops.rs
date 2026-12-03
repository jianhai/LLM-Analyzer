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
        is_logit: bool,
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
        mul_elem(self.a + self.w + self.o, b)
    }
}

fn mul_elem(elems: u64, b: Bits) -> u64 {
    (elems as f64 * mem_multiplier(b)) as u64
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
                is_logit,
                h,
                m,
                n,
                d,
                hkv,
                ..
            } => {
                if *is_logit {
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
        assert_eq!(t.w_bytes(Bits::Bf16), (6144 * 4096 * 2) as u64); // 50,331,648
        assert_eq!(t.total_bytes(Bits::Bf16), 92_274_688);
    }

    #[test]
    fn attn_tensor_algebra() {
        let op = Op::Attn {
            name: "Logit",
            is_logit: true,
            h: 32,
            m: 8,
            n: 8,
            d: 64,
            hkv: 8,
            res: Residency {
                a_on: false,
                w_on: false,
                o_on: true,
            },
        };
        assert_eq!(op.macs(2), 2 * 32 * 8 * 8 * 64);
        // K 张量 (B, Hkv, N, D)
        assert_eq!(
            op.tensors(2).w_bytes(Bits::Bf16),
            (2 * 8 * 8 * 64 * 2) as u64
        );
        // Attend: w = V 张量 (B, Hkv, N, D), o = (B,H,M,D)
        let at = Op::Attn {
            name: "Attend",
            is_logit: false,
            h: 32,
            m: 8,
            n: 8,
            d: 64,
            hkv: 8,
            res: Residency {
                a_on: true,
                w_on: false,
                o_on: false,
            },
        };
        assert_eq!(
            at.tensors(2).a_bytes(Bits::Bf16),
            (2 * 32 * 8 * 8 * 2) as u64
        );
        assert_eq!(
            at.tensors(2).o_bytes(Bits::Bf16),
            (2 * 32 * 8 * 64 * 2) as u64
        );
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
