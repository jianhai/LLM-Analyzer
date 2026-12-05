use crate::npu::NpuSpec;
use crate::ops::{Op, Residency};
use crate::units::{bw_gib_to_bytes, compute_multiplier, tflops_to_ops_per_sec, Bits};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Bound {
    Compute,
    Memory,
    Comm,
}

impl Bound {
    pub fn label(&self) -> &'static str {
        match self {
            Bound::Compute => "Compute",
            Bound::Memory => "Memory",
            Bound::Comm => "Comm",
        }
    }
}

/// GenZ 的受限类型判定规则(单一真源)。
///
/// com_to_mem_ratio = compute/memory;>1 → Compute,否则 Memory;
/// compute==memory==0 且 comm>0 → Comm;memory==0 时 ratio 记 0。
///
/// 单算子走 [`OpCost::finalize`],聚合口径(把同相位同名算子的累计时间喂进来)
/// 走本函数 —— 两者必须给出同一个答案。
pub fn derive_bound(compute_s: f64, memory_s: f64, comm_s: f64) -> Bound {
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

pub struct OpCost {
    pub compute_s: f64,
    pub memory_s: f64,
    /// comm_s 由 Task 7 的 analyze 经 with_comm 注入,公式在 comm.rs
    pub comm_s: f64,
    pub exec_s: f64,
    pub bound: Bound,
}

impl OpCost {
    /// 统一推导 exec_s 与 bound(GenZ 语义:compute/memory 比值,严格 >1 为 Compute;
    /// compute==memory==0 且 comm>0 → Comm)
    fn finalize(compute_s: f64, memory_s: f64, comm_s: f64) -> Self {
        let exec_s = compute_s.max(memory_s).max(comm_s);
        let bound = derive_bound(compute_s, memory_s, comm_s);
        OpCost {
            compute_s,
            memory_s,
            comm_s,
            exec_s,
            bound,
        }
    }

    /// Task 7 为 Sync 算子附加集合通信时间,重导出 exec_s/bound
    pub fn with_comm(self, comm_s: f64) -> Self {
        Self::finalize(self.compute_s, self.memory_s, comm_s)
    }
}

/// GenZ operator_base.py::get_roofline 语义的逐算子计时代价
pub fn cost(op: &Op, sys: &NpuSpec, bits: Bits, batch: u64) -> OpCost {
    // compute = MACs × compute_multiplier(bits) / (峰值 MAC/s) / eff_compute
    let compute_s = op.macs(batch) as f64 * compute_multiplier(bits)
        / tflops_to_ops_per_sec(sys.flops_tflops)
        / sys.eff_compute;

    // memory:逐张量按 Residency 选片上/片外带宽
    let memory_s = if op.macs(batch) == 0 {
        // GenZ 特例:MACs==0(Sync)不产生访存计时
        0.0
    } else {
        tensor_time(op, sys, bits, batch) / sys.eff_mem
    };

    // comm_s 由 Task 7 的 analyze 经 with_comm 注入,公式在 comm.rs
    OpCost::finalize(compute_s, memory_s, 0.0)
}

/// 逐张量(a/w/o)按驻留选带宽的访存时间
fn tensor_time(op: &Op, sys: &NpuSpec, bits: Bits, batch: u64) -> f64 {
    let res = match op {
        Op::Gemm { res, .. } | Op::Attn { res, .. } => *res,
        // 仅防御;cost() 的 MACs==0 守卫先返回
        Op::Sync { .. } => Residency::ALL_OFF,
    };
    let t = op.tensors(batch);
    let on = bw_gib_to_bytes(sys.onchip_bw_gib);
    let off = bw_gib_to_bytes(sys.mem_bw_gib);
    let per = |bytes: u64, on_chip: bool| bytes as f64 / if on_chip { on } else { off };
    per(t.a_bytes(bits), res.a_on) + per(t.w_bytes(bits), res.w_on) + per(t.o_bytes(bits), res.o_on)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::npu::systems;
    use crate::ops::{Collective, OpCategory, Residency};

    fn h100() -> NpuSpec {
        systems::get("H100_GPU").unwrap()
    }

    fn qkv_prefill() -> Op {
        Op::Gemm {
            name: "QKV",
            m: 6144,
            n: 2048,
            k: 4096,
            res: Residency::ALL_OFF,
            cat: OpCategory::QKVO,
        }
    }

    #[test]
    fn qkv_prefill_h100_bf16() {
        // python3 金标准:
        // compute = 6144*2048*4096 / (989e12/2)        = 1.0422569777957533e-4
        // memory  = (2048*4096+6144*4096+2048*6144)*2 / (3400*2^30)
        //                                                = 2.5275735294117647e-5
        let c = cost(&qkv_prefill(), &h100(), Bits::Bf16, 1);
        let compute = 1.0422569777957533e-4;
        let memory = 2.5275735294117647e-5;
        assert!((c.compute_s - compute).abs() < compute * 1e-6);
        assert!((c.memory_s - memory).abs() < memory * 1e-6);
        assert!((c.exec_s - compute).abs() < compute * 1e-6);
        assert_eq!(c.bound, Bound::Compute);
    }

    #[test]
    fn decode_gemv_is_memory_bound() {
        // m=6144, n=1, k=4096, DECODE: a、o 走片上 18000 GiB/s,w 走片外 3400 GiB/s
        // compute = 6144*4096/(989e12/2) = 5.089145399393327e-8
        // memory  = 6144*4096*2/(3400*2^30) + (4096+6144)*2/(18000*2^30)
        //         = 1.3787824344011694e-05
        let op = Op::Gemm {
            name: "QKV",
            m: 6144,
            n: 1,
            k: 4096,
            res: Residency::DECODE,
            cat: OpCategory::QKVO,
        };
        let c = cost(&op, &h100(), Bits::Bf16, 1);
        assert!((c.compute_s - 5.089145399393327e-8).abs() < 5.089145399393327e-8 * 1e-6);
        assert!((c.memory_s - 1.3787824344011694e-05).abs() < 1.3787824344011694e-05 * 1e-6);
        assert_eq!(c.bound, Bound::Memory);
    }

    #[test]
    fn zero_macs_zeroes_memory() {
        // GenZ 特例:MACs==0(Sync)→ memory_s 强制 0
        let op = Op::Sync {
            name: "MHA AR",
            coll: Collective::AllReduce,
            elems: 2048 * 4096,
            nodes: 8,
        };
        let c = cost(&op, &h100(), Bits::Bf16, 1);
        assert_eq!(c.memory_s, 0.0);
        assert_eq!(c.compute_s, 0.0);
    }

    #[test]
    fn efficiency_derates() {
        let mut sys = h100();
        sys.eff_compute = 0.5;
        let base = cost(&qkv_prefill(), &h100(), Bits::Bf16, 1);
        let half = cost(&qkv_prefill(), &sys, Bits::Bf16, 1);
        assert!((half.compute_s - 2.0 * base.compute_s).abs() < 2.0 * base.compute_s * 1e-9);
    }

    #[test]
    fn eff_mem_derates_memory() {
        let mut sys = h100();
        sys.eff_mem = 0.5;
        let base = cost(&qkv_prefill(), &h100(), Bits::Bf16, 1);
        let half = cost(&qkv_prefill(), &sys, Bits::Bf16, 1);
        assert!((half.memory_s - 2.0 * base.memory_s).abs() < 2.0 * base.memory_s * 1e-9);
        assert!((half.compute_s - base.compute_s).abs() < base.compute_s * 1e-9);
    }

    #[test]
    fn comm_bound_via_with_comm() {
        let c = OpCost::finalize(0.0, 0.0, 1e-3).with_comm(1e-3);
        assert_eq!(c.bound, Bound::Comm);
        assert_eq!(c.bound.label(), "Comm");
        assert_eq!(c.exec_s, 1e-3);
        assert_eq!(c.comm_s, 1e-3);

        assert_eq!(Bound::Compute.label(), "Compute");
        assert_eq!(Bound::Memory.label(), "Memory");
    }
}
