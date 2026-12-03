#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Bits {
    Fp32,
    Bf16,
    Fp8,
    Int8,
    Int4,
    Fp4,
    Int2,
}

impl Bits {
    pub fn label(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
            Self::Int8 => "int8",
            Self::Int4 => "int4",
            Self::Fp4 => "fp4",
            Self::Int2 => "int2",
        }
    }
}

/// GenZ compute_multiplier: 相对 bf16 峰值算力的时间折算
pub fn compute_multiplier(b: Bits) -> f64 {
    match b {
        Bits::Fp32 => 2.0,
        Bits::Bf16 => 1.0,
        Bits::Fp8 => 0.5,
        Bits::Int8 => 0.5,
        Bits::Int4 => 0.25,
        Bits::Fp4 => 0.25,
        Bits::Int2 => 0.125,
    }
}

/// 字节/元素
pub fn mem_multiplier(b: Bits) -> f64 {
    match b {
        Bits::Fp32 => 4.0,
        Bits::Bf16 => 2.0,
        Bits::Fp8 => 1.0,
        Bits::Int8 => 1.0,
        Bits::Int4 => 0.5,
        Bits::Fp4 => 0.5,
        Bits::Int2 => 0.25,
    }
}

pub const TERA: f64 = 1e12; // FLOP/s 的 SI 前缀
pub const GIB: f64 = 1_073_741_824.0; // 2^30,GenZ 带宽前缀

pub fn bw_gib_to_bytes(g: f64) -> f64 {
    g * GIB
}

/// GenZ: GB→MB→B 均为二进制
pub fn mem_gb_to_bytes(gb: f64) -> f64 {
    gb * 1024.0 * 1_048_576.0
}

/// MAC/s
pub fn tflops_to_ops_per_sec(t: f64) -> f64 {
    t * TERA / 2.0
}

#[cfg(test)]
mod tests {
    use crate::units::*;

    #[test]
    fn bit_multipliers_match_genz() {
        assert_eq!(compute_multiplier(Bits::Fp32), 2.0);
        assert_eq!(compute_multiplier(Bits::Bf16), 1.0);
        assert_eq!(compute_multiplier(Bits::Fp8), 0.5);
        assert_eq!(compute_multiplier(Bits::Int8), 0.5);
        assert_eq!(compute_multiplier(Bits::Int4), 0.25);
        assert_eq!(mem_multiplier(Bits::Bf16), 2.0);
        assert_eq!(mem_multiplier(Bits::Fp8), 1.0);
        assert_eq!(mem_multiplier(Bits::Int4), 0.5);
        assert_eq!(mem_multiplier(Bits::Fp32), 4.0);
    }

    #[test]
    fn bw_uses_binary_prefix() {
        // GenZ: 3400 "GB/s" 实为 GiB/s
        assert_eq!(bw_gib_to_bytes(3400.0), 3400.0 * 1_073_741_824.0);
        assert_eq!(mem_gb_to_bytes(80.0), 80.0 * 1024.0 * 1_048_576.0);
    }
}
