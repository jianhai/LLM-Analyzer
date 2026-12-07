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

/// 每元素字节数(有理数 分子/分母)。
///
/// 与 GenZ `GenZ/npu.py` 的 `mem_multiplier` 逐值一致:
/// fp32=4/1, bf16=2/1, fp8=1/1, int8=1/1, int4=1/2, fp4=1/2, int2=1/4。
///
/// 用有理数而不是 f64 的原因:sub-byte 精度(int4/fp4/int2)的每元素字节数小于 1,
/// 若直接 `mem_multiplier(bits) as u64` 会截断成 0 —— 整张算子表的访存量归零,
/// 显存报告与「访存受限」判定全部失真。有理数表是内存口径的唯一真源,
/// [`mem_multiplier`] 由它派生。
pub(crate) fn mem_bytes_ratio(b: Bits) -> (u64, u64) {
    match b {
        Bits::Fp32 => (4, 1),
        Bits::Bf16 => (2, 1),
        Bits::Fp8 => (1, 1),
        Bits::Int8 => (1, 1),
        Bits::Int4 => (1, 2),
        Bits::Fp4 => (1, 2),
        Bits::Int2 => (1, 4),
    }
}

/// 元素数 → 字节数(四舍五入到整字节)。
///
/// 整数乘数精度(fp32/bf16/fp8/int8)的结果与整数乘法逐位相同,parity 金标准不受影响;
/// sub-byte 精度与 GenZ 的浮点字节数**绝对**误差 < 1 B(每张量四舍五入一次):
/// 相对误差在真实规模的模型上 < 1e-6,极小的自定义模型(编辑器允许的最小维度)上可达 ~0.8%,
/// 仍在 parity 的 1% 容差内。
/// 元素数过大导致字节数超出 u64 时饱和到 u64::MAX(而不是回绕)。
pub(crate) fn mem_bytes(elems: u64, b: Bits) -> u64 {
    let (num, den) = mem_bytes_ratio(b);
    let scaled = (elems as u128) * (num as u128);
    let den = den as u128;
    u64::try_from((scaled + den / 2) / den).unwrap_or(u64::MAX)
}

/// 字节/元素(浮点,与 GenZ mem_multiplier 一致;由有理数表派生,避免两处真源)
pub fn mem_multiplier(b: Bits) -> f64 {
    let (num, den) = mem_bytes_ratio(b);
    num as f64 / den as f64
}

pub const TERA: f64 = 1e12; // FLOP/s 的 SI 前缀
pub const GIB: f64 = 1_073_741_824.0; // 2^30,GenZ 带宽前缀

pub(crate) fn bw_gib_to_bytes(g: f64) -> f64 {
    g * GIB
}

/// GenZ: GB→MB→B 均为二进制
pub(crate) fn mem_gb_to_bytes(gb: f64) -> f64 {
    gb * 1024.0 * 1_048_576.0
}

/// MAC/s
pub(crate) fn tflops_to_ops_per_sec(t: f64) -> f64 {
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
        assert_eq!(mem_multiplier(Bits::Fp4), 0.5);
        assert_eq!(mem_multiplier(Bits::Int2), 0.25);
    }

    /// sub-byte 精度的每元素字节数 < 1,截断成 u64 会归零(见 mem_bytes_ratio 文档)。
    #[test]
    fn sub_byte_ratios_are_not_truncated() {
        assert_eq!(mem_bytes_ratio(Bits::Int4), (1, 2));
        assert_eq!(mem_bytes_ratio(Bits::Fp4), (1, 2));
        assert_eq!(mem_bytes_ratio(Bits::Int2), (1, 4));
        // 曾经的真 bug:0.5 as u64 == 0
        assert_eq!(mem_multiplier(Bits::Int4) as u64, 0);
        assert_ne!(mem_bytes(1024, Bits::Int4), 0);
    }

    #[test]
    fn mem_bytes_matches_genz_multiplier() {
        // 整数乘数:与整数乘法逐位相同(parity 金标准不受影响)
        for (b, per) in [
            (Bits::Fp32, 4u64),
            (Bits::Bf16, 2),
            (Bits::Fp8, 1),
            (Bits::Int8, 1),
        ] {
            for elems in [0u64, 1, 2, 7, 4096, 8_029_995_008] {
                assert_eq!(mem_bytes(elems, b), elems * per, "{b:?} elems={elems}");
            }
        }
        // sub-byte:四舍五入到整字节
        assert_eq!(mem_bytes(1024, Bits::Int4), 512);
        assert_eq!(mem_bytes(1024, Bits::Int2), 256);
        // 0.5 B → 1 B(0.25 B → 0 B)
        assert_eq!(mem_bytes(1, Bits::Int4), 1);
        assert_eq!(mem_bytes(1, Bits::Int2), 0);
        // 3 个 int4 元素 = 1.5 B → 2 B
        assert_eq!(mem_bytes(3, Bits::Int4), 2);
        // 整数乘数下与 mem_multiplier 完全一致
        let elems = 8_029_995_008u64;
        for b in [Bits::Fp32, Bits::Bf16, Bits::Fp8, Bits::Int8] {
            assert_eq!(mem_bytes(elems, b) as f64, elems as f64 * mem_multiplier(b));
        }
    }

    #[test]
    fn mem_bytes_saturates_instead_of_wrapping() {
        assert_eq!(mem_bytes(u64::MAX, Bits::Fp32), u64::MAX);
        assert_eq!(mem_bytes(u64::MAX, Bits::Bf16), u64::MAX);
    }

    #[test]
    fn bw_uses_binary_prefix() {
        // GenZ: 3400 "GB/s" 实为 GiB/s
        assert_eq!(bw_gib_to_bytes(3400.0), 3400.0 * 1_073_741_824.0);
        assert_eq!(mem_gb_to_bytes(80.0), 80.0 * 1024.0 * 1_048_576.0);
    }
}
