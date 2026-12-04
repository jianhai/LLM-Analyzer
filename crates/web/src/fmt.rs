/// 格式化辅助:时间 / 容量 / 吞吐。
/// 毫秒自适应:<1ms 显示 µs;否则 ms。3 位有效数字。非有限值 → "—"。
pub fn ms(v: f64) -> String {
    if !v.is_finite() {
        return "—".to_string();
    }
    if v > 0.0 && v < 1.0 {
        sig3(v * 1000.0, "µs")
    } else {
        sig3(v, "ms")
    }
}

/// 字节 → GiB,2 位小数。非有限值 → "—"。
pub fn gb(bytes: f64) -> String {
    if !bytes.is_finite() {
        return "—".to_string();
    }
    format!("{:.2} GiB", bytes / (1024.0 * 1024.0 * 1024.0))
}

/// 数量(参数量等)自适应:M / G / T,2 位小数。非有限值 → "—"。
pub fn params(v: f64) -> String {
    if !v.is_finite() {
        return "—".to_string();
    }
    if v >= 1e12 {
        format!("{:.2} T", v / 1e12)
    } else if v >= 1e9 {
        format!("{:.2} G", v / 1e9)
    } else if v >= 1e6 {
        format!("{:.2} M", v / 1e6)
    } else {
        format!("{v:.0}")
    }
}

/// 字节自适应:GiB / MiB / KiB,2 位小数。非有限值 → "—"。
pub fn bytes(v: f64) -> String {
    if !v.is_finite() {
        return "—".to_string();
    }
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * KIB;
    const GIB: f64 = 1024.0 * MIB;
    if v >= GIB {
        format!("{:.2} GiB", v / GIB)
    } else if v >= MIB {
        format!("{:.2} MiB", v / MIB)
    } else {
        format!("{:.2} KiB", v / KIB)
    }
}

/// MACs 自适应(明细表用):≥1e12 → T,否则 G,2 位小数。
pub fn macs(v: f64) -> String {
    if !v.is_finite() {
        return "—".to_string();
    }
    if v >= 1e12 {
        format!("{:.2} T", v / 1e12)
    } else {
        format!("{:.2} G", v / 1e9)
    }
}

/// 字节自适应(明细表用):≥1 GiB → GiB(2 位),否则 MiB(1 位)。
pub fn bytes_short(bytes: u64) -> String {
    const GIB: f64 = 1_073_741_824.0;
    const MIB: f64 = 1_048_576.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else {
        format!("{:.1} MiB", b / MIB)
    }
}

/// tok/s,千分位分隔。非有限值 → "—"。
pub fn tps(v: f64) -> String {
    if !v.is_finite() {
        return "—".to_string();
    }
    let int = format!("{v:.0}");
    let neg = int.starts_with('-');
    let digits = if neg { &int[1..] } else { int.as_str() };
    let mut grouped = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            grouped.push(',');
        }
        grouped.push(c);
    }
    if neg {
        grouped.insert(0, '-');
    }
    grouped
}

/// 3 位有效数字 + 单位。
fn sig3(v: f64, unit: &str) -> String {
    if v == 0.0 {
        return format!("0 {unit}");
    }
    let mag = v.abs().log10().floor() as i32;
    // 先四舍五入到 3 位有效数字
    let scale = 10f64.powi(mag - 2);
    let v = (v / scale).round() * scale;
    let mag = v.abs().log10().floor() as i32;
    let digits = (2 - mag).clamp(0, 20) as usize;
    let scaled = format!("{v:.digits$}");
    // 去掉多余尾零(仅当存在小数点时)
    let trimmed = if scaled.contains('.') {
        scaled.trim_end_matches('0').trim_end_matches('.')
    } else {
        &scaled
    };
    format!(
        "{} {}",
        if trimmed.is_empty() { "0" } else { trimmed },
        unit
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ms_formats() {
        assert_eq!(ms(0.5), "500 µs");
        assert_eq!(ms(12.34), "12.3 ms");
        assert_eq!(ms(1234.0), "1230 ms");
    }

    #[test]
    fn ms_non_finite_is_dash() {
        assert_eq!(ms(f64::NAN), "—");
        assert_eq!(ms(f64::INFINITY), "—");
    }

    #[test]
    fn gb_formats() {
        assert_eq!(gb(1024.0 * 1024.0 * 1024.0), "1.00 GiB");
        assert_eq!(gb(15_000_000_000.0), "13.97 GiB");
    }

    #[test]
    fn gb_non_finite_is_dash() {
        assert_eq!(gb(f64::NAN), "—");
        assert_eq!(gb(f64::NEG_INFINITY), "—");
    }

    #[test]
    fn bytes_formats() {
        assert_eq!(bytes(131_072.0), "128.00 KiB");
        assert_eq!(bytes(2.5 * 1024.0 * 1024.0), "2.50 MiB");
        assert_eq!(bytes(3.0 * 1024.0 * 1024.0 * 1024.0), "3.00 GiB");
        assert_eq!(bytes(f64::NAN), "—");
    }

    #[test]
    fn params_formats() {
        assert_eq!(params(8_029_995_008.0), "8.03 G");
        assert_eq!(params(70.55e9), "70.55 G");
        assert_eq!(params(1.5e12), "1.50 T");
        assert_eq!(params(123_456.0), "123456");
    }

    #[test]
    fn params_non_finite_is_dash() {
        assert_eq!(params(f64::NAN), "—");
    }

    #[test]
    fn macs_formats() {
        assert_eq!(macs(2.5e12), "2.50 T");
        assert_eq!(macs(123.4e9), "123.40 G");
        assert_eq!(macs(f64::NAN), "—");
    }

    #[test]
    fn bytes_short_formats() {
        assert_eq!(bytes_short(3 * 1_073_741_824), "3.00 GiB");
        assert_eq!(bytes_short(2_621_440), "2.5 MiB");
        assert_eq!(bytes_short(0), "0.0 MiB");
    }

    #[test]
    fn tps_formats() {
        assert_eq!(tps(1234.0), "1,234");
        assert_eq!(tps(42.0), "42");
        assert_eq!(tps(1234567.0), "1,234,567");
    }

    #[test]
    fn tps_non_finite_is_dash() {
        assert_eq!(tps(f64::NAN), "—");
        assert_eq!(tps(f64::INFINITY), "—");
    }
}
