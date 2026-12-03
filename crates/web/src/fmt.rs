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
