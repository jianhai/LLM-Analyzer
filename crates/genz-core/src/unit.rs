//! GenZ units. Memory and bandwidth use binary prefixes; other quantities use SI.
use crate::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Unit {
    pub unit_mem: String,
    pub unit_compute: String,
    pub unit_time: String,
    pub unit_bw: String,
    pub unit_freq: String,
    pub unit_energy: String,
    pub unit_flop: String,
}
impl Default for Unit {
    fn default() -> Self {
        Self {
            unit_mem: "MB".into(),
            unit_compute: "Tflops".into(),
            unit_time: "msec".into(),
            unit_bw: "GBsec".into(),
            unit_freq: "MHz".into(),
            unit_energy: "pJ".into(),
            unit_flop: "MFLOP".into(),
        }
    }
}
impl Unit {
    pub fn factor(&self, kind: &str) -> Result<f64> {
        let (label, binary) = match kind {
            "C" => (&self.unit_compute, false),
            "M" => (&self.unit_mem, true),
            "T" => (&self.unit_time, false),
            "BW" => (&self.unit_bw, true),
            "F" => (&self.unit_freq, false),
            "E" => (&self.unit_energy, false),
            "O" => (&self.unit_flop, false),
            _ => return Err(format!("Unknown unit kind {kind}")),
        };
        let exp = match label.chars().next() {
            Some('K') => 1,
            Some('M') => 2,
            Some('G') => 3,
            Some('T') => 4,
            Some('m') => -1,
            Some('u') => -2,
            Some('n') => -3,
            Some('p') => -4,
            _ => return Err(format!("Unknown unit prefix {label}")),
        };
        Ok((if binary { 1024f64 } else { 1000f64 }).powi(exp))
    }
    pub fn unit_to_raw(&self, value: f64, kind: &str) -> Result<f64> {
        Ok(value * self.factor(kind)?)
    }
    pub fn raw_to_unit(&self, value: f64, kind: &str) -> Result<f64> {
        Ok(value / self.factor(kind)?)
    }
    pub fn convert(&self, table: &mut [Value], to_default: bool) -> Result<()> {
        let base = Self::default();
        let rules = [
            ("M", &self.unit_mem, &base.unit_mem),
            ("C", &self.unit_compute, &base.unit_compute),
            ("T", &self.unit_time, &base.unit_time),
            ("O", &self.unit_flop, &base.unit_flop),
        ];
        let Some(first) = table.first() else {
            return Ok(());
        };
        let mut mapping = vec![];
        for key in first.as_object().ok_or("Expected table record")?.keys() {
            let mut col = (key.clone(), 1.);
            for (kind, custom, standard) in rules {
                let (from, to) = if to_default {
                    (custom, standard)
                } else {
                    (standard, custom)
                };
                if from != to
                    && let Some(prefix) = key.strip_suffix(&format!("({from})"))
                {
                    let factor = base.factor(kind)? / self.factor(kind)?;
                    col = (
                        format!("{prefix}({to})"),
                        if to_default { 1. / factor } else { factor },
                    );
                    break;
                }
            }
            mapping.push((key.clone(), col.0, col.1))
        }
        for row in table {
            let old = row.as_object_mut().ok_or("Expected table record")?;
            let mut fields = Map::with_capacity(old.len());
            for (src, dst, factor) in &mapping {
                let mut v = old
                    .remove(src)
                    .ok_or_else(|| format!("Missing column {src}"))?;
                if *factor != 1. {
                    v = json!(v.as_f64().ok_or("Expected numeric cell")? * factor)
                }
                fields.insert(dst.clone(), v);
            }
            *old = fields;
        }
        Ok(())
    }
}
