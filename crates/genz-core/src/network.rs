//! Placement of logical parallelism across physical network dimensions.
use crate::Result;
use serde_json::{Value, json};

pub fn hierarchy(s: &str) -> Result<Vec<(String, u64)>> {
    let mut out = vec![];
    for part in s.split('_') {
        let (name, size) = part
            .strip_suffix('}')
            .and_then(|s| s.split_once('{'))
            .ok_or("Invalid parallelism hierarchy")?;
        let n = size.parse::<u64>().map_err(|e| e.to_string())?;
        if n == 0 || name.is_empty() || out.iter().any(|(x, _)| x == name) {
            return Err("Invalid hierarchy dimension".into());
        }
        out.push((name.into(), n))
    }
    Ok(out)
}
pub fn merge(s: &str, dim: &str, into: &str) -> Result<String> {
    let mut dims = hierarchy(s)?;
    let idx = dims
        .iter()
        .position(|(x, _)| x == dim)
        .ok_or("Missing merge dimension")?;
    let (_, n) = dims.remove(idx);
    let dest = dims
        .iter_mut()
        .find(|(x, _)| x == into)
        .ok_or("Missing destination dimension")?;
    dest.1 = dest.1.checked_mul(n).ok_or("hierarchy overflow")?;
    Ok(dims
        .iter()
        .map(|(x, n)| format!("{x}{{{n}}}"))
        .collect::<Vec<_>>()
        .join("_"))
}
pub type Division = (Vec<Vec<f64>>, Vec<Vec<usize>>);
pub fn divide(physical: &[u64], logical: &[u64]) -> Result<Division> {
    if physical.contains(&0) || logical.contains(&0) {
        return Err("node counts must be positive".into());
    }
    let mut remain: Vec<f64> = physical.iter().map(|n| *n as f64).collect();
    let mut i = 0;
    let mut sizes = vec![];
    let mut indexes = vec![];
    for &count in logical {
        let mut used = 1.;
        let (mut part, mut indices) = (vec![], vec![]);
        while used < count as f64 {
            let available = remain
                .get_mut(i)
                .ok_or("insufficient physical dimensions")?;
            let need = count as f64 / used;
            indices.push(i);
            if *available <= need {
                part.push(*available);
                used *= *available;
                i += 1
            } else {
                part.push(need);
                *available /= need;
                break;
            }
        }
        sizes.push(part);
        indexes.push(indices);
    }
    Ok((sizes, indexes))
}
pub fn select(net: &Value, s: &str, dim: &str) -> Result<Value> {
    let dims = hierarchy(s)?;
    let idx = dims
        .iter()
        .position(|(x, _)| x == dim)
        .ok_or("Missing parallelism dimension")?;
    let logical: Vec<_> = dims.iter().map(|x| x.1).collect();
    let physical: Vec<u64> =
        serde_json::from_value(net["npus_count"].clone()).map_err(|e| e.to_string())?;
    if physical.iter().map(|x| *x as u128).product::<u128>()
        != logical.iter().map(|x| *x as u128).product::<u128>()
    {
        return Err("Network and hierarchy node counts differ".into());
    }
    let (sizes, index) = divide(&physical, &logical)?;
    let mut result = json!({});
    for (k, values) in net.as_object().ok_or("Expected network config object")? {
        if k == "dimensions-count" {
            continue;
        }
        result[k] = if k == "npus_count" {
            json!(sizes[idx].iter().map(|x| *x as u64).collect::<Vec<_>>())
        } else {
            let values = values.as_array().ok_or("Expected dimension array")?;
            json!(
                index[idx]
                    .iter()
                    .map(|i| values
                        .get(*i)
                        .cloned()
                        .ok_or_else(|| format!("Missing {k} dimension {i}")))
                    .collect::<Result<Vec<_>>>()?
            )
        }
    }
    result["dimensions-count"] = json!(index[idx].len());
    Ok(result)
}
