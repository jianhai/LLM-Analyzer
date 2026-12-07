use crate::Result;
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Mtp {
    pub draft_tokens: usize,
    pub acceptance_rate: f64,
}

impl Mtp {
    pub fn validate(&self) -> Result<()> {
        if !(1..=8).contains(&self.draft_tokens) || !(0.0..=1.0).contains(&self.acceptance_rate) {
            return Err("MTP 每轮候选数须为 1–8，条件接受率须在 0–1 之间".into());
        }
        Ok(())
    }

    /// Expected number of verification rounds at each width, including the
    /// guaranteed target token. Shorten the last proposal to the output budget.
    pub fn rounds(&self, steps: u64) -> Vec<f64> {
        let width = steps.min(self.draft_tokens as u64 + 1) as usize;
        let mut counts = vec![0.; width + 1];
        if width == 0 {
            return counts;
        }
        // State j is the probability that j already-emitted tokens remain before
        // the next round. One additional coordinate counts full-width launches.
        let mut transition = vec![vec![0.; width + 1]; width + 1];
        let p = self.acceptance_rate;
        let mut prefix = 1.;
        for j in 0..width {
            transition[j][0] = if j + 1 == width {
                prefix
            } else {
                prefix * (1. - p)
            };
            prefix *= p;
            if j > 0 {
                transition[j - 1][j] = 1.;
            }
        }
        transition[width][0] = 1.;
        transition[width][width] = 1.;
        let mut state = vec![0.; width + 1];
        state[0] = 1.;
        let advance = |matrix: &[Vec<f64>], state: &[f64]| -> Vec<f64> {
            matrix
                .iter()
                .map(|row| row.iter().zip(state).map(|(a, b)| a * b).sum())
                .collect()
        };
        let mut power = transition.clone();
        let mut n = steps - width as u64 + 1;
        while n > 0 {
            if n % 2 == 1 {
                state = advance(&power, &state);
            }
            n /= 2;
            if n > 0 {
                power = power
                    .iter()
                    .map(|row| {
                        (0..row.len())
                            .map(|col| row.iter().enumerate().map(|(k, a)| a * power[k][col]).sum())
                            .collect()
                    })
                    .collect();
            }
        }
        counts[width] = state[width];
        for remaining in (1..width).rev() {
            counts[remaining] = state[0];
            // Outcomes reaching the end never contribute to another launch.
            state = advance(&transition, &state);
        }
        counts
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn counts_full_partial_and_rejected_proposals() {
        let counts = |n, p| {
            Mtp {
                draft_tokens: 2,
                acceptance_rate: p,
            }
            .rounds(n)
        };
        assert_eq!(counts(0, 0.5), vec![0.]);
        assert_eq!(counts(7, 1.), vec![0., 1., 0., 2.]);
        assert_eq!(counts(7, 0.), vec![0., 1., 1., 5.]);
        assert_eq!(counts(2, 0.75), vec![0., 0.25, 1.]);
        for steps in [3, 12, 128, 1000000] {
            let c = counts(steps, 0.75);
            let emitted = c[1] + 1.75 * c[2] + (1.75 + 0.75 * 0.75) * c[3];
            assert!((emitted - steps as f64).abs() < 1e-7 * steps as f64);
        }
    }
}
