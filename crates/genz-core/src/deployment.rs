//! A closed batch of equal-length requests sharing one model replica.
mod mtp;
mod profile;
mod shared;
use crate::timing::Timing;
use crate::{
    Result,
    config::{Model, Npu, tensor_precision},
};
pub use mtp::Mtp;
use profile::StageResult;
use serde::Deserialize;
use serde_json::{Value, json};
use shared::{Estimator, Layout};

#[derive(Deserialize)]
pub struct Pool<S = Npu> {
    pub system: S,
    pub tp: u64,
    pub moe_tp: Option<u64>,
    pub attention_dp: Option<u64>,
    pub ep: u64,
    pub pp: u64,
    pub cp: u64,
}

impl Pool {
    fn validate(&self, model: &Model, input: u64) -> Result<Layout> {
        self.system.validate()?;
        if [self.tp, self.ep, self.pp, self.cp].contains(&0) {
            return Err("TP、EP、PP、CP 均须为正整数".into());
        }
        if !model.num_experts.is_multiple_of(self.ep) {
            return Err(format!("EP 须能整除专家数 {}", model.num_experts));
        }
        if self.pp > model.num_decoder_layers {
            return Err(format!("PP 超过模型层数 {}", model.num_decoder_layers));
        }
        if self.cp > input {
            return Err("CP 超过输入 token 数".into());
        }
        if model.mamba_d_state.is_some() && self.cp > 1 {
            return Err("状态空间层暂不支持 CP".into());
        }
        let layout = self.layout(model)?;
        if layout.moe_tp > model.moe_intermediate_size || !model.hidden_size.is_multiple_of(self.tp)
        {
            return Err("并行度与模型维度不兼容".into());
        }
        if model.mamba_d_state.is_none() && !model.num_attention_heads.is_multiple_of(self.tp) {
            return Err(format!(
                "Attention TP {} 须能整除注意力头数 {}",
                self.tp, model.num_attention_heads
            ));
        }
        Ok(layout)
    }
}

#[derive(Deserialize)]
pub struct Workload {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub concurrency: Vec<u64>,
    pub link_gib_s: Option<f64>,
    pub mtp: Option<Mtp>,
}

/// A closed batch and its resolved resources. The same model and device
/// descriptors serve every concurrency point.
pub struct Sweep {
    pub model: Model,
    pub max_model_len: u64,
    pub workload: Workload,
    pub bits: String,
    pub prefill: Pool,
    pub decode: Option<Pool>,
}

impl Sweep {
    fn validate(&self) -> Result<(Layout, Option<Layout>)> {
        let model = &self.model;
        if let Some(mtp) = &self.workload.mtp {
            mtp.validate()?;
            if model.mamba_d_state.is_some() {
                return Err("当前 MTP 验证图仅支持注意力模型".into());
            }
        }
        if model.moe_layer_freq == Some(0)
            || model.first_k_dense_replace.unwrap_or(0) > model.num_decoder_layers
        {
            return Err("无效的 MoE 层频率或稠密前缀".into());
        }
        if model.unique_layers != 1 {
            return Err("GenZ 的完整 Prefill / Decode 模型暂不支持该模型的多种周期层组合".into());
        }
        let limit = self.max_model_len;
        if self.workload.input_tokens == 0
            || self.workload.output_tokens == 0
            || self
                .workload
                .input_tokens
                .saturating_add(self.workload.output_tokens)
                > limit
        {
            return Err(format!(
                "输入和输出长度须为正整数，合计不超过 {limit} tokens"
            ));
        }
        if self.workload.concurrency.is_empty()
            || self.workload.concurrency.len() > 64
            || self
                .workload
                .concurrency
                .iter()
                .any(|n| !(1..=65536).contains(n))
        {
            return Err("请输入 1 至 64 个并发点，每个并发度应在 1 至 65536 之间".into());
        }
        let prefill_layout = self
            .prefill
            .validate(model, self.workload.input_tokens)
            .map_err(|e| format!("Prefill · {e}"))?;
        let decode_layout = if let Some(decode) = &self.decode {
            if model.mamba_d_state.is_some() {
                return Err("PD 分离目前仅支持使用注意力 KV 缓存的模型".into());
            }
            if !self
                .workload
                .link_gib_s
                .is_some_and(|bw| bw.is_finite() && bw > 0.)
            {
                return Err("PD 分离需要正数的 KV 传输带宽（GiB/s）".into());
            }
            Some(
                decode
                    .validate(model, self.workload.input_tokens)
                    .map_err(|e| format!("Decode · {e}"))?,
            )
        } else {
            None
        };
        Ok((prefill_layout, decode_layout))
    }

    fn estimator<'a>(
        &'a self,
        pool: &'a Pool,
        layout: &'a Layout,
        batch: u64,
        timing: &'a dyn Timing,
    ) -> Estimator<'a> {
        Estimator {
            model: &self.model,
            pool,
            layout,
            system: &pool.system,
            timing,
            batch,
            prompt: self.workload.input_tokens,
            mtp_resident: self.workload.mtp.is_some(),
        }
    }

    fn point(
        &self,
        timing: &dyn Timing,
        batch: u64,
        rounds: &[f64],
        prefill_layout: &Layout,
        decode_layout: Option<&Layout>,
    ) -> Result<Value> {
        let model = &self.model;
        let mtp = self.workload.mtp.is_some() && self.workload.output_tokens > 2;
        let prefill_estimator = self.estimator(&self.prefill, prefill_layout, batch, timing);
        let prefill = prefill_estimator.stage(None, 1, mtp)?;
        let ttft = prefill.latency_ms();
        let prefill_error = prefill.capacity_error(prefill_estimator.system, "prefill");
        let mut profiles = json!({"prefill":prefill.report(prefill_estimator.system, 1, prefill_error.is_none())?});
        if let Some(error) = prefill_error {
            return Ok(json!({"concurrency":batch,"stages":profiles,"error":error}));
        }
        let steps = self.workload.output_tokens - 1;
        let mut handoff = 0.;
        let mut transfer_gib = 0.;
        let mut tpot = None;
        if steps > 0 {
            let decode = match self.decode.as_ref().zip(decode_layout) {
                Some((pool, layout)) => self.estimator(pool, layout, batch, timing),
                None => prefill_estimator,
            };
            let mut total = StageResult::default();
            for (width, &count) in rounds.iter().enumerate().skip(1) {
                if count == 0. {
                    continue;
                }
                let q = width as u64;
                let last = decode.stage(Some(steps), q, mtp)?;
                if let Some(error) = last.capacity_error(decode.system, "decode") {
                    profiles["decode"] = last.report(decode.system, steps, false)?;
                    return Ok(json!({"concurrency":batch,"stages":profiles,"error":error}));
                }
                // Shortened rounds occur only at the output tail.
                if q == steps || width + 1 < rounds.len() {
                    total.add_sample(&last, count);
                } else {
                    let first = decode.stage(Some(q), q, mtp)?;
                    total.add_sample(&first, count / 2.);
                    total.add_sample(&last, count / 2.);
                }
            }
            if self.decode.is_some() {
                let kv_per_token = 2.
                    * (model.num_decoder_layers + u64::from(mtp)) as f64
                    * model.num_key_value_heads as f64
                    * model.head_dim as f64
                    * tensor_precision(&self.bits)?.kv_bytes;
                let mut bytes = batch as f64 * self.workload.input_tokens as f64 * kv_per_token;
                if mtp {
                    bytes += batch as f64
                        * model.hidden_size as f64
                        * tensor_precision(&self.bits)?.activation_bytes;
                }
                transfer_gib = bytes / crate::analysis::GIB;
                handoff = 1000. * transfer_gib / self.workload.link_gib_s.unwrap();
                total.work.record_transfer("P→D KV transfer", handoff);
            }
            tpot = Some(total.latency_ms() / steps as f64);
            profiles["decode"] = total.report(decode.system, steps, true)?;
        }
        let elapsed = ttft + steps as f64 * tpot.unwrap_or(0.);
        let throughput = 1000. * batch as f64 * self.workload.output_tokens as f64 / elapsed;
        if !elapsed.is_finite() || !throughput.is_finite() || elapsed <= 0. {
            return Err("配置超出数值计算范围".into());
        }
        let mut row = json!({"concurrency":batch, "stages":profiles, "ttft_ms":ttft, "tpot_ms":tpot,
            "prefill_weights_gib":prefill.weights_mib / 1024., "prefill_kv_gib":prefill.kv_mib / 1024.,
            "post_first_token_tok_s":tpot.map(|ms| 1000. * batch as f64 / ms),
            "throughput_tok_s":throughput, "kv_transfer_ms":handoff, "elapsed_ms":elapsed});
        if self.decode.is_some() {
            row["kv_transfer_gib"] = json!(transfer_gib);
            row["pd_average_gib_s"] =
                json!(tpot.map(|ms| 1000. * transfer_gib / (ms * steps as f64)));
        }
        if self.workload.mtp.is_some() {
            let n: f64 = rounds.iter().sum();
            row["mtp_expected_rounds"] = json!(n);
            row["mtp_tokens_per_round"] = json!((n > 0.).then(|| steps as f64 / n));
        }
        Ok(row)
    }
}

impl Sweep {
    pub fn estimate(mut self, timing: &dyn Timing) -> Result<Value> {
        for pool in std::iter::once(&mut self.prefill).chain(&mut self.decode) {
            pool.system.bits.clone_from(&self.bits);
            pool.system.w4a8c8_compute_dtype = self.model.w4a8c8_compute_dtype;
        }
        tensor_precision(&self.bits)?;
        let (prefill_layout, decode_layout) = self.validate()?;
        self.workload.concurrency.sort_unstable();
        self.workload.concurrency.dedup();
        let steps = self.workload.output_tokens - 1;
        let rounds = self
            .workload
            .mtp
            .as_ref()
            .map_or_else(|| vec![0., steps as f64], |m| m.rounds(steps));
        Ok(Value::Array(
            self.workload
                .concurrency
                .iter()
                .map(|&batch| {
                    let mut row = self
                        .point(
                            timing,
                            batch,
                            &rounds,
                            &prefill_layout,
                            decode_layout.as_ref(),
                        )
                        .unwrap_or_else(|e| json!({"concurrency":batch, "error":e}));
                    row["prefill_layout"] = json!(prefill_layout);
                    if let Some(layout) = &decode_layout {
                        row["decode_layout"] = json!(layout);
                    }
                    row
                })
                .collect(),
        ))
    }
}
