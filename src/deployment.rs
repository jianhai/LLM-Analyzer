//! A closed batch of equal-length requests sharing one model replica.
use crate::{
    Result,
    analysis::{collective_seconds, number},
    config::{Model, Npu, Request, model_config, precision},
    inference::model_at_batch,
};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
struct Pool {
    system: String,
    tp: u64,
    ep: u64,
    pp: u64,
    cp: u64,
}

impl Pool {
    fn validate(&self, model: &Model, input: u64) -> Result<()> {
        Npu::resolve(&json!(self.system))?;
        if [self.tp, self.ep, self.pp, self.cp].contains(&0) {
            return Err("TP、EP、PP、CP 均须为正整数".into());
        }
        if !model.num_experts.is_multiple_of(self.ep) {
            return Err(format!("EP 须能整除专家数 {}", model.num_experts));
        }
        if self.pp > model.num_decoder_layers {
            return Err(format!("PP 超过模型层数 {}", model.num_decoder_layers));
        }
        if model.num_decoder_layers.div_ceil(self.pp) * (self.pp - 1) >= model.num_decoder_layers {
            return Err("当前 PP 无法让 GenZ 划分的每个流水段都分到模型层".into());
        }
        if self.cp > input {
            return Err("CP 超过输入 token 数".into());
        }
        if model.mamba_d_state.is_some() && self.cp > 1 {
            return Err("状态空间层暂不支持 CP".into());
        }
        let ranks = self.tp.checked_mul(self.ep).ok_or("并行度溢出")?;
        if ranks > model.hidden_size
            || model.mamba_d_state.is_none() && !model.num_attention_heads.is_multiple_of(ranks)
        {
            return Err(format!(
                "TP × EP 与模型的注意力头数 {} 不兼容",
                model.num_attention_heads
            ));
        }
        Ok(())
    }
}

#[derive(Deserialize)]
struct Sweep {
    model: String,
    bits: String,
    input_tokens: u64,
    output_tokens: u64,
    concurrency: Vec<u64>,
    prefill: Pool,
    // An independent Decode pool implies PD separation.
    decode: Option<Pool>,
    link_gib_s: Option<f64>,
}

impl Sweep {
    fn validate(&self, model: &Model) -> Result<()> {
        if model.unique_layers != 1 {
            return Err("GenZ 的完整 Prefill / Decode 模型暂不支持该模型的多种周期层组合".into());
        }
        let limit = model_config(&json!(self.model))?["max_model_len"]
            .as_u64()
            .ok_or("模型目录缺少上下文长度")?;
        if self.input_tokens == 0
            || self.output_tokens == 0
            || self.input_tokens.saturating_add(self.output_tokens) > limit
        {
            return Err(format!(
                "输入和输出长度须为正整数，合计不超过 {limit} tokens"
            ));
        }
        if self.concurrency.is_empty()
            || self.concurrency.len() > 64
            || self.concurrency.iter().any(|n| !(1..=65536).contains(n))
        {
            return Err("请输入 1 至 64 个并发点，每个并发度应在 1 至 65536 之间".into());
        }
        self.prefill
            .validate(model, self.input_tokens)
            .map_err(|e| format!("Prefill · {e}"))?;
        if let Some(decode) = &self.decode {
            decode
                .validate(model, self.input_tokens)
                .map_err(|e| format!("Decode · {e}"))?;
            if model.mamba_d_state.is_some() {
                return Err("PD 分离目前仅支持使用注意力 KV 缓存的模型".into());
            }
            if !self.link_gib_s.is_some_and(|bw| bw.is_finite() && bw > 0.) {
                return Err("PD 分离需要正数的 KV 传输带宽（GiB/s）".into());
            }
        }
        Ok(())
    }

    fn stage_ms(&self, model: &Model, pool: &Pool, batch: u64, suffix: Option<u64>) -> Result<f64> {
        let stage = if suffix.is_some() {
            "decode"
        } else {
            "prefill"
        };
        let cp = pool.cp;
        let local_prompt = self.input_tokens.div_ceil(cp);
        // GenZ's attention graph uses global queries and local KV for prefill.
        // Pad to the slowest rank and shard the generated context during decode too.
        let request = Request {
            model: json!(self.model),
            stage: stage.into(),
            system_name: json!(pool.system),
            bits: self.bits.clone(),
            beam_size: 1,
            batch_size: batch,
            tensor_parallel: pool.tp,
            expert_parallel: pool.ep,
            pipeline_parallel: pool.pp,
            sequence_parallel: cp,
            input_tokens: local_prompt * cp,
            output_tokens: (self.input_tokens + suffix.unwrap_or(0)).div_ceil(cp) - local_prompt,
            ..Default::default()
        };
        // One synchronous batch traverses every PP stage. The ordinary CLI
        // uses a smaller microbatch when PP > 1, which would omit requests here.
        let out = model_at_batch(&request, batch).map_err(|e| {
            if e.starts_with("All params would not fit") {
                format!("{stage} 显存不足 · {e}")
            } else {
                format!("{stage} · {e}")
            }
        })?;
        let latency = number(&out, "Latency")?;
        if cp == 1 {
            return Ok(latency);
        }

        let npu = Npu::resolve(&request.system_name)?;
        let heads = model.num_attention_heads / (pool.tp * pool.ep);
        let queries = if suffix.is_some() {
            1
        } else {
            request.input_tokens
        };
        let vectors = batch as f64 * queries as f64 * heads as f64;
        let vector_bytes = vectors * model.head_dim as f64 * precision(&self.bits)?.1;
        // Merge partial attention outputs, including two fp32 softmax statistics per head.
        let partial_bytes = vector_bytes + vectors * 8.;
        let exchange = if suffix.is_some() {
            collective_seconds(1, partial_bytes, cp, &npu)?
        } else {
            // Ring AllGather of Q, then ReduceScatter of attention partials.
            // ReduceScatter has the same ring traffic/startup as AllGather.
            collective_seconds(3, vector_bytes, cp, &npu)?
                + collective_seconds(3, partial_bytes, cp, &npu)?
        };
        Ok(latency + 1000. * model.num_decoder_layers as f64 * exchange)
    }

    fn point(&self, model: &Model, batch: u64) -> Result<Value> {
        let ttft = self.stage_ms(model, &self.prefill, batch, None)?;
        let steps = self.output_tokens - 1;
        let mut handoff = 0.;
        let mut tpot = None;
        if steps > 0 {
            let decode = self.decode.as_ref().unwrap_or(&self.prefill);
            let last = self.stage_ms(model, decode, batch, Some(steps))?;
            let first = if steps == 1 {
                last
            } else {
                self.stage_ms(model, decode, batch, Some(1))?
            };
            if self.decode.is_some() {
                let kv_per_token = 2.
                    * model.num_decoder_layers as f64
                    * model.num_key_value_heads as f64
                    * model.head_dim as f64
                    * precision(&self.bits)?.1;
                let bytes = batch as f64 * self.input_tokens as f64 * kv_per_token;
                handoff = 1000. * bytes / (self.link_gib_s.unwrap() * (1u64 << 30) as f64);
            }
            tpot = Some((first + last) / 2. + handoff / steps as f64);
        }
        let elapsed = ttft + steps as f64 * tpot.unwrap_or(0.);
        let throughput = 1000. * batch as f64 * self.output_tokens as f64 / elapsed;
        if !elapsed.is_finite() || !throughput.is_finite() || elapsed <= 0. {
            return Err("配置超出数值计算范围".into());
        }
        Ok(json!({"concurrency":batch, "ttft_ms":ttft, "tpot_ms":tpot,
            "throughput_tok_s":throughput, "kv_transfer_ms":handoff, "elapsed_ms":elapsed}))
    }
}

pub fn sweep(q: &Value) -> Result<Value> {
    let mut sweep: Sweep = serde_json::from_value(q.clone()).map_err(|e| e.to_string())?;
    let model = Model::resolve(&json!(sweep.model))?;
    precision(&sweep.bits)?;
    sweep.validate(&model)?;
    sweep.concurrency.sort_unstable();
    sweep.concurrency.dedup();
    Ok(Value::Array(
        sweep
            .concurrency
            .iter()
            .map(|&batch| {
                sweep
                    .point(&model, batch)
                    .unwrap_or_else(|e| json!({"concurrency":batch, "error":e}))
            })
            .collect(),
    ))
}
