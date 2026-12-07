//! Critical-rank estimate for attention and expert groups on the same devices.
use super::{Pool, StageResult, profile::Execution};
use crate::{
    Result,
    analysis::{self, LATENCY, Options, number},
    config::{GraphOptions, Model, Npu, tensor_precision},
    graph::{self, Layer},
};

#[derive(serde::Serialize)]
pub(super) struct Layout {
    pub cards: u64,
    pub attention_dp: u64,
    pub moe_dp: u64,
    pub moe_tp: u64,
}

impl Pool {
    pub(super) fn layout(&self, m: &Model) -> Result<Layout> {
        let moe_tp = self.moe_tp.unwrap_or(1);
        let checked = |a: u64, b: u64| a.checked_mul(b).ok_or("并行度溢出");
        if [
            self.tp,
            self.cp,
            self.ep,
            self.pp,
            moe_tp,
            self.attention_dp.unwrap_or(1),
        ]
        .contains(&0)
        {
            return Err("并行度须为正整数".into());
        }
        if m.num_experts == 1 && (moe_tp != 1 || self.ep != 1) {
            return Err("稠密模型的 EP 和 MoE TP 须为 1".into());
        }
        let a = checked(self.tp, self.cp)?;
        let e = checked(moe_tp, self.ep)?;
        let (mut x, mut y) = (a, e);
        while y != 0 {
            (x, y) = (y, x % y);
        }
        let dp = self.attention_dp.unwrap_or(e / x);
        let ranks = checked(a, dp)?;
        if !ranks.is_multiple_of(e) {
            return Err("每个流水段的 Attention TP × CP × DP 卡数须能被 MoE TP × EP 整除".into());
        }
        Ok(Layout {
            cards: checked(ranks, self.pp)?,
            attention_dp: dp,
            moe_dp: ranks / e,
            moe_tp,
        })
    }
}

#[derive(Default, Clone)]
struct Cost {
    work: Execution,
    weights: f64,
    kv: f64,
}

impl Cost {
    fn add(&mut self, other: &Cost, count: u64) {
        self.work.add(&other.work, count as f64);
        self.weights += other.weights * count as f64;
        self.kv += other.kv * count as f64;
    }
}

pub(super) struct Estimator<'a> {
    pub model: &'a Model,
    pub pool: &'a Pool,
    pub system: &'a Npu,
    pub timing: &'a dyn crate::timing::Timing,
    pub layout: &'a Layout,
    pub batch: u64,
    pub prompt: u64,
    pub mtp_resident: bool,
}

impl Estimator<'_> {
    fn measure(&self, layers: &[Layer], batch: u64) -> Result<Cost> {
        let rows = analysis::analyze_with_hbm(
            layers,
            self.system,
            Options {
                batch,
                beam: 1,
                on_chip: true,
                ..Default::default()
            },
            self.timing,
        )?;
        let s = analysis::summary(&rows, false)?;
        let mut work = Execution::default();
        analysis::visit(&rows, |row, repeats| {
            work.record(
                row["Layer Name"].as_str().ok_or("Missing layer name")?,
                repeats * number(row, LATENCY)?,
                repeats * number(row, "HBM bytes")?,
                repeats * number(row, analysis::OPS)? * 1e6,
            );
            Ok(())
        })?;
        Ok(Cost {
            work,
            weights: number(&s, "Total Weights (MB)")?,
            kv: number(&s, "KV Cache (MB)")?,
        })
    }

    fn dense_ffn(&self, seq: u64, batch: u64, intermediate: u64, residency: u64) -> Result<Cost> {
        let m = self.model;
        let width = intermediate.div_ceil(self.pool.tp);
        let mut ops = vec![
            Layer::gemm("up+gate", width * m.num_ffi, seq, m.hidden_size, residency),
            Layer::gemm("down", m.hidden_size, seq, width, residency),
        ];
        if self.pool.tp > 1 {
            ops.push(Layer::sync("FFN AR", seq, m.hidden_size, self.pool.tp, 1));
        }
        self.measure(&ops, batch)
    }

    fn experts(
        &self,
        queries: u64,
        local_seq: u64,
        local_batch: u64,
        residency: u64,
    ) -> Result<Cost> {
        let (m, p) = (self.model, self.pool);
        let hidden = m.hidden_size;
        // Router and shared expert follow the attention input partition.
        let mut router = vec![Layer::gemm(
            "Gate",
            m.num_experts,
            local_seq,
            hidden / p.tp,
            0,
        )];
        if p.tp > 1 {
            router.push(Layer::sync("Gate AR", local_seq, m.num_experts, p.tp, 1));
        }
        let mut cost = self.measure(&router, local_batch)?;
        if m.n_shared_experts > 0 {
            let mut shared = self.dense_ffn(
                local_seq,
                local_batch,
                m.shared_expert_intermediate_size * m.n_shared_experts,
                residency,
            )?;
            shared.work.prefix("Shared expert");
            cost.add(&shared, 1);
        }
        let tokens = self
            .batch
            .checked_mul(queries)
            .ok_or("专家 token 数溢出")?
            .div_ceil(self.layout.moe_dp);
        let assignments = tokens.checked_mul(m.expert_top_k).ok_or("专家路由数溢出")?;
        let active = assignments.min(m.num_experts);
        let local_active = active.div_ceil(p.ep);
        let local_experts = m.num_experts / p.ep;
        let width = m.moe_intermediate_size.div_ceil(self.layout.moe_tp);
        let mut ops = Vec::new();
        let routed = assignments.div_ceil(p.ep);
        if p.ep > 1 {
            ops.push(Layer::sync("Dispatch A2A", routed, hidden, p.ep, 2));
        }
        for (slots, per_expert) in [
            (local_active, assignments.div_ceil(active)),
            (local_experts - local_active, 0),
        ] {
            if slots > 0 {
                ops.push(Layer::gemm(
                    "up+gate",
                    slots * width * m.num_ffi,
                    per_expert,
                    hidden,
                    residency,
                ));
                ops.push(Layer::gemm(
                    "down",
                    hidden,
                    per_expert,
                    slots * width,
                    residency,
                ));
            }
        }
        if self.layout.moe_tp > 1 {
            ops.push(Layer::sync("FFN AR", routed, hidden, self.layout.moe_tp, 1));
        }
        if p.ep > 1 {
            ops.push(Layer::sync("Collect A2A", routed, hidden, p.ep, 2));
        }
        let mut experts = self.measure(&ops, 1)?;
        experts.work.prefix("Routed expert");
        cost.add(&experts, 1);
        Ok(cost)
    }

    // suffix is the prefix length generated since prefill, including positions
    // currently being verified. Each of the q query positions shares a KV cache.
    fn blocks(&self, suffix: Option<u64>, q: u64) -> Result<(Cost, Cost, Cost, Cost)> {
        let (m, p) = (self.model, self.pool);
        let batch = self.batch.div_ceil(self.layout.attention_dp);
        let local_prompt = self.prompt.div_ceil(p.cp);
        let local_seq = if suffix.is_some() { q } else { local_prompt };
        let queries = if suffix.is_some() { q } else { self.prompt };
        let padded = local_prompt * p.cp;
        let req = GraphOptions {
            tensor_parallel: p.tp,
            sequence_parallel: p.cp,
            input_tokens: padded,
            output_tokens: (self.prompt + suffix.unwrap_or(0)).div_ceil(p.cp) - local_prompt,
            stage: if suffix.is_some() {
                "decode"
            } else {
                "prefill"
            }
            .into(),
            ..Default::default()
        };
        let attn = if m.mamba_d_state.is_some() {
            graph::component_for_model(m, &req, "mamba")?
        } else {
            graph::attention(m, &req, if suffix.is_some() { q } else { padded })
        };
        let mut attention = self.measure(&attn, batch)?;
        if p.cp > 1 {
            let vectors = batch as f64
                * (if suffix.is_some() { q } else { padded }) as f64
                * (m.num_attention_heads / p.tp) as f64;
            let bytes =
                vectors * m.head_dim as f64 * tensor_precision(&self.system.bits)?.activation_bytes;
            let partial = bytes + vectors * 8.;
            if suffix.is_some() {
                attention.work.record_transfer(
                    "CP AllReduce",
                    1000. * self.timing.transfer(self.system, 1, partial, p.cp)?,
                );
            } else {
                attention.work.record_transfer(
                    "CP AllGather",
                    1000. * self.timing.transfer(self.system, 3, bytes, p.cp)?,
                );
                attention.work.record_transfer(
                    "CP ReduceScatter",
                    1000. * self.timing.transfer(self.system, 3, partial, p.cp)?,
                );
            }
        }
        let res = if suffix.is_some() { 5 } else { 0 };
        let mut dense = attention.clone();
        dense.add(
            &self.dense_ffn(local_seq, batch, m.intermediate_size, res)?,
            1,
        );
        let mut moe = attention;
        if m.num_experts > 1 {
            moe.add(&self.experts(queries, local_seq, batch, res)?, 1);
        }
        let embed_req = GraphOptions {
            sequence_parallel: 1,
            ..req
        };
        let embed = self.measure(
            &graph::embedding(
                m,
                &embed_req,
                if suffix.is_some() { 0 } else { local_seq },
                false,
            ),
            batch,
        )?;
        let head = self.measure(&graph::embedding(m, &embed_req, local_seq, true), batch)?;
        Ok((dense, moe, embed, head))
    }

    pub fn stage(&self, suffix: Option<u64>, q: u64, mtp: bool) -> Result<StageResult> {
        let (m, p) = (self.model, self.pool);
        let (dense, moe, embed, head) = self.blocks(suffix, q)?;
        let batch = self.batch.div_ceil(self.layout.attention_dp);
        let seq = if suffix.is_some() {
            q
        } else {
            self.prompt.div_ceil(p.cp)
        };
        let prefix = m.first_k_dense_replace.unwrap_or(0);
        let freq = m.moe_layer_freq.unwrap_or(1);
        let layers = m.num_decoder_layers;
        let mut extra = Cost::default();
        if self.mtp_resident {
            // One reusable prediction block on the last stage. Its embedding and
            // vocabulary head are shared. The fusion projection is private.
            let (draft_dense, draft_moe, _, draft_head) = if suffix.is_some() && q > 1 {
                self.blocks(suffix, 1)?
            } else {
                (dense.clone(), moe.clone(), embed.clone(), head.clone())
            };
            extra = if m.num_experts > 1 && layers > prefix && (layers - 1).is_multiple_of(freq) {
                draft_moe
            } else {
                draft_dense
            };
            let draft_seq = if suffix.is_some() { 1 } else { seq };
            let mut fusion = vec![Layer::gemm(
                "MTP projection",
                m.hidden_size.div_ceil(p.tp),
                draft_seq,
                2 * m.hidden_size,
                0,
            )];
            if p.tp > 1 {
                fusion.push(Layer::sync("MTP gather", draft_seq, m.hidden_size, p.tp, 3));
            }
            extra.add(&self.measure(&fusion, batch)?, 1);
            // The prediction module reads the embedding of each proposed token.
            // A separate final pipeline stage needs its own copy of the shared table.
            if p.pp > 1 {
                extra.weights += embed.weights;
            }
            let bytes_read = batch as f64
                * draft_seq as f64
                * m.hidden_size as f64
                * tensor_precision(&self.system.bits)?.weight_bytes;
            extra.work.record(
                "Embedding lookup",
                1000. * bytes_read
                    / (analysis::GIB * self.system.offchip_mem_bw * self.system.memory_efficiency),
                bytes_read,
                0.,
            );
            if suffix.is_some() {
                let mut proposal = std::mem::take(&mut extra.work);
                proposal.add(&draft_head.work, 1.);
                extra.work.add(&proposal, (q - 1) as f64);
            }
            if !mtp {
                extra.work = Execution::default();
                extra.kv = 0.;
            }
            extra.work.prefix("MTP");
        }
        let per_stage = layers / p.pp;
        let remainder = layers % p.pp;
        let mut result = StageResult::default();
        for stage in 0..p.pp {
            let start = stage * per_stage + stage.min(remainder);
            let end = start + per_stage + u64::from(stage < remainder);
            let sparse = if m.num_experts > 1 {
                end.div_ceil(freq)
                    .saturating_sub(start.max(prefix).div_ceil(freq))
            } else {
                0
            };
            let mut cost = Cost::default();
            cost.add(&dense, end - start - sparse);
            cost.add(&moe, sparse);
            if stage == 0 {
                cost.add(&embed, 1);
            }
            if stage + 1 == p.pp {
                cost.add(&head, 1);
                cost.add(&extra, 1);
            }
            result.record_capacity(cost.weights, cost.kv);
            result.work.add(&cost.work, 1.);
            result.cards.push(cost.work);
        }
        if p.pp > 1 {
            let bytes = batch as f64
                * seq as f64
                * m.hidden_size as f64
                * tensor_precision(&self.system.bits)?.activation_bytes;
            result.work.record_transfer(
                "PP transfer",
                (p.pp - 1) as f64 * 1000. * self.timing.transfer(self.system, 5, bytes, 1)?,
            );
        }
        Ok(result)
    }
}
