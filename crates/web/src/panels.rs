use analyzer::model::models;
use analyzer::npu::systems;
use analyzer::{Bits, NpuSpec};
use leptos::prelude::*;

use crate::editors::{on_model_change, on_system_change, CUSTOM_LABEL, CUSTOM_SENTINEL};
use crate::fmt;
use crate::state::AppCtx;

/// 顶栏:模型 / 系统 / 精度 / TP 选择器(横排)。
#[component]
pub fn TopBar() -> impl IntoView {
    let ctx = use_context::<AppCtx>().expect("AppCtx 已注入");
    let ctx_m = ctx.clone();
    let ctx_s = ctx.clone();
    view! {
        <div class="topbar">
            <label class="field field--model">
                <span>"模型"</span>
                <SelectSignal
                    value=ctx.model_key
                    options=models::all().map(|m| m.name).chain([CUSTOM_SENTINEL]).collect()
                    on_change=move |v| on_model_change(&ctx_m, v)
                />
            </label>
            <label class="field field--system">
                <span>"系统"</span>
                <SelectSignal
                    value=ctx.system_key
                    options=systems::all()
                        .map(|s: NpuSpec| s.name)
                        .chain([CUSTOM_SENTINEL])
                        .collect()
                    on_change=move |v| on_system_change(&ctx_s, v)
                />
            </label>
            <label class="field field--bits">
                <span>"精度"</span>
                <select
                    prop:value=move || bits_label(ctx.bits.get()).to_string()
                    on:input=move |ev| {
                        if let Some(b) = bits_from_label(&event_target_value(&ev)) {
                            ctx.bits.set(b);
                        }
                    }
                >
                    {BITS_OPTIONS.iter().map(|(_, l)| {
                        view! { <option value=*l>{*l}</option> }
                    }).collect_view()}
                </select>
            </label>
            <label class="field field--tp">
                <span>"TP"</span>
                <select
                    prop:value=move || ctx.tp.get().to_string()
                    on:input=move |ev| {
                        if let Ok(v) = event_target_value(&ev).parse::<u32>() {
                            ctx.tp.set(v);
                        }
                    }
                >
                    {[1u32, 2, 4, 8].map(|t| {
                        view! { <option value=t.to_string()>{t.to_string()}</option> }
                    }).collect_view()}
                </select>
            </label>
        </div>
    }
}

/// 精度选项(Bits ↔ 标签)。
///
/// 覆盖 analyzer 支持的全部 7 档;按「常用在前」排序。
/// sub-byte 档位(int4/fp4/int2)的每元素字节数小于 1,analyzer 用有理数换算,
/// 不再像早期版本那样被截断成 0 字节。
const BITS_OPTIONS: &[(Bits, &str)] = &[
    (Bits::Bf16, "bf16"),
    (Bits::Fp8, "fp8"),
    (Bits::Int8, "int8"),
    (Bits::Int4, "int4"),
    (Bits::Fp32, "fp32"),
    (Bits::Fp4, "fp4"),
    (Bits::Int2, "int2"),
];

// 编译期提醒:Bits 新增变体时这个 match 不再穷尽、编译失败 —— 顺手把 BITS_OPTIONS 补一行。
// 不加的话,新精度会让下拉框静默显示成 bf16(bits_label 的兜底),而实际算的是新精度。
const _: () = match Bits::Bf16 {
    Bits::Bf16 => (),
    Bits::Fp8 => (),
    Bits::Int8 => (),
    Bits::Int4 => (),
    Bits::Fp32 => (),
    Bits::Fp4 => (),
    Bits::Int2 => (),
};

fn bits_label(b: Bits) -> &'static str {
    BITS_OPTIONS
        .iter()
        .find(|(b2, _)| *b2 == b)
        .map(|(_, l)| *l)
        .expect("BITS_OPTIONS 覆盖全部 Bits 变体")
}

fn bits_from_label(label: &str) -> Option<Bits> {
    BITS_OPTIONS
        .iter()
        .find(|(_, l)| *l == label)
        .map(|(b, _)| *b)
}

/// 通用下拉:绑定 `RwSignal<&'static str>`;prop:value 双向跟随信号,
/// 程序化 set 后下拉自动选中对应项。
/// 哨兵 `__custom__` 渲染为「自定义…」选项;on_change 在用户改选时回调。
#[component]
fn SelectSignal(
    value: RwSignal<&'static str>,
    options: Vec<&'static str>,
    on_change: impl Fn(&'static str) + Clone + 'static,
) -> impl IntoView {
    view! {
        <select
            prop:value=move || value.get().to_string()
            on:input=move |ev| {
                let v = event_target_value(&ev);
                if let Some(opt) = options.iter().find(|o| o.to_string() == v) {
                    on_change(opt);
                }
            }
        >
            {options
                .iter()
                .map(|o| {
                    let label = if *o == CUSTOM_SENTINEL { CUSTOM_LABEL } else { *o };
                    view! { <option value=*o>{label}</option> }
                })
                .collect_view()}
        </select>
    }
}

/// 左栏:batch / in_len / out_len(数字输入 + range 滑块双向绑定)+ 模型概要。
///
/// 窄屏(≤900px)下这一栏折叠成一条标题,默认收起:纯 CSS 的 checkbox 开关,
/// 不引入 JS 状态 —— 桌面端恒展开,规则见 style.css 的 `.fold-body`。
/// 标题带 `--fold` 修饰类:节标题右侧那条延展线画在 label 里(夹在文字与折叠箭头之间),
/// 而不是像其他节标题那样画在 h2 的 ::after 上。
#[component]
pub fn SideBar(report: Memo<Result<analyzer::Report, String>>) -> impl IntoView {
    let ctx = use_context::<AppCtx>().expect("AppCtx 已注入");
    view! {
        <section class="panel panel--side sidebar">
            <input type="checkbox" id="params-fold" class="fold-toggle" />
            <h2 class="sidebar-title sidebar-title--fold">
                <label for="params-fold" class="fold-label">
                    <span>"规模参数"</span>
                    <span class="fold-arrow" aria-hidden="true"></span>
                </label>
            </h2>
            <div class="fold-body">
                <NumField
                    label="Batch"
                    value=ctx.batch
                    min=1 max=256 step=1
                />
                <NumField
                    label="输入长度 (tokens)"
                    value=ctx.in_len
                    min=256 max=32768 step=256
                />
                <NumField
                    label="输出长度 (tokens)"
                    value=ctx.out_len
                    min=64 max=4096 step=64
                />
                <ModelSummary report=report/>
            </div>
        </section>
    }
}

/// 模型概要:参数量 / KV 每 token / 每卡权重 —— 这几个数在别处看不到,
/// 但它们决定了权重能否装进显存、KV 每 token 占多少。
/// MLA 模型给「注意力」;混合注意力模型另给「层排布」「状态 / 序列」;MoE 模型再给「专家」与
/// 「激活权重 / token」(常驻的是全部专家,每个 token 只读命中的几个);稀疏注意力给预算
/// (跨层共享时再给一行「indexer 层」);mHC 给一行「残差」;n-gram 表给主机内存。
/// 值一律写短(侧栏只有 264 px,长值会折行 —— 实测),细节放进 title。
#[component]
fn ModelSummary(report: Memo<Result<analyzer::Report, String>>) -> impl IntoView {
    let ctx = use_context::<AppCtx>().expect("AppCtx 已注入");
    view! {
        <div class="summary-block">
            <h3 class="sidebar-title">"模型概要"</h3>
            {move || {
                let m = ctx.model();
                let bits = ctx.bits.get();
                let weight = report.get().ok().map(|r| fmt::bytes(r.weight_bytes as f64));
                let mla = m.mla.map(|ma| (m.num_attention_heads, ma.q_rank, ma.kv_rank, ma.qk_rope_dim));
                let hybrid = m.hybrid.map(|h| {
                    (
                        m.full_attention_layers(),
                        m.linear_attention_layers(),
                        h.full_attention_interval,
                        fmt::bytes(m.state_bytes_per_seq(bits) as f64),
                        // KDA 的门控走低秩投影;GDN 是每头标量门 + 整份输出门
                        h.linear.gate_rank > 0,
                    )
                });
                let moe = m.moe.map(|mo| {
                    (
                        mo.experts,
                        mo.top_k,
                        mo.shared_expert_dim,
                        m.dense_ffn_layers(),
                        report
                            .get()
                            .ok()
                            .map(|r| fmt::bytes(r.active_weight_bytes as f64)),
                    )
                });
                // 跨层共享 top-k 时另给一行「indexer 层」(每个全注意力层都自带时不显示)
                let indexer = m
                    .sparse_attn
                    .as_ref()
                    .and_then(|s| s.indexer.as_ref());
                let shared_indexer = indexer
                    .is_some_and(|i| i.share_every > 1 || i.skip_offset > 0)
                    .then_some((m.indexer_layers(), m.num_decoder_layers));
                // 键池压缩:indexer 每几个 token 一池
                let kpool = indexer.and_then(|i| i.kpool.then_some(i.compress));
                let sparse = m.sparse_attn.map(|sp| sp.budget_tokens);
                let mhc = m.mhc.map(|h| h.streams);
                let host = (m.host_weight_elems > 0)
                    .then(|| fmt::bytes(m.host_weight_bytes(bits) as f64));
                view! {
                    <dl class="summary-list">
                        <dt>"参数量"</dt>
                        <dd>{fmt::count(m.total_params() as f64)}</dd>
                        <dt>"KV / token"</dt>
                        <dd>{fmt::bytes(m.kv_bytes_per_token(bits))}</dd>
                        {mla.map(|(heads, q_rank, kv_rank, rope)| view! {
                            <>
                                <dt title=format!(
                                    "多头潜在注意力:{heads} 个头,Q 秩 {q_rank} / KV 秩 {kv_rank}{}。KV cache 每层每 token 只存 {} 个元素(全头共享一份);TP 下每卡整份复制,不随并行度缩小",
                                    if rope > 0 {
                                        format!(" + {rope} RoPE")
                                    } else {
                                        " + NoPE(不带位置编码)".to_string()
                                    },
                                    if rope > 0 {
                                        format!("{kv_rank} + {rope}")
                                    } else {
                                        format!("{kv_rank}")
                                    }
                                )>"注意力"</dt>
                                <dd>{format!("MLA 秩 {q_rank}/{kv_rank}")}</dd>
                            </>
                        })}
                        {hybrid.map(|(full, linear, interval, state, kda)| view! {
                            <>
                                <dt title=format!(
                                    "每 {interval} 层一个全注意力层,其余为 {}",
                                    if kda {
                                        "KDA(Kimi Delta Attention:逐通道门控的 delta 规则,门控走低秩投影;按 Gated DeltaNet 内核计)"
                                    } else {
                                        "Gated DeltaNet"
                                    }
                                )>"层排布"</dt>
                                <dd>{format!("{full} 全注意力 / {linear} 线性")}</dd>
                                <dt title="线性注意力层的 fp32 状态 + 卷积窗口,不随上下文增长(未分片)">"状态 / 序列"</dt>
                                <dd>{state}</dd>
                            </>
                        })}
                        {moe.map(|(experts, top_k, shared, dense, active)| view! {
                            <>
                                <dt title=format!(
                                    "路由专家每个 token 只过 top-{top_k} 个,但全部 {experts} 个都常驻显存;+ 1 = 共享专家(中间维 {shared}),每个 token 都过{}",
                                    if dense > 0 {
                                        format!(";前 {dense} 层是稠密 FFN")
                                    } else {
                                        String::new()
                                    }
                                )>"专家"</dt>
                                <dd>{format!("{experts} × top-{top_k} + 1")}</dd>
                                {active.map(|a| view! {
                                    <>
                                        <dt title="batch 1 时每个解码步读到的权重(每卡);MoE 只读命中的专家,远小于每卡权重">"激活权重 / token"</dt>
                                        <dd>{a}</dd>
                                    </>
                                })}
                            </>
                        })}
                        {sparse.map(|budget| view! {
                            <>
                                <dt title=format!(
                                    "每个查询只看 indexer 选出的预算内 token;KV 缓存仍存整个上下文{}",
                                    kpool
                                        .map(|c| format!(";indexer 的键每 {c} 个 token 一池,另缓存池化门分数"))
                                        .unwrap_or_default()
                                )>"稀疏注意力"</dt>
                                <dd>{format!("预算 {budget} token")}</dd>
                            </>
                        })}
                        {mhc.map(|streams| view! {
                            <>
                                <dt title=format!(
                                    "流形约束超连接:每个 token 有 {streams} 条残差流,注意力块与 MLP 块各用一个投影从拼接后的残差流算出 pre / post / comb 系数(comb 经 Sinkhorn 投影成双随机矩阵);投影每卡复制,流混合的逐元素流量不计"
                                )>"残差"</dt>
                                <dd>{format!("mHC {streams} 流")}</dd>
                            </>
                        })}
                        {shared_indexer.map(|(own, layers)| view! {
                            <>
                                <dt title=format!(
                                    "indexer 只在这 {own} 层里给全部 token 打分并选出 top-k,其余层复用最近一次的选择;它的键缓存也只存在于这些层"
                                )>"indexer 层"</dt>
                                <dd>{format!("{own} / {layers}")}</dd>
                            </>
                        })}
                        {weight.map(|w| view! {
                            <>
                                <dt>"每卡权重"</dt>
                                <dd>{w}</dd>
                            </>
                        })}
                        {host.map(|h| view! {
                            <>
                                <dt title="n-gram 嵌入表等主机侧常驻权重:不占加速器显存(官方口径),不参与 OOM 判定">"主机内存"</dt>
                                <dd>{h}</dd>
                            </>
                        })}
                    </dl>
                }
            }}
        </div>
    }
}

/// 滑块刻度总数。滑块本身只认 0..=SLIDER_POS 的位置,真正的数值按对数换算:
/// 线性刻度下 batch 8 / 输入 2048 / 输出 256 的滑块全都挤在轨道最左边(实测),
/// 而这几个值正是常用区间 —— 轨道右半边对应的量级平时根本用不到。
/// 10000 而不是 1000:batch 1..=256 的对数刻度在高端很密(254→255 只差 0.7 个千分位),
/// 1000 个位置里有 12 个整数取不到(200 / 208 / 215 … 254);万分之一的位置全部够用。
const SLIDER_POS: f64 = 10_000.0;

/// 数值 → 滑块位置(0..=SLIDER_POS,等比即等距)。
pub fn value_to_pos(v: u64, min: u64, max: u64) -> f64 {
    if max <= min || min == 0 {
        return 0.0;
    }
    let v = v.clamp(min, max) as f64;
    (v / min as f64).ln() / (max as f64 / min as f64).ln() * SLIDER_POS
}

/// 滑块位置 → 数值,取整到 step 的倍数并夹在 [min, max]。
pub fn pos_to_value(pos: f64, min: u64, max: u64, step: u64) -> u64 {
    if max <= min || min == 0 {
        return min;
    }
    let t = (pos / SLIDER_POS).clamp(0.0, 1.0);
    let raw = min as f64 * (max as f64 / min as f64).powf(t);
    let snapped = (raw / step as f64).round() * step as f64;
    (snapped as u64).clamp(min, max)
}

/// 千分位整数(滑块两端的量程标注)。
fn grouped(v: u64) -> String {
    let s = v.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// 数字字段:`<input type="number">` + 对数刻度 `<input type="range">` 双向绑定。
#[component]
fn NumField(
    label: &'static str,
    value: RwSignal<u64>,
    min: u64,
    max: u64,
    step: u64,
) -> impl IntoView {
    let set = move |v: u64| value.set(v.clamp(min, max));
    // 数字输入框解析失败时红框提示(仅 UI 态,不写信号)。
    let invalid: RwSignal<bool> = RwSignal::new(false);
    view! {
        <div class="numfield">
            <label>
                <span class="numlabel">{label}</span>
                <input type="number"
                    class=move || if invalid.get() { "invalid" } else { "" }
                    min=min.to_string() max=max.to_string() step=step.to_string()
                    prop:value=move || value.get().to_string()
                    on:change=move |ev| {
                        match event_target_value(&ev).parse::<u64>() {
                            Ok(v) => {
                                invalid.set(false);
                                set(v);
                            }
                            Err(_) => invalid.set(true),
                        }
                    }
                />
            </label>
            // 两端标量程:对数刻度上「一半」不等于中点,不标出来没人知道右端是 256 还是 32K
            <div class="numrange">
                <span class="numrange-end">{grouped(min)}</span>
                <input type="range"
                    aria-label=label
                    min="0" max=SLIDER_POS.to_string() step="1"
                    // 已选段填充:轨道用 --pct 画渐变(见 style.css)
                    style=move || format!(
                        "--pct:{:.2}%",
                        value_to_pos(value.get(), min, max) / SLIDER_POS * 100.0
                    )
                    prop:value=move || format!("{:.0}", value_to_pos(value.get(), min, max))
                    on:input=move |ev| {
                        if let Ok(p) = event_target_value(&ev).parse::<f64>() {
                            set(pos_to_value(p, min, max, step));
                        }
                    }
                />
                <span class="numrange-end">{grouped(max)}</span>
            </div>
        </div>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 回归:线性滑块下三个规模参数的滑块全部贴左(实测 batch 8 / in 2048 / out 256
    /// 分别落在 3% / 6% / 6% 的位置)。对数刻度下它们应该在轨道中段。
    #[test]
    fn common_values_sit_mid_track_on_a_log_slider() {
        for (v, min, max) in [(8u64, 1u64, 256u64), (2048, 256, 32768), (256, 64, 4096)] {
            let pct = value_to_pos(v, min, max) / SLIDER_POS * 100.0;
            assert!(
                (15.0..85.0).contains(&pct),
                "{v} 落在 {pct:.1}%,仍贴着轨道一端"
            );
        }
    }

    #[test]
    fn log_slider_round_trips_through_the_step_grid() {
        for (min, max, step) in [(1u64, 256u64, 1u64), (256, 32768, 256), (64, 4096, 64)] {
            // 值 → 位置 → 值 必须回到原值:拖动滑块到某数值所在的位置,读数不能变成别的数
            let mut v = min;
            while v <= max {
                assert_eq!(
                    pos_to_value(value_to_pos(v, min, max), min, max, step),
                    v,
                    "{v} 经过滑块往返后变了"
                );
                v += step * ((v / step).max(1) * 3).max(1);
            }
            // 任意位置都落在 step 网格上且不越界
            for pos in [0.0, 1.0, 250.0, 2500.0, 5000.0, 7500.0, 9999.0, SLIDER_POS] {
                let got = pos_to_value(pos, min, max, step);
                assert!((min..=max).contains(&got), "{got} 越界");
                assert_eq!(got % step, 0, "{got} 不是 step 的倍数");
            }
        }
    }

    /// 回归:1000 个位置时 batch 的高端有 12 个整数滑不到(200 / 208 / 215 … 254),
    /// 数字框填 254 后滑块被摆到 255 的位置。每个整数都必须有至少一个位置能命中。
    #[test]
    fn every_batch_value_is_reachable_from_the_slider() {
        let mut reached = vec![false; 257];
        for p in 0..=(SLIDER_POS as u64) {
            reached[pos_to_value(p as f64, 1, 256, 1) as usize] = true;
        }
        let missing: Vec<u64> = (1u64..=256).filter(|v| !reached[*v as usize]).collect();
        assert!(missing.is_empty(), "滑块取不到的 batch 值:{missing:?}");
    }

    #[test]
    fn slider_ends_are_the_range_ends() {
        assert_eq!(pos_to_value(0.0, 256, 32768, 256), 256);
        assert_eq!(pos_to_value(SLIDER_POS, 256, 32768, 256), 32768);
        assert_eq!(value_to_pos(256, 256, 32768), 0.0);
        assert_eq!(value_to_pos(32768, 256, 32768), SLIDER_POS);
        // 退化区间(min == max)不 panic
        assert_eq!(pos_to_value(500.0, 8, 8, 1), 8);
        assert_eq!(value_to_pos(8, 8, 8), 0.0);
    }

    #[test]
    fn grouped_adds_thousands_separators() {
        assert_eq!(grouped(1), "1");
        assert_eq!(grouped(256), "256");
        assert_eq!(grouped(1000), "1,000");
        assert_eq!(grouped(32768), "32,768");
        assert_eq!(grouped(1234567), "1,234,567");
    }
}
