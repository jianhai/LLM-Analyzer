use leptos::prelude::*;
use wasm_bindgen::JsValue;

use analyzer::analyze::Phase;

use crate::charts::{breakdown, kv_growth, roofline};
use crate::echart::EChart;
use crate::editors::CustomEditors;
use crate::fmt;
use crate::panels::{SideBar, TopBar};
use crate::state::AppCtx;

/// Err 时占位卡片的标题(与 Ok 分支的卡片一一对应)。
const EMPTY_CARD_TITLES: &[&str] = &["TTFT", "TPOT", "吞吐", "显存"];

/// 主应用:顶栏 + 左栏(参数)+ 右侧内容区(指标卡)。
#[component]
pub fn App() -> impl IntoView {
    let ctx = AppCtx::new();
    provide_context(ctx.clone());
    let report = ctx.report();

    // roofline option:report(含 system/bits 依赖)+ 当前生效系统/精度 → JsValue
    let ctx_opt = ctx.clone();
    let report_opt = report;
    let roof_opt: Memo<Option<JsValue>> = Memo::new(move |_| match report_opt.get() {
        Ok(r) => {
            let sys = ctx_opt.system();
            let bits = ctx_opt.bits.get();
            to_js(roofline::option(&r, &sys, bits))
        }
        Err(_) => None,
    });

    // KV 增长 option:依赖 report + in/out/batch/tp
    let ctx_opt = ctx.clone();
    let report_opt = report;
    let kv_opt: Memo<Option<JsValue>> = Memo::new(move |_| match report_opt.get() {
        Ok(r) => to_js(kv_growth::option(
            &r,
            ctx_opt.in_len.get() + ctx_opt.out_len.get(),
            ctx_opt.batch.get(),
            ctx_opt.tp.get(),
        )),
        Err(_) => None,
    });

    // 逐算子分解 option:依赖 report
    let report_opt = report;
    let brk_opt: Memo<Option<JsValue>> = Memo::new(move |_| match report_opt.get() {
        Ok(r) => to_js(breakdown::option(&r)),
        Err(_) => None,
    });

    view! {
        <div class="app">
            <header class="topbar-wrap">
                <div class="brand">
                    <h1>"LLM Roofline Analyzer"</h1>
                </div>
                <TopBar/>
                <a
                    class="gh-link"
                    href="https://atomgit.com/luanjianhai/Analyzer"
                    target="_blank"
                    rel="noopener noreferrer"
                >"AtomGit"</a>
            </header>
            <div class="main">
                <aside class="sidebar-wrap">
                    <SideBar/>
                    <CustomEditors/>
                </aside>
                <section class="content">
                    {move || match report.get() {
                        Err(msg) => view! {
                            <div class="banner error">{msg}</div>
                            <div class="cards">
                                {EMPTY_CARD_TITLES.iter().map(|t| {
                                    view! { <MetricCard title=t value="—".to_string()/> }
                                }).collect_view()}
                            </div>
                        }
                        .into_any(),
                        Ok(r) => view! {
                            <div class="cards">
                                <MetricCard title="TTFT" value=fmt::ms(r.ttft_ms)/>
                                <MetricCard title="TPOT" value=fmt::ms(r.tpot_ms)/>
                                <MetricCard title="吞吐" value=format!("{} tok/s", fmt::tps(r.decode_throughput_tps)) emph=true/>
                                <MemCard
                                    total_bytes=r.total_bytes
                                    weight_bytes=r.weight_bytes
                                    kv_bytes=r.kv_bytes
                                    mem_size_bytes=r.mem_size_bytes
                                    fits=r.fits_in_memory
                                />
                            </div>
                            <div class="chart-row">
                                <div class="chart-main">
                                    <EChart id="roofline".to_string() option=roof_opt/>
                                </div>
                                <div class="chart-side">
                                    <EChart id="kvgrowth".to_string() option=kv_opt/>
                                </div>
                            </div>
                            <div class="chart-full">
                                <EChart id="breakdown".to_string() option=brk_opt/>
                            </div>
                            <OpTable per_op=r.per_op.clone()/>
                        }
                        .into_any(),
                    }}
                </section>
            </div>
            <footer class="foot">
                <span>"灵感来自于 "</span>
                <a
                    href="https://github.com/astra-sim/GenZ-LLM-Analyzer"
                    target="_blank"
                    rel="noopener noreferrer"
                >"GenZ/ECHELON"</a>
            </footer>
        </div>
    }
}

/// serde_json::Value → JsValue。
/// 注意:serde_wasm_bindgen::to_value 会把 map(serde_json::Value)序列化成
/// JS Map,ECharts 拿到后视为空对象;必须用 serialize_maps_as_objects。
fn to_js(v: serde_json::Value) -> Option<JsValue> {
    use serde::Serialize;
    v.serialize(&serde_wasm_bindgen::Serializer::new().serialize_maps_as_objects(true))
        .ok()
}

/// 逐算子明细表(<details> 可折叠)。per_op 已按 ms 降序。
#[component]
fn OpTable(per_op: Vec<analyzer::OpStat>) -> impl IntoView {
    fn row(op_stat: analyzer::OpStat) -> impl IntoView {
        view! {
            <tr>
                <td>{op_stat.name.clone()}</td>
                <td>{phase_label(op_stat.phase)}</td>
                <td>{op_stat.count.to_string()}</td>
                <td>{fmt::macs(op_stat.macs as f64)}</td>
                <td>{fmt::bytes_short(op_stat.bytes)}</td>
                <td>{fmt::ms(op_stat.ms)}</td>
                <td>{bound_zh(op_stat.bound)}</td>
            </tr>
        }
    }
    view! {
        <details class="op-table">
            <summary>"逐算子明细"</summary>
            <table>
                <thead>
                    <tr>
                        <th>"名称"</th>
                        <th>"相位"</th>
                        <th>"次数"</th>
                        <th>"MACs"</th>
                        <th>"字节"</th>
                        <th>"耗时"</th>
                        <th>"受限"</th>
                    </tr>
                </thead>
                <tbody>
                    <For each=move || per_op.clone() key=|o| (o.name.clone(), o.phase) let(op_stat)>
                        {row(op_stat)}
                    </For>
                </tbody>
            </table>
        </details>
    }
}

fn phase_label(p: Phase) -> &'static str {
    match p {
        Phase::Prefill => "Prefill",
        Phase::Decode => "Decode",
    }
}

fn bound_zh(b: analyzer::Bound) -> &'static str {
    use analyzer::Bound;
    match b {
        Bound::Compute => "计算受限",
        Bound::Memory => "访存受限",
        Bound::Comm => "通信",
    }
}

/// 普通指标卡。emph=true 时读数用强调色(主指标:吞吐)。
#[component]
fn MetricCard(
    title: &'static str,
    value: String,
    #[prop(default = false)] emph: bool,
) -> impl IntoView {
    view! {
        <div class="card">
            <div class="card-title">{title}</div>
            <div class="card-value" class:accent=emph>{value}</div>
        </div>
    }
}

/// 显存卡:总量 + 权重/KV 拆分 + 每卡容量;OOM 时红边提示。
#[component]
fn MemCard(
    total_bytes: u64,
    weight_bytes: u64,
    kv_bytes: u64,
    mem_size_bytes: u64,
    fits: bool,
) -> impl IntoView {
    view! {
        <div class=if fits { "card card-ok" } else { "card card-oom" }>
            <div class="card-title">"显存"</div>
            <div class="card-value">{fmt::gb(total_bytes as f64)}</div>
            <div class="card-sub">
                {format!("权重 {} / KV {}", fmt::gb(weight_bytes as f64), fmt::gb(kv_bytes as f64))}
                <br/>
                {format!("每卡可用 {}", fmt::gb(mem_size_bytes as f64))}
            </div>
            {if fits {
                None
            } else {
                Some(
                    view! {
                        <div class="oom-badge">
                            {format!(
                                "OOM:需要 {} / 可用 {}",
                                fmt::gb(total_bytes as f64),
                                fmt::gb(mem_size_bytes as f64),
                            )}
                        </div>
                    },
                )
            }}
        </div>
    }
}
