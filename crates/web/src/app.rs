use leptos::prelude::*;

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

    view! {
        <div class="app">
            <header class="topbar-wrap">
                <h1>"LLM Roofline Analyzer"</h1>
                <TopBar/>
            </header>
            <div class="main">
                <aside class="sidebar-wrap">
                    <SideBar/>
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
                                <MetricCard title="吞吐" value=format!("{} tok/s", fmt::tps(r.decode_throughput_tps))/>
                                <MemCard
                                    total_bytes=r.total_bytes
                                    weight_bytes=r.weight_bytes
                                    kv_bytes=r.kv_bytes
                                    mem_size_bytes=r.mem_size_bytes
                                    fits=r.fits_in_memory
                                />
                            </div>
                            // TODO(Task 12/13):Roofline 图表区
                        }
                        .into_any(),
                    }}
                </section>
            </div>
        </div>
    }
}

/// 普通指标卡。
#[component]
fn MetricCard(title: &'static str, value: String) -> impl IntoView {
    view! {
        <div class="card">
            <div class="card-title">{title}</div>
            <div class="card-value">{value}</div>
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
