use leptos::prelude::*;
use wasm_bindgen::JsValue;

use crate::charts::{bound_zh, breakdown, kv_growth, phase_label, roofline};
use crate::echart::EChart;
use crate::editors::CustomEditors;
use crate::fmt;
use crate::panels::{SideBar, TopBar};
use crate::presets::PresetBar;
use crate::state::AppCtx;

/// 复制按钮的状态。失败态单独占一态:写入被拒绝时要如实提示,不能一律报「已复制」。
#[derive(Clone, Copy, PartialEq, Eq)]
enum CopyState {
    Idle,
    Done,
    Failed,
}

/// 主应用:顶栏 + 左栏(参数)+ 右侧内容区(指标卡与图表)。
///
/// 内容区是**静态骨架**:横幅 / 配置行 / 指标卡是响应式闭包,三张图与它们的 `EChart`
/// 组件常驻。改参时只有 option 的 Memo 变化,glue 走增量 `setOption` —— 图表实例不重建。
/// (以前整块内容区是一个闭包,组件函数每次改参都重跑:三个实例先 dispose 再 init。)
#[component]
pub fn App() -> impl IntoView {
    let ctx = AppCtx::new();
    provide_context(ctx.clone());
    let report = ctx.report();

    // 「已复制 / 复制失败」提示:配置一变就复位(用 Effect 追踪 report,无需定时器依赖)
    let copied: RwSignal<CopyState> = RwSignal::new(CopyState::Idle);
    Effect::new(move |_| {
        // 追踪 report:配置一变就复位提示
        let _ = report.get();
        copied.set(CopyState::Idle);
    });

    // 明细表的排序状态:必须活在这个组件里 —— OpTable 每次改参都会重建,
    // 放在它内部的话用户点好的排序会跟着参数一起被重置。
    let op_sort: RwSignal<OpSort> = RwSignal::new(None);

    // 当前工作点的上下文长度(in + out):KV 曲线与它的状态说明共用,analyzer 内部也是这个口径
    let ctx_len = ctx.clone();
    let ctx_len: Memo<u64> = Memo::new(move |_| ctx_len.in_len.get() + ctx_len.out_len.get());

    // 三个图表的 option 与面板头文字都从同一个 report 派生;分析出错时 option 为 None
    // (glue 清空画布,面板头下方显示空态注记)。标题类文字走 HTML,不进 canvas。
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
    let ctx_opt = ctx.clone();
    let report_opt = report;
    let roof_sub: Memo<String> = Memo::new(move |_| match report_opt.get() {
        Ok(r) => roofline::subtitle(&r, &ctx_opt.system(), ctx_opt.bits.get()),
        Err(_) => String::new(),
    });

    // 每卡 KV 速率取自 report 本身(含 batch 与 TP 分片),不再单独读 batch/tp。
    let report_opt = report;
    let kv_len = ctx_len;
    let kv_opt: Memo<Option<JsValue>> = Memo::new(move |_| match report_opt.get() {
        Ok(r) => to_js(kv_growth::option(&r, kv_len.get())),
        Err(_) => None,
    });
    // 容量状态:说明行 + 右侧状态标签,同一个判定(与图上的红色区域一致)。
    // 分析出错时两者都为空串:没有报告就没有「容量内 / 超出」可说,标签不渲染。
    let report_opt = report;
    let kv_len = ctx_len;
    let kv_note: Memo<(String, bool)> = Memo::new(move |_| match report_opt.get() {
        Ok(r) => kv_growth::status(&r, kv_len.get()),
        Err(_) => (String::new(), false),
    });
    let kv_sub: Memo<String> = Memo::new(move |_| kv_note.get().0);
    let kv_pill: Memo<(String, bool)> = Memo::new(move |_| {
        let (note, over) = kv_note.get();
        if note.is_empty() {
            return (String::new(), false);
        }
        (if over { "超出容量" } else { "容量内" }.to_string(), over)
    });

    // 逐算子分解 option:依赖 report;副标题是固定提示
    let report_opt = report;
    let brk_opt: Memo<Option<JsValue>> = Memo::new(move |_| match report_opt.get() {
        Ok(r) => to_js(breakdown::option(&r)),
        Err(_) => None,
    });
    let brk_sub: Memo<String> = Memo::new(move |_| breakdown::SUBTITLE.to_string());

    // 配置说明行(「模型 · 系统 · TP · batch」)读的是输入信号,与 report 是否出错无关
    let ctx_note = ctx.clone();
    let config_note = move || {
        format!(
            "{} · {} · TP {} · batch {}",
            ctx_note.model().name,
            ctx_note.system().name,
            ctx_note.tp.get(),
            ctx_note.batch.get()
        )
    };

    // 指标卡:Ok / Err 两种状态共用同一套视图类型,改参时 Leptos 原地重建、不换节点
    let ctx_cards = ctx.clone();
    let report_cards = report;
    let cards = move || {
        let r = report_cards.get().ok();
        let (in_len, out_len, batch, tp) = (
            ctx_cards.in_len.get(),
            ctx_cards.out_len.get(),
            ctx_cards.batch.get(),
            ctx_cards.tp.get(),
        );
        // 出错时读数显示「—」,副标题照写 —— 说明是哪组参数无效
        let value = |f: &dyn Fn(&analyzer::Report) -> String| {
            r.as_ref().map(f).unwrap_or_else(|| "—".to_string())
        };
        view! {
            <div class="cards">
                <MetricCard
                    title="TTFT"
                    value=value(&|r| fmt::ms(r.ttft_ms))
                    sub=Some(format!("prefill {in_len} tok × {batch} seq"))
                />
                <MetricCard
                    title="TPOT"
                    value=value(&|r| fmt::ms(r.tpot_ms))
                    sub=Some(format!("decode {out_len} tok × {batch} seq"))
                />
                <MetricCard
                    title="吞吐"
                    emph=true
                    value=value(&|r| format!("{} tok/s", fmt::tps(r.decode_throughput_tps)))
                    sub=Some(format!("batch {batch} · TP {tp}"))
                />
                <MemCard report=r.clone()/>
            </div>
        }
    };

    view! {
        <div class="app">
            <header class="topbar-wrap">
                <div class="topbar-inner">
                <div class="brand">
                    <h1>"LLM Roofline Analyzer"</h1>
                    <p class="brand-sub">"LLM 推理性能建模 · 纯 Rust · 无后端"</p>
                </div>
                <TopBar/>
                </div>
            </header>
            <div class="main">
                <aside class="sidebar-wrap">
                    <PresetBar/>
                    <SideBar report=report/>
                    <CustomEditors/>
                </aside>
                <main class="content">
                    {move || report.get().err().map(|msg| view! {
                        <div class="banner error" role="alert">{msg}</div>
                    })}
                    <div class="content-bar">
                        <span class="content-bar-note">{config_note}</span>
                        {move || report.get().is_ok().then(|| view! { <CopyButton report=report copied=copied/> })}
                    </div>
                    {cards}
                    <EChart
                        id="roofline".to_string()
                        label="Roofline 图:算子强度与可达吞吐"
                        title="Roofline(每卡)"
                        sub=roof_sub
                        option=roof_opt
                    />
                    <div class="chart-row">
                        <EChart
                            id="breakdown".to_string()
                            label="逐算子耗时分解:Prefill 与 Decode 各类算子占比"
                            title="逐算子耗时分解"
                            sub=brk_sub
                            option=brk_opt
                        />
                        <EChart
                            id="kvgrowth".to_string()
                            label="KV 增长曲线:每卡显存随上下文长度的变化"
                            title="KV 增长(每卡)"
                            sub=kv_sub
                            pill=Some(kv_pill)
                            option=kv_opt
                        />
                    </div>
                    {move || report.get().ok().map(|r| view! { <OpTable per_op=r.per_op sort=op_sort/> })}
                </main>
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

/// 复制摘要按钮。摘要文本在**点击时**才拼(以前每次改参都拼一遍)。
#[component]
fn CopyButton(
    report: Memo<Result<analyzer::Report, String>>,
    copied: RwSignal<CopyState>,
) -> impl IntoView {
    let ctx = use_context::<AppCtx>().expect("AppCtx 已注入");
    view! {
        <button
            type="button"
            class="copy-btn"
            class:copy-failed=move || copied.get() == CopyState::Failed
            title="把当前配置与指标复制为纯文本"
            on:click=move |_| {
                let text = report.with_untracked(|r| match r {
                    Ok(r) => crate::summary::summary_text(&ctx, r),
                    // 按钮只在分析成功时渲染;真到了这里,把出错原因复制出去也有用
                    Err(msg) => msg.clone(),
                });
                // 结果由 JS 侧回调告知:写入被拒绝时如实报失败
                crate::clipboard::copy_text(&text, move |ok| {
                    copied.set(if ok {
                        CopyState::Done
                    } else {
                        CopyState::Failed
                    });
                });
            }
        >
            <span aria-live="polite">
                {move || match copied.get() {
                    CopyState::Idle => "复制摘要",
                    CopyState::Done => "已复制 ✓",
                    CopyState::Failed => "复制失败",
                }}
            </span>
        </button>
    }
}

/// 明细表的排序状态:None = analyzer 给的默认顺序(耗时降序)。
/// 放在 App 里而不是 OpTable 里:改参时 OpTable 会整个重建,组件内的信号会被重置,
/// 用户刚点好的排序会跟着参数一起丢。
type OpSort = Option<(usize, bool)>;

/// 明细表列:(表头文字, 首次点击的排序方向)。
/// 文本列首次升序(按字母),数值列首次降序(大的在前)。
const OP_COLUMNS: &[(&str, bool)] = &[
    ("名称", true),
    ("相位", true),
    ("次数", false),
    ("MACs", false),
    ("字节", false),
    ("耗时", false),
    ("占比", false),
    ("受限", true),
];

/// 各相位总耗时:占比列与底部小计共用同一个口径。
fn phase_totals(per_op: &[analyzer::OpStat]) -> Vec<(analyzer::analyze::Phase, f64)> {
    [
        analyzer::analyze::Phase::Prefill,
        analyzer::analyze::Phase::Decode,
    ]
    .into_iter()
    .map(|p| {
        let total: f64 = per_op.iter().filter(|o| o.phase == p).map(|o| o.ms).sum();
        (p, total)
    })
    .collect()
}

/// 某算子占**所在相位**总耗时的比例(0..1)。
/// 分母是相位而不是全表:两个相位的量程差两个数量级(284 ms vs 4.78 ms),
/// 按全表算的话 decode 的每一行都只有百分之几,读不出「decode 里谁最贵」。
fn op_share(op: &analyzer::OpStat, totals: &[(analyzer::analyze::Phase, f64)]) -> f64 {
    let total = totals
        .iter()
        .find(|(p, _)| *p == op.phase)
        .map(|(_, t)| *t)
        .unwrap_or(0.0);
    if total > 0.0 {
        op.ms / total
    } else {
        0.0
    }
}

fn cmp_op(
    a: &analyzer::OpStat,
    b: &analyzer::OpStat,
    col: usize,
    totals: &[(analyzer::analyze::Phase, f64)],
) -> std::cmp::Ordering {
    match col {
        0 => a.name.cmp(b.name),
        1 => a.phase.cmp(&b.phase),
        2 => a.count.cmp(&b.count),
        3 => a.macs.cmp(&b.macs),
        4 => a.bytes.cmp(&b.bytes),
        5 => a.ms.total_cmp(&b.ms),
        6 => op_share(a, totals).total_cmp(&op_share(b, totals)),
        _ => bound_zh(a.bound).cmp(bound_zh(b.bound)),
    }
}

/// aria-sort 取值:读屏器靠它播报当前排序,不能只靠箭头字符。
fn aria_sort(sort: OpSort, col: usize) -> &'static str {
    match sort {
        Some((c, true)) if c == col => "ascending",
        Some((c, false)) if c == col => "descending",
        _ => "none",
    }
}

/// 表头箭头:当前列按方向给 ↑/↓,其余列给一个淡的 ↕ 表示「可排序」。
fn sort_arrow(sort: OpSort, col: usize) -> &'static str {
    match sort {
        Some((c, true)) if c == col => "↑",
        Some((c, false)) if c == col => "↓",
        _ => "↕",
    }
}

/// 逐算子明细表(<details> 可折叠)。per_op 已按 ms 降序。
/// 组件只在分析成功时挂载;改参时同类型原地重建,展开态不会丢。
#[component]
fn OpTable(per_op: Vec<analyzer::OpStat>, sort: RwSignal<OpSort>) -> impl IntoView {
    let totals = phase_totals(&per_op);
    let rows = {
        let per_op = per_op.clone();
        let totals = totals.clone();
        move || {
            let mut v = per_op.clone();
            if let Some((col, asc)) = sort.get() {
                // 稳定排序:同值(如同一相位的多行「访存受限」)保持耗时降序
                v.sort_by(|a, b| {
                    let ord = cmp_op(a, b, col, &totals);
                    if asc {
                        ord
                    } else {
                        ord.reverse()
                    }
                });
            }
            v
        }
    };
    let row = {
        let totals = totals.clone();
        move |op_stat: analyzer::OpStat| {
            let share = op_share(&op_stat, &totals);
            view! {
                <tr>
                    <td>{op_stat.name}</td>
                    <td>{phase_label(op_stat.phase)}</td>
                    <td>{op_stat.count.to_string()}</td>
                    <td>{fmt::count(op_stat.macs as f64)}</td>
                    <td>{fmt::bytes_short(op_stat.bytes)}</td>
                    <td>{fmt::ms(op_stat.ms)}</td>
                    <td class="share" style=format!("--w:{:.1}%", share * 100.0)>
                        <span class="share-num">{format!("{:.1}%", share * 100.0)}</span>
                    </td>
                    <td>{bound_zh(op_stat.bound)}</td>
                </tr>
            }
        }
    };
    view! {
        <details class="op-table">
            <summary>
                <span class="panel-title">"逐算子明细"</span>
                <span class="panel-sub">"按耗时降序 · 点击展开 · 点列头排序"</span>
            </summary>
            <div class="op-table-body">
            <table>
                <thead>
                    <tr>
                        {OP_COLUMNS.iter().enumerate().map(|(i, (label, asc_first))| {
                            let label = *label;
                            let asc_first = *asc_first;
                            view! {
                                <th scope="col" aria-sort=move || aria_sort(sort.get(), i)>
                                    <button
                                        type="button"
                                        class="th-sort"
                                        class:sorted=move || matches!(sort.get(), Some((c, _)) if c == i)
                                        on:click=move |_| sort.update(|s| {
                                            // 同一列再来一次就反向;换列则取该列的默认方向
                                            *s = Some(match *s {
                                                Some((c, asc)) if c == i => (c, !asc),
                                                _ => (i, asc_first),
                                            });
                                        })
                                    >
                                        <span>{label}</span>
                                        <span class="sort-arrow" aria-hidden="true">
                                            {move || sort_arrow(sort.get(), i)}
                                        </span>
                                    </button>
                                </th>
                            }
                        }).collect_view()}
                    </tr>
                </thead>
                <tbody>
                    <For each=rows key=|o| (o.name, o.phase) let(op_stat)>
                        {row(op_stat)}
                    </For>
                </tbody>
                // 两行相位小计:各相位自己的次数 / MACs / 字节 / 耗时合计
                <tfoot>
                    {phase_totals(&per_op).into_iter().map(|(phase, ms)| {
                        let ops: Vec<_> = per_op.iter().filter(|o| o.phase == phase).collect();
                        let count: u64 = ops.iter().map(|o| o.count).sum();
                        let macs: u64 = ops.iter().map(|o| o.macs).sum();
                        let bytes: u64 = ops.iter().map(|o| o.bytes).sum();
                        view! {
                            <tr>
                                <td colspan="2">{format!("{} 小计", phase_label(phase))}</td>
                                <td>{count.to_string()}</td>
                                <td>{fmt::count(macs as f64)}</td>
                                <td>{fmt::bytes_short(bytes)}</td>
                                <td>{fmt::ms(ms)}</td>
                                <td class="share" style="--w:100%">
                                    <span class="share-num">"100%"</span>
                                </td>
                                <td></td>
                            </tr>
                        }
                    }).collect_view()}
                </tfoot>
            </table>
            </div>
        </details>
    }
}

/// 普通指标卡。emph=true 时读数用强调色(主指标:吞吐)。
/// sub 为副标题:说明这个读数是在什么条件下算出来的。
#[component]
fn MetricCard(
    title: &'static str,
    value: String,
    #[prop(default = false)] emph: bool,
    #[prop(default = None)] sub: Option<String>,
) -> impl IntoView {
    view! {
        <div class="card">
            <div class="card-title">{title}</div>
            <div class="card-value" class:accent=emph>{value}</div>
            {sub.map(|s| view! { <div class="card-sub">{s}</div> })}
        </div>
    }
}

/// 显存卡:总量 + 容量条(权重 | KV | 余量)+ 图例;OOM 时红边 + 徽标。
///
/// 容量条把「离 OOM 还有多远」变成一眼可读的量,取代原先的三行小字;
/// 三段的配色与 KV 图的「权重」「权重+KV」两条线同色,卡片与图能直接对上。
/// 报告为 None(分析出错)时只显示「—」。
#[component]
fn MemCard(#[prop(default = None)] report: Option<analyzer::Report>) -> impl IntoView {
    let fits = report.as_ref().map(|r| r.fits_in_memory).unwrap_or(true);
    // 两段的宽度(占每卡容量的百分比)。OOM 时权重+KV 超过容量,按比例压回 100%,
    // 「需要多少」由 OOM 徽标说明 —— 条本身只表达「装满了」。
    let segs = report.as_ref().map(|r| {
        let cap = r.mem_size_bytes as f64;
        if cap <= 0.0 {
            return (0.0, 0.0);
        }
        let used = (r.weight_bytes + r.kv_bytes) as f64;
        let scale = if used > cap { cap / used } else { 1.0 };
        (
            r.weight_bytes as f64 / cap * scale * 100.0,
            r.kv_bytes as f64 / cap * scale * 100.0,
        )
    });
    view! {
        <div class=if fits { "card" } else { "card card-oom" }>
            <div class="card-title">"显存"</div>
            <div class="card-value">
                {report
                    .as_ref()
                    .map(|r| fmt::bytes(r.total_bytes as f64))
                    .unwrap_or_else(|| "—".to_string())}
            </div>
            {report.zip(segs).map(|(r, (w, kv))| view! {
                // 条是装饰:数值在下面的图例里,读屏器读图例即可
                <div class="mem-bar" aria-hidden="true">
                    <span class="mem-seg mem-seg--weight" style=format!("width:{w:.2}%")></span>
                    <span class="mem-seg mem-seg--kv" style=format!("width:{kv:.2}%")></span>
                </div>
                <div class="mem-legend">
                    <span class="mem-key mem-key--weight">
                        {format!("权重 {}", fmt::bytes(r.weight_bytes as f64))}
                    </span>
                    <span class="mem-key mem-key--kv">
                        {format!("KV {}", fmt::bytes(r.kv_bytes as f64))}
                    </span>
                    {if r.fits_in_memory {
                        view! {
                            <span class="mem-key mem-key--free">
                                {format!(
                                    "余量 {}",
                                    fmt::bytes((r.mem_size_bytes - r.total_bytes) as f64)
                                )}
                            </span>
                        }.into_any()
                    } else {
                        view! {
                            <span class="mem-key mem-key--over">
                                {format!(
                                    "超出 {}",
                                    fmt::bytes((r.total_bytes - r.mem_size_bytes) as f64)
                                )}
                            </span>
                        }.into_any()
                    }}
                </div>
                <div class="card-sub">
                    {format!("每序列 KV(未分片) {}", fmt::bytes(r.kv_bytes_per_seq as f64))}
                </div>
                {(!r.fits_in_memory).then(|| view! {
                    <div class="oom-badge">
                        {format!(
                            "OOM:需要 {} / 可用 {}",
                            fmt::bytes(r.total_bytes as f64),
                            fmt::bytes(r.mem_size_bytes as f64),
                        )}
                    </div>
                })}
            })}
        </div>
    }
}
