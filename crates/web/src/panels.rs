use analyzer::model::models;
use analyzer::npu::systems;
use analyzer::{Bits, NpuSpec};
use leptos::prelude::*;

use crate::editors::{on_model_change, on_system_change, CUSTOM_LABEL, CUSTOM_SENTINEL};
use crate::state::AppCtx;

/// 顶栏:模型 / 系统 / 精度 / TP 选择器(横排)。
#[component]
pub fn TopBar() -> impl IntoView {
    let ctx = use_context::<AppCtx>().expect("AppCtx 已注入");
    let ctx_m = ctx.clone();
    let ctx_s = ctx.clone();
    view! {
        <div class="topbar">
            <label class="field">
                <span>"模型"</span>
                <SelectSignal
                    value=ctx.model_key
                    options=models::all().map(|m| m.name).chain([CUSTOM_SENTINEL]).collect()
                    on_change=move |v| on_model_change(&ctx_m, v)
                />
            </label>
            <label class="field">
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
            <label class="field">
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
            <label class="field">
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
const BITS_OPTIONS: &[(Bits, &str)] = &[
    (Bits::Bf16, "bf16"),
    (Bits::Fp8, "fp8"),
    (Bits::Int4, "int4"),
];

fn bits_label(b: Bits) -> &'static str {
    BITS_OPTIONS
        .iter()
        .find(|(b2, _)| *b2 == b)
        .map(|(_, l)| *l)
        .unwrap_or("bf16")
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

/// 左栏:batch / in_len / out_len(数字输入 + range 滑块双向绑定)。
#[component]
pub fn SideBar() -> impl IntoView {
    let ctx = use_context::<AppCtx>().expect("AppCtx 已注入");
    view! {
        <div class="sidebar">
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
        </div>
    }
}

/// 数字字段:`<input type="number">` + `<input type="range">` 双向绑定。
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
            <input type="range"
                aria-label=label
                min=min.to_string() max=max.to_string() step=step.to_string()
                prop:value=move || value.get().to_string()
                on:input=move |ev| {
                    if let Ok(v) = event_target_value(&ev).parse::<u64>() { set(v); }
                }
            />
        </div>
    }
}
