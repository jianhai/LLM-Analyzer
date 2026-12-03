use analyzer::{Bits, NpuSpec};
use analyzer::model::models;
use analyzer::npu::systems;
use leptos::prelude::*;

use crate::state::AppCtx;

/// 顶栏:模型 / 系统 / 精度 / TP 选择器(横排)。
#[component]
pub fn TopBar() -> impl IntoView {
    let ctx = use_context::<AppCtx>().expect("AppCtx 已注入");
    view! {
        <div class="topbar">
            <label class="field">
                <span>"模型"</span>
                <SelectSignal
                    value=ctx.model_key
                    options=models::all().map(|m| m.name).chain(["自定义…(Task 14)"]).collect()
                />
            </label>
            <label class="field">
                <span>"系统"</span>
                <SelectSignal
                    value=ctx.system_key
                    options=systems::all()
                        .map(|s: NpuSpec| s.name)
                        .chain(["自定义…(Task 14)"])
                        .collect()
                />
            </label>
            <label class="field">
                <span>"精度"</span>
                <select on:input=move |ev| {
                    let v = event_target_value(&ev);
                    let b = match v.as_str() {
                        "fp8" => Some(Bits::Fp8),
                        "int4" => Some(Bits::Int4),
                        "bf16" => Some(Bits::Bf16),
                        _ => None,
                    };
                    if let Some(b) = b { ctx.bits.set(b); }
                }>
                    <option value="bf16" selected=true>"bf16"</option>
                    <option value="fp8">"fp8"</option>
                    <option value="int4">"int4"</option>
                </select>
            </label>
            <label class="field">
                <span>"TP"</span>
                <select on:input=move |ev| {
                    if let Ok(v) = event_target_value(&ev).parse::<u32>() {
                        ctx.tp.set(v);
                    }
                }>
                    {[1u32, 2, 4, 8].map(|t| {
                        let sel = t == 1;
                        view! {
                            <option value=t.to_string() selected=sel>{t.to_string()}</option>
                        }
                    }).collect_view()}
                </select>
            </label>
        </div>
    }
}

/// 通用下拉:绑定 `RwSignal<&'static str>`,选中项高亮,禁用态占位。
#[component]
fn SelectSignal(value: RwSignal<&'static str>, options: Vec<&'static str>) -> impl IntoView {
    view! {
        <select on:input=move |ev| {
            let v = event_target_value(&ev);
            if let Some(opt) = options.iter().find(|o| o.to_string() == v) {
                value.set(opt);
            }
        }>
            {options
                .iter()
                .filter(|o| !o.contains("自定义"))
                .map(|o| {
                    let sel = *o == value.get();
                    view! { <option value=*o selected=sel>{*o}</option> }
                })
                .collect_view()}
            {options
                .iter()
                .filter(|o| o.contains("自定义"))
                .map(|_| {
                    view! { <option disabled=true>"自定义…(Task 14)"</option> }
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
    view! {
        <div class="numfield">
            <label>
                <span class="numlabel">{label}</span>
                <input type="number"
                    min=min.to_string() max=max.to_string() step=step.to_string()
                    prop:value=move || value.get().to_string()
                    on:input=move |ev| {
                        if let Ok(v) = event_target_value(&ev).parse::<u64>() { set(v); }
                    }
                />
            </label>
            <input type="range"
                min=min.to_string() max=max.to_string() step=step.to_string()
                prop:value=move || value.get().to_string()
                on:input=move |ev| {
                    if let Ok(v) = event_target_value(&ev).parse::<u64>() { set(v); }
                }
            />
        </div>
    }
}
