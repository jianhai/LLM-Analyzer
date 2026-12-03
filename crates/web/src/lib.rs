use leptos::prelude::*;

pub mod echart;

use echart::EChart;
use serde_json::json;

#[component]
pub fn App() -> impl IntoView {
    // 演示:滑块 n → 折线图 y=2x 与 y=x^2(0..n)
    let (n, set_n) = create_signal(6u32);
    let option = Memo::new(move |_| {
        let n = n.get() as f64;
        let xs: Vec<f64> = (0..=n as usize).map(|i| i as f64).collect();
        let lin: Vec<f64> = xs.iter().map(|x| 2.0 * x).collect();
        let sq: Vec<f64> = xs.iter().map(|x| x * x).collect();
        serde_wasm_bindgen::to_value(&json!({
            "tooltip": {},
            "legend": { "data": ["y=2x", "y=x^2"] },
            "xAxis": { "type": "category", "data": xs },
            "yAxis": { "type": "value" },
            "series": [
                { "name": "y=2x", "type": "line", "data": lin },
                { "name": "y=x^2", "type": "line", "data": sq }
            ]
        }))
        .ok()
    });
    view! {
        <h1>"LLM Roofline Analyzer"</h1>
        <label>"n = " {move || n.get()}</label>
        <input type="range" min="1" max="20"
            prop:value=move || n.get().to_string()
            on:input=move |ev| {
                if let Ok(v) = event_target_value(&ev).parse::<u32>() { set_n.set(v); }
            }
        />
        <EChart id="demo".to_string() option/>
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn mount() {
    leptos::mount::mount_to_body(App);
}

#[cfg(test)]
mod tests {
    use analyzer::{analyze, Analysis, Bits};
    use analyzer::model::models;
    use analyzer::npu::systems;

    #[test]
    fn analyzer_runs_on_host() {
        // wasm 之外先验证链接
        let r = analyze(
            models::get("meta-llama/Llama-3.1-8B").unwrap(),
            &systems::get("H100_GPU").unwrap(),
            &Analysis {
                batch_size: 1,
                input_tokens: 2048,
                output_tokens: 256,
                tp: 1,
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        assert!(r.ttft_ms > 0.0);
    }
}
