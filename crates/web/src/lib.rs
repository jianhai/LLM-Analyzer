use leptos::prelude::*;

#[component]
pub fn App() -> impl IntoView {
    let (n, set_n) = create_signal(0u32);
    view! {
        <h1>"LLM Roofline Analyzer"</h1>
        <button on:click=move |_| set_n.update(|x| *x += 1)>{move || n.get()}</button>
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
