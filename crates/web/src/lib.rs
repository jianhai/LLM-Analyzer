pub mod app;
pub mod charts;
pub mod clipboard;
pub mod echart;
pub mod editors;
pub mod fmt;
pub mod panels;
pub mod presets;
pub mod state;
pub mod summary;

pub use app::App;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn mount() {
    leptos::mount::mount_to_body(App);
}

#[cfg(test)]
mod tests {
    use analyzer::model::models;
    use analyzer::npu::systems;
    use analyzer::{analyze, Analysis, Bits};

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

    #[test]
    fn fmt_helpers() {
        assert_eq!(crate::fmt::ms(0.25), "250 µs");
        assert_eq!(crate::fmt::gb(2.0 * 1024.0 * 1024.0 * 1024.0), "2.00 GiB");
        assert_eq!(crate::fmt::tps(9876.0), "9,876");
    }
}
