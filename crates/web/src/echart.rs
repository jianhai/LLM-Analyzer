use leptos::prelude::*;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = window)]
    fn rfChartInit(id: &str, option: &JsValue) -> bool;
    #[wasm_bindgen(js_namespace = window)]
    fn rfChartUpdate(id: &str, option: &JsValue) -> bool;
    #[wasm_bindgen(js_namespace = window)]
    fn rfChartClear(id: &str) -> bool;
    #[wasm_bindgen(js_namespace = window)]
    fn rfChartResize(id: &str) -> bool;
    #[wasm_bindgen(js_namespace = window)]
    fn rfChartDispose(id: &str) -> bool;
}

/// ECharts 容器组件。option 为已序列化的 ECharts option(serde_wasm_bindgen::to_value)。
/// id 必须页面唯一。初次挂载即渲染;option 变化走 rfChartUpdate 增量更新(不重建实例);
/// 卸载时 dispose;窗口 resize 转发给图表。
#[component]
pub fn EChart(
    id: String,
    /// 图表的可访问名称(读屏器朗读;图表本身是 canvas,没有可读文本)
    label: &'static str,
    /// 派生的 option Memo<Option<JsValue>>
    option: Memo<Option<JsValue>>,
) -> impl IntoView {
    let effect_id = id.clone();
    let resize_id = id.clone();
    let dispose_id = id.clone();

    // 首次运行先尝试 update,失败(尚未 init)则 init;后续变化增量更新。
    // Effect 在视图挂载到 DOM 后首拍运行,保证 init 时元素已存在。
    Effect::new(move |_| {
        // option 为 None(如分析出错)时清空图表,避免旧图残留
        let Some(opt) = option.get() else {
            let _ = rfChartClear(&effect_id);
            return;
        };
        if !rfChartUpdate(&effect_id, &opt) {
            let _ = rfChartInit(&effect_id, &opt);
        }
    });

    // 窗口 resize → 图表 resize
    let handle = window_event_listener(leptos::ev::resize, move |_| {
        let _ = rfChartResize(&resize_id);
    });

    on_cleanup(move || {
        handle.remove();
        let _ = rfChartDispose(&dispose_id);
    });

    view! {
        <div class="chart" id=id role="img" aria-label=label></div>
    }
}
