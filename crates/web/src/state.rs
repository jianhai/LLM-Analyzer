use analyzer::{analyze, Analysis, AnalysisError, Bits, ModelConfig, NpuSpec, Report};
use analyzer::model::models;
use analyzer::npu::systems;
use leptos::prelude::*;

/// 全局应用状态,在 App 根 provide_context 注入。
#[derive(Clone)]
pub struct AppCtx {
    pub model_key: RwSignal<&'static str>,
    pub system_key: RwSignal<&'static str>,
    /// Some 时覆盖 model_key(Task 14 自定义模型用)。
    pub custom_model: RwSignal<Option<ModelConfig>>,
    /// Some 时覆盖 system_key(Task 14 自定义系统用)。
    pub custom_system: RwSignal<Option<NpuSpec>>,
    pub batch: RwSignal<u64>,
    pub in_len: RwSignal<u64>,
    pub out_len: RwSignal<u64>,
    pub tp: RwSignal<u32>,
    pub bits: RwSignal<Bits>,
}

impl AppCtx {
    pub fn new() -> Self {
        Self {
            model_key: RwSignal::new("meta-llama/Llama-3.1-8B"),
            system_key: RwSignal::new("H100_GPU"),
            custom_model: RwSignal::new(None),
            custom_system: RwSignal::new(None),
            batch: RwSignal::new(8),
            in_len: RwSignal::new(2048),
            out_len: RwSignal::new(256),
            tp: RwSignal::new(1),
            bits: RwSignal::new(Bits::Bf16),
        }
    }

    /// 当前生效的模型(自定义优先)。
    pub fn model(&self) -> ModelConfig {
        self.custom_model.get().unwrap_or_else(|| {
            *models::get(self.model_key.get()).expect("model_key 在静态表内")
        })
    }

    /// 当前生效的系统(自定义优先)。
    pub fn system(&self) -> NpuSpec {
        self.custom_system
            .get()
            .unwrap_or_else(|| systems::get(self.system_key.get()).expect("system_key 在静态表内"))
    }

    /// 分析结果 Memo:Err(AnalysisError) → 中文字符串。
    pub fn report(&self) -> Memo<Result<Report, String>> {
        let ctx = self.clone();
        Memo::new(move |_| {
            let m = ctx.model();
            let s = ctx.system();
            let a = Analysis {
                batch_size: ctx.batch.get(),
                input_tokens: ctx.in_len.get(),
                output_tokens: ctx.out_len.get(),
                tp: ctx.tp.get(),
                bits: ctx.bits.get(),
            };
            analyze(&m, &s, &a).map_err(|e| err_zh(&e))
        })
    }
}

fn err_zh(e: &AnalysisError) -> String {
    match e {
        AnalysisError::InvalidConfig { field, reason } => {
            format!("参数无效:字段「{field}」— {reason}")
        }
        AnalysisError::Overflow { field } => {
            format!("计算溢出:字段「{field}」的数值过大,请减小规模")
        }
    }
}
