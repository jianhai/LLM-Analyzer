from .._bridge import run_model


def prefill_modeling(
    model="BERT",
    batch_size=1,
    input_tokens=4096,
    system_name="A100_40GB_GPU",
    system_eff=1,
    bits="bf16",
    debug=False,
    model_profiling=False,
    tensor_parallel=1,
    pipeline_parallel=1,
    expert_parallel=1,
    collective_strategy="GenZ",
    network_config=None,
    parallelism_hierarchy="TP{1}_EP{1}_PP{1}",
    model_offload=False,
):
    return run_model("prefill", locals())
