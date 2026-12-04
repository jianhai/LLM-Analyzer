from .._bridge import run_model


def chunked_modeling(
    model="BERT",
    prefill_kv_sizes=[(1024, 511)],
    decode_kv_sizes=[1600, 1601, 1602],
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
    ceff=None,
    meff=None,
):
    return run_model("chunked", locals())
