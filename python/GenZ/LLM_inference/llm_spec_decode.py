from .._bridge import call, run_model
from .._native_loader import native


def spec_prefill_modeling(
    model="meta-llama/Llama-3.1-70B",
    draft_model="meta-llama/meta-llama-3.1-8b",
    batch_size=1,
    input_tokens=1024,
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
    return run_model("prefill", locals(), "spec_prefill")


def spec_decode_modeling(
    model="meta-llama/Llama-3.1-70B",
    draft_model="meta-llama/meta-llama-3.1-8b",
    batch_size=1,
    input_tokens=1024,
    output_tokens=1024,
    token_acceptance_rate=0.7,
    num_parallel_tokens=8,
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
    draft_system_config=None,
):
    return run_model("decode", locals(), "spec_decode")


def expected_tokens(N: int, x: float):
    if native is not None:
        if N < 1:
            raise ValueError("N must be positive")
        return native.expected_tokens(N, x)
    return call("expected_tokens", n=N, probability=x)
