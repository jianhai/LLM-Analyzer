from __future__ import annotations
from ._blocks import block, native, ffn_geometry
from .default_models import ModelConfig
from ..parallelism import ParallelismConfig


def ffn_prefill(
    model_config: ModelConfig,
    parallelism_config: ParallelismConfig,
    input_sequence_length: int,
):
    if native is None:
        return block("ffn", "prefill", locals())
    return ffn_geometry(
        model_config.hidden_size,
        model_config.intermediate_size,
        model_config.num_ffi,
        model_config.num_experts,
        model_config.expert_top_k,
        model_config.moe_intermediate_size,
        model_config.n_shared_experts,
        model_config.shared_expert_intermediate_size,
        model_config.ffn_implementation,
    ).rows(
        "ffn",
        "prefill",
        parallelism_config.tensor_parallel,
        parallelism_config.expert_parallel,
        parallelism_config.sequence_parallel,
        input_sequence_length,
    )


def ffn_decode(model_config: ModelConfig, parallelism_config: ParallelismConfig):
    if native is None:
        return block("ffn", "decode", locals())
    return ffn_geometry(
        model_config.hidden_size,
        model_config.intermediate_size,
        model_config.num_ffi,
        model_config.num_experts,
        model_config.expert_top_k,
        model_config.moe_intermediate_size,
        model_config.n_shared_experts,
        model_config.shared_expert_intermediate_size,
        model_config.ffn_implementation,
    ).rows(
        "ffn",
        "decode",
        parallelism_config.tensor_parallel,
        parallelism_config.expert_parallel,
        parallelism_config.sequence_parallel,
        1,
    )


def deepseek_ffn_prefill(
    model_config: ModelConfig,
    parallelism_config: ParallelismConfig,
    input_sequence_length: int,
):
    if native is None:
        return block("deepseek_ffn", "prefill", locals())
    return ffn_geometry(
        model_config.hidden_size,
        model_config.intermediate_size,
        model_config.num_ffi,
        model_config.num_experts,
        model_config.expert_top_k,
        model_config.moe_intermediate_size,
        model_config.n_shared_experts,
        model_config.shared_expert_intermediate_size,
        model_config.ffn_implementation,
    ).rows(
        "deepseek_ffn",
        "prefill",
        parallelism_config.tensor_parallel,
        parallelism_config.expert_parallel,
        parallelism_config.sequence_parallel,
        input_sequence_length,
    )
