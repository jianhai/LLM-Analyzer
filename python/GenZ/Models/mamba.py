from __future__ import annotations
from ._blocks import block, native, mamba_geometry
from .default_models import ModelConfig
from ..parallelism import ParallelismConfig


def mamda_ssn_slow(
    model_config: ModelConfig,
    parallelism_config: ParallelismConfig,
    input_sequence_length: int,
):
    if native is None:
        return block("mamba", "prefill", locals())[4:11]
    return mamba_geometry(
        model_config.hidden_size,
        model_config.mamba_d_state,
        model_config.mamba_d_conv,
        model_config.mamba_expand,
        model_config.mamba_dt_rank,
    ).rows(
        "mamba",
        "prefill",
        parallelism_config.tensor_parallel,
        parallelism_config.expert_parallel,
        parallelism_config.sequence_parallel,
        input_sequence_length,
    )[4:11]


def mamba_prefill(
    model_config: ModelConfig,
    parallelism_config: ParallelismConfig,
    input_sequence_length: int,
):
    if native is None:
        return block("mamba", "prefill", locals())
    return mamba_geometry(
        model_config.hidden_size,
        model_config.mamba_d_state,
        model_config.mamba_d_conv,
        model_config.mamba_expand,
        model_config.mamba_dt_rank,
    ).rows(
        "mamba",
        "prefill",
        parallelism_config.tensor_parallel,
        parallelism_config.expert_parallel,
        parallelism_config.sequence_parallel,
        input_sequence_length,
    )


def mamba_decode(
    model_config: ModelConfig,
    parallelism_config: ParallelismConfig,
    input_sequence_length: int,
):
    if native is None:
        return block("mamba", "decode", locals())
    return mamba_geometry(
        model_config.hidden_size,
        model_config.mamba_d_state,
        model_config.mamba_d_conv,
        model_config.mamba_expand,
        model_config.mamba_dt_rank,
    ).rows(
        "mamba",
        "decode",
        parallelism_config.tensor_parallel,
        parallelism_config.expert_parallel,
        parallelism_config.sequence_parallel,
        input_sequence_length,
    )
