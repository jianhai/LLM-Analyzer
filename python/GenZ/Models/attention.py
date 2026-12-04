from __future__ import annotations
from ._blocks import block, native, attention_geometry
from .default_models import ModelConfig
from ..parallelism import ParallelismConfig


def mha_flash_attention_prefill(
    model_config: ModelConfig,
    parallelism_config: ParallelismConfig,
    input_sequence_length: int,
):
    if native is None:
        return block("attention", "prefill", locals())
    return attention_geometry(
        model_config.hidden_size,
        model_config.num_attention_heads,
        model_config.num_key_value_heads,
        model_config.head_dim,
    ).rows(
        "attention",
        "prefill",
        parallelism_config.tensor_parallel,
        parallelism_config.expert_parallel,
        parallelism_config.sequence_parallel,
        input_sequence_length,
    )


def mha_flash_attention_decode(
    model_config: ModelConfig,
    parallelism_config: ParallelismConfig,
    input_sequence_length: int,
    output_gen_tokens: int,
):
    if native is None:
        return block("attention", "decode", locals())
    return attention_geometry(
        model_config.hidden_size,
        model_config.num_attention_heads,
        model_config.num_key_value_heads,
        model_config.head_dim,
    ).rows(
        "attention",
        "decode",
        parallelism_config.tensor_parallel,
        parallelism_config.expert_parallel,
        parallelism_config.sequence_parallel,
        input_sequence_length,
        output_gen_tokens,
    )


def mha_flash_attention_chunked(
    model_config: ModelConfig,
    parallelism_config: ParallelismConfig,
    chunk_size: int,
    prefill_kv_sizes: list[int, int],
    decode_kv_sizes: list[int],
):
    if native is None:
        return block("attention", "chunked", locals())
    return attention_geometry(
        model_config.hidden_size,
        model_config.num_attention_heads,
        model_config.num_key_value_heads,
        model_config.head_dim,
    ).rows(
        "attention",
        "chunked",
        parallelism_config.tensor_parallel,
        parallelism_config.expert_parallel,
        parallelism_config.sequence_parallel,
        chunk_size,
        0,
        prefill_kv_sizes,
        decode_kv_sizes,
    )
