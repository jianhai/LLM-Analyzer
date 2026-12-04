from __future__ import annotations
from ._blocks import block, native
from .default_models import ModelConfig
from ..parallelism import ParallelismConfig


def input_embedding(
    model_config: ModelConfig,
    parallelism_config: ParallelismConfig,
    input_sequence_length: int,
):
    if native is None:
        return block("input_embedding", "prefill", locals())
    return native.embedding(
        model_config.hidden_size,
        model_config.vocab_size,
        parallelism_config.tensor_parallel * parallelism_config.expert_parallel,
        parallelism_config.sequence_parallel,
        input_sequence_length,
        False,
    )


def output_embedding(
    model_config: ModelConfig,
    parallelism_config: ParallelismConfig,
    input_sequence_length: int,
):
    if native is None:
        return block("output_embedding", "prefill", locals())
    return native.embedding(
        model_config.hidden_size,
        model_config.vocab_size,
        parallelism_config.tensor_parallel * parallelism_config.expert_parallel,
        parallelism_config.sequence_parallel,
        input_sequence_length,
        True,
    )
