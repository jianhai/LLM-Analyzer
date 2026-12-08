import ast
import csv
from functools import lru_cache
import io
import json

from .._bridge import call
from .._native_loader import native
from .utils import OpType, ResidencyInfo, CollectiveType


def block(component, stage, values):
    params = dict(values)
    model = params.pop("model_config")
    parallel = vars(params.pop("parallelism_config"))
    tokens = params.pop("chunk_size", params.pop("input_sequence_length", 1))
    output = params.pop("output_gen_tokens", 0)
    data = call(
        "components",
        model=model,
        component=component,
        stage=stage,
        input_tokens=tokens,
        output_tokens=output,
        **parallel,
        **params,
    )
    result = []
    for record in list(csv.reader(io.StringIO(data)))[1:]:
        if record[-1] == "12":
            result.append(
                [
                    record[0],
                    record[1],
                    ast.literal_eval(record[2]),
                    *map(int, record[3:]),
                ]
            )
        else:
            result.append([record[0], *map(int, record[1:])])
    return result


if native is not None:

    def enum_table(enum):
        return tuple(enum._value2member_map_.get(i) for i in range(max(enum) + 1))

    native.set_codes(
        enum_table(OpType), enum_table(ResidencyInfo), enum_table(CollectiveType)
    )


@lru_cache(maxsize=256)
def attention_geometry(hidden_size, num_attention_heads, num_key_value_heads, head_dim):
    return native.Blocks(json.dumps(locals()))


@lru_cache(maxsize=256)
def ffn_geometry(
    hidden_size,
    intermediate_size,
    num_ffi,
    num_experts,
    expert_top_k,
    moe_intermediate_size,
    n_shared_experts,
    shared_expert_intermediate_size,
    ffn_implementation,
):
    return native.Blocks(json.dumps(locals()))


@lru_cache(maxsize=128)
def mamba_geometry(
    hidden_size, mamba_d_state, mamba_d_conv, mamba_expand, mamba_dt_rank
):
    return native.Blocks(json.dumps(locals()))
