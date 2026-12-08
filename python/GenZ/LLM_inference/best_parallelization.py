import pandas as pd
from .._bridge import call
from .._native_loader import native
from ..Models import get_configs


def factors(n):
    if native is not None:
        return native.factors(n)
    return call("factors", n=int(n))


def get_various_parallelization(model="llama2_7b", total_nodes=8):
    if native is not None:
        cfg = get_configs(model)
        if total_nodes < 1:
            raise ValueError("total_nodes must be positive")
        return set(
            native.candidates(
                cfg.num_attention_heads, cfg.num_decoder_layers, total_nodes
            )
        )
    return {
        tuple(pair)
        for pair in reversed(call("parallelism", model=model, total_nodes=total_nodes))
    }


def _search(command, args):
    pairs = list(get_various_parallelization(args["model"], args["total_nodes"]))
    rows = call(command, **args, candidate_order=pairs)
    columns = (["batch"] if command == "pareto" else []) + [
        "micro batch",
        "TP",
        "PP",
        "Latency(ms)",
        "Tokens/s",
    ]
    return pd.DataFrame(rows, columns=columns, index=[r["_index"] for r in rows])


def get_best_parallelization_strategy(
    stage="decode",
    model="llama2_7b",
    total_nodes=8,
    batch_size=1,
    beam_size=1,
    input_tokens=2000,
    output_tokens=256,
    system_name={
        "Flops": 200,
        "Memory_size": 32,
        "Memory_BW": 1000,
        "ICN": 300,
        "real_values": True,
    },
    bits="bf16",
    debug=False,
):
    return _search("best", locals())


def get_pareto_optimal_performance(
    stage="decode",
    model="llama2_7b",
    total_nodes=8,
    batch_list=1,
    beam_size=1,
    input_tokens=2000,
    output_tokens=256,
    system_name={
        "Flops": 200,
        "Memory_size": 32,
        "Memory_BW": 1000,
        "ICN": 300,
        "real_values": True,
    },
    bits="bf16",
    debug=False,
):
    return _search("pareto", locals())
