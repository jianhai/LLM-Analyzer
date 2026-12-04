import json
from pathlib import Path
from .._bridge import call
from .._native_loader import native


def divide_npus_count(network_config, parallelism_sizes):
    if native is not None:
        return native.divide_nodes(network_config["npus_count"], parallelism_sizes)
    return tuple(
        call(
            "divide_npus_count",
            npus_count=network_config["npus_count"],
            sizes=parallelism_sizes,
        )
    )


def merge_parallelism_hierarchy(parallelism_hierarchy, merge_dim="EP", merge_into="TP"):
    if native is not None:
        return native.merge_hierarchy(parallelism_hierarchy, merge_dim, merge_into)
    return call("merge_hierarchy", **locals())


def get_network_config(network_config, parallelism_hierarchy, parallelism):
    if native is not None:
        return native.select_network(
            json.dumps(network_config), parallelism_hierarchy, parallelism
        )
    return call("network", **locals())


def replace_collective_implementation(file_path, new_value):
    path = Path(file_path)
    config = json.loads(path.read_text())
    for k in (
        "all-reduce-implementation",
        "all-gather-implementation",
        "reduce-scatter-implementation",
    ):
        config[k] = new_value
    path.write_text(json.dumps(config, indent=4))


def get_astrasim_collective_time(
    collective_size,
    collective_type,
    system=None,
    network_config=None,
    load_imbalance=None,
):
    codes = {"ALLREDUCE": 1, "ALLTOALL": 2, "ALLGATHER": 3, "REDUCESCATTER": 4}
    return call(
        "astra",
        op=codes[collective_type],
        bytes=collective_size,
        system_name=system,
        network_config=network_config,
        load_imbalance=load_imbalance,
    )
