from copy import copy
from functools import lru_cache
from typing import Optional
import pandas as pd
from ..npu import NPU
from .._bridge import call
from .._native_loader import native
from ..unit import Unit

unit = Unit()


class RuntimeBreakdown:
    def __init__(self):
        # Blockwise
        self.Embedding: float = 0
        self.MHA: float = 0
        self.FFN: float = 0
        self.Collective: float = 0
        # Smaller Layers
        self.LA_layers: float = 0
        self.QKVO_layers: float = 0
        self.FFN_layers: float = 0
        # Others
        self.Softmax: float = 0
        self.AR_time: float = 0
        self.A2A_time: float = 0
        self.Send_Recv_time: float = 0
        self.Mamba_time: float = 0

    def __repr__(self):
        variables = vars(self)
        return ", ".join(f"{name}: {value}" for name, value in variables.items())

    def to_dict(self):
        return vars(self)


class ModelingOutput(dict):
    Latency: float = 0
    Throughput: float = 0
    Runtime_breakdown: Optional[RuntimeBreakdown] = None
    is_offload: Optional[bool] = False
    model_df: Optional[pd.DataFrame] = None
    summary_table: Optional[pd.DataFrame] = None
    tokens_generated: Optional[int] = 0


def get_offload_system(system, total_memory_req, debug):
    capacity = system.off_chip_mem_size / (2**20)
    if debug:
        external = system.get_external_mem_bw() if system.external_mem_bw else 128
        print(
            f"Total Memory Req:{total_memory_req / 1024}GB, Total device mem:{capacity / 1024}GB, Mem Offload:{(total_memory_req - capacity) / 1024}GB @ {external} GB/s"
        )
    if total_memory_req > capacity:
        if native is None:
            config = call("offload", system_name=system, required_mb=total_memory_req)
            bw = config["offchip_mem_bw"]
        else:
            bw = native.offload_bandwidth(
                total_memory_req,
                capacity,
                system.offchip_mem_bw / (2**30),
                system.get_external_mem_bw(),
            )
        system.set_offchip_mem_bw(bw)
        if debug:
            print(f"New BW:{bw}")
    return system


@lru_cache(maxsize=64)
def _preset(flops, memory, bandwidth, link, latency):
    return NPU(
        unit=unit,
        frequency=1000,
        flops=flops,
        off_chip_mem_size=memory * 1024,
        offchip_mem_bw=bandwidth,
        external_mem_bw=128,
        interchip_link_bw=link,
        interchip_link_latency=latency,
    )


def get_inference_system(
    system_name="A100_40GB_GPU",
    bits="bf16",
    ceff=1,
    meff=1,
    collective_strategy="GenZ",
    network_config=None,
    parallelism_hierarchy="TP{1}_EP{1}_PP{1}",
    **kwargs,
):
    if isinstance(system_name, str):
        from Systems.system_configs import system_configs

        if system_name not in system_configs:
            system_configs.update(call("systems"))
        if system_name not in system_configs:
            raise ValueError(f"Unknown system {system_name}") from None
        system_name = system_configs[system_name]
    if isinstance(system_name, NPU):
        system = system_name
    elif isinstance(system_name, dict) and system_name.get("real_values"):
        system = copy(
            _preset(
                system_name.get("Flops", 320),
                system_name.get("Memory_size", 2000),
                system_name.get("Memory_BW", 40),
                system_name.get("ICN", 150),
                system_name.get("ICN_LL", 1),
            )
        )
    else:
        system = NPU.from_dict(call("npu", system_name=system_name))
    system.bits = bits
    system.compute_efficiency, system.memory_efficiency = ceff, meff
    system.collective_strategy, system.network_config = (
        collective_strategy,
        network_config,
    )
    system.parallelism_hierarchy = parallelism_hierarchy
    return system
