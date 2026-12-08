import numpy as np
import math
from GenZ.unit import Unit
import json


class NPU(object):
    compute_multiplier = {
        "w4a8c8": 0.5,
        "int8": 0.5,
        "bf16": 1,
        "f32": 2,
        "int4": 0.25,
        "int2": 0.125,
        "fp8": 0.5,
        "fp6": 0.5,
        "fp4": 0.25,
    }
    mem_multiplier = {
        "w4a8c8": 1,
        "int8": 1,
        "bf16": 2,
        "f32": 4,
        "int4": 0.5,
        "int2": 0.25,
        "fp8": 1,
        "fp6": 0.75,
        "fp4": 0.5,
    }

    def __init__(
        self,
        unit=None,
        flops=123,
        mxu_shape=None,
        onchip_mem_bw=18000,
        on_chip_mem_size=float("Inf"),
        offchip_mem_bw=900,
        off_chip_mem_size=float("Inf"),
        external_mem_bw=0,
        frequency=940,
        bits="bf16",
        compute_efficiency=1,
        memory_efficiency=1,
        comm_efficiency=1,
        interchip_link_bw=25,
        num_nodes=1,
        interchip_link_latency=1.9,
        compute_engine="GenZ",  # GenZ or Scale-sim or real-HW or profiled-ops
        collective_strategy="GenZ",  # GenZ or ASTRA-SIM or profiled-ops
        topology="FullyConnected",
        parallelism_hierarchy="TP{1}_EP{1}_PP{1}",
        network_config=None,
        gear_params=None,
        system_name=None,
        w4a8c8_compute_dtype=None,
    ):

        if unit is None:
            self.unit = Unit()
        else:
            self.unit = unit

        self.flops = self.unit.unit_to_raw(flops, type="C")
        self.op_per_sec = self.flops / 2

        self.frequency = self.unit.unit_to_raw(frequency, type="F")
        self.onchip_mem_bw = self.unit.unit_to_raw(onchip_mem_bw, type="BW")
        self.offchip_mem_bw = self.unit.unit_to_raw(offchip_mem_bw, type="BW")
        self.interchip_link_bw = self.unit.unit_to_raw(interchip_link_bw, type="BW")
        self.interchip_link_latency = interchip_link_latency * 1e-6  ## us
        self.external_mem_bw = self.unit.unit_to_raw(external_mem_bw, type="BW")
        self.on_chip_mem_size = self.unit.unit_to_raw(on_chip_mem_size, type="M")
        self.on_chip_mem_left_size = self.unit.unit_to_raw(on_chip_mem_size, type="M")
        self.off_chip_mem_size = self.unit.unit_to_raw(off_chip_mem_size, type="M")
        self.compute_efficiency = compute_efficiency
        self.memory_efficiency = memory_efficiency
        self.comm_efficiency = comm_efficiency
        self.mxu_shape = mxu_shape

        self.compute_engine = compute_engine
        assert self.compute_engine.lower() in [
            "genz",
            "scale-sim",
            "real-hw",
            "profiled-ops",
        ], "Invalid compute_engine. Must be one of: GenZ, Scale-sim, real-HW"

        self.collective_strategy = collective_strategy
        assert self.collective_strategy in ["GenZ", "ASTRA-SIM", "profiled-ops"], (
            "Invalid collective_strategy. Must be one of: GenZ, ASTRA-SIM, profiled-ops"
        )
        self.system_name = system_name
        if self.compute_engine == "profiled-ops":
            from ._bridge import call

            self._profiled_bits = bits
            spec = call("sdk", method="spec", hardware=system_name)
            self.offchip_mem_bw = spec["mem_bw"]
            self.off_chip_mem_size = spec["mem_capacity"]
        self.num_nodes = num_nodes
        self.topology = topology
        self.bits = bits
        self.w4a8c8_compute_dtype = w4a8c8_compute_dtype
        self.parallelism_hierarchy = parallelism_hierarchy  ## TP{1}_EP{1}_PP{1}
        self.network_config = network_config
        if gear_params:
            self.gear_r = gear_params["r"]
            self.gear_s = gear_params["s"]
            self.gear_b = gear_params["b"]
            self.quantization_type = "gear"
        else:
            self.quantization_type = None

    def __str__(self):
        unit = Unit()
        a = f"Accelerator OPS: {unit.raw_to_unit(self.flops, type='C')} TOPS , Freq = {unit.raw_to_unit(self.frequency, type='F')} GHz, Num Nodes = {self.num_nodes} \n"
        b = f"On-Chip mem size: {unit.raw_to_unit(self.on_chip_mem_size, type='M')} MB , Off-chip mem size:{unit.raw_to_unit(self.off_chip_mem_size, type='M')} MB\n"
        c = f"On-Chip mem BW: {unit.raw_to_unit(self.onchip_mem_bw, type='BW')} GB/s , Off-chip mem BW:{unit.raw_to_unit(self.offchip_mem_bw, type='BW')} GB/s, External-mem BW:{unit.raw_to_unit(self.external_mem_bw, type='BW')} GB/s,\n"
        return a + b + c

    def get_params(self):
        unit = Unit()
        a = f"Accelerator OPS: {unit.raw_to_unit(self.flops, type='C')} TOPS , Freq = {unit.raw_to_unit(self.frequency, type='F')} GHz, Num Nodes = {self.num_nodes}"
        b = f" Off-chip mem size:{unit.raw_to_unit(self.off_chip_mem_size, type='M') / 1024} GB "
        c = f" Off-chip mem BW:{unit.raw_to_unit(self.offchip_mem_bw, type='BW')} GB/s, External-mem BW:{unit.raw_to_unit(self.external_mem_bw, type='BW')} GB/s"
        return a + b + c

    @classmethod
    def from_dict(cls, config_dict):
        init_params = cls.__init__.__code__.co_varnames[
            1 : cls.__init__.__code__.co_argcount
        ]
        filtered_params = {k: v for k, v in config_dict.items() if k in init_params}
        return cls(**{k: v for k, v in filtered_params.items() if v is not None})

    @classmethod
    def from_json(cls, json_str):
        config_dict = json.loads(json_str)
        return cls.from_dict(config_dict)

    def set_onchip_mem_bw(self, onchip_mem_bw):
        self.onchip_mem_bw = self.unit.unit_to_raw(onchip_mem_bw, type="BW")

    def set_offchip_mem_bw(self, offchip_mem_bw):
        self.offchip_mem_bw = self.unit.unit_to_raw(offchip_mem_bw, type="BW")

    def get_offchip_mem_bw(self):
        return self.unit.raw_to_unit(self.offchip_mem_bw, type="BW")

    def get_external_mem_bw(self):
        return self.unit.raw_to_unit(self.external_mem_bw, type="BW")

    def get_interchip_link_bw(self):
        return self.unit.raw_to_unit(self.interchip_link_bw, type="BW")

    def get_off_chip_mem_size(self):
        return self.unit.raw_to_unit(self.off_chip_mem_size, type="M")

    def claim_onchip_mem(self, data_sz):
        if data_sz > self.on_chip_mem_left_size:
            raise ValueError(
                f"Not enough on-chip memory: Need {data_sz}, only has {self.on_chip_mem_size}"
            )
        self.on_chip_mem_left_size -= data_sz
        return self.on_chip_mem_left_size

    def release_onchip_mem(self, data_sz):
        self.on_chip_mem_left_size = max(
            self.on_chip_mem_size, data_sz + self.on_chip_mem_left_size
        )
        return self.on_chip_mem_left_size

    def get_bit_multiplier(self, type="C", data="w", operators=None):
        bits = self.bits.lower()
        if type == "C":
            if bits == "w4a8c8" and self.w4a8c8_compute_dtype == "fp16":
                return 1
            return self.compute_multiplier[bits]
        elif type == "M":
            if bits == "w4a8c8" and data == "w":
                return 0.5
            if self.quantization_type == "gear":
                if data == "k" or data == "v":
                    # print(
                    #     f"Quantized KV bits: {self.mem_multiplier[self.gear_b]}",
                    #     f"Sparsity bits:{(self.gear_s/100) * self.mem_multiplier[self.bits]}",
                    #     f"Operators: ", operators,
                    #     f"Low Rank Bits: {((np.prod(operators[:-2])/np.prod(operators)) * (operators[-2]*self.gear_r + operators[-1]*self.gear_r) * self.mem_multiplier[self.bits])}")

                    return (
                        self.mem_multiplier[self.gear_b]
                        + (self.gear_s / 100) * self.mem_multiplier[bits]
                        + (
                            (np.prod(operators[:-2]) / np.prod(operators))
                            * (
                                operators[-2] * self.gear_r
                                + operators[-1] * self.gear_r
                            )
                            * self.mem_multiplier[bits]
                        )
                    )
            return self.mem_multiplier[bits]

    def _wire(self):
        # Rust NPU inputs use TFLOP/s, MiB, GiB/s, MHz and microseconds.
        mb, gb = 2**20, 2**30
        return dict(
            flops=self.flops / 1e12,
            frequency=self.frequency / 1e6,
            onchip_mem_bw=self.onchip_mem_bw / gb,
            offchip_mem_bw=self.offchip_mem_bw / gb,
            on_chip_mem_size=self.on_chip_mem_size / mb,
            off_chip_mem_size=self.off_chip_mem_size / mb,
            external_mem_bw=self.external_mem_bw / gb,
            bits=self.bits,
            w4a8c8_compute_dtype=self.w4a8c8_compute_dtype,
            profiled_bits=getattr(self, "_profiled_bits", None),
            interchip_link_bw=self.interchip_link_bw / gb,
            interchip_link_latency=self.interchip_link_latency * 1e6,
            compute_efficiency=self.compute_efficiency,
            memory_efficiency=self.memory_efficiency,
            comm_efficiency=self.comm_efficiency,
            collective_strategy=self.collective_strategy,
            compute_engine=self.compute_engine,
            mxu_shape=self.mxu_shape or [],
            gear_params=dict(r=self.gear_r, s=self.gear_s, b=self.gear_b)
            if self.quantization_type == "gear"
            else None,
            system_name=self.system_name,
            network_config=self.network_config,
            num_nodes=self.num_nodes,
            topology=self.topology,
            parallelism_hierarchy=self.parallelism_hierarchy,
            scale_sim_csv=getattr(self, "scale_sim_csv", None),
        )
