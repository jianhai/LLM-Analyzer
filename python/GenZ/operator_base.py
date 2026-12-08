"""Object interface to Rust operator shapes and roofline rows."""

from enum import IntEnum
from functools import cached_property
import json
import csv
import io
import math
import numpy as np
from ._native_loader import native
from ._bridge import call, restore_dimension, wire

op_type_dicts = {
    0: "FC",
    1: "CONV2D",
    2: "DWCONV",
    3: "GEMM",
    4: "Logit",
    5: "Attend",
    6: "Sync",
    9: "Logit",
    10: "Attend",
    11: "CONV1D",
    12: "Einsum",
    13: "Repeat",
    14: "EndRepeat",
    15: "Norm",
    16: "Avg",
    17: "Special_Func",
}


class Operator:
    def __init__(self, dim, density=(1.0, 1.0, 1.0)):
        self.name = dim[0]
        self.dim = [
            int(x) if isinstance(x, (int, float, np.int32, np.int64)) else x
            for x in dim[1:]
        ]
        self.density_a, self.density_w, self.density_o = density
        self._refresh_geometry()
        self.input_a, self.input_w, self.output = self.get_tensors()
        self.num_ops = self.get_num_ops()
        self.set_mem_pin(*self.get_default_mem_loc())
        if self.dim[-1] == 6:
            self.collective_type, self.num_collective_nodes = self.dim[-2], self.dim[-3]

    def _refresh_geometry(self):
        self._dimensions_seen = tuple(self.dim)
        self.__dict__.pop("_csv", None)
        self.batch = int(self.dim[0])
        self._native = None
        if native is not None:
            if self.dim[-1] == 12:
                self._native = native.NativeOperator.from_csv(self._csv, self.batch)
            else:
                self._native = native.NativeOperator(
                    self.name,
                    self.batch,
                    self.dim[1:-2],
                    int(self.dim[-2]),
                    int(self.dim[-1]),
                )
            self._shape = self._native.describe()
        else:
            self._shape = call(
                "operator", csv=self._csv, batch_size=self.batch, describe=True
            )

    def _check_geometry(self):
        if tuple(self.dim) != self._dimensions_seen:
            self._refresh_geometry()

    def __getstate__(self):
        state = vars(self).copy()
        for key in ("_native", "_dimensions_seen", "_csv", "_shape"):
            state.pop(key, None)
        return state

    def __setstate__(self, state):
        vars(self).update(state)
        if hasattr(self, "equation"):
            self._einsum_seen = self.equation, self.dimensions.copy()
            self.dim[1:3] = [self.equation, repr(self.dimensions)]
        self._refresh_geometry()

    @cached_property
    def _csv(self):
        stream = io.StringIO()
        writer = csv.writer(stream)
        writer.writerow(["Name", "M", "N", "D", "H", "Z", "Z", "T"])
        writer.writerow(
            [
                self.name,
                *(int(v) if isinstance(v, IntEnum) else v for v in self.dim[1:]),
            ]
        )
        return stream.getvalue()

    def get_default_mem_loc(self):
        return ["off"] * 3

    def set_mem_pin(self, input_a=None, input_b=None, output=None):
        for key, v in zip(
            ("input_a_loc", "input_w_loc", "output_loc"), (input_a, input_b, output)
        ):
            if v is not None:
                if v not in ("on", "off"):
                    raise ValueError(f"Unknown residency {v}")
                setattr(self, key, v)

    def set_tensor(self, input_a=None, input_w=None, output=None):
        for key, v in zip(("input_a", "input_w", "output"), (input_a, input_w, output)):
            if v is not None:
                setattr(self, key, v)

    def get_tensors(self):
        self._check_geometry()
        if self.dim[-1] in (6, 13, 14):
            return 0, 0, 0
        if self.dim[-1] == 12:
            return tuple(list(d) for d in self._shape["tensors"])
        if self._native is not None:
            return self._shape["tensors"]
        return tuple(tuple(d) for d in self._shape["tensors"])

    def get_dimensions(self):
        self._check_geometry()
        if self._native is not None and self.dim[-1] not in (6, 13, 14):
            tensors = self.get_tensors()
            return [tensors] if self.dim[-1] == 3 else tensors
        return restore_dimension(
            {
                "Dimension": self._shape["dimension"],
                "Op Type": self.get_op_type(self.dim),
            }
        )

    def get_op_type(self, dim):
        return op_type_dicts[dim[-1]]

    def get_num_ops(self):
        self._check_geometry()
        return self._shape["macs"]

    def get_effective_num_ops(self, system=None):
        return self.get_num_ops()

    def get_effective_dim_len(self):
        return self._shape["length"] or None

    def get_gemms(self):
        self._check_geometry()
        return tuple(self._shape["gemms"])

    def communication_data(self):
        self._check_geometry()
        return self._shape["communication_data"]

    def get_density_list(self):
        return [self.density_a, self.density_w, self.density_o]

    def get_loc_list(self):
        return [self.input_a_loc, self.input_w_loc, self.output_loc]

    def get_size(self, tensor):
        if isinstance(tensor, (list, tuple)):
            return math.prod(tensor)
        return tensor.prod() if hasattr(tensor, "prod") else tensor

    def get_sz_list(self):
        return list(map(self.get_size, [self.input_a, self.input_w, self.output]))

    def get_num_data(self):
        return sum(self.get_sz_list())

    def get_onchip_occupancy(self):
        return sum(
            n for n, loc in zip(self.get_sz_list(), self.get_loc_list()) if loc == "on"
        )

    def _row(self, system, unit, profile):
        self._check_geometry()
        tensors = [
            t
            if isinstance(t, (list, tuple))
            else t.reshape(-1).tolist()
            if isinstance(t, np.ndarray)
            else [t]
            for t in (self.input_a, self.input_w, self.output)
        ]
        pins = [loc == "on" for loc in self.get_loc_list()]
        if (
            self._native is not None
            and system.compute_engine.lower() == "genz"
            and system.collective_strategy == "GenZ"
        ):
            row = self._native.report(
                json.dumps(wire(system)),
                tensors,
                pins,
                profile,
                json.dumps(vars(unit)) if unit is not None else None,
            )
        else:
            row = call(
                "operator",
                csv=self._csv,
                batch_size=self.batch,
                system_name=system,
                tensors=tensors,
                pins=pins,
                model_characterstics=profile,
                unit=unit,
            )
        row["Layer Name"] = self.name
        row["Dimension"] = restore_dimension(row)
        if "C Effcy" in row:
            row["C Effcy"] = system.compute_efficiency
        return row

    def get_model_characterstics(self, system, unit=None):
        return self._row(system, unit, True)

    def get_roofline(self, system, unit=None):
        return self._row(system, unit, False)

    def get_operators_size(self, system):
        a, w, out = self.get_sz_list()
        element = system.get_bit_multiplier("M", data="a")
        if self.dim[-1] in (0, 1, 2, 3, 11):
            weight_element = system.get_bit_multiplier("M", data="w")
        elif self.dim[-1] in (4, 5, 9, 10):
            cache = "k" if self.dim[-1] in (4, 9) else "v"
            weight_element = system.get_bit_multiplier(
                "M", data=cache, operators=self.input_w
            )
        else:
            weight_element = element
        return [a * element, w * weight_element, out * element]

    def get_effective_num_data(self, system):
        return sum(self.get_operators_size(system))

    def get_ideal_memory_time(self, system):
        if system.bits.lower() == "w4a8c8":
            size = self.get_effective_num_data(system)
        else:
            size = self.get_num_data() * system.get_bit_multiplier("M")
        return size / system.offchip_mem_bw, size / system.onchip_mem_bw

    def get_ideal_compute_time(self, system):
        return self.get_num_ops() * system.get_bit_multiplier("C") / system.op_per_sec

    def get_compute_time(self, system):
        if system.compute_engine.lower() == "genz":
            return self.get_ideal_compute_time(system)
        return (
            self.get_roofline(system)["Compute time (msec)"]
            * system.compute_efficiency
            / 1000
        )

    def get_memory_time(self, system):
        if system.compute_engine == "profiled-ops":
            return 0
        return sum(
            n / (system.onchip_mem_bw if loc == "on" else system.offchip_mem_bw)
            for n, loc in zip(self.get_operators_size(system), self.get_loc_list())
        )

    def get_communication_time(self, system):
        if self.dim[-1] != 6:
            return 0
        return (
            self.get_roofline(system)["Communication time (msec)"]
            * system.comm_efficiency
            / 1000
        )
