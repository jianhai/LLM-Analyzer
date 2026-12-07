"""Transport between pandas callers and the persistent Rust analyzer."""

from functools import lru_cache
from operator import itemgetter
import atexit
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import warnings


import numpy as np
import pandas as pd

_child = None
_owner = None
_lock = threading.Lock()


def _command():
    override = os.getenv("GENZ_BIN")
    if override:
        return override
    name = "genz.exe" if os.name == "nt" else "genz"
    candidates = [
        Path(__file__).with_name("_bin") / name,
        Path(__file__).resolve().parents[2] / "target/release" / name,
    ]
    for binary in candidates:
        if binary.is_file():
            return str(binary)
    installed = shutil.which(name)
    if installed:
        return installed
    raise RuntimeError("Build LLM-Analyzer with cargo build --release, or set GENZ_BIN")


def _shutdown():
    global _child
    if _child is not None and _owner == os.getpid():
        _child.stdin.close()
        _child.wait()
    _child = None


def _after_fork():
    global _child, _lock
    _child = None
    _lock = threading.Lock()


atexit.register(_shutdown)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def wire(value):
    if value is None or type(value) in (int, str, bool):
        return value
    if type(value) is float:
        return value if math.isfinite(value) else None
    if hasattr(value, "_wire"):
        return wire(value._wire())
    if isinstance(value, pd.DataFrame):
        return {
            "columns": value.columns.tolist(),
            "records": value.to_numpy(dtype=object).tolist(),
        }
    if isinstance(value, np.generic):
        return wire(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (list, tuple, np.ndarray)):
        return [wire(x) for x in value]
    if isinstance(value, dict):
        return {k: wire(v) for k, v in value.items()}
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "__dict__"):
        return wire(vars(value))
    return value


def call(command, **kwargs):
    global _child, _owner
    if command in {
        "model",
        "generate",
        "components",
        "spec_prefill",
        "spec_decode",
        "minimum",
        "best",
        "pareto",
        "parallelism",
    }:
        from .Models.get_language_model import get_configs

        for key in ("model", "draft_model"):
            if isinstance(kwargs.get(key), str):
                kwargs[key] = get_configs(kwargs[key])
    payload = json.dumps(
        dict(command=command, **wire(kwargs)),
        allow_nan=False,
        default=wire,
        separators=(",", ":"),
    )
    with _lock:
        if _child is None or _owner != os.getpid() or _child.poll() is not None:
            env = os.environ.copy()
            env.setdefault("GENZ_BACKEND_PYTHON", sys.executable)
            _child = subprocess.Popen(
                [_command(), "--stream"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                encoding="utf8",
                env=env,
            )
            _owner = os.getpid()
        _child.stdin.write(payload + "\n")
        _child.stdin.flush()
        line = _child.stdout.readline()
    if not line:
        raise RuntimeError("Rust analyzer exited before returning a result")
    response = json.loads(line)
    if "error" in response:
        raise ValueError(response["error"])
    return response["ok"]


def restore_dimension(row):
    shape = row["Dimension"]
    kind = row["Op Type"]
    if kind == "GEMM":
        return [tuple(tuple(t) for t in shape[0])]
    if kind == "Einsum" or (kind == "Sync" and shape is not None):
        return tuple(shape)
    if isinstance(shape, list):
        return tuple(tuple(t) for t in shape)
    return shape


@lru_cache(maxsize=32)
def _table_layout(names):
    return pd.Index(names, dtype=object), itemgetter(*names)


def frame(records, compute_efficiency=None):
    for row in records:
        if "Op Type" in row:
            if compute_efficiency is not None and "C Effcy" in row:
                row["C Effcy"] = compute_efficiency
            row["Dimension"] = restore_dimension(row)
    if not records:
        return pd.DataFrame(dtype=object)
    columns, values = _table_layout(tuple(records[0]))
    matrix = np.array([values(row) for row in records], dtype=object)
    return pd.DataFrame(
        matrix, columns=columns.copy(deep=False), dtype=object, copy=False
    )


def run_model(stage, values, command="model"):
    from .LLM_inference.utils import ModelingOutput, RuntimeBreakdown

    args = dict(values)
    debug = args.pop("debug", False)
    system = args.get("system_name")
    if stage != "chunked" and args.get("batch_size", 1) < args["pipeline_parallel"]:
        warnings.warn(
            "Batch size is divided into micro batches for pipeline parallel, micro batch size:1",
            stacklevel=3,
        )
    if hasattr(system, "_wire"):
        for key in (
            "bits",
            "collective_strategy",
            "network_config",
            "parallelism_hierarchy",
        ):
            setattr(system, key, args[key])
        system.compute_efficiency = system.memory_efficiency = args["system_eff"]
    result = call(command, stage=stage, return_system_state=True, **args)
    state = result.pop("system_state")
    if state["offloaded"]:
        if hasattr(system, "set_offchip_mem_bw"):
            system.offchip_mem_bw = state["offchip_mem_bw"] * 2**30
        warnings.warn(
            f"Some Parameter offloaded, effective Memory BW:{state['offchip_mem_bw']}",
            stacklevel=3,
        )
    elif (
        state["capacity_mb"] is not None and state["required_mb"] > state["capacity_mb"]
    ):
        warnings.warn(
            f"All params would not fit on chip. Required {state['required_mb']} MB, capacity {state['capacity_mb']} MB",
            stacklevel=3,
        )
    df = frame(result["model_df"], args["system_eff"])
    summary = pd.DataFrame(result["summary_table"])
    if args.get("model_profiling"):
        if command.startswith("spec_"):
            # pd.concat on two original frames preserves each frame's row indices.
            split = df.index[df["Layer Name"] == "classifier"][0] + 1
            if split < len(df) and df.iloc[split]["Layer Name"] == "classifier_AG":
                split += 1
            df.index = list(range(split)) + list(range(len(df) - split))
            summary.index = [0] * len(summary)
        return df, summary
    if debug:
        from .utils.plot_rooflines import display_df
        from .analyse_model import simplify_df

        display_df(simplify_df(df))
        print(summary)
    breakdown = RuntimeBreakdown()
    vars(breakdown).update(result["Runtime_breakdown"])
    result.update(model_df=df, summary_table=summary, Runtime_breakdown=breakdown)
    return ModelingOutput(result)
