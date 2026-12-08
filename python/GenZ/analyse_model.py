"""Pandas API for native graph analysis and aggregation."""

from enum import IntEnum
import csv
import io
from pathlib import Path

import pandas as pd
from ._bridge import call, frame
from .npu import NPU
from .LLM_inference.utils import RuntimeBreakdown


def get_model_df(
    model,
    system=None,
    unit=None,
    batch_size=1,
    data_path="/tmp/genz/data",
    intermediate_on_chip=False,
    beam_size=1,
    beam_merge=False,
    model_characterstics=False,
):
    system = NPU() if system is None else system
    rows = call(
        "analyze",
        csv_path=Path(data_path) / "model" / model,
        system_name=system,
        batch_size=batch_size,
        intermediate_on_chip=intermediate_on_chip,
        beam_size=beam_size,
        beam_merge=beam_merge,
        model_characterstics=model_characterstics,
        unit=unit,
    )
    return frame(rows, system.compute_efficiency)


def analysis_model(
    model_dims,
    system=None,
    unit=None,
    densities=None,
    intermediate_on_chip=False,
    beam_size=1,
    beam_merge=False,
    model_characterstics=False,
):
    system = NPU() if system is None else system
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(["Name", "M", "N", "D", "H", "Z", "Z", "T"])
    batches = []
    rows = (
        model_dims
        if densities is None
        else (row for row, _ in zip(model_dims, densities))
    )
    for row in rows:
        if beam_merge and row[-1] in (9, 10):
            row[1] /= beam_size
        batches.append(int(row[1]))
        writer.writerow(
            [row[0], *(int(v) if isinstance(v, IntEnum) else v for v in row[2:])]
        )
    result = call(
        "analyze",
        csv=stream.getvalue(),
        row_batches=batches,
        system_name=system,
        model_characterstics=model_characterstics,
        intermediate_on_chip=intermediate_on_chip,
        unit=unit,
    )
    return frame(result, system.compute_efficiency)


def get_summary_table(df, unit=None, model_characterstics=False):
    return pd.DataFrame(
        call(
            "summary", model_df=df, model_characterstics=model_characterstics, unit=unit
        )
    )


def simplify_df(df):
    out = frame(call("simplify", model_df=df))
    additive = {
        "Latency (msec)",
        "Compute time (msec)",
        "Memory time (msec)",
        "Communication time (msec)",
        "Cycles",
        "Compute cycle",
        "Memory cycle",
        "Communication cycle",
        "Num ops (MFLOP)",
        "Input_a (MB)",
        "Input_w (MB)",
        "Output (MB)",
        "Total Data (MB)",
    }
    order = sorted(set(df.columns) - additive) + [
        k for k in df.columns if k in additive
    ]
    return out.reindex(columns=order).infer_objects()


def get_runtime_breakdown(df):
    result = RuntimeBreakdown()
    vars(result).update(call("breakdown", model_df=df))
    return result


def get_attn_index(df):
    return [i for i, t in enumerate(df["Op Type"]) if "Attend" in t or "Logit" in t]


def get_mamba_index(df):
    return [
        i
        for i, (t, n) in enumerate(zip(df["Op Type"], df["Layer Name"]))
        if "CONV1D" in t or "x calc" in n
    ]
