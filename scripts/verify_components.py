"""Compare standalone Python component calls and interleaved steady-state timings."""

import argparse
from contextlib import ExitStack
from enum import IntEnum
import json
import math
from numbers import Integral, Real
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def canonical(v):
    if isinstance(v, IntEnum):
        return [type(v).__name__, v.name]
    if isinstance(v, dict):
        return {k: canonical(x) for k, x in sorted(v.items())}
    if isinstance(v, (list, tuple)):
        return [type(v).__name__, [canonical(x) for x in v]]
    if isinstance(v, Integral) or isinstance(v, Real) and float(v).is_integer():
        return int(v)
    return v


def mutable_inputs():
    import copy
    import pickle
    import numpy as np
    from GenZ import get_configs, NPU, ParallelismConfig, Unit
    from GenZ.Models.attention import mha_flash_attention_prefill
    from GenZ.operators import Einsum, GEMM

    dev, unit = NPU(), Unit()
    gemm = GEMM(["test", np.int64(2), 7.9, 5, 8, 1, 1, 0, 3], (1, 1, 1))
    gemm.set_tensor(input_a=np.array([3, 8]))
    gemm.set_mem_pin(input_a="on")
    gemm.dim[2] = 6
    gemm.name = "renamed"
    restored = pickle.loads(pickle.dumps(gemm))
    einsum = Einsum(
        ["einsum", 3, "bi,ij->bj", "{'b':'b','i':4,'j':5}", 1, 1, 1, 0, 12], (1, 1, 1)
    )
    einsum.dimensions["j"] = 9
    model = copy.deepcopy(get_configs("gpt-2"))
    parallel = ParallelismConfig(tensor_parallel=2)
    original = mha_flash_attention_prefill(model, parallel, 3)
    changed = mha_flash_attention_prefill(model, parallel, 3)
    changed[0][1] = 999
    model.hidden_size *= 2
    parallel.tensor_parallel = 1
    return [
        gemm.get_roofline(dev, unit),
        restored.get_roofline(dev, unit),
        einsum.equation,
        einsum.get_dimensions(),
        einsum.get_num_ops(),
        copy.deepcopy(einsum).get_dimensions(),
        original,
        changed,
        mha_flash_attention_prefill(model, parallel, 3),
    ]


def cases(network=False):
    from GenZ import get_configs, NPU, Unit, ModelConfig, ParallelismConfig
    from GenZ.Models.embedding import input_embedding, output_embedding
    from GenZ.Models.attention import (
        mha_flash_attention_prefill,
        mha_flash_attention_decode,
        mha_flash_attention_chunked,
    )
    from GenZ.Models.ffn import ffn_prefill, ffn_decode, deepseek_ffn_prefill
    from GenZ.Models.mamba import mamba_prefill, mamba_decode, mamda_ssn_slow
    from GenZ.operators import GEMM
    from GenZ import (
        factors,
        get_various_parallelization,
        get_offload_system,
        get_inference_system,
    )
    from GenZ.LLM_inference.llm_spec_decode import expected_tokens
    from GenZ.collective_times import (
        get_AR_time,
        get_A2A_time,
        get_AG_time,
        get_message_pass_time,
    )

    m = get_configs("gpt-2")
    mix = get_configs("mixtral_8x7b")
    ds = get_configs("deepseek-ai/deepseek-moe-16b-base")
    mb = get_configs("state-spaces/mamba-130m-hf")
    p = ParallelismConfig(tensor_parallel=2)
    ep = ParallelismConfig(tensor_parallel=2, expert_parallel=2)
    dev = NPU()
    u = Unit()
    o = GEMM(["gemm", 4, 64, 16, 256, 1, 1, 0, 3], (1, 1, 1))
    device = NPU(off_chip_mem_size=64, offchip_mem_bw=900)

    def offload(i):
        device.set_offchip_mem_bw(900)
        return get_offload_system(device, 64 + i, False).offchip_mem_bw

    def system_preset(i):
        s = get_inference_system(("H100_GPU", "A100_40GB_GPU")[i % 2])
        return s.flops, s.offchip_mem_bw, s.mxu_shape, s.off_chip_mem_size, s.bits

    funcs = {
        "factors": lambda i: factors(i),
        "expected_tokens": lambda i: expected_tokens(1 + i % 20, 0.6),
        "parallel_candidates": lambda i: sorted(
            get_various_parallelization("gpt-2", 2 + i % 32)
        ),
        "offload_bandwidth": offload,
        "system_preset": system_preset,
        "AR": lambda i: get_AR_time(i * 10, 4, dev),
        "AG": lambda i: get_AG_time(i * 10, 4, dev),
        "AllToAll": lambda i: get_A2A_time(i * 10, 4, dev),
        "MessagePass": lambda i: get_message_pass_time(i * 10, dev),
        "input_embedding": lambda i: input_embedding(m, p, i),
        "output_embedding": lambda i: output_embedding(m, p, i),
        "attention_prefill": lambda i: mha_flash_attention_prefill(m, p, i),
        "attention_decode": lambda i: mha_flash_attention_decode(m, p, i, i // 4),
        "attention_chunked": lambda i: mha_flash_attention_chunked(
            m, p, i, [(i, 5)], [(2, 17), 48]
        ),
        "dense_ffn": lambda i: ffn_prefill(m, p, i),
        "moe_ffn": lambda i: ffn_prefill(mix, ep, i),
        "moe_decode": lambda i: ffn_decode(mix, ep),
        "deepseek_ffn": lambda i: deepseek_ffn_prefill(ds, ep, i),
        "mamba_prefill": lambda i: mamba_prefill(mb, p, i),
        "mamba_decode": lambda i: mamba_decode(mb, p, i),
        "mamba_ssn": lambda i: mamda_ssn_slow(mb, p, i),
        "operator_dimensions": lambda i: GEMM(
            ["gemm", 4, 64, i, 256, 1, 1, 0, 3], (1, 1, 1)
        ).get_dimensions(),
        "operator_roofline": lambda i: o.get_roofline(dev, u),
        "custom_config": lambda i: vars(
            ModelConfig(
                model="custom",
                hidden_size=96,
                intermediate_size=i,
                num_attention_heads=6,
                num_decoder_layers=3,
            )
        ),
    }
    if network:
        from GenZ.Astra_sim.get_astra_sim_time import (
            divide_npus_count,
            get_network_config,
            merge_parallelism_hierarchy,
        )

        net = dict(
            npus_count=[8, 2],
            bandwidth=[280, 100],
            latency=[100, 600],
            topology=["Ring", "Switch"],
        )
        order = ("TP{2}_EP{4}_PP{2}", "PP{2}_EP{4}_TP{2}")
        funcs.update(
            {
                "divide_nodes": lambda i: divide_npus_count(
                    net, ([2, 4, 2], [1, 2, 8])[i % 2]
                ),
                "merge_hierarchy": lambda i: merge_parallelism_hierarchy(order[i % 2]),
                "select_network": lambda i: get_network_config(net, order[i % 2], "TP"),
            }
        )
    return funcs


def worker():
    import GenZ

    funcs = cases("--network" in sys.argv)
    print(json.dumps([str(Path(GenZ.__file__).resolve()), list(funcs)]), flush=True)
    for req in sys.stdin:
        name, op, loops = json.loads(req)
        if op == "mutable":
            print(json.dumps(canonical(mutable_inputs())), flush=True)
            continue
        fn = funcs[name]
        if op == "check":
            values = [canonical(fn(i)) for i in (1, 2, 17, 153, 513)]
            print(json.dumps(values), flush=True)
        else:
            start = time.perf_counter_ns()
            for i in range(1, loops + 1):
                fn(i)
            print((time.perf_counter_ns() - start) / loops, flush=True)


def compare(a, b, path):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            compare(a[k], b[k], path + "." + k)
    elif isinstance(a, list):
        assert type(b) is list and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f"{path}[{i}]")
    elif isinstance(a, (int, float)):
        assert math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12), (path, a, b)
    else:
        assert a == b, (path, a, b)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, default=ROOT.parent / "GenZ-LLM-Analyzer")
    p.add_argument("--bindings", type=Path, default=ROOT / "python")
    p.add_argument("--repeat", type=int, default=11)
    p.add_argument("--loops", type=int, default=1024)
    p.add_argument(
        "--network",
        action="store_true",
        help="Also compare ASTRA topology helpers; requires the reference Chakra Python module",
    )
    args = p.parse_args()
    if min(args.repeat, args.loops) < 1:
        p.error("repeat and loops must be positive")
    if hasattr(os, "sched_getaffinity"):
        cpu = min(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {cpu})
        print(f"Both workers use CPU {cpu}.", flush=True)
    with tempfile.TemporaryDirectory() as d, ExitStack() as stack:
        workers = []
        for location in [args.reference, args.bindings]:
            proc = stack.enter_context(
                subprocess.Popen(
                    [
                        sys.executable,
                        __file__,
                        "--worker",
                        *(["--network"] if args.network else []),
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                    cwd=d,
                    env=dict(
                        os.environ,
                        PYTHONPATH=os.pathsep.join(
                            filter(
                                None,
                                (str(location.resolve()), os.environ.get("PYTHONPATH")),
                            )
                        ),
                    ),
                )
            )
            stack.callback(proc.stdin.close)
            origin, names = json.loads(proc.stdout.readline())
            assert Path(origin).is_relative_to(location.resolve()), origin
            workers.append(proc)

        def ask(side, name, op):
            proc = workers[side]
            proc.stdin.write(json.dumps([name, op, args.loops]) + "\n")
            proc.stdin.flush()
            return json.loads(proc.stdout.readline())

        slow = []
        compare(ask(0, "", "mutable"), ask(1, "", "mutable"), "mutable inputs")
        print(
            "Mutable inputs, independent outputs and pickle round-trip matched.",
            flush=True,
        )
        for name in names:
            compare(ask(0, name, "check"), ask(1, name, "check"), name)
            samples = [[], []]
            for i in range(args.repeat + 1):
                for side in (i % 2, 1 - i % 2):
                    value = ask(side, name, "time")
                    if i:
                        samples[side].append(value)
            ref, rs = map(statistics.median, samples)
            print(
                f"{name:22s} {ref / 1000:8.3f} us   {rs / 1000:8.3f} us  {ref / rs:6.2f}x",
                flush=True,
            )
            if rs > ref:
                slow.append(name)
        if slow:
            raise AssertionError(f"Slower standalone calls: {slow}")


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker()
    else:
        main()
