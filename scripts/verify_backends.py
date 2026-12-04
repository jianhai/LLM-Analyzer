"""Validate optional timing sources on their real dependencies.

Run from the reference Python environment. Each selected dependency is required.
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import importlib.util
import shutil
import re
import statistics
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument(
    "backends",
    nargs="+",
    choices=["astra", "imbalance", "imbalance-fixture", "profiled", "scale", "cuda"],
)
parser.add_argument("--reference", type=Path, default=ROOT.parent / "GenZ-LLM-Analyzer")
parser.add_argument("--binary", type=Path, default=ROOT / "target/release/genz")
args = parser.parse_args()
sys.path.insert(0, str(args.reference.resolve()))
from GenZ import NPU
from GenZ.operators import GEMM, Logit, Attend

os.environ.setdefault("GENZ_BACKEND_PYTHON", sys.executable)
args.binary = args.binary.resolve()
args.reference = args.reference.resolve()
worker = subprocess.Popen(
    [args.binary, "--stream"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
)


def query(q):
    worker.stdin.write(json.dumps(q) + "\n")
    worker.stdin.flush()
    line = json.loads(worker.stdout.readline())
    if "error" in line:
        raise ValueError(line["error"])
    return line["ok"]


def equal(a, b):
    assert math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12), (a, b)


def benchmark(label, reference, native, repeats=7):
    samples = [[], []]
    results = [reference(), native()]
    for trial in range(repeats):
        for side in (trial % 2, 1 - trial % 2):
            start = time.perf_counter_ns()
            (reference, native)[side]()
            samples[side].append((time.perf_counter_ns() - start) / 1e6)
    before, after = map(statistics.median, samples)
    print(
        f"{label}: reference {before:.3f} ms, Rust {after:.3f} ms ({before / after:.2f}x)",
        flush=True,
    )
    assert after <= before, f"{label} analyzer wall time regressed"
    return results


def original_astra(folder):
    # The published wrapper has absolute host paths. Run an isolated copy and
    # relocate those paths only, preserving its trace generation and run.sh.
    source = args.reference.resolve() / "GenZ/Astra_sim"
    for file in ("system.json", "memory.json", "run.sh", "get_astra_sim_time.py"):
        shutil.copy2(source / file, folder / file)
    script = folder / "run.sh"
    script.write_text(
        script.read_text().replace("/tmp/genz/chakra", str(folder / "chakra"))
    )
    binary = (
        folder
        / "astra-sim/build/astra_analytical/build/AnalyticalAstra/bin/AnalyticalAstra"
    )
    binary.parent.mkdir(parents=True)
    binary.symlink_to(Path(os.environ["GENZ_ASTRA_BIN"]).resolve())
    module_path = folder / "get_astra_sim_time.py"
    code = module_path.read_text().replace(
        "/home/abhimanyu/synergy3/work/GenZ-LLM-Analyzer/GenZ/Astra_sim", str(folder)
    )
    code = code.replace("/tmp/genz/chakra", str(folder / "chakra"))
    code = code.replace(
        '"/home/abhimanyu/miniconda3/envs/chakra_env/bin/python"',
        repr(os.environ.get("GENZ_CHAKRA_PYTHON", sys.executable)),
    )
    module_path.write_text(
        code.replace('"python", "-m"', repr(sys.executable) + ', "-m"')
    )
    spec = importlib.util.spec_from_file_location(
        "GenZ.Astra_sim.relocated_reference", module_path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.get_astrasim_collective_time


def astra_collectives(cases):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        reference = original_astra(folder)
        cwd = Path.cwd()
        os.chdir(folder)
        try:
            for op, kind, topology, size, weights in cases:
                net = dict(
                    topology=[topology], npus_count=[4], latency=[1000], bandwidth=[150]
                )
                q = dict(
                    command="astra",
                    op=op,
                    bytes=size,
                    network_config=net,
                    load_imbalance=weights,
                )
                want, actual = benchmark(
                    f"ASTRA {kind} {topology}",
                    lambda: reference(
                        size, kind, network_config=net, load_imbalance=weights
                    ),
                    lambda: query(q),
                )
                # Recent ASTRA builds prefix sys[rank] with a timestamp. The
                # old wrapper reads the first bracket pair as the rank. Read
                # the actual rank and cycles directly from its simulator log.
                raw = (folder / "astra_output.txt").read_text()
                by_rank = {
                    rank: int(cycles)
                    for rank, cycles in re.findall(
                        r"sys\[(\d+)\] finished, (\d+) cycles", raw
                    )
                }
                assert want and set(want.values()) <= set(by_rank.values())
                want = by_rank
                assert len(want) == 4 and actual == want, (want, actual)
                print(f"  cycles by rank {actual}", flush=True)
        finally:
            os.chdir(cwd)


def imbalance_fixture():
    # Expose only our test generator through this temporary Python namespace.
    # Protobuf types, trace conversion, simulator and reference wrapper stay real.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        generator = root / "chakra/src/generator"
        generator.mkdir(parents=True)
        for pkg in [generator, generator.parent, generator.parent.parent]:
            (pkg / "__init__.py").write_text(
                "from pkgutil import extend_path\n__path__=extend_path(__path__,__name__)\n"
            )
        shutil.copy2(
            ROOT / "tests/astra_imbalance_generator.py", generator / "generator.py"
        )
        env = dict(
            os.environ,
            GENZ_CHAKRA_PYTHON=sys.executable,
            PYTHONPATH=os.pathsep.join([tmp, os.environ.get("PYTHONPATH", "")]),
        )
        subprocess.run(
            [
                sys.executable,
                __file__,
                "imbalance",
                "--reference",
                str(args.reference),
                "--binary",
                str(args.binary),
            ],
            env=env,
            check=True,
            timeout=120,
        )


def imbalance():
    astra_collectives(
        [(2, "ALLTOALL", "FullyConnected", 67108864, [0.1, 0.2, 0.3, 0.4])]
    )


def astra():
    astra_collectives(
        [
            (op, kind, topology, 524288, None)
            for op, kind, topology in [
                (1, "ALLREDUCE", "Ring"),
                (2, "ALLTOALL", "FullyConnected"),
                (3, "ALLGATHER", "Switch"),
                (4, "REDUCESCATTER", "Ring"),
            ]
        ]
    )
    # Physical topology selection and nested repeat multiplication with a real simulator.
    q = dict(
        model="gpt-2",
        input_tokens=128,
        system_name="H100_GPU",
        tensor_parallel=2,
        pipeline_parallel=2,
        parallelism_hierarchy="TP{2}_EP{1}_PP{2}",
        collective_strategy="ASTRA-SIM",
        network_config=dict(
            topology=["Ring", "Switch"],
            npus_count=[2, 2],
            latency=[400, 900],
            bandwidth=[120, 50],
        ),
    )
    modeled = query(q)
    assert (
        modeled["Runtime_breakdown"]["AR_time"] > 0
        and modeled["Runtime_breakdown"]["Send_Recv_time"] > 0
    )


def scale():
    from GenZ.Scale_Sim import get_scale_sim_time as ref

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cycles.csv"
        with path.open("w") as f:
            w = csv.writer(f)
            w.writerow(["B", "M", "N", "K", "256", "128"])
            w.writerows(
                [
                    [2, 4, 3, 5, 938, 1129],
                    [4, 8, 16, 64, 1201, 2305],
                    [4, 8, 64, 16, 1212, 2424],
                ]
            )
        read = ref.pd.read_csv
        for shape in ((256, 256), (4, 128, 128), (16, 64, 64)):
            conf = dict(frequency=1000, mxu_shape=shape, compute_engine="scale-sim")
            system = NPU(**conf)
            for cls, dims in [
                (GEMM, [3, 4, 5, 1, 1, 0, 3]),
                (Logit, [2, 8, 16, 64, 2, 3, 4]),
                (Attend, [2, 8, 16, 64, 2, 1, 5]),
            ]:
                with patch.object(ref.pd, "read_csv", lambda _: read(path)):
                    t = ref.get_scale_sim_time(cls(["op", 2, *dims], (1, 1, 1)), system)
                q = dict(
                    command="analyze",
                    batch_size=2,
                    system_name={**conf, "scale_sim_csv": str(path)},
                    csv="Name,M,N,D,H,Z,Z,T\nop," + ",".join(map(str, dims)),
                )
                equal(query(q)[0]["Compute time (msec)"] / 1000, t)
        from GenZ.analyse_model import analysis_model

        dims = [
            ["op", 2, 3, 4, 5, 1, 1, 0, 3],
            ["op", 2, 2, 8, 16, 64, 2, 3, 4],
            ["op", 2, 2, 8, 16, 64, 2, 1, 5],
        ]
        data = "Name,M,N,D,H,Z,Z,T\n" + "\n".join(
            ",".join(map(str, [d[0], *d[2:]])) for d in dims
        )
        with patch.object(ref.pd, "read_csv", lambda _: read(path)):
            before, after = benchmark(
                "SCALE-Sim operator table",
                lambda: analysis_model(dims, system=system),
                lambda: query(
                    dict(
                        command="analyze",
                        batch_size=2,
                        csv=data,
                        system_name={**conf, "scale_sim_csv": str(path)},
                    )
                ),
            )
        for left, right in zip(before["Latency (msec)"], after):
            equal(left, right["Latency (msec)"])
    print("SCALE-Sim: 9 CSV lookup and shape combinations matched")


def profiled():
    from aiconfigurator.sdk import common
    from aiconfigurator.sdk.perf_database import (
        get_database,
        get_latest_database_version,
    )

    hw = "h100_sxm"
    mode = common.DatabaseMode.SOL
    db = get_database(hw, "vllm", get_latest_database_version(hw, "vllm"))
    spec = query(dict(command="sdk", method="spec", hardware=hw))
    assert spec["mem_capacity"] == db.system_spec["gpu"]["mem_capacity"]
    for bits in ("bf16", "fp8"):
        quant = "float16" if bits == "bf16" else "fp8"
        for m in (1, 16):
            h, kv, k, n, batch = 8, 2, 128, 64, 4
            gemm = float(
                db.query_gemm(
                    m=batch * m,
                    n=1024,
                    k=k,
                    quant_mode=common.GEMMQuantMode[quant],
                    database_mode=mode,
                )
            )
            attention = dict(
                b=batch,
                n=h,
                n_kv=kv,
                head_size=k // kv,
                kvcache_quant_mode=common.KVCacheQuantMode[quant],
                database_mode=mode,
            )
            if m == 1:
                att = float(db.query_generation_attention(s=n, **attention)) / 2
            else:
                att = (
                    float(
                        db.query_context_attention(
                            s=m,
                            prefix=n - m,
                            fmha_quant_mode=common.FMHAQuantMode[quant],
                            **attention,
                        )
                    )
                    / 2
                )
            data = f"Name,M,N,D,H,Z,Z,T\nQKV,1024,{m},{k},1,1,0,3\nLogit,{h},{m},{n},{k},{kv},3,4\nAttend,{h},{m},{n},{k},{kv},1,5"
            result = query(
                dict(
                    command="analyze",
                    batch_size=batch,
                    csv=data,
                    system_name=dict(
                        compute_engine="profiled-ops", system_name=hw, bits=bits
                    ),
                )
            )
            for row, t in zip(result, [gemm, att, att]):
                equal(row["Latency (msec)"], t)
                equal(row["Memory time (msec)"], 0)
    print(
        "AIConfigurator: H100 hardware spec, GEMM and prefill/decode attention matched SDK SOL queries"
    )

    # The pinned SDK renamed four bfloat16 enum members. Make the old
    # spellings visible only in the reference interpreter for this comparison.
    for name in ["GEMMQuantMode", "FMHAQuantMode", "KVCacheQuantMode", "MoEQuantMode"]:
        enum = getattr(common, name)
        if not hasattr(enum, "bfloat16") and hasattr(enum, "float16"):
            setattr(enum, "bfloat16", enum.float16)
    from GenZ import prefill_modeling, decode_modeling

    for bits in ("bf16", "fp8"):
        for stage, fn in [("prefill", prefill_modeling), ("decode", decode_modeling)]:
            conf = dict(compute_engine="profiled-ops", system_name=hw, bits=bits)
            device = NPU(**conf)
            kw = dict(model="gpt-2", bits=bits, input_tokens=64)
            before, after = benchmark(
                f"AIConfigurator {bits} {stage}",
                lambda: fn(system_name=device, **kw),
                lambda: query(dict(stage=stage, system_name=conf, **kw)),
            )
            for key in ("Latency", "Throughput"):
                equal(before[key], after[key])
            for i, row in before["model_df"].iterrows():
                for k in [
                    "Latency (msec)",
                    "Compute time (msec)",
                    "Memory time (msec)",
                    "Communication time (msec)",
                ]:
                    equal(row[k], after["model_df"][i][k])

    # Changing the analysis precision on an existing NPU preserves the
    # precision chosen when its measurement database was opened.
    conf = dict(compute_engine="profiled-ops", system_name=hw, bits="fp8")
    device = NPU(**conf)
    kw = dict(model="gpt-2", bits="bf16", input_tokens=64)
    before = prefill_modeling(system_name=device, **kw)
    after = query(dict(stage="prefill", system_name=conf, **kw))
    equal(before["Latency"], after["Latency"])


def cuda():
    import torch
    from GenZ.Real_HW.get_real_hw_time import get_real_hw_time

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA verification requires an NVIDIA device")
    device = NPU(compute_engine="real-hw")
    for cls, dims in [
        (GEMM, [256, 256, 256, 1, 1, 0, 3]),
        (Logit, [8, 64, 64, 32, 2, 3, 4]),
        (Attend, [8, 64, 64, 32, 2, 1, 5]),
    ]:
        op = cls(["bench", 1, *dims], (1, 1, 1))
        q = dict(
            command="analyze",
            csv="Name,M,N,D,H,Z,Z,T\nbench," + ",".join(map(str, dims)),
            system_name=dict(compute_engine="real-hw"),
        )
        left = []
        right = []
        for _ in range(7):
            left.append(get_real_hw_time(op, device))
            right.append(query(q)[0]["Compute time (msec)"] / 1000)
        a, b = statistics.median(left[1:]), statistics.median(right[1:])
        print(f"CUDA {cls.__name__} median measurement: reference={a} s, Rust={b} s")
        assert min(a, b) > 0 and 0.5 <= a / b <= 2.0, (
            "timing differs by more than 2x; examine GPU clocks and competing work"
        )
    # Compare analyzer wall time for the same complete operator table.
    # Square GEMMs match the reference real-HW wrapper's layout assertion.
    from GenZ.analyse_model import analysis_model

    dims = [
        ["q", 1, 256, 256, 256, 1, 1, 0, 3],
        ["k", 1, 8, 64, 64, 32, 2, 3, 4],
        ["v", 1, 8, 64, 64, 32, 2, 1, 5],
    ]
    q = dict(
        command="analyze",
        csv="Name,M,N,D,H,Z,Z,T\n"
        + "\n".join(",".join(map(str, [d[0], *d[2:]])) for d in dims),
        system_name=dict(compute_engine="real-hw"),
    )
    rates = [[], []]
    for i in range(11):
        for side in (i % 2, 1 - i % 2):
            start = time.perf_counter()
            if side == 0:
                analysis_model(dims, system=device)
            else:
                query(q)
            rates[side].append(time.perf_counter() - start)
    original, rust = (statistics.median(x[1:]) for x in rates)
    print(f"CUDA analyzer wall time: reference={original:.6f} s, Rust={rust:.6f} s")
    assert rust <= original, "real-HW analyzer latency regressed"


try:
    for name in args.backends:
        {
            "astra": astra,
            "imbalance": imbalance,
            "imbalance-fixture": imbalance_fixture,
            "profiled": profiled,
            "scale": scale,
            "cuda": cuda,
        }[name]()
finally:
    worker.stdin.close()
    worker.wait()
