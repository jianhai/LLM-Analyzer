"""Differential test and wall-time regression gate against the source checkout."""

import argparse
import csv
import io
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import warnings

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("--reference", type=Path, default=ROOT.parent / "GenZ-LLM-Analyzer")
p.add_argument("--binary", type=Path, default=ROOT / "target/release/genz")
p.add_argument("--repeat", type=int, default=7)
p.add_argument("--catalog-only", action="store_true")
p.add_argument(
    "--matrix",
    action="store_true",
    help="also compare complete outputs of every catalog model in three stages",
)
p.add_argument(
    "--parallel-matrix",
    action="store_true",
    help="use a distributed workload for each model with varying TP, PP, EP, batch and precision",
)
p.add_argument(
    "--cold-start",
    action="store_true",
    help="measure fresh processes and peak RSS using GNU time on Linux",
)
args = p.parse_args()
sys.path.insert(0, str(args.reference.resolve()))
import numpy as np
import pandas as pd
import GenZ as py
from GenZ.Models.default_models import MODEL_DICT
from GenZ.LLM_inference.llm_spec_decode import (
    spec_decode_modeling,
    spec_prefill_modeling,
)
from GenZ.power import get_energy
from Systems.system_configs import system_configs

if not Path(py.__file__).resolve().is_relative_to(args.reference.resolve()):
    raise RuntimeError(f"Reference imported from {py.__file__}")
if args.repeat < 1:
    p.error("--repeat must be positive")


def plain(obj):
    if isinstance(obj, pd.DataFrame):
        return [plain(row) for row in obj.to_dict("records")]
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [plain(x) for x in obj]
    if isinstance(obj, dict):
        return {k: plain(v) for k, v in obj.items()}
    if hasattr(obj, "to_dict"):
        return plain(obj.to_dict())
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def compare(got, want, path="result"):
    if isinstance(want, dict):
        assert set(got) == set(want), (path, set(got) ^ set(want))
        for k, v in want.items():
            compare(got[k], v, f"{path}.{k}")
    elif isinstance(want, list):
        assert isinstance(got, list) and len(got) == len(want), (
            path,
            len(got),
            len(want),
        )
        for i, v in enumerate(want):
            compare(got[i], v, f"{path}[{i}]")
    elif type(want) in (int, float):
        assert math.isclose(got, want, rel_tol=1e-10, abs_tol=1e-12), (path, got, want)
    else:
        assert got == want, (path, got, want)


class Runner:
    def __init__(self):
        self.child = subprocess.Popen(
            [args.binary, "--stream"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )

    def __call__(self, q):
        self.child.stdin.write(json.dumps(q) + "\n")
        self.child.stdin.flush()
        result = json.loads(self.child.stdout.readline())
        if "error" in result:
            raise ValueError(result["error"])
        return result["ok"]

    def close(self):
        self.child.stdin.close()
        if self.child.wait():
            raise RuntimeError("Rust worker exited unsuccessfully")


def reference(q):
    kw = dict(q)
    command = kw.pop("command", "model")
    stage = kw.pop("stage", "prefill")
    fn = {
        "prefill": py.prefill_modeling,
        "decode": py.decode_modeling,
        "chunked": py.chunked_modeling,
    }[stage]
    if isinstance(kw["system_name"], dict) and not kw["system_name"].get("real_values"):
        kw["system_name"] = py.NPU(**kw["system_name"])
    if isinstance(kw["model"], dict):
        kw["model"] = py.ModelConfig(**kw["model"])
    if command == "spec_prefill":
        fn = spec_prefill_modeling
    elif command == "spec_decode":
        fn = spec_decode_modeling
        ds = dict(kw.get("draft_system_config", {}))
        if "system" in ds:
            ds["system"] = py.NPU(**ds["system"])
        kw["draft_system_config"] = ds
    if stage == "chunked":
        kw["decode_kv_sizes"] = [
            tuple(x) if isinstance(x, list) else x for x in kw["decode_kv_sizes"]
        ]
    result = fn(**kw)
    if isinstance(result, tuple):
        return dict(zip(("model_df", "summary_table"), result))
    return result


def cold_start():
    q = dict(model="gpt-2", stage="prefill", input_tokens=128)
    commands = [
        [
            sys.executable,
            "-c",
            'from GenZ import prefill_modeling; print(prefill_modeling(model="gpt-2",input_tokens=128)["Latency"])',
        ],
        [str(args.binary.resolve()), "--json", json.dumps(q)],
    ]
    times, memory = [[], []], [[], []]
    for i in range(args.repeat):
        latencies = [None, None]
        for side in (i % 2, 1 - i % 2):
            start = time.perf_counter_ns()
            result = subprocess.run(
                ["/usr/bin/time", "-f", "rss=%M", *commands[side]],
                cwd=args.reference.resolve(),
                check=True,
                text=True,
                capture_output=True,
            )
            times[side].append((time.perf_counter_ns() - start) / 1e6)
            memory[side].append(int(result.stderr.strip().rsplit("rss=", 1)[1]))
            output = json.loads(result.stdout)
            latencies[side] = output["Latency"] if side else output
        compare(latencies[1], latencies[0])
    before, after = map(statistics.median, times)
    print(
        f"Fresh processes: Python {before:.3f} ms, Rust {after:.3f} ms; median peak RSS (KiB) "
        f"{statistics.median(memory[0])}, {statistics.median(memory[1])}",
        flush=True,
    )
    assert after <= before, "cold-start wall time regressed"


def suite(engine):
    catalog = engine({"command": "catalog", "builtin_only": True})
    # Match the geometry that the original emitter actually used when comparing
    # two implementations of the same graph. Corrected shapes have separate
    # hand-calculated regression cases in tests/catalog_import.rs and deployment.rs.
    legacy_shapes = {}
    for name, cfg in catalog["configs"].items():
        if cfg["num_experts"] <= 1:
            continue
        for stage in ("prefill", "decode", "chunked"):
            shape = dict(cfg, first_k_dense_replace=None, moe_layer_freq=None)
            if stage != "chunked" or cfg["ffn_implementation"] != "deepseek":
                shape.update(moe_intermediate_size=cfg["intermediate_size"],
                             n_shared_experts=0, ffn_implementation="default")
            if shape != cfg:
                legacy_shapes[name, stage] = shape

    def run(request):
        name = request.get("model")
        if isinstance(name, str) and request.get("command", "model") in ("generate", "model"):
            key = catalog["aliases"].get(name.lower()), request.get("stage", "prefill")
            if key in legacy_shapes:
                request = dict(request, model=legacy_shapes[key])
        return engine(request)
    assert len(catalog["configs"]) == len(MODEL_DICT.list_models())
    for name in MODEL_DICT.models:
        cfg = run({"command": "config", "model": name.swapcase()})
        compare(
            cfg, json.loads(json.dumps(vars(py.get_configs(name)), default=vars)), name
        )
    compare(run({"command": "systems", "builtin_only": True}), system_configs)
    with tempfile.TemporaryDirectory() as tmp:
        import ast

        for name in MODEL_DICT.list_models():
            for stage in ("prefill", "decode", "chunked"):
                kw = dict(name=name, data_path=tmp)
                q = dict(command="generate", model=name, stage=stage)
                if stage == "chunked":
                    kw.update(prefill_kv_sizes=[(10, 7)], decode_kv_sizes=[23])
                    q.update(prefill_kv_sizes=[[10, 7]], decode_kv_sizes=[23])
                try:
                    filename = getattr(py, f"create_full_{stage}_model")(**kw)
                except ValueError as exc:
                    try:
                        run(q)
                    except ValueError:
                        continue
                    raise AssertionError(f"{name}, {stage}: expected rejection {exc}")
                rows = list(csv.reader((Path(tmp) / "model" / filename).open()))
                got = list(csv.reader(io.StringIO(run(q))))
                for table in (got, rows):
                    for row in table:
                        for i, cell in enumerate(row[1:], 1):
                            try:
                                row[i] = float(cell)
                            except ValueError:
                                pass
                        if row[-1] == 12:
                            row[2] = ast.literal_eval(row[2])
                compare(got, rows, f"{name}/{stage}")
    print(
        f"Catalog and full graphs: {len(catalog['configs'])} models × 3 stages, {len(system_configs)} systems",
        flush=True,
    )
    if args.catalog_only:
        return
    if args.matrix or args.parallel_matrix:
        accepted, rejected = 0, 0
        speedups = []
        systems = list(system_configs)
        for i, name in enumerate(MODEL_DICT.list_models()):
            for stage in ("prefill", "decode", "chunked"):
                kw = dict(
                    model=name,
                    stage=stage,
                    system_name=systems[i % len(systems)],
                    model_offload=True,
                )
                if stage == "chunked":
                    kw.update(prefill_kv_sizes=[(9, 24)], decode_kv_sizes=[31])
                else:
                    kw.update(batch_size=2, input_tokens=64)
                if stage == "decode":
                    kw.update(output_tokens=7, Bb=2)
                if args.parallel_matrix:
                    kw.update(
                        tensor_parallel=(1, 2, 4)[i % 3],
                        pipeline_parallel=(2, 3)[i % 2],
                        expert_parallel=2
                        if py.get_configs(name).num_experts % 2 == 0
                        else 1,
                        bits=("bf16", "int4", "fp8", "int8")[i % 4],
                        system_eff=(0.65, 0.9)[i % 2],
                    )
                    if stage != "chunked":
                        kw.update(batch_size=(1, 4, 13)[i % 3], input_tokens=27 + i)
                    else:
                        kw.update(
                            prefill_kv_sizes=[(12, 23), (0, 5)],
                            decode_kv_sizes=[(2, 13), 35],
                        )
                try:
                    want = reference(kw)
                except ValueError as exc:
                    try:
                        run(kw)
                    except ValueError:
                        rejected += 1
                        continue
                    raise AssertionError((name, stage, exc))
                compare(run(kw), plain(want), f"{name}/{stage}")
                # Both engines are warm after the parity check above. The CLI
                # sample includes serialization, pipe transfer and JSON parsing.
                samples = [[], []]
                for trial in range(3):
                    for side in (trial % 2, 1 - trial % 2):
                        started = time.perf_counter_ns()
                        (reference if side == 0 else run)(kw)
                        samples[side].append(time.perf_counter_ns() - started)
                py_ns, rs_ns = map(statistics.median, samples)
                if rs_ns > py_ns:
                    raise AssertionError(f"matrix wall-time regression: {name}/{stage}")
                speedups.append(py_ns / rs_ns)
                accepted += 1
        print(
            f"End-to-end matrix: {accepted} outputs and {rejected} paired rejections; minimum speedup {min(speedups):.2f}x",
            flush=True,
        )
    base = dict(model="gpt-2", system_name="H100_GPU")
    workloads = [
        dict(stage="prefill", batch_size=8, input_tokens=2048),
        dict(
            stage="decode",
            model="meta-llama/meta-llama-3.1-8b",
            batch_size=8,
            input_tokens=2048,
            output_tokens=256,
            Bb=4,
        ),
        dict(
            stage="decode",
            model="mixtral_8x7b",
            bits="fp8",
            batch_size=8,
            tensor_parallel=2,
            expert_parallel=2,
            pipeline_parallel=2,
            Bb=2,
            output_tokens=192,
        ),
        dict(
            stage="chunked",
            model="deepseek-ai/deepseek-moe-16b-base",
            prefill_kv_sizes=[[20, 128], [7, 11]],
            decode_kv_sizes=[80, [2, 31], [1, 3, 15, 4]],
            expert_parallel=2,
        ),
        dict(
            stage="prefill",
            model="state-spaces/mamba-130m-hf",
            input_tokens=51,
            batch_size=3,
            tensor_parallel=2,
        ),
        dict(
            stage="decode",
            model="state-spaces/mamba-130m-hf",
            input_tokens=100,
            output_tokens=10,
        ),
        dict(
            stage="decode",
            system_name=dict(
                flops=320, offchip_mem_bw=1200, off_chip_mem_size=32, external_mem_bw=64
            ),
            model_offload=True,
            input_tokens=64,
            output_tokens=17,
        ),
        dict(
            stage="prefill", model_profiling=True, model="mixtral_8x7b", input_tokens=13
        ),
        dict(
            stage="decode",
            system_name=dict(gear_params=dict(r=4, s=2, b="int4")),
            input_tokens=64,
            output_tokens=17,
        ),
        dict(
            command="spec_prefill",
            draft_model="gpt-2",
            batch_size=8,
            input_tokens=192,
            pipeline_parallel=2,
        ),
        dict(
            command="spec_decode",
            draft_model="gpt-2",
            batch_size=4,
            input_tokens=512,
            output_tokens=30,
            pipeline_parallel=2,
            num_parallel_tokens=5,
            token_acceptance_rate=0.6,
            draft_system_config={},
        ),
        dict(
            command="spec_decode",
            draft_model="gpt-2",
            batch_size=4,
            input_tokens=64,
            output_tokens=17,
            draft_system_config=dict(
                tp=2, pp=1, ub=2, system=dict(flops=300, offchip_mem_bw=1500)
            ),
        ),
        dict(
            stage="prefill",
            model=dict(
                model="custom",
                hidden_size=96,
                num_attention_heads=6,
                num_key_value_heads=2,
                head_dim=16,
                intermediate_size=192,
                vocab_size=500,
                num_decoder_layers=6,
            ),
            tensor_parallel=2,
        ),
    ]
    for bits in ("int8", "int4", "int2", "fp8", "fp6", "fp4", "f32", "bf16"):
        workloads.append(
            dict(
                stage="decode",
                bits=bits,
                input_tokens=33,
                output_tokens=0 if bits == "f32" else 19,
                Bb=1,
            )
        )
    print("case             Python ms    Rust ms    speedup", flush=True)
    for i, settings in enumerate(workloads):
        q = base | settings
        expected = reference(q)
        got = run(q)
        compare(got, plain(expected))
        if "Latency" in got:
            compare(
                run(dict(command="energy", model_df=got["model_df"])),
                float(get_energy(expected["model_df"])),
            )
        times = [[], []]
        for step in range(args.repeat):
            for side in (step % 2, 1 - step % 2):
                start = time.perf_counter_ns()
                (reference if side == 0 else run)(q)
                times[side].append((time.perf_counter_ns() - start) / 1e6)
        ref, rust = map(statistics.median, times)
        print(
            f"{i + 1:02d} {q.get('command', q.get('stage', '')):12s} {ref:10.3f} {rust:10.3f} {ref / rust:9.2f}x",
            flush=True,
        )
        if rust > ref:
            raise AssertionError("Rust median wall time exceeded reference")
    for cmd, fn in [
        ("best", py.get_best_parallelization_strategy),
        ("pareto", py.get_pareto_optimal_performance),
        ("minimum", py.get_minimum_system_size),
    ]:
        kw = dict(
            stage="decode",
            model="gpt-2",
            system_name="H100_GPU",
            input_tokens=50,
            output_tokens=13,
        )
        if cmd != "minimum":
            kw.update(total_nodes=4)
        if cmd == "pareto":
            kw.update(batch_list=[1, 4, 8])
        if cmd == "best":
            kw.update(batch_size=4)
        reference_result = plain(fn(**kw))
        result = run(dict(command=cmd, **kw))
        if cmd == "pareto":
            key = lambda row: (row["batch"], row["TP"], row["PP"])
            reference_result.sort(key=key)
            result.sort(key=key)
        compare(result, reference_result, cmd)
    print("Search, Pareto, platform sizing: passed", flush=True)


if __name__ == "__main__":
    print(platform.platform(), sys.version.split()[0], args.binary, flush=True)
    if args.cold_start:
        cold_start()
    worker = Runner()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            suite(worker)
    finally:
        worker.close()
