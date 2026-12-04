"""Compare public Python calls in isolated interpreters, including pandas metadata."""

import argparse
import math
import os
from pathlib import Path
import pickle
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def cases():
    import GenZ as g
    from GenZ.LLM_inference.llm_spec_decode import spec_decode_modeling
    from GenZ.Models import MODEL_DICT
    from GenZ.power import get_energy

    npus = dict(flops=340, offchip_mem_bw=900, off_chip_mem_size=8, external_mem_bw=32)
    cfg = g.ModelConfig(
        model="custom",
        hidden_size=96,
        num_attention_heads=6,
        num_key_value_heads=3,
        vocab_size=2000,
        num_decoder_layers=3,
        intermediate_size=256,
    )
    d = dict(
        model="gpt-2",
        input_tokens=64,
        batch_size=8,
        tensor_parallel=2,
        pipeline_parallel=2,
    )
    yield "prefill", lambda: g.prefill_modeling(**d)
    yield "decode", lambda: g.decode_modeling(**d, output_tokens=16, Bb=3)
    yield "profile", lambda: g.prefill_modeling(**d, model_profiling=True)
    yield (
        "spec_profile",
        lambda: spec_decode_modeling(
            **d, draft_model="gpt-2", model_profiling=True, draft_system_config={}
        ),
    )
    yield (
        "chunked",
        lambda: g.chunked_modeling(
            model=cfg, prefill_kv_sizes=[(5, 12)], decode_kv_sizes=[(2, 20), 5]
        ),
    )

    def offload():
        gpu = g.NPU(**npus)
        result = g.decode_modeling(
            model=cfg,
            input_tokens=28,
            output_tokens=4,
            Bb=2,
            system_name=gpu,
            bits="fp8",
            model_offload=True,
        )
        return [result, gpu.get_offchip_mem_bw(), gpu.bits]

    yield "custom_npu", offload

    def frames():
        unit = g.Unit(
            unit_mem="KB", unit_flop="GFLOP", unit_time="usec", unit_compute="Gflops"
        )
        file = g.create_inference_moe_decode_layer(
            24,
            "mixtral_8x7b",
            output_gen_tokens=8,
            tensor_parallel=2,
            expert_parallel=2,
        )
        rows = g.get_model_df(
            file,
            system=g.NPU(bits="int4"),
            unit=unit,
            batch_size=8,
            beam_merge=True,
            beam_size=2,
        )
        return [rows, g.get_summary_table(rows, unit=unit)]

    yield "csv_custom_units", frames

    def raw_rows():
        from GenZ.analyse_model import analysis_model

        layers = [
            ["Repeat", 2, 3, 1, 1, 1, 1, 1, 13],
            ["Logit", 5, 4, 3, 9, 16, 2, 3, 9],
            ["End Repeat", 7, 3, 1, 1, 1, 1, 1, 14],
        ]
        table = analysis_model(
            layers,
            system=g.NPU(),
            unit=g.Unit(unit_time="usec"),
            beam_merge=True,
            beam_size=2,
        )
        return [table, layers]

    yield "mixed_batch_rows", raw_rows

    def reports():
        out = g.prefill_modeling(**d)
        rows = out["model_df"]
        return [
            g.simplify_df(rows),
            get_energy(
                rows, 500, dict(Static=0.3, Compute=0.4, Memory=0.2, Network=0.1)
            ),
        ]

    yield "reports", reports
    from GenZ.Models.Model_sets.microsoft import phi3mini_config

    yield (
        "catalog",
        lambda: [MODEL_DICT.list_models(), phi3mini_config.model_quality.to_dict()],
    )
    for fn in (
        g.get_best_parallelization_strategy,
        g.get_pareto_optimal_performance,
        g.get_minimum_system_size,
    ):
        yield (
            fn.__name__,
            lambda fn=fn: fn(model="gpt-2", input_tokens=128, output_tokens=32),
        )


def portable(value):
    # Keep pandas row/column/index labels and tensor tuples intact in the pickle.
    if isinstance(value, dict):
        return {k: portable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(portable(v) for v in value)
    if type(value).__name__ == "RuntimeBreakdown":
        return dict(value.to_dict())
    return value


def child(path, repeat):
    import GenZ

    results = {}
    for name, fn in cases():
        value = fn()
        times = []
        for _ in range(repeat):
            start = time.perf_counter_ns()
            fn()
            times.append((time.perf_counter_ns() - start) / 1e6)
        results[name] = (portable(value), statistics.median(times))
    with open(path, "wb") as f:
        pickle.dump((str(Path(GenZ.__file__).resolve()), results), f)


def equal(a, b):
    import pandas as pd
    from numbers import Number

    if isinstance(a, pd.DataFrame):
        pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-10, atol=1e-12)
    elif isinstance(a, (list, tuple)):
        assert type(a) == type(b) and len(a) == len(b), (type(a), type(b))
        for i, j in zip(a, b):
            equal(i, j)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            equal(a[k], b[k])
    elif isinstance(a, Number):
        assert math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12), (a, b)
    else:
        assert a == b, (a, b)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reference", type=Path, default=ROOT.parent / "GenZ-LLM-Analyzer")
    p.add_argument("--bindings", type=Path, default=ROOT / "python")
    p.add_argument("--repeat", type=int, default=5)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        outputs = []
        for i, source in enumerate([args.reference, args.bindings]):
            file = tmp / f"{i}.pkl"
            env = os.environ.copy()
            env["PYTHONPATH"] = str(source.resolve())
            env.setdefault("PYTHONWARNINGS", "ignore")
            subprocess.run(
                [sys.executable, __file__, "--child", str(file), str(args.repeat)],
                env=env,
                cwd=tmp,
                check=True,
            )
            with file.open("rb") as f:
                origin, result = pickle.load(f)
            assert Path(origin).is_relative_to(source.resolve()), origin
            outputs.append(result)
        for name, (before, t1) in outputs[0].items():
            after, t2 = outputs[1][name]
            equal(before, after)
            print(f"{name:35s} {t1:9.3f} ms   {t2:9.3f} ms", flush=True)
            if t2 > t1:
                raise AssertionError(f"Python API wall-time regression: {name}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        child(sys.argv[2], int(sys.argv[3]))
    else:
        main()
