"""Replay both real-HW adapters on CPU PyTorch and compare their CUDA API requests.

This is a functional check of the backend protocol. Timing samples are discarded.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CASES = [
    [8, 16, 16, 1, 1, 0, 3],
    [8, 3, 7, 16, 2, 3, 4],
    [8, 3, 7, 16, 2, 1, 5],
    [4, 1, 11, 8, 1, 3, 9],
    [4, 1, 11, 8, 1, 1, 10],
]


def enable_trace():
    """Test-only instrumentation, loaded in fresh interpreters via sitecustomize."""
    import torch

    log = Path(os.environ["GENZ_REPLAY_LOG"])
    randn, einsum = torch.randn, torch.einsum
    rng = torch.Generator(device="cpu").manual_seed(815)

    def record(*fields):
        with log.open("a") as stream:
            print(json.dumps(fields), file=stream)

    def allocate(shape, *, dtype, device):
        record("allocate", list(shape), str(dtype), str(device))
        return randn(shape, dtype=dtype, device="cpu", generator=rng)

    def contraction(equation, a, b):
        value = einsum(equation, a, b)
        checksum = hashlib.sha256(value.numpy().tobytes()).hexdigest()
        record("einsum", equation, list(value.shape), checksum)
        return value

    torch.randn = allocate
    torch.einsum = contraction
    torch.cuda.is_available = lambda: True
    torch.cuda.synchronize = lambda: record("synchronize")
    torch.cuda.empty_cache = lambda: record("empty_cache")


def run_original(reference):
    sys.path.insert(0, str(reference))
    from GenZ import NPU
    from GenZ.operators import GEMM, Logit, Attend
    from GenZ.Real_HW.get_real_hw_time import get_real_hw_time

    system = NPU(compute_engine="real-hw")
    for dims in CASES:
        cls = {3: GEMM, 4: Logit, 5: Attend, 9: Logit, 10: Attend}[dims[-1]]
        op = cls(["work", 2, *dims], (1, 1, 1))
        get_real_hw_time(op, system)
    op = GEMM(["unsupported", 2, 8, 7, 16, 1, 1, 0, 3], (1, 1, 1))
    try:
        get_real_hw_time(op, system)
    except AssertionError:
        return
    raise AssertionError("Reference accepted mismatched GEMM dimensions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference", type=Path, default=ROOT.parent / "GenZ-LLM-Analyzer"
    )
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/genz")
    args = parser.parse_args()
    import torch

    print(f"CPU replay on PyTorch {torch.__version__}", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "sitecustomize.py").write_text(
            "from verify_cuda_contract import enable_trace\nenable_trace()\n"
        )
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            [tmp, str(ROOT / "scripts"), env.get("PYTHONPATH", "")]
        )
        env["GENZ_BACKEND_PYTHON"] = sys.executable
        original, native = folder / "reference.jsonl", folder / "rust.jsonl"
        subprocess.run(
            [sys.executable, __file__, "--original", str(args.reference.resolve())],
            cwd=folder,
            env=dict(env, GENZ_REPLAY_LOG=str(original)),
            check=True,
        )

        queries = [
            dict(
                command="analyze",
                batch_size=2,
                system_name=dict(compute_engine="real-hw"),
                csv="Name,M,N,D,H,Z,Z,T\nwork," + ",".join(map(str, dims)),
            )
            for dims in [*CASES, [8, 7, 16, 1, 1, 0, 3]]
        ]
        run = subprocess.run(
            [args.binary.resolve(), "--stream"],
            cwd=folder,
            env=dict(env, GENZ_REPLAY_LOG=str(native)),
            text=True,
            input="".join(json.dumps(q) + "\n" for q in queries),
            capture_output=True,
            check=True,
        )
        results = list(map(json.loads, run.stdout.splitlines()))
        assert len(results) == len(queries) and all(
            "ok" in row for row in results[:-1]
        ), results
        assert "error" in results[-1]
        events = [json.loads(line) for line in original.read_text().splitlines()]
        actual = [json.loads(line) for line in native.read_text().splitlines()]
        assert events == actual, (
            "Allocation, operation output or synchronization differs"
        )
        expected = ["allocate"] * 2 + ["einsum", "synchronize"] * 6 + ["empty_cache"]
        assert [e[0] for e in events] == expected * len(CASES)
        assert all(
            e[2:] == ["torch.float16", "cuda"] for e in events if e[0] == "allocate"
        )
        print(
            f"{len(CASES)} operator forms and {len(events)} events matched, including 30 FP16 output checksums. Invalid GEMM matched."
        )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--original"]:
        run_original(Path(sys.argv[2]))
    else:
        main()
