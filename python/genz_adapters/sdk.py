"""Protocol adapter for the optional aiconfigurator and PyTorch Python APIs."""

import contextlib
import functools
import gc
import json
import statistics
import sys
import time


@functools.lru_cache(maxsize=16)
def database(hardware, backend="vllm", version=None):
    from aiconfigurator.sdk.perf_database import (
        get_database,
        get_latest_database_version,
    )

    version = version or get_latest_database_version(hardware, backend)
    db = get_database(hardware, backend, version)
    if db is None:
        raise ValueError(f"No {backend} database for {hardware} version {version}")
    return db


def cuda(q):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device required by real-HW")
    if q["method"] == "gpu":
        p = torch.cuda.get_device_properties("cuda")
        return dict(
            gpu_name=p.name,
            total_memory_gb=p.total_memory / 2**30,
            max_square_matrix_dim=int((p.total_memory / 6) ** 0.5 * 0.8),
            max_batch_size=32,
        )
    tensors = [
        torch.randn(q[k], dtype=torch.float16, device="cuda") for k in ("a", "b")
    ]
    result = torch.einsum(q["equation"], *tensors)
    torch.cuda.synchronize()
    durations = []
    for _ in range(q["repeats"]):
        start = time.perf_counter()
        result = torch.einsum(q["equation"], *tensors)
        torch.cuda.synchronize()
        durations.append(time.perf_counter() - start)
        del result
    del tensors
    torch.cuda.empty_cache()
    gc.collect()
    return statistics.median(durations)


def handle(q):
    if q["method"] in ("cuda", "gpu"):
        return cuda(q)
    from aiconfigurator.sdk import common

    if q["method"] == "list":
        from aiconfigurator.sdk.perf_database import get_supported_databases

        return get_supported_databases()
    db = database(q["hardware"], q.get("backend", "vllm"), q.get("version"))
    if q["method"] == "spec":
        return db.system_spec["gpu"]
    if q["method"] == "query":
        allowed = {
            "gemm",
            "generation_attention",
            "context_attention",
            "nccl",
            "custom_allreduce",
            "p2p",
            "moe",
            "trtllm_alltoall",
        }
        if q["operation"] not in allowed:
            raise ValueError("Unknown SDK operation")
        kwargs = q["kwargs"]
        for key, (enum, member) in q.get("enums", {}).items():
            kwargs[key] = getattr(common, enum)[member]
        return float(getattr(db, "query_" + q["operation"])(**kwargs))
    bits, kind, dims, batch = q["bits"], q["kind"], q["dims"], q["batch"]
    mode = common.DatabaseMode[q.get("mode", "SOL")]
    if kind == 3:
        m, n, k = dims[:3]
        quant = {
            "bf16": "float16",
            "int8": "int8_wo",
            "int4": "int4_wo",
            "fp4": "nvfp4",
        }.get(bits, "fp8")
        return (
            float(
                db.query_gemm(
                    m=batch * n,
                    n=m,
                    k=k,
                    quant_mode=common.GEMMQuantMode[quant],
                    database_mode=mode,
                )
            )
            / 1000
        )
    if kind in (4, 5, 9, 10):
        heads, m, n, d, kv = dims
        kv_dtype = common.KVCacheQuantMode[
            {"bf16": "float16", "int8": "int8"}.get(bits, "fp8")
        ]
        kwargs = dict(
            b=batch,
            n=heads,
            n_kv=kv,
            head_size=d // kv,
            database_mode=mode,
            kvcache_quant_mode=kv_dtype,
        )
        if m > 1:
            fmha = common.FMHAQuantMode["float16" if bits == "bf16" else "fp8"]
            value = db.query_context_attention(
                s=m, prefix=n - m, fmha_quant_mode=fmha, **kwargs
            )
        else:
            value = db.query_generation_attention(s=n, **kwargs)
        return float(value) / 2000
    op = q["collective"]
    size = batch * dims[0] * dims[1]
    quant = common.CommQuantMode[
        {"bf16": "half", "int8": "int8"}.get(q.get("comm_bits", bits), "fp8")
    ]
    elements = int(size // quant.value.memory)
    if op == 5:
        return float(db.query_p2p(message_bytes=size, database_mode=mode)) / 1000
    if op == 1:
        try:
            return (
                float(
                    db.query_custom_allreduce(
                        quant_mode=quant,
                        tp_size=dims[-1],
                        size=elements,
                        database_mode=mode,
                    )
                )
                / 1000
            )
        except (ValueError, KeyError, NotImplementedError):
            pass
    return (
        float(
            db.query_nccl(
                dtype=quant,
                num_gpus=dims[-1],
                operation={
                    1: "all_reduce",
                    2: "alltoall",
                    3: "all_gather",
                    4: "reduce_scatter",
                }[op],
                message_size=elements,
                database_mode=mode,
            )
        )
        / 1000
    )


for line in sys.stdin:
    try:
        with contextlib.redirect_stdout(sys.stderr):
            result = handle(json.loads(line))
        response = json.dumps(dict(ok=result), allow_nan=False)
    except Exception as error:
        response = json.dumps(dict(error=f"{type(error).__name__}: {error}"))
    print(response, flush=True)
