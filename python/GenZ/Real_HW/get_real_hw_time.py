from copy import copy
from .._bridge import call


def get_max_gpu_size():
    try:
        return call("sdk", method="gpu")
    except ValueError as e:
        if "CUDA device required" not in str(
            e
        ) and "No module named 'torch'" not in str(e):
            raise
        return dict(
            gpu_name="No GPU available",
            total_memory_gb=0,
            max_square_matrix_dim=0,
            max_batch_size=0,
        )


def run_einsum(einsum_str, tensor_a_shape, tensor_b_shape, num_repeats):
    return 1000 * call(
        "sdk",
        method="cuda",
        equation=einsum_str,
        a=tensor_a_shape,
        b=tensor_b_shape,
        repeats=num_repeats,
    )


def get_real_hw_time(op, system):
    device = copy(system)
    device.compute_engine = "real-hw"
    return op.get_compute_time(device)
