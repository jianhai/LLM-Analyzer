from copy import copy


def get_scale_sim_time(op, system):
    device = copy(system)
    device.compute_engine = "scale-sim"
    return op.get_compute_time(device)
