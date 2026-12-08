from ._native_loader import native
from ._bridge import call


def get_AR_time(data, numNodes, system):
    if native is not None:
        return native.collective_time(
            1, data, numNodes, system.interchip_link_latency, system.interchip_link_bw
        )
    return call("collective", op=1, bytes=data, nodes=numNodes, system_name=system)


def get_AG_time(data, numNodes, system):
    if native is not None:
        return native.collective_time(
            3, data, numNodes, system.interchip_link_latency, system.interchip_link_bw
        )
    return call("collective", op=3, bytes=data, nodes=numNodes, system_name=system)


if native is not None:
    get_message_pass_time = native.get_message_pass_time
else:

    def get_message_pass_time(data, system):
        return call("collective", op=5, bytes=data, nodes=1, system_name=system)


def get_A2A_time(data, numNodes, system):
    if native is not None:
        return native.collective_time(
            2, data, numNodes, system.interchip_link_latency, system.interchip_link_bw
        )
    return call("collective", op=2, bytes=data, nodes=numNodes, system_name=system)
