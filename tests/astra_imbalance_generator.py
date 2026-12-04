"""Test fixture for the upstream custom Chakra generator's command-line interface.

Each rank sends a share of its payload to every other rank. The share depends
on the destination. The original unpublished generator is tested separately.
"""

import argparse
from decimal import Decimal
from chakra.schema.protobuf.et_def_pb2 import (
    AttributeProto,
    COMM_RECV_NODE,
    COMM_SEND_NODE,
    GlobalMetadata,
    Node,
)
from chakra.src.third_party.utils.protolib import encodeMessage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--num_npus", type=int, required=True)
    parser.add_argument("--default_comm_size", type=int, required=True)
    parser.add_argument("--default_load_imbalance", required=True)
    args = parser.parse_args()
    shares = list(map(Decimal, args.default_load_imbalance.split()))
    assert args.num_npus == 4 and args.default_comm_size == 67108864
    assert shares == list(map(Decimal, ["0.1", "0.2", "0.3", "0.4"]))
    for rank in range(args.num_npus):
        with open(f"{args.output}.{rank}.et", "wb") as stream:
            encodeMessage(stream, GlobalMetadata(version="1.0.2"))
            for src in range(args.num_npus):
                for dst in range(args.num_npus):
                    if src == dst or rank not in (src, dst):
                        continue
                    tag = src * args.num_npus + dst
                    node = Node(
                        id=tag + 1,
                        name=f"{src} to {dst}",
                        type=COMM_SEND_NODE if rank == src else COMM_RECV_NODE,
                    )
                    node.attr.extend(
                        [
                            AttributeProto(name="comm_src", int32_val=src),
                            AttributeProto(name="comm_dst", int32_val=dst),
                            AttributeProto(name="comm_tag", int32_val=tag),
                            AttributeProto(
                                name="comm_size",
                                int64_val=int(args.default_comm_size * shares[dst]),
                            ),
                        ]
                    )
                    encodeMessage(stream, node)


if __name__ == "__main__":
    main()
