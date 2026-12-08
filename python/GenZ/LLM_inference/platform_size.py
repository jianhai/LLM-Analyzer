from .._bridge import call


def get_minimum_system_size(
    stage="decode",
    model="llama2_7b",
    max_batch_size=1,
    beam_size=1,
    input_tokens=2000,
    output_tokens=256,
    system_name={
        "Flops": 200,
        "Memory_size": 32,
        "Memory_BW": 1000,
        "ICN": 300,
        "real_values": True,
    },
    bits="bf16",
    debug=False,
):
    args = dict(locals())
    args["batch_size"] = args.pop("max_batch_size")
    return call("minimum", **args)
