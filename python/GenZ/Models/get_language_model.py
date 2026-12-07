from __future__ import annotations
from datetime import datetime
from difflib import get_close_matches
from enum import IntEnum
import csv
import io
from pathlib import Path
from uuid import uuid4
from .._bridge import call
from .default_models import MODEL_DICT, ModelConfig, _restore
from .utils import *
from .ffn import ffn_prefill, deepseek_ffn_prefill

DATA_PATH = "/tmp/genz/data/"


def _csv_file(text, data_path, name):
    folder = Path(data_path) / "model"
    folder.mkdir(parents=True, exist_ok=True)
    filename = (
        name.replace("/", "_")
        + datetime.now().strftime("%m_%d_%Y_%H_%M_%S")
        + str(uuid4())
        + ".csv"
    )
    (folder / filename).write_text(text)
    return filename


def _generate(scope, stage, name, where, kw):
    args = dict(kw)
    for old, new in [
        ("input_sequence_length", "input_tokens"),
        ("output_gen_tokens", "output_tokens"),
    ]:
        if old in args:
            args[new] = args.pop(old)
    text = call("generate", scope=scope, stage=stage, model=name, **args)
    base = name.model if isinstance(name, ModelConfig) else name
    return _csv_file(
        text, where, base + "_" + ("prefix" if stage == "prefill" else stage) + "_"
    )


def get_configs(name):
    if isinstance(name, ModelConfig):
        return name
    if isinstance(name, str):
        name = name.lower()
        result = MODEL_DICT.get_model(name)
        if result is not None:
            return result
        # A running notebook can outlive a catalog import by the Web service.
        try:
            config = call("config", model=name)
        except ValueError as exc:
            if not str(exc).startswith("Unknown model "):
                raise
        else:
            result = object.__new__(ModelConfig)
            vars(result).update(_restore(config))
            MODEL_DICT.add_model(result)
            return result
        matches = get_close_matches(name, MODEL_DICT.list_models(), cutoff=0.4)
        if matches:
            print("Did you mean one of these models?")
            for match in matches:
                print(f" - {match}")
    raise ValueError(
        "ERROR, model name parsed incorrect, please check!!! Model Name:", name
    )


def get_ffn_implementation(model_config: ModelConfig):
    if model_config.ffn_implementation == "default":
        return ffn_prefill
    elif model_config.ffn_implementation == "deepseek":
        return deepseek_ffn_prefill
    else:
        raise ValueError("FFN implementation not supported")


def save_layers(layers: list, data_path: str, name: str):
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["Name", "M", "N", "D", "H", "Z", "Z", "T"])
    writer.writerows(
        [int(v) if isinstance(v, IntEnum) else v for v in row] for row in layers
    )
    return _csv_file(out.getvalue(), data_path, name)


def repeat_layers(num_repeat: int):
    return [["Repeat", num_repeat, 1, 1, 1, 1, 1, OpType.REPEAT]]


def end_repeat_layers(num_repeat: int):
    return [["End Repeat", num_repeat, 1, 1, 1, 1, 1, OpType.ENDREPEAT]]


def create_inference_moe_prefill_layer(
    input_sequence_length, name="GPT-2", data_path=DATA_PATH, **args
):
    return _generate(
        "layer",
        "prefill",
        name,
        data_path,
        dict(**args, input_sequence_length=input_sequence_length),
    )


def create_inference_moe_decode_layer(
    input_sequence_length,
    name="GPT-2",
    data_path=DATA_PATH,
    output_gen_tokens=32,
    **args,
):
    return _generate(
        "layer",
        "decode",
        name,
        data_path,
        dict(
            **args,
            input_sequence_length=input_sequence_length,
            output_gen_tokens=output_gen_tokens,
        ),
    )


def create_full_prefill_model(
    name: str | ModelConfig = "GPT-2",
    input_sequence_length: int = 1024,
    data_path: str = DATA_PATH,
    **args,
):
    return _generate(
        "full",
        "prefill",
        name,
        data_path,
        dict(**args, input_sequence_length=input_sequence_length),
    )


def create_full_decode_model(
    name: str | ModelConfig = "GPT-2",
    input_sequence_length: int = 1024,
    output_gen_tokens: int = 0,
    data_path: str = DATA_PATH,
    **args,
):
    return _generate(
        "full",
        "decode",
        name,
        data_path,
        dict(
            **args,
            input_sequence_length=input_sequence_length,
            output_gen_tokens=output_gen_tokens,
        ),
    )


def create_full_chunked_model(
    name: str = "GPT-2",
    prefill_kv_sizes: list[int, int] = [],
    decode_kv_sizes: list[int] = [],
    data_path: str = DATA_PATH,
    **args,
):
    return _generate(
        "full",
        "chunked",
        name,
        data_path,
        dict(
            **args, prefill_kv_sizes=prefill_kv_sizes, decode_kv_sizes=decode_kv_sizes
        ),
    )


def create_inference_mamba_prefix_model(
    input_sequence_length, name="jamba", data_path=DATA_PATH, **args
):
    return _generate(
        "mamba",
        "prefill",
        name,
        data_path,
        dict(**args, input_sequence_length=input_sequence_length),
    )


def create_inference_mamba_decode_model(
    input_sequence_length, name="jamba", data_path=DATA_PATH, **args
):
    return _generate(
        "mamba",
        "decode",
        name,
        data_path,
        dict(**args, input_sequence_length=input_sequence_length),
    )


def einsum_test(equation=None, einsum_vars=None):
    if equation is None:
        A = (2, 3, 4)
        B = (2, 4, 5)
        C = (5, 6)
        equation = "ijk,ikl,lm->ijm"
        einsum_vars = parse_einsum_expression(equation, A, B, C)
    layers = [
        [
            "test",
            equation,
            einsum_vars,
            1,
            1,
            1,
            ResidencyInfo.All_offchip,
            OpType.EINSUM,
        ]
    ]
    return save_layers(layers=layers, data_path=DATA_PATH, name="einsum_")
