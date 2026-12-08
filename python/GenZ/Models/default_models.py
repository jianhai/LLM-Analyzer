from math import ceil, lcm
import inspect
import sys
from threading import Lock
from typing import Optional
from .model_quality import QualityMetricsCollection, QualityMetric
from . import model_quality as quality_types
from .._bridge import call


def _restore(config):
    quality = config.get("model_quality")
    if isinstance(quality, dict):
        metrics = QualityMetricsCollection()
        for fields in quality.get("metrics", []):
            metric_class = getattr(quality_types, fields["name"], QualityMetric)
            metric = object.__new__(metric_class)
            vars(metric).update(fields)
            metrics.add_metric(metric)
        config["model_quality"] = metrics
    return config


class ModelConfig:
    def __init__(
        self,
        model="dummy",
        vocab_size=32000,
        max_model_len=128000,
        hidden_size=4096,
        intermediate_size=11008,
        num_ffi=1,
        num_encoder_layers=0,
        num_decoder_layers=32,
        num_attention_heads=32,
        head_dim=None,
        num_key_value_heads=None,
        hidden_act="silu",
        sliding_window=None,
        ffn_implementation="default",
        moe_layer_freq=None,
        num_experts=1,
        expert_top_k=1,
        moe_intermediate_size=None,
        n_shared_experts=0,
        shared_expert_intermediate_size=None,
        first_k_dense_replace=None,
        mamba_d_state=None,
        mamba_d_conv=None,
        mamba_expand=None,
        mamba_dt_rank="auto",
        mamba_conv_bias=True,
        mamba_proj_bias=False,
        mamba_layer_period=1,
        attn_layer_offset=0,
        attn_layer_period=1,
        expert_layer_offset=0,
        expert_layer_period=1,
        model_quality: Optional[QualityMetricsCollection] = None,
        w4a8c8_compute_dtype=None,
        **kwargs,
    ):
        self.model = model
        if w4a8c8_compute_dtype is not None:
            self.w4a8c8_compute_dtype = w4a8c8_compute_dtype
        self.vocab_size = vocab_size
        self.max_model_len = max_model_len  ## Maximum length of the model
        self.num_decoder_layers = num_decoder_layers
        self.num_encoder_layers = num_encoder_layers

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_ffi = num_ffi
        self.hidden_act = hidden_act

        # Attention Parameters
        self.num_attention_heads = num_attention_heads
        self.sliding_window = sliding_window
        # for backward compatibility
        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads
        if head_dim is None:
            head_dim = self.hidden_size // self.num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim

        # MoE Parameters
        self.is_moe = num_experts > 1
        self.moe_layer_freq = (
            moe_layer_freq  ## If n, than every nth value is moe layer.
        )
        self.num_experts = num_experts
        self.expert_top_k = expert_top_k
        self.moe_intermediate_size = (
            moe_intermediate_size
            if moe_intermediate_size is not None
            else intermediate_size
        )
        self.n_shared_experts = n_shared_experts
        self.shared_expert_intermediate_size = (
            shared_expert_intermediate_size
            if shared_expert_intermediate_size is not None
            else intermediate_size
        )
        self.first_k_dense_replace = first_k_dense_replace

        # Mamba Parameters
        self.mamba_d_state = mamba_d_state
        self.mamba_d_conv = mamba_d_conv
        self.mamba_expand = mamba_expand if mamba_expand is not None else 1
        self.mamba_dt_rank = (
            ceil(self.hidden_size / 16) if mamba_dt_rank == "auto" else mamba_dt_rank
        )
        self.mamba_conv_bias = mamba_conv_bias
        self.mamba_proj_bias = mamba_proj_bias
        self.is_mamba = mamba_d_state is not None

        # Multi-Type Model Parameters
        self.expert_layer_period = expert_layer_period
        self.expert_layer_offset = expert_layer_offset
        self.attn_layer_period = attn_layer_period
        self.attn_layer_offset = attn_layer_offset
        self.mamba_layer_period = mamba_layer_period

        # Create the 2D list of parameters
        # print(self.is_mamba, self.is_moe)
        self.layer_type = (
            [["MHA-global", "Dense"]] if not (self.is_mamba or self.is_moe) else []
        )
        if self.is_mamba and self.is_moe:
            self.unique_layers = lcm(
                self.mamba_layer_period,
                self.expert_layer_period,
                self.attn_layer_period,
            )
        elif self.is_mamba:
            self.unique_layers = self.mamba_layer_period
        elif self.is_moe:
            self.unique_layers = self.expert_layer_period
        else:
            self.unique_layers = 1
        if self.num_decoder_layers % self.unique_layers:
            raise AssertionError(
                "Number of decoder layers must be divisible by the unique layers"
            )
        self.layer_type = (
            [["MHA-global", "Dense"]]
            if not (self.is_mamba or self.is_moe)
            else [
                [
                    "Mamba"
                    if self.is_mamba and i % self.mamba_layer_period == 0
                    else "MHA-global",
                    "MoE"
                    if self.is_moe
                    and i % self.expert_layer_period == self.expert_layer_offset
                    else "Dense",
                ]
                for i in range(self.unique_layers)
            ]
        )
        self.ffn_implementation = ffn_implementation
        self.model_quality = model_quality

    @property
    def layers_block_type(self):
        return [
            "MHA-global"
            if i % self.attn_layer_period == self.attn_layer_offset
            else "Mamba"
            for i in range(self.num_decoder_layers)
        ]

    @property
    def layers_num_experts(self):
        return [
            self.num_experts
            if i % self.expert_layer_period == self.expert_layer_offset
            else 1
            for i in range(self.num_decoder_layers)
        ]

    def get_kv_size(self):
        return 2 * self.num_decoder_layers * self.head_dim * self.num_key_value_heads

    def __str__(self):
        return str(vars(self))


def get_all_model_configs(file_name):
    current_module = sys.modules[file_name]
    model_configs = {}
    for name, obj in inspect.getmembers(current_module):
        if isinstance(obj, ModelConfig):
            model_configs[obj.model.lower()] = obj
            if "/" in obj.model:
                model_configs[obj.model.split("/")[1].lower()] = obj
    return model_configs


class ModelCollection:
    def __init__(self, models=None):
        if models is not None:
            self.models = models
        else:
            self.models = {}

    def add_model(self, model_config):
        if not isinstance(model_config, ModelConfig):
            raise TypeError("model_config must be an instance of ModelConfig")
        self.models[model_config.model] = model_config

    def get_model(self, model_name):
        model_name_lower = model_name.lower()
        for name in self.models:
            if name.lower() == model_name_lower:
                return self.models[name]
        return None

    def remove_model(self, model_name):
        if model_name in self.models:
            del self.models[model_name]

    def list_models(self):
        names = {}
        for key, model in self.models.items():
            previous = names.get(model)
            if previous is None or len(key) > len(previous):
                names.pop(model, None)
                names[model] = key
        return list(names.values())

    def add_model_collection(self, model_collection):
        if not isinstance(model_collection, ModelCollection):
            raise TypeError("model_collection must be an instance of ModelCollection")
        self.models.update(model_collection.models)

    def __str__(self):
        return str({name: str(config) for name, config in self.models.items()})


class _CatalogModels(ModelCollection):
    _lock = Lock()

    def __init__(self, models):
        super().__init__(models)
        self._imported = {}
        self._refresh_imported()

    def _refresh_imported(self):
        current = call("imported_catalog")["models"]
        for name in self._imported.keys() - current.keys():
            self.remove_model(name)
        for name, config in current.items():
            if self._imported.get(name) != config:
                model = object.__new__(ModelConfig)
                vars(model).update(_restore(config.copy()))
                self.add_model(model)
        self._imported = current

    def get_model(self, model_name):
        with self._lock:
            if model_name.lower() not in _catalog["aliases"]:
                self._refresh_imported()
            return super().get_model(model_name)

    def list_models(self):
        with self._lock:
            self._refresh_imported()
            return super().list_models()


_catalog = call("catalog", builtin_only=True)
_instances = {k: object.__new__(ModelConfig) for k in _catalog["configs"]}
for k, cfg in _catalog["configs"].items():
    vars(_instances[k]).update(_restore(cfg))
MODEL_DICT = _CatalogModels(
    {k: _instances[v] for k, v in _catalog.get("names", _catalog["aliases"]).items()}
)
