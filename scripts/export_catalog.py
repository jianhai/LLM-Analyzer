"""Refresh embedded data from an installed source checkout (development only)."""

import importlib
import json
from pathlib import Path

from GenZ.Models.default_models import MODEL_DICT, ModelConfig
from Systems.system_configs import system_configs

data = Path(__file__).resolve().parents[1] / "data"
data.mkdir(exist_ok=True)
configs = {c.model: vars(c) for c in MODEL_DICT.models.values()}
aliases = {key.lower(): c.model for key, c in MODEL_DICT.models.items()}
modules = {}
for group in ("alibaba", "google", "meta", "microsoft", "misc", "mistral", "nvidia"):
    module = importlib.import_module(f"GenZ.Models.Model_sets.{group}")
    entries = getattr(module, group + "_models")
    modules[group] = {
        "variables": {
            k: v.model for k, v in vars(module).items() if isinstance(v, ModelConfig)
        },
        "entries": {k: v.model for k, v in entries.items()},
    }
for name, value in [
    (
        "catalog",
        dict(
            configs=configs,
            aliases=aliases,
            modules=modules,
            names={k: c.model for k, c in MODEL_DICT.models.items()},
        ),
    ),
    ("systems", system_configs),
]:
    (data / (name + ".json")).write_text(
        json.dumps(value, indent=2, default=vars) + "\n"
    )
