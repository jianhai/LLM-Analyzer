from ..default_models import _catalog, _instances


def _members(group):
    module = _catalog["modules"][group]
    entries = {k: _instances[v] for k, v in module["entries"].items()}
    configs = {k: _instances[v] for k, v in module["variables"].items()}
    return {group + "_models": entries, **configs}
