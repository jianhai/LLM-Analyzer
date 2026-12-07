from threading import Lock

from GenZ._bridge import call

system_configs = call("systems", builtin_only=True)
_builtin_names = frozenset(system_configs)
_imported = {}
_lock = Lock()


def _refresh_imported():
    global _imported
    current = call("imported_catalog")["systems"]
    for name in _imported.keys() - current.keys():
        system_configs.pop(name, None)
    for name, spec in current.items():
        if _imported.get(name) != spec:
            system_configs[name] = spec.copy()
    _imported = current


def system_by_name(name):
    if name in _builtin_names:
        return system_configs[name]
    with _lock:
        _refresh_imported()
        return system_configs[name]


_refresh_imported()
