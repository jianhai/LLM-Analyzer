"""Deployment estimates and persistent model/device presets from the GenZ engine."""
from ._bridge import call as _call


def deployment_sweep(**request):
    """Estimate one closed batch at each requested concurrency, in ascending order."""
    return _call("deployment_sweep", **request)


def catalog(*, builtin_only=False):
    """Return model names, aliases and complete configurations."""
    return _call("catalog", builtin_only=builtin_only)


def systems(*, builtin_only=False):
    """Return device specifications keyed by name."""
    return _call("systems", builtin_only=builtin_only)


def imported_catalog():
    """Read the current user-defined models and devices."""
    return _call("imported_catalog")


def import_catalog(bundle):
    """Atomically import the models and systems in a decoded JSON bundle."""
    return _call("import_catalog", bundle=bundle)


def delete_catalog(kind, name, *, expected=None):
    """Delete one imported preset, optionally checking its observed contents."""
    if expected is None:
        return _call("delete_catalog", kind=kind, name=name)
    return _call("delete_catalog", kind=kind, name=name, expected=expected)


def import_example():
    """Return the UTF-8 JSON bytes also printed by genz --import-example."""
    return _call("import_example").encode("utf-8")
