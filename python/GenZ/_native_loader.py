"""Locate the bundled extension or the shared library of a Cargo source build."""

import importlib
import importlib.machinery
import importlib.util
from pathlib import Path
import sys

try:
    native = importlib.import_module("GenZ._native")
except ModuleNotFoundError as exc:
    if exc.name != "GenZ._native":
        raise
    stem = {"darwin": "libgenz_native.dylib", "win32": "genz_native.dll"}.get(
        sys.platform, "libgenz_native.so"
    )
    path = Path(__file__).resolve().parents[2] / "target/release" / stem
    native = None
    if path.is_file():
        name = "GenZ._native"
        loader = importlib.machinery.ExtensionFileLoader(name, str(path))
        spec = importlib.util.spec_from_file_location(name, path, loader=loader)
        native = importlib.util.module_from_spec(spec)
        loader.exec_module(native)
        sys.modules[name] = native
