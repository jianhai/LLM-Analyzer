"""Bundle the release CLI and the CPython stable-ABI extension."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
from setuptools import setup, Distribution
from setuptools.command.build_py import build_py


class Build(build_py):
    def run(self):
        super().run()
        root = Path(__file__).parent.resolve()
        target = Path(self.build_lib).resolve().parent / "cargo"
        subprocess.run(
            ["cargo", "build", "--release", "--workspace", "--locked", "--target-dir", str(target)],
            cwd=root,
            check=True,
        )
        name = "genz.exe" if os.name == "nt" else "genz"
        folder = Path(self.build_lib) / "GenZ" / "_bin"
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy2(target / "release" / name, folder / name)
        library = {"win32": "genz_native.dll", "darwin": "libgenz_native.dylib"}.get(
            sys.platform, "libgenz_native.so"
        )
        extension = "_native.pyd" if os.name == "nt" else "_native.abi3.so"
        shutil.copy2(target / "release" / library, folder.parent / extension)


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return True


setup(
    cmdclass={"build_py": Build},
    distclass=BinaryDistribution,
    options={"bdist_wheel": {"py_limited_api": "cp310"}},
)
