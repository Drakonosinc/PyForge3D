from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from setuptools import setup
from setuptools.command.build_py import build_py as _build_py


def _lib_ext() -> str:
    if sys.platform == "win32":
        return ".dll"
    if sys.platform == "darwin":
        return ".dylib"
    return ".so"


def _compile_native(out_path: str) -> None:
    c_src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src", "pyforge3d", "renderer", "_native_rasterizer.c")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    compiler = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    is_msvc = False
    if compiler is None and sys.platform == "win32":
        compiler = shutil.which("cl")
        is_msvc = compiler is not None
    if compiler is None:
        raise RuntimeError("No C compiler found on PATH while PYFORGE3D_BUILD_WHEEL=1.")

    if is_msvc:
        with tempfile.TemporaryDirectory(prefix="pf3d_wheel_msvc_") as tmp_dir:
            cmd = [compiler, "/O2", "/LD", "/nologo", c_src, f"/Fo:{tmp_dir}{os.sep}", f"/Fe:{out_path}"]
            subprocess.check_call(cmd)
        for ext in (".exp", ".lib"):
            sidecar = os.path.splitext(out_path)[0] + ext
            if os.path.exists(sidecar):
                os.remove(sidecar)
    else:
        cmd = [compiler, "-O3", "-fno-math-errno", "-shared"]
        if sys.platform == "win32":
            cmd.append("-static-libgcc")
        else:
            cmd.extend(["-fPIC", "-pthread"])
        cmd.extend([c_src, "-o", out_path])
        if sys.platform != "win32":
            cmd.append("-lm")
        subprocess.check_call(cmd)


class BuildPyWithOptionalNative(_build_py):
    def run(self) -> None:
        super().run()
        if os.environ.get("PYFORGE3D_BUILD_WHEEL", "").strip() == "1":
            out_path = os.path.join(self.build_lib, "pyforge3d", "renderer", f"_pyforge3d_native{_lib_ext()}")
            _compile_native(out_path)


cmdclass: dict = {"build_py": BuildPyWithOptionalNative}

if os.environ.get("PYFORGE3D_BUILD_WHEEL", "").strip() == "1":
    try:
        from wheel.bdist_wheel import bdist_wheel as _bdist_wheel

        class PlatformBdistWheel(_bdist_wheel):
            def finalize_options(self) -> None:
                super().finalize_options()
                self.root_is_pure = False

            def get_tag(self) -> tuple[str, str, str]:
                _, _, plat = super().get_tag()
                return ("py3", "none", plat)

        cmdclass["bdist_wheel"] = PlatformBdistWheel
    except ImportError:
        pass

setup(cmdclass=cmdclass)
