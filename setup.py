"""setup.py: Build optional FOLD C++20 hardware-native extension (fold_mb._core)."""

import os
import sys
from setuptools import setup

ext_modules = []
cmdclass = {}

if os.environ.get("FOLD_NO_CPP", "0") != "1":
  try:
    from pybind11.setup_helpers import Pybind11Extension, build_ext

    extra_compile_args = []
    extra_link_args = []
    if sys.platform.startswith("linux"):
      extra_compile_args = ["-O3", "-fopenmp"]
      extra_link_args = ["-fopenmp"]
    elif sys.platform == "darwin":
      extra_compile_args = ["-O3"]
    elif sys.platform == "win32":
      extra_compile_args = ["/O2", "/std:c++20", "/openmp"]

    ext_modules = [
        Pybind11Extension(
            "fold_mb._core",
            ["src/fold_core.cpp"],
            cxx_std=20,
            extra_compile_args=extra_compile_args,
            extra_link_args=extra_link_args,
        )
    ]
    cmdclass = {"build_ext": build_ext}
  except Exception:
    ext_modules = []

setup(
    ext_modules=ext_modules,
    cmdclass=cmdclass,
)
