"""Builds the C coder into textkv/_lib and tags the wheel for the platform (native code, but no Python C API)."""
import os, subprocess, sys
from setuptools import Distribution, setup
from setuptools.command.build_py import build_py
from setuptools.command.bdist_wheel import bdist_wheel


class Build(build_py):
    def run(self): subprocess.check_call([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "build_lib.py")]); super().run()


class Dist(Distribution):
    def has_ext_modules(self): return True


class Wheel(bdist_wheel):
    def get_tag(self): return "py3", "none", super().get_tag()[2]


setup(distclass=Dist, cmdclass={"build_py": Build, "bdist_wheel": Wheel})
