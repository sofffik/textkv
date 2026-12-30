"""Builds the C coder into textkv/_lib and tags the wheel for the platform (native code, but no Python C API)."""
import os, re, subprocess, sys
from setuptools import Distribution, setup
from setuptools.command.build_py import build_py
from setuptools.command.bdist_wheel import bdist_wheel


HERE = os.path.dirname(os.path.abspath(__file__))


def pypi_readme():
    """README.md for the PyPI page. PyPI does not resolve relative links, so point them at the files of this version."""
    with open(os.path.join(HERE, 'textkv', '__init__.py'), encoding='utf-8') as f:
        version = re.search(r'^__version__ = [\'"]([^\'"]+)', f.read(), re.M).group(1)
    with open(os.path.join(HERE, 'README.md'), encoding='utf-8') as f:
        text = f.read()
    text = re.sub(r' @ git\+https://github\.com/sofffik/textkv', '', text)     # on PyPI the package is installed by name
    text = re.sub(r'"?git\+https://github\.com/sofffik/textkv"?', 'textkv', text)
    text = text.replace('Linux and macOS need a\nC compiler (clang or gcc). On Windows `ziglang` is downloaded for the build, which can take several minutes. Also on Windows,',
                        'Ready packages for Linux (x86-64 and ARM64), macOS and 64-bit Windows\nneed no compiler; elsewhere the package is built from source with clang or gcc. On Windows,')
    page = 'https://github.com/sofffik/textkv/blob/v%s/' % version
    raw = 'https://raw.githubusercontent.com/sofffik/textkv/v%s/' % version
    text = re.sub(r'(src=|srcset=)"(?!https?:)', lambda m: m.group(1) + '"' + raw, text)
    text = re.sub(r'(!\[[^\]]*\]\()(?!https?:|#)', lambda m: m.group(1) + raw, text)
    return re.sub(r'(\]\(|href=")(?!https?:|mailto:|#)', lambda m: m.group(1) + page, text)


class Build(build_py):
    def run(self): subprocess.check_call([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "build_lib.py")]); super().run()


class Dist(Distribution):
    def has_ext_modules(self): return True


class Wheel(bdist_wheel):
    def get_tag(self): return "py3", "none", super().get_tag()[2]


setup(long_description=pypi_readme(), long_description_content_type='text/markdown', distclass=Dist, cmdclass={"build_py": Build, "bdist_wheel": Wheel})
