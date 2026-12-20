import os

from setuptools import find_packages, setup

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _BW
except ImportError:  # older setuptools + wheel package
    from wheel.bdist_wheel import bdist_wheel as _BW


class bdist_wheel(_BW):
    """Platform wheel: the package bundles a native binary in _bin/, so it
    must not be tagged py3-none-any."""

    def finalize_options(self):
        self.root_is_pure_lib = False
        super().finalize_options()
        # setuptools>=70 derives root_is_pure from root_is_pure_lib during
        # finalize; the wheel-package command reads root_is_pure directly.
        self.root_is_pure = False


# The wheel bundles the Rust CLI binary under weightsmithy/_bin/, so it is
# platform-specific even though the Python code is pure. Build via
# python/scripts/build_wheel.py (compiles + copies the binary first).
# The llama flavor carries a +llama local version so core/llama wheels for
# the same platform+python never collide. WEIGHTSMITHY_VERSION, when set
# (CI derives it from the git tag, e.g. v0.1.0-alpha.1 -> 0.1.0a1), is the
# base version to which flavor suffixes still append.
_base = os.environ.get("WEIGHTSMITHY_VERSION") or "0.1.0"
if os.environ.get("WEIGHTSMITHY_CUDA_WHEEL") == "1":
    VERSION = f"{_base}+llama.cuda"
elif os.environ.get("WEIGHTSMITHY_LLAMA_WHEEL") == "1":
    VERSION = f"{_base}+llama"
else:
    VERSION = _base
setup(
    packages=find_packages(),
    package_data={"weightsmithy": ["_bin/*"]},
    cmdclass={"bdist_wheel": bdist_wheel},
    version=VERSION,
)
