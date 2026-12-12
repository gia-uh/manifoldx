"""Session setup for the whole suite.

The shipped engine is the Rust core. The suite keeps pinning the Python
reference as the oracle, so a native change cannot hide a Python regression
and the internal contracts that only the reference exposes stay checked.
Native tests set MANIFOLDX_CORE=rust themselves, and an explicit value in the
environment wins.
"""

import os


def pytest_configure(config):
    os.environ.setdefault("MANIFOLDX_CORE", "python")
