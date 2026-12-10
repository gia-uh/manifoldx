"""Run only with an installed wheel, from the verifier's disposable cwd."""

import os
import sys

from manifoldx import Engine
from manifoldx._core import _selection
import manifoldx.engine as engine_module

state = sys.argv[1]
# An empty value and "python" select the reference on purpose, and neither
# loads the extension.
for value in ("", "python"):
    os.environ["MANIFOLDX_CORE"] = value
    engine = Engine("selection", max_entities=16)
    assert engine._device is None
    assert engine.store.max_entities == 16
    assert "manifoldx._core_native" not in sys.modules

# Unset selects the shipped native engine when the installed extension loads,
# the reference when the wheel carries none, and fails loudly on a broken one.
os.environ.pop("MANIFOLDX_CORE", None)
if state == "installed":
    name, _ = _selection()
    assert name == "rust", name
    assert "manifoldx._core_native" in sys.modules
elif state == "missing":
    name, _ = _selection()
    assert name == "python", name
else:
    try:
        _selection()
    except ImportError as exc:
        assert "could not load" in str(exc), exc
    else:
        raise AssertionError("unset selected a broken extension")

os.environ["MANIFOLDX_CORE"] = "rust"


def reject_python_initialization(*args, **kwargs):
    raise AssertionError("Rust selection reached Python initialization")


engine_module._warm_wgpu_types = reject_python_initialization
engine_module.EntityStore = reject_python_initialization
if state == "installed":
    name, bootstrap = _selection()
    assert name == "rust" and bootstrap["graphics"] == "native desktop base", bootstrap
    engine = Engine("selection", max_entities=16)
    assert engine._world._capacity == 16 and engine._graphics is not None
    engine.close()
    print("Rust Engine constructed from the installed native wheel")
    sys.exit(0)
elif state == "missing":
    expected, message = ImportError, "requires manifoldx._core_native"
else:
    assert state == "unloadable", state
    expected, message = ImportError, "manifoldx._core_native could not load"

try:
    Engine("selection")
except expected as exc:
    assert message in str(exc), str(exc)
    if state == "missing":
        assert isinstance(exc.__cause__, ModuleNotFoundError)
    elif state == "unloadable":
        assert isinstance(exc.__cause__, (ImportError, OSError)), exc.__cause__
        assert not isinstance(exc.__cause__, ModuleNotFoundError), exc.__cause__
    print(f"rust {state}: {type(exc).__name__}: {exc}")
else:
    raise AssertionError("Rust selection constructed a Python Engine")
print("Python startup usable; Rust rejected before Engine state initialization")
