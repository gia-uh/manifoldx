"""Public declarations used by the native brick-wall scene."""

import os
from pathlib import Path
import runpy
import sys
import subprocess

import numpy as np
import pytest
import manifoldx as mx


def test_asleep_is_an_initial_condition_on_an_independent_declaration():
    active = mx.RigidBody.dynamic(mass=2, velocity=(1, 2, 3))
    dormant = active.asleep()
    np.testing.assert_array_equal(active.get_data(1)[0], [2, 1, 2, 3, 0, 0, 0, 0])
    np.testing.assert_array_equal(dormant.get_data(1)[0], [2, 1, 2, 3, 0, 0, 0, 1])


@pytest.mark.parametrize("inject", [False, True])
def test_brick_wall_desktop(inject):
    pytest.importorskip("manifoldx._core_native")
    if sys.platform.startswith("linux") and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        pytest.skip("requires a window server")
    frames = 32 if inject else 240
    subprocess.run(
        [sys.executable, __file__, "injected" if inject else "native"],
        env={**os.environ, "MANIFOLDX_CORE": "rust", "MANIFOLDX_DESKTOP_FRAMES": str(frames)},
        check=True, timeout=90,
    )


def _check_window(inject):
    from manifoldx._desktop import _NativeEngine

    frames = int(os.environ["MANIFOLDX_DESKTOP_FRAMES"])
    original_run = _NativeEngine.run
    before = []
    observed = []

    def instrument(engine, scene):
        @scene.on("startup")
        def remember_wall(event):
            before.append(engine.world.query("Transform").numpy().copy())
        if inject:
            engine.on("frame")(lambda event: observed.append(event["frame"]))
        return original_run(engine, scene)

    _NativeEngine.run = instrument
    example = Path(__file__).resolve().parents[1] / "examples" / "rigid_bodies.py"
    engine = runpy.run_path(str(example))["engine"]
    try:
        report = engine.desktop_report
        assert report["presented"] == frames
        assert all(sample["instances"] == 194 for sample in report["samples"])
        if inject:
            assert len(observed) == frames
            assert report["python_frame_entries"] >= frames
        else:
            assert report["python_frame_entries"] == 0
            after = engine.world.query("Transform").numpy()
            assert np.isfinite(after).all()
            np.testing.assert_array_equal(before[0][0], after[0])
            movement = np.linalg.norm(after[1:129, :3] - before[0][1:129, :3], axis=1)
            assert np.count_nonzero(movement > 0.4) >= 3
            assert after[130:193:2, 1].min() > 0.18
    finally:
        engine.close()


if __name__ == "__main__":
    _check_window(sys.argv[1] == "injected")
