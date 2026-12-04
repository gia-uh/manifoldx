"""Exercise the signed-off example through the installed desktop engine."""

import math
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import pytest


def _contract():
    design = Path(__file__).resolve().parents[1] / "design.md"
    code = design.read_text().split("## Hello World\n", 1)[1]
    code = code.split("```python {run}\n", 1)[1].split("```", 1)[0]
    assert len(code.splitlines()) == 27
    return code


def test_entity_system_rejects_unsupported_expression_at_registration(monkeypatch):
    pytest.importorskip("manifoldx._core_native")
    from manifoldx import Engine, modeling
    from manifoldx.compute.transpile import ComputeShaderCompileError

    monkeypatch.delenv("MANIFOLDX_CORE", raising=False)
    engine = Engine("Invalid entity system")
    scene = engine.scene("invalid")

    @scene.on("startup")
    def setup(event):
        entity = scene.spawn(modeling.box(), color="blue", position=(0, 0, 0))

        @entity.system
        def unsupported(e, clock):
            e.position.y = math.cos(clock.time)

    with pytest.raises(ComputeShaderCompileError) as error:
        engine.run(scene)
    assert error.value.filename == __file__
    assert Path(__file__).read_text().splitlines()[error.value.line - 1].strip() == (
        "e.position.y = math.cos(clock.time)"
    )
    assert error.value.col > 1


def test_bound_kernel_does_not_follow_reused_slot():
    pytest.importorskip("manifoldx._core_native")
    from manifoldx import World
    from manifoldx.compute.kernel import _compile_entity

    def move(e, clock):
        e.position.y = clock.time

    world = World(1)
    world.register("Transform", kind="f32", width=10)
    (old,) = world.spawn(payload={"Transform": np.zeros((1, 10), dtype="float32")})
    world._register_kernel(_compile_entity(move), "cpu", old)
    world._native.destroy(world._handles((old,)))
    (new,) = world.spawn(payload={"Transform": np.full((1, 10), 7, dtype="float32")})
    assert new.slot == old.slot and new.generation != old.generation
    world.run(frames=2, paced=False)
    assert world.query("Transform").numpy().tolist() == [[7] * 10]


@pytest.mark.parametrize(
    ("frames", "time", "inject"),
    [(300, 5.0, False), (60, math.pi / 6, False), (96, math.pi / 6, False),
     (60, math.pi / 2, False), (96, math.pi / 2, False), (3, 0.05, True)],
)
def test_literal_contract_native_desktop(tmp_path, frames, time, inject):
    pytest.importorskip("manifoldx._core_native")
    if sys.platform.startswith("linux") and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        pytest.skip("requires a window server")

    example = tmp_path / "hello.py"
    example.write_text(_contract())
    driver = tmp_path / "check.py"
    driver.write_text(textwrap.dedent(f"""\
        import math
        import runpy
        import numpy as np
        from manifoldx._desktop import _NativeEngine

        run = _NativeEngine.run
        observed = []
        def instrument(engine, scene):
            engine.set_fixed_timestep({time!r} / {frames})
            if {inject!r}:
                engine.on("frame")(lambda event: observed.append(event["frame"]))
            return run(engine, scene)
        _NativeEngine.run = instrument

        engine = runpy.run_path({str(example)!r})["engine"]
        report = engine.desktop_report
        assert report["presented"] == report["scheduler_frames"] == {frames}
        assert all(sample["instances"] == 3 for sample in report["samples"])
        if {inject!r}:
            assert len(observed) == {frames}
        assert report["python_frame_entries"] == 0, "native Python entry probe fired"
        t = {time!r}
        assert abs(report["elapsed"] - t) < 1e-6
        np.testing.assert_allclose(engine.camera.position, (0, 3, 10))
        np.testing.assert_allclose(engine.camera.target, (0, 1, 0))
        sphere, box, pyramid = engine.world.query("Transform").numpy()
        np.testing.assert_allclose(sphere[:3], (-2.5, 1 + .6 * math.sin(3*t), 0), atol=1e-5)
        rotation = np.array([0, math.sin(.75*t), 0, math.cos(.75*t)])
        sign = np.sign(np.dot(box[3:7], rotation))
        np.testing.assert_allclose(box[3:7], sign * rotation, atol=1e-5)
        np.testing.assert_allclose(1.5 * pyramid[7], 1.5 * (1 + .3 * math.sin(2*t)), atol=1e-5)
        """))
    env = {**os.environ, "MANIFOLDX_DESKTOP_FRAMES": str(frames)}
    env.pop("MANIFOLDX_CORE", None)
    result = subprocess.run(
        [sys.executable, str(driver)], env=env, capture_output=True, text=True, timeout=60,
    )
    if inject:
        assert result.returncode != 0
        assert "AssertionError: native Python entry probe fired" in result.stderr
    else:
        assert result.returncode == 0, result.stdout + result.stderr
