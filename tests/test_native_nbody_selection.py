"""Verify collection semantics and the generated native desktop example."""

import os
from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import manifoldx as mx
from manifoldx.components import Component
from manifoldx.compute.transpile import ComputeShaderCompileError
from manifoldx.types import Float, Vector3


class Drift(Component):
    velocity: Vector3


class Weight(Component):
    mass: Float


class Body(mx.Entity):
    transform: mx.Transform
    motion: Drift
    weight: Weight
    mesh: mx.Mesh


class Unplaced(mx.Entity):
    motion: Drift


def _scene(monkeypatch):
    pytest.importorskip("manifoldx._core_native")
    monkeypatch.delenv("MANIFOLDX_CORE", raising=False)
    engine = mx.Engine("Selection semantics", max_entities=16)
    return engine, engine.scene("selection")


def test_different_force_and_stable_membership(monkeypatch):
    engine, scene = _scene(monkeypatch)
    moving = scene.select(Drift)
    heavy = scene.select(Weight).where(lambda weight: weight.mass >= 2.0)

    @scene.on("startup")
    def populate(event):
        for x, mass in [(1, 2), (3, 5), (10, 1)]:
            scene.spawn(Body(transform=mx.Transform(position=(x, 0, 0)),
                             motion=Drift(velocity=(0, 0, 0)), weight=Weight(mass=mass)))
        bare = scene.spawn(mx.Entity())
        assert bare.slot == 3

    @moving.system
    def step(bodies, clock):
        for source in heavy:
            source.mass *= 0.1
        for body in bodies:
            for source in heavy:
                delta = source.entity.transform.position - body.entity.transform.position
                body.velocity += delta * (3 * source.mass * clock.dt)
        for body in bodies:
            body.entity.transform.position += body.velocity * clock.dt

    scene._setup(None)
    world = engine.world
    assert len(world.query("Mesh").read().entities) == 0
    assert len(world.query("Transform").read().entities) == 3
    assert world._native.live_handles([3]) == [(3, 1)]
    world.run(frames=2, hz=2, paced=False)
    mass = np.array([0.2, 0.5])
    x = np.array([1.0, 3.0, 10.0])
    velocity = ((x[:2] - x[:, None]) * mass * (3 * 0.5)).sum(axis=1)
    np.testing.assert_allclose(world.query(Drift).numpy("velocity")[:, 0], velocity, atol=1e-6)
    np.testing.assert_allclose(world.query("Transform").numpy()[:, 0], x + velocity, atol=1e-6)
    np.testing.assert_allclose(world.query(Weight).numpy("mass")[:, 0], [*mass, 1], atol=1e-6)


def test_incompatible_owner_names_the_access(monkeypatch):
    engine, scene = _scene(monkeypatch)
    moving = scene.select(Drift)

    @scene.on("startup")
    def populate(event):
        scene.spawn(Unplaced(motion=Drift(velocity=(0, 0, 0))))

    @moving.system
    def step(bodies, clock):
        for body in bodies:
            body.velocity = body.entity.transform.position

    with pytest.raises(ComputeShaderCompileError, match="incompatible owner component") as error:
        engine.run(scene)
    assert error.value.filename == __file__
    assert Path(__file__).read_text().splitlines()[error.value.line - 1].strip() == (
        "body.velocity = body.entity.transform.position"
    )


@pytest.mark.parametrize("inject", [False, True])
def test_literal_nbody_desktop(tmp_path, inject):
    pytest.importorskip("manifoldx._core_native")
    if sys.platform.startswith("linux") and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        pytest.skip("requires a window server")

    example = Path(__file__).resolve().parents[1] / "examples" / "nbody_select.py"
    driver = tmp_path / "verify.py"
    driver.write_text(textwrap.dedent(f"""\
        import runpy
        import numpy as np
        from manifoldx._desktop import _NativeEngine

        run = _NativeEngine.run
        observed = []
        initial = []
        def instrument(engine, scene):
            engine.set_fixed_timestep(1 / 60)
            components = scene._startup[0].__globals__
            @scene.on("startup")
            def read_initial(event):
                columns = ("Transform", components["Motion"], components["Gravity"])
                initial.extend(engine.world.query(column).numpy().copy() for column in columns)
            if {inject!r}:
                engine.on("frame")(lambda event: observed.append(event["frame"]))
            return run(engine, scene)
        _NativeEngine.run = instrument

        example = runpy.run_path({str(example)!r})
        engine = example["engine"]
        report = engine.desktop_report
        assert report["presented"] == report["scheduler_frames"] == 4
        assert report["samples"]
        assert all(sample["instances"] == 2080 for sample in report["samples"])
        if {inject!r}:
            assert len(observed) == 4
        assert report["python_frame_entries"] == 0, "native Python entry probe fired"
        np.testing.assert_allclose(engine.camera.position, (0, 0, 85))
        np.testing.assert_allclose(engine.camera.target, (0, 0, 0))
        transform, velocity, mass = initial
        assert mass.shape == (32, 1)
        assert velocity.shape == (2080, 3)
        pos = transform[:, :3].astype(np.float64)
        start = pos.copy()
        velocity = velocity.astype(np.float64)
        for _ in range(4):
            delta = pos[None, :32, :] - pos[:, None, :]
            d2 = (delta ** 2).sum(axis=2) + 0.05 ** 2
            velocity += (delta * (mass[:, 0] / (60 * d2 ** 1.5))[..., None]).sum(axis=1)
            pos += velocity / 60
        actual = engine.world.query("Transform").numpy()[:, :3]
        np.testing.assert_allclose(actual, pos, atol=8e-6, rtol=2e-6)
        assert np.min(np.linalg.norm(actual - start, axis=1)) > 0.01
        """))
    env = {**os.environ, "MANIFOLDX_DESKTOP_FRAMES": "4"}
    env.pop("MANIFOLDX_CORE", None)
    result = subprocess.run(
        [sys.executable, str(driver)], env=env, capture_output=True, text=True, timeout=90,
    )
    if inject:
        assert result.returncode != 0
        assert "AssertionError: native Python entry probe fired" in result.stderr
    else:
        assert result.returncode == 0, result.stdout + result.stderr
