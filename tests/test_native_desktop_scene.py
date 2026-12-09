"""Application scene ownership and pipeline order in the native desktop loop."""

import os
import subprocess
import sys
import textwrap
from threading import current_thread

import numpy as np
import pytest


def test_background_task_callbacks_run_at_the_frame_boundary(monkeypatch):
    pytest.importorskip("manifoldx._core_native")
    from manifoldx import Engine

    monkeypatch.setenv("MANIFOLDX_CORE", "rust")
    engine = Engine("Tasks")
    owner = current_thread()
    received = []
    try:
        task = engine.background(lambda value: (value, current_thread()))(7)
        assert task.wait()[0] == 7
        task.on_ready(lambda value: received.append((value, current_thread())))
        assert received == []
        engine._begin_application_frame(1 / 60)
        engine._begin_application_frame(1 / 60)
        assert len(received) == 1
        (value, worker), callback_thread = received[0]
        assert value == 7 and worker is not owner and callback_thread is owner
    finally:
        engine.close()



def test_native_scene_bulk_spawn_keeps_every_index_and_tint(monkeypatch):
    pytest.importorskip("manifoldx._core_native")
    from manifoldx import Engine, Transform
    from manifoldx.components import Tint

    monkeypatch.setenv("MANIFOLDX_CORE", "rust")
    engine = Engine("Bulk spawn", width=64, height=48, max_entities=16)
    positions = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.float32)
    colors = np.eye(3, dtype=np.float32)
    frames = []

    @engine.system
    def edit_batch(q, dt):
        frames.append(dt)
        if len(frames) == 1:
            batch = engine.spawn(Transform(pos=positions), Tint(rgb=colors), n=3)
            assert len(set(batch.indices)) == 3
            assert batch.index == batch.indices[0]
            engine.state.batch = batch
            transforms = engine.world.query("Transform").read()
            rows = transforms.numpy().copy()
            rows[:, :3] = positions + 10
            assert [entity.slot for entity in transforms.entities] == list(batch.indices)
            engine.world.replace("Transform", transforms.entities, rows)
        else:
            batch = engine.state.batch
            np.testing.assert_array_equal(
                engine.world.query("Transform").read().numpy()[:, :3], positions + 10,
            )
            np.testing.assert_array_equal(engine.world.query(Tint).read().numpy(), colors)
            batch.destroy()
            assert not engine.world.query(Tint).read().entities

    try:
        engine.render_frame(dt=1 / 60)
        engine.render_frame(dt=1 / 60)
        assert len(frames) == 2
    finally:
        engine.close()


@pytest.mark.parametrize(("pipelined", "instances"), [(True, [1, 1, 2, 1]), (False, [1, 2, 1, 1])])
def test_native_desktop_scene_edits_and_pipeline_order(tmp_path, pipelined, instances):
    pytest.importorskip("manifoldx._core_native")
    if sys.platform.startswith("linux") and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        pytest.skip("requires a window server")

    app = tmp_path / "play.py"
    app.write_text(textwrap.dedent(f"""\
        from manifoldx import Engine, Material, Mesh, Query, Transform
        from manifoldx.components import Component, Fade
        from manifoldx.resources import BasicMaterial, cube
        from manifoldx.types import Float

        engine = Engine("Scene", width=64, height=48, pipelined={pipelined})
        mesh = Mesh(cube(1, 1, 1))
        material = Material(BasicMaterial(color="#fff"))
        engine.spawn(mesh, material, Transform())

        class Late(Component):
            value: Float

        Late.register(engine.store)
        assert engine.world.query(Late).read().entities == ()
        calls = []

        @engine.system
        def animate(q: Query[Late], dt):
            calls.append(tuple(q))
            if len(calls) == 2:
                engine.state.spawned = engine.spawn(mesh, material, Transform(), Late(), Fade())
                entity = engine.state.spawned
                entity.transform.pos = (0.1, 0.0, 0.0)
                engine.store._components["Fade"][entity.index, 0] = 0.7
                assert engine.world.query(Fade).read().numpy()[0, 0] > 0.6
            elif len(calls) == 3:
                assert list(q) == [engine.state.spawned.index]
                engine.destroy(list(q))

        engine.run()
        assert calls == [(), (), (engine.state.spawned.index,), ()]
        assert [s["instances"] for s in engine.desktop_report["samples"]] == {instances}
        """))
    result = subprocess.run(
        [sys.executable, str(app)], cwd=tmp_path,
        env={**os.environ, "MANIFOLDX_CORE": "rust", "MANIFOLDX_DESKTOP_FRAMES": "4"},
        text=True, capture_output=True, timeout=45,
    )
    assert result.returncode == 0, result.stdout + result.stderr
