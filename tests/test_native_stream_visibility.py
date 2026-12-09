"""Stream visibility at the native renderer's scene barrier."""

import pytest

from manifoldx import Engine


@pytest.fixture
def scene(monkeypatch):
    native = pytest.importorskip("manifoldx._core_native")
    if not hasattr(native, "_NativeGraphics"):
        pytest.skip("native renderer is unavailable")
    monkeypatch.setenv("MANIFOLDX_CORE", "rust")
    engine = Engine("Stream visibility", width=64, height=64, max_entities=1024)
    try:
        yield engine._graphics, engine.world._native
    finally:
        engine.close()


def submit(graphics, version, *, count=1, key=None):
    if key is None:
        # Interleave two producers in a single native scene.
        key = (1 + version % 2, 0, version, 0)
    return graphics.stream_commit(
        key, version, [], (0.0, 0.0, 0.0), [(count, [])], [], True
    )


def test_native_visibility_burst_is_drained_across_frames(scene):
    graphics, world = scene
    for version in range(1, 131):
        assert submit(graphics, version) is not False

    published = 0
    frames = []
    while published < 130 and len(frames) < 130:
        current = graphics.capture(world, 64, 64, None, None)["streamed_cells"]
        frames.append(current - published)
        assert 0 < current - published <= 16
        for version in range(published + 1, current + 1):
            assert graphics.stream_result(version) is True
        if current < 130:
            assert graphics.stream_result(current + 1) is None
        published = current
    assert published == 130
    assert len(frames) > 1
    print(f"130 commits by frame: {frames}")


def test_native_visibility_orders_versions_within_each_producer(scene):
    graphics, world = scene
    assert submit(graphics, 4, key=(1, 0, 0, 0))
    assert submit(graphics, 2, key=(2, 0, 0, 0))
    assert submit(graphics, 3, key=(1, 0, 0, 0))
    assert graphics.capture(world, 64, 64, None, None)["streamed_cells"] == 2
    assert graphics.stream_result(4) is True
    assert graphics.stream_result(2) is True
    with pytest.raises(ValueError, match="stale streamed cell version"):
        graphics.stream_result(3)


def test_native_visibility_backpressure_and_cancelled_replacement(scene):
    graphics, world = scene
    key = (1, 0, 0, 0)
    assert submit(graphics, 1, key=key)
    assert graphics.capture(world, 64, 64, None, None)["streamed_cells"] == 1
    assert graphics.stream_result(1) is True

    for version in range(2, 258):
        assert submit(graphics, version, key=key if version == 257 else None)
    assert submit(graphics, 258) is False
    graphics.stream_hide(key, 257)
    assert submit(graphics, 258)
    # A discard suppresses a receipt even if its commit has yet to run.
    graphics.stream_discard_results([256])

    for _ in range(256):
        count = graphics.capture(world, 64, 64, None, None)["streamed_cells"]
        if count == 257:
            break
    assert count == 257  # includes the prior version of the cancelled replacement
    assert graphics.stream_result(256) is None
    assert graphics.stream_result(257) is None
    assert submit(graphics, 259)
    assert submit(graphics, 260) is False  # unread receipts hold queue slots
    assert graphics.stream_result(258) is True
    assert submit(graphics, 260)


def test_native_visibility_row_budget_keeps_whole_cells(scene):
    graphics, world = scene
    # Invalid positions reject each large cell without needing a large world.
    for version in (1, 2):
        assert graphics.stream_commit(
            (1, 0, version, 0), version, [], (float("inf"), 0.0, 0.0), [(4097, [])], [], True
        )
    assert submit(graphics, 3)
    for version in (1, 2):
        assert graphics.capture(world, 64, 64, None, None)["streamed_cells"] == 0
        with pytest.raises(ValueError, match="invalid streamed position"):
            graphics.stream_result(version)
        assert graphics.stream_result(version + 1) is None
    assert graphics.capture(world, 64, 64, None, None)["streamed_cells"] == 1
    assert graphics.stream_result(3) is True


def test_native_quad_holds_coarse_coverage_until_all_children_are_visible(monkeypatch):
    native = pytest.importorskip("manifoldx._core_native")
    if not hasattr(native, "_NativeGraphics"):
        pytest.skip("native renderer is unavailable")
    from manifoldx.streaming import QuadStreamer, _NativeCell

    monkeypatch.setenv("MANIFOLDX_CORE", "rust")
    engine = Engine("Stream cut", width=64, height=64, max_entities=12000)
    quad = QuadStreamer(
        engine, cell=16, origin=(0, 0), levels=1, exists=lambda *_: True,
        build=lambda *_: None, error=lambda level: 2**level,
    )
    root = (1, 0, 0)
    children = list(quad._children(root))
    graphics, world = engine._graphics, engine.world._native

    def capture():
        return graphics.capture(world, 64, 64, None, None)["streamed_cells"]

    try:
        quad._ready[root] = _NativeCell((), ((1, ()),), (), 0.0)
        quad._gpu[root] = {"done": True, "ids": ()}
        quad._draw(root, (0.0, 0.0, 0.0))
        assert capture() == 1
        for child in children:
            quad._ready[child] = _NativeCell((), ((2048, ()),), (), 0.0)
            quad._gpu[child] = {"done": True, "ids": ()}
        monkeypatch.setattr(quad, "_select", lambda *args: children)
        quad.focus(0.0, 0.0)
        assert root in quad.drawn()
        assert 1 < capture() <= 3
        for _ in range(4):
            quad.focus(0.0, 0.0)
            if root not in quad.drawn():
                break
            assert 2 <= capture() <= 5
        assert quad.drawn() == set(children)
        assert capture() == 4
    finally:
        quad.close()
        engine.close()


def test_native_instances_replace_atomically_and_respect_layers(monkeypatch):
    import numpy as np

    from manifoldx import Transform
    from manifoldx.components import Fade
    from manifoldx.resources import StandardMaterial, cube

    native = pytest.importorskip("manifoldx._core_native")
    if not hasattr(native, "_NativeGraphics"):
        pytest.skip("native renderer is unavailable")
    monkeypatch.setenv("MANIFOLDX_CORE", "rust")
    engine = Engine("Stream instances", width=64, height=64)
    graphics = engine._graphics
    key = (1, 0, 0, 0)

    def capture():
        return graphics.capture(engine.world._native, 64, 64, None, None)

    def submit_instances(version, n, **kwargs):
        transforms = Transform(pos=(0, 0, 0)).get_data(n).ravel().tolist()
        return graphics.stream_instances(key, version, mesh, material, (50000.25, 0, 0),
                                         transforms, 1, [0.2, 0.6, 0.1] * n, **kwargs)

    try:
        engine.set_origin(50000, 0)
        # Capture uses the declared native scene camera.
        engine.camera.set_pose((0, 2, 6), (0, 0, 0))
        mesh = engine._mesh(cube(1, 1, 1))
        material = engine._material(StandardMaterial("#ffffff", vertex_colors=True, tinted=True))
        engine._register_component(Fade)
        assert submit_instances(1, 2, initial_fade=0.0)
        assert graphics.stream_result(1) is None
        engine.render_frame(dt=1 / 60)
        assert graphics.stream_result(1) is True
        old = engine.world.query("Transform").read()
        assert len(old.entities) == 2
        np.testing.assert_array_equal(engine.world.query(Fade).read().numpy().ravel(), [0, 0])
        np.testing.assert_array_equal(old.numpy()[:, 0], [.25, .25])
        assert engine.last_frame["instances"] == 2
        assert submit_instances(2, 3)
        assert graphics.stream_cancel(key, 2)
        assert graphics.stream_result(2) is None
        assert submit_instances(3, 1)
        engine.set_origin(50001, 0)
        engine.camera.layers = {0}
        engine.render_frame(dt=1 / 60)
        assert graphics.stream_result(3) is True
        current = engine.world.query("Transform").read()
        assert set(old.entities).isdisjoint(current.entities)
        np.testing.assert_array_equal(current.numpy()[:, 0], [-.75])
        assert engine.last_frame["instances"] == 0
        engine.camera.layers = {1}
        engine.render_frame(dt=1 / 60)
        assert engine.last_frame["instances"] == 1

        # A stale removal cannot retire the new version.
        graphics.stream_hide(key, 1)
        assert capture()["streamed_cells"] == 1
        for version in range(10, 27):
            assert submit(graphics, version)
        assert graphics.stream_remove(key, 3)
        graphics.retire_scene([mesh], [material])
        engine.render_frame(dt=1 / 60)
        assert graphics.stream_result(3) is None
        assert engine.last_frame["instances"] == 1
        for _ in range(18):
            engine.render_frame(dt=1 / 60)
            if graphics.stream_result(3):
                break
        else:
            pytest.fail("the hide receipt never arrived")
        assert engine.last_frame["instances"] == 0
    finally:
        engine.close()


def test_native_removals_share_visibility_slots_and_frame_budget(scene):
    graphics, world = scene
    for version in range(1, 257):
        assert submit(graphics, version)
    assert not graphics.stream_remove((2, 0, 1, 0), 1)
    graphics.stream_discard_results(list(range(1, 257)))
    for _ in range(256):
        count = graphics.capture(world, 64, 64, None, None)["streamed_cells"]
        if count == 256:
            break
    assert count == 256
    for version in range(1, 257):
        assert graphics.stream_remove((1 + version % 2, 0, version, 0), version)
    assert not submit(graphics, 257)
    current = graphics.capture(world, 64, 64, None, None)["streamed_cells"]
    assert 0 < 256 - current <= 16
    assert graphics.stream_result(1) is True
    assert submit(graphics, 257)
    stats = graphics.stream_visibility_stats()
    assert stats[0] == stats[2] == 256


def test_native_replacing_and_hiding_rows_charges_the_shared_row_budget(monkeypatch):
    native = pytest.importorskip("manifoldx._core_native")
    if not hasattr(native, "_NativeGraphics"):
        pytest.skip("native renderer is unavailable")
    monkeypatch.setenv("MANIFOLDX_CORE", "rust")
    engine = Engine("Stream row budget", width=64, height=64, max_entities=8192)
    graphics, world = engine._graphics, engine.world._native
    key = (1, 0, 0, 0)

    def capture():
        return graphics.capture(world, 64, 64, None, None)["streamed_cells"]

    try:
        assert submit(graphics, 1, key=key, count=2048)
        assert capture() == 1
        assert graphics.stream_result(1)
        assert submit(graphics, 2, key=key, count=2048)
        assert graphics.stream_remove(key, 2)
        assert submit(graphics, 3, count=2049)
        assert capture() == 1
        assert graphics.stream_result(2)  # 2048 new rows and 2048 old rows
        assert capture() == 0  # 2048 retired rows leave too little room for version 3
        assert graphics.stream_result(2)
        assert graphics.stream_result(3) is None
        assert capture() == 1
        assert graphics.stream_result(3)
    finally:
        engine.close()


@pytest.mark.parametrize("queued", [0, 17, 130])
def test_native_gui_image_presents_during_visibility_backlog(monkeypatch, queued):
    import numpy as np

    from manifoldx.gui import Image, Panel

    native = pytest.importorskip("manifoldx._core_native")
    if not hasattr(native, "_NativeGraphics"):
        pytest.skip("native renderer is unavailable")
    monkeypatch.setenv("MANIFOLDX_CORE", "rust")
    # Use the normal Engine GUI sync and native capture path.
    engine = Engine("GUI visibility backlog", width=64, height=64, max_entities=512)
    try:
        graphics = engine._graphics
        blank = np.asarray(engine.render_frame(supersample=1)).copy()
        for version in range(1, queued + 1):
            assert submit(graphics, version)
        icon = ('<svg width="16" height="16" xmlns="http://www.w3.org/2000/svg">'
                '<rect width="16" height="16" fill="red"/></svg>')
        engine.gui.append(Panel([Image(icon)]))
        frame = np.asarray(engine.render_frame(supersample=1))
        assert np.any((frame[..., 0] > 200) & (frame[..., 1] < 30))
        assert np.any(frame != blank)
        if queued:
            assert graphics.stream_result(1) is True
            assert graphics.stream_result(17) is None
    finally:
        engine.close()


def test_native_bulk_retirement_shares_budget_and_cancels_staging(scene):
    graphics, world = scene
    bounds = [[0., 0., 0.], [1., 1., 1.]]

    def count():
        return graphics.capture(world, 64, 64, None, None)["stream_resources"][0]

    ids = list(range(1000, 1128))
    for mesh in ids:
        assert graphics.try_stage_mesh_begin(mesh, bounds, 68, 12)
    for _ in range(128):
        if count() == len(ids):
            break
    else:
        pytest.fail("staged allocations did not drain")

    # Mix the staged single-mesh path, the legacy FIFO path and bulk retirement.
    graphics.stream_begin(2000, bounds, 68, 12)
    assert count() == 129
    graphics.stream_retire(ids[0])
    graphics.stream_retire(2000)
    assert graphics.try_stage_mesh_begin(3000, bounds, 68, 12)
    assert graphics.try_stage_mesh_finish(3000)
    graphics.retire_scene([*ids[1:], 3000], [])
    assert submit(graphics, 1)
    previous = 129
    for _ in range(130):
        current = count()
        assert 0 < previous - current <= 32
        assert not graphics.take_staged_meshes([3000])
        if current == 0:
            break
        assert graphics.stream_result(1) is None
        previous = current
    assert current == 0
    receipt = graphics.stream_result(1)
    if receipt is None:
        assert count() == 0
        receipt = graphics.stream_result(1)
    assert receipt is True



def test_native_transition_starts_together_and_waits_for_both_versions(monkeypatch):
    from manifoldx.components import Fade

    native = pytest.importorskip("manifoldx._core_native")
    if not hasattr(native, "_NativeGraphics"):
        pytest.skip("native renderer is unavailable")
    monkeypatch.setenv("MANIFOLDX_CORE", "rust")
    engine = Engine("Stream transition", width=64, height=64)
    graphics = engine._graphics

    def frame(time):
        graphics.animation(time, (0, 0), [])
        graphics.capture(engine.world._native, 64, 64, None, None)
        return sorted(engine.world.query(Fade).read().numpy().ravel())

    try:
        engine._register_component(Fade)
        old, new = (1, 0, 1, 0), (1, 0, 2, 0)
        for key, version, fade in [(old, 1, 1.0), (new, 2, 0.0)]:
            assert graphics.stream_commit(
                key, version, [], (0, 0, 0), [(2, [("Fade", [fade] * 2, None)])], [], True,
            )
        assert frame(1.0) == [0, 0, 1, 1]
        assert graphics.stream_result(1) and graphics.stream_result(2)
        assert graphics.stream_transition(3, [(new, 99)], [(old, 1)], 0.25)
        assert frame(2.0) == [0, 0, 1, 1]
        with pytest.raises(ValueError, match="unavailable streamed transition cell"):
            graphics.stream_result(3)

        assert graphics.stream_transition(4, [(new, 2)], [(old, 1)], 0.25)
        assert frame(3.0) == [-1, -1, 0, 0]
        assert frame(3.125) == [-0.5, -0.5, 0.5, 0.5]
        assert graphics.stream_result(4) is None
        assert frame(3.25) == [0, 0, 1, 1]
        assert graphics.stream_result(4) is True
        assert graphics.stream_remove(old, 1)
        assert frame(3.5) == [1, 1]
    finally:
        engine.close()


def test_native_transition_renders_complementary_pixels(monkeypatch):
    import numpy as np

    from manifoldx import Transform
    from manifoldx.components import Fade
    from manifoldx.resources import StandardMaterial, cube

    native = pytest.importorskip("manifoldx._core_native")
    if not hasattr(native, "_NativeGraphics"):
        pytest.skip("native renderer is unavailable")
    monkeypatch.setenv("MANIFOLDX_CORE", "rust")
    engine = Engine("Render streamed fades", width=64, height=64)
    graphics = engine._graphics

    def frame(time):
        graphics.animation(time, (0, 0), [])
        capture = graphics.capture(engine.world._native, 64, 64, None, None)
        return np.frombuffer(capture["rgba"], dtype=np.uint8).reshape(64, 64, 4)

    try:
        engine.camera.set_pose((0, 0, 6), (0, 0, 0))
        engine._register_component(Fade)
        mesh = engine._mesh(cube(2, 2, 2))
        transform = Transform().get_data(1).ravel().tolist()
        old, new = (1, 0, 1, 0), (1, 0, 2, 0)
        for key, version, color in [(old, 1, "#ff0000"), (new, 2, "#00ff00")]:
            material = engine._material(StandardMaterial(color, faded=True))
            assert graphics.stream_instances(key, version, mesh, material, (0, 0, 0),
                                             transform, 0, [1.0, 1.0, 1.0], initial_fade=0.0)
        engine.render_frame(dt=0)
        assert graphics.stream_result(1) and graphics.stream_result(2)
        hidden = frame(0.25)
        assert graphics.stream_transition(3, [(old, 1)], [], 0.0)
        first = frame(0.5)
        assert graphics.stream_result(3) is True
        assert np.any(first != hidden, axis=2).sum() > 100
        assert np.array_equal(first, frame(0.5))

        assert graphics.stream_transition(4, [(new, 2)], [(old, 1)], 0.25)
        before, midpoint, after = (frame(t) for t in (1.0, 1.125, 1.25))
        assert np.array_equal(first, before)
        changed = np.any(before != after, axis=2)
        assert changed.sum() > 100
        from_old = np.all(midpoint == before, axis=2)
        from_new = np.all(midpoint == after, axis=2)
        assert np.all(from_old | from_new)
        assert 0.45 < from_old[changed].mean() < 0.55
        assert graphics.stream_result(4) is True
    finally:
        engine.close()
