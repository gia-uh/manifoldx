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
