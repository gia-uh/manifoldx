"""Structural operations through the installed compiler and native scheduler."""

import json
import unittest

import manifoldx as mx
from manifoldx import _native


class Tile(mx.Entity):
    transform: mx.Transform = mx.Transform()
    mesh: mx.Mesh = mx.Mesh(mx.box(1, 2, 3))


class Marker(mx.Entity):
    transform: mx.Transform
    mesh: mx.Mesh


class Cursor(mx.Entity):
    transform: mx.Transform = mx.Transform()
    speed: mx.Velocity = mx.Velocity()


class Session(mx.Component):
    phase: int = 0
    count: int = 0
    record: int = 0
    enabled: bool = True


class Reset(mx.Event):
    pass


class StructuralTests(unittest.TestCase):
    def setUp(self):
        self.engine = mx.Engine("Selection")
        self.scene = self.engine.scene("tiles")
        self.addCleanup(self.scene.close)

    def step(self):
        self.engine.step(self.scene)
        return self.scene._prepare().instances()

    def test_reset_motion_and_restart(self):
        scene = self.scene
        cursor = scene.spawn(Cursor())
        alias = cursor.transform.position
        session = Session()
        scene.spawn(session)
        session.record = 7
        scene.spawn(Marker(mx.Transform((0, 3, 0)), mx.Mesh(mx.sphere(1))))
        rows, columns = 3, 5

        @scene.reaction
        def rebuild(event: Reset, ctx: mx.Context):
            for old in ctx.query(Tile):
                ctx.destroy(old)
            for i in range(rows):
                for j in range(columns):
                    point = mx.Vector3(2 * (j - 2), 4.8 + i, 0)
                    ctx.spawn(Tile(), position=point)
            session.count = 0
            session.phase = 1

        @scene.system(frequency=120)
        def advance(ctx: mx.Context):
            if session.phase == 1:
                cursor.transform.position = mx.Vector3(1, 3.35, 0)
                cursor.speed.x = 3
                cursor.speed.y = -3
                session.phase = 2
                return
            if session.phase != 2:
                return
            cursor.transform.position += cursor.speed * ctx.dt
            session.count += 1
            if session.enabled:
                session.record = max(session.record, session.count)
            session.phase = 2 if session.count < 9 else 0

        self.assertEqual(len(self.step()), 3)
        previous = 2
        for restart in range(20):
            scene.emit(Reset())
            live = self.step()
            self.assertEqual(len(live), 3 + rows * columns)
            self.assertGreater(live[3][0], previous)
            previous = live[-1][0]
            self.assertEqual(
                [tuple(p) for _, _, p in live[3:] if p is not None],
                [
                    (2 * (j - 2), 4.8 + i, 0)
                    for i in range(rows)
                    for j in range(columns)
                ],
            )
            self.assertIs(cursor.transform.position, alias)
            self.assertEqual(tuple(alias), (1, 3.35, 0))
            self.assertEqual((session.phase, session.count), (2, 0))
            self.assertEqual(session.record, 7 if restart == 0 else 9)
            self.step()
            self.assertAlmostEqual(alias.x, 1.025)
            self.assertAlmostEqual(alias.y, 3.325)
            for _ in range(8):
                self.step()
            self.assertEqual((session.phase, session.record), (0, 9))

    def test_snapshot_and_order(self):
        scene = self.scene
        scene.spawn(Tile())

        @scene.system(frequency=1)
        def first(ctx: mx.Context):
            ctx.spawn(Tile(), position=mx.Vector3(1, 0, 0))
            for old in ctx.query(Tile):
                ctx.destroy(old)

        @scene.system(frequency=1)
        def second(ctx: mx.Context):
            for old in ctx.query(Tile):
                ctx.destroy(old)
            ctx.spawn(Tile(), position=mx.Vector3(2, 0, 0))

        for _ in range(5):
            self.assertEqual([p[0] for _, _, p in self.step() if p is not None], [1, 2])

    def test_dependency_observes_creation(self):
        scene = self.scene

        @scene.system(frequency=1)
        def first(ctx: mx.Context):
            ctx.spawn(Tile(), position=mx.Vector3(1, 0, 0))

        @scene.system(frequency=1, after=(first,))
        def second(ctx: mx.Context):
            for tile in ctx.query(Tile):
                ctx.destroy(tile)

        self.assertEqual(self.step(), [])

    def test_failed_batch_leaves_original_frame(self):
        scene = self.scene
        scene.spawn(Tile())
        session = Session()
        scene.spawn(session)

        @scene.system(frequency=1)
        def change(ctx: mx.Context):
            session.count += 1
            for old in ctx.query(Tile):
                ctx.destroy(old)
            ctx.spawn(Tile(), position=mx.Vector3(1, 2, 3))
            ctx.emit(Reset())
            session.enabled = mx.clamp(1, session.count, 0) > 0

        runtime = scene._prepare()
        before = runtime.instances(), runtime.snapshot()
        with self.assertRaisesRegex(RuntimeError, "lower <= upper"):
            self.step()
        self.assertEqual((runtime.instances(), runtime.snapshot()), before)
        self.assertEqual(runtime.drain(), [])

    def test_destroyed_capture_never_targets_replacement(self):
        scene = self.scene
        original = scene.spawn(Tile())

        @scene.system(frequency=1)
        def replace(ctx: mx.Context):
            for old in ctx.query(Tile):
                ctx.destroy(old)
            ctx.spawn(Tile(), position=mx.Vector3(4, 0, 0))

        @scene.system(frequency=1, after=(replace,))
        def edit(ctx: mx.Context):
            original.transform.position.x += 1

        with self.assertRaisesRegex(RuntimeError, "destroyed entity"):
            self.step()
        self.assertEqual(self.scene._prepare().instances()[0][2], [4, 0, 0])

    def test_class_identity_and_lazy_choice(self):
        class Other(Tile):
            pass

        Other.__name__ = Tile.__name__
        self.scene.spawn(Other())
        self.scene.spawn(Tile())
        session = Session()
        self.scene.spawn(session)

        @self.scene.system(frequency=1)
        def select(ctx: mx.Context):
            for old in ctx.query(Tile):
                ctx.destroy(old)
            x = max(1.0, 2.0) if session.enabled else mx.clamp(1, 1, session.count)
            ctx.spawn(Tile(), position=mx.Vector3(x, 0, 0))

        survivor, _, replacement = self.step()
        self.assertEqual(survivor[0], 0)
        self.assertNotEqual(survivor[1], replacement[1])
        self.assertEqual(replacement[2], [2, 0, 0])

    def test_invalid_metadata(self):
        @self.scene.system(frequency=1)
        def create(ctx: mx.Context):
            ctx.spawn(Tile(), position=mx.Vector3(1, 2, 3))

        for path in (
            ("entity", "position"),
            ("entity", "velocity"),
            ("mesh", "entity"),
        ):
            plan = self.scene._plan()
            plan["templates"][0][path[0]][path[1]] = 10
            with self.assertRaises(ValueError):
                _native.Runtime(json.dumps(plan))
        plan = self.scene._plan()
        plan["systems"][0]["body"][0]["kind"] = 100
        with self.assertRaisesRegex(ValueError, "template"):
            _native.Runtime(json.dumps(plan))

    def test_reject_python_constructor_without_calling_it(self):
        class Custom(Tile):
            def __init__(self):
                raise AssertionError("constructor ran")

        @self.scene.system(frequency=1)
        def invalid(ctx: mx.Context):
            ctx.spawn(Custom(), position=mx.Vector3(0, 0, 0))

        with self.assertRaisesRegex(TypeError, "generated constructor"):
            self.step()

    def test_reject_escaping_query_handle(self):
        @self.scene.system(frequency=1)
        def invalid(ctx: mx.Context):
            for tile in ctx.query(Tile):
                tile.transform.position.x += 1

        with self.assertRaisesRegex(TypeError, "query requires"):
            self.step()
