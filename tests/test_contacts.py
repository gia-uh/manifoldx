"""Contacts and committed audio through the installed simulation API."""

import unittest

import manifoldx as mx


class Mover(mx.Entity):
    transform: mx.Transform
    speed: mx.Velocity
    mesh: mx.Mesh = mx.Mesh(mx.sphere(0.1))
    collider: mx.Collider = mx.Collider(mx.box(1, 1, 1))


class Target(mx.Entity):
    transform: mx.Transform = mx.Transform()
    mesh: mx.Mesh = mx.Mesh(mx.box(1, 1, 1))
    collider: mx.Collider = mx.Collider.from_mesh()


class State(mx.Component):
    count: int = 0
    observed: float = 0
    normal: mx.Vector3 = mx.Vector3()


class Reset(mx.Event):
    pass


class ContactTests(unittest.TestCase):
    def setUp(self):
        self.engine = mx.Engine("Contacts")
        self.scene = self.engine.scene("boxes")
        self.addCleanup(self.scene.close)
        self.state = State()
        self.scene.spawn(self.state)

    def step(self, n=1):
        for _ in range(n):
            self.engine.step(self.scene)

    def move(self, position, velocity):
        mover = self.scene.spawn(Mover(mx.Transform(position), mx.Velocity(*velocity)))

        @self.scene.system(frequency=1)
        def advance(ctx: mx.Context):
            mover.transform.position += mover.speed * ctx.dt

        return mover, advance

    def test_bounce_overlay_and_dependent(self):
        state = self.state
        spare = self.scene.spawn(Mover(mx.Transform((0, 5, 0)), mx.Velocity(1, 1, 1)))
        mover, advance = self.move((-1.5, 0, 0), (0.75, 0.25, 0))
        self.scene.spawn(Target())

        @self.scene.reaction
        def reflect(hit: mx.Contact[Mover, Target], ctx: mx.Context):
            hit.bounce()
            state.observed = mover.speed.x
            state.normal = hit.normal
            ctx.tone(hz=100 - mover.speed.x, seconds=0.1)

        @self.scene.system(frequency=1, after=(advance,))
        def observe(ctx: mx.Context):
            if mover.speed.x < 0:
                ctx.tone(hz=200 - mover.transform.position.x, seconds=0.2)

        self.step()
        self.assertEqual(tuple(spare.speed), (1, 1, 1))
        self.assertEqual(tuple(mover.speed), (-0.75, 0.25, 0))
        self.assertEqual(tuple(mover.transform.position), (-1, 0.25, 0))
        self.assertEqual(tuple(state.normal), (-1, 0, 0))
        self.assertEqual(state.observed, -0.75)
        self.assertEqual(self.scene.drain_tones(), [(100.75, 0.1), (201, 0.2)])
        self.assertEqual(self.scene.drain_tones(), [])

    def test_moving_side_passes_through_once(self):
        state = self.state
        target = self.scene.spawn(Target(mx.Transform((-1.5, 0, 0))))
        self.scene.spawn(Mover(mx.Transform((0, 0.25, 0)), mx.Velocity()))

        @self.scene.system(frequency=1)
        def slide(ctx: mx.Context):
            target.transform.position.x += 0.5

        @self.scene.reaction
        def record(hit: mx.Contact[Mover, Target], ctx: mx.Context):
            state.normal = hit.normal
            state.count += 1

        self.step(8)
        self.assertEqual(state.count, 1)
        self.assertEqual(tuple(state.normal), (1, 0, 0))

    def test_two_faces_preserve_bounce_during_redirection(self):
        state = self.state
        mover, _ = self.move((1.5, 1.5, 0), (-0.5, -0.5, 0))
        self.scene.spawn(Target(mx.Transform((0, 1, 0))))
        self.scene.spawn(Target(mx.Transform((1, 0, 0))))

        @self.scene.reaction
        def redirect(hit: mx.Contact[Mover, Target], ctx: mx.Context):
            state.count += 1
            if hit.normal.x > 0:
                hit.bounce()
            else:
                mover.speed.x = -2
                mover.speed.y = 3

        self.step()
        self.assertEqual(tuple(mover.speed), (2, 3, 0))
        self.step()
        self.assertEqual(tuple(mover.transform.position), (3, 4, 0))
        self.assertEqual(state.count, 2)

    def test_tied_corner(self):
        state = self.state
        mover, _ = self.move((1.5, 1.5, 0), (-0.5, -0.5, 0))
        self.scene.spawn(Target())

        @self.scene.reaction
        def reflect(hit: mx.Contact[Mover, Target], ctx: mx.Context):
            hit.bounce()
            state.normal = hit.normal

        self.step()
        self.assertEqual(tuple(mover.speed), (0.5, -0.5, 0))
        self.assertEqual(tuple(state.normal), (1, 0, 0))

    def test_last_face_entered_and_destroyed_pair(self):
        state = self.state
        self.move((-1.25, 1.5, 0), (0.75, -0.6, 0))
        self.scene.spawn(Target())
        self.scene.spawn(Target(mx.Transform((0, 0, 1.01))))

        @self.scene.reaction
        def remove(hit: mx.Contact[Mover, Target], ctx: mx.Context):
            state.normal = hit.normal
            state.count += 1
            ctx.destroy(hit.other)

        @self.scene.reaction
        def stale(hit: mx.Contact[Mover, Target], ctx: mx.Context):
            state.count += 100

        self.step()
        self.assertEqual(state.count, 1)
        self.assertEqual(tuple(state.normal), (0, 1, 0))

    def test_repeated_returns_and_tone_order(self):
        state = self.state
        self.move((0, 0, 0), (0, 0, 1))
        self.scene.spawn(Target(mx.Transform((0, 0, 2))))
        self.scene.spawn(Target(mx.Transform((0, 0, -2))))

        @self.scene.reaction
        def reflect(hit: mx.Contact[Mover, Target], ctx: mx.Context):
            hit.bounce()
            state.count += 1
            ctx.tone(hz=100 + state.count, seconds=0.1)
            ctx.tone(seconds=0.2, hz=200 + state.count)

        self.step(6)
        self.assertEqual(state.count, 3)
        self.assertEqual(
            self.scene.drain_tones(),
            [(101, 0.1), (201, 0.2), (102, 0.1), (202, 0.2), (103, 0.1), (203, 0.2)],
        )

    def test_dynamic_target_and_restart(self):
        state = self.state
        mover = self.scene.spawn(Mover(mx.Transform(), mx.Velocity(1, 0, 0)))

        @self.scene.reaction
        def reset(event: Reset, ctx: mx.Context):
            for old in ctx.query(Target):
                ctx.destroy(old)
            ctx.spawn(Target(), position=mx.Vector3(2, 0, 0))
            ctx.spawn(Target(), position=mx.Vector3(4, 0, 0))
            mover.transform.position.x = 0
            state.count = 0

        @self.scene.system(frequency=1)
        def advance(ctx: mx.Context):
            if ctx.input.held("Right"):
                mover.transform.position.x += 1

        @self.scene.reaction
        def hit_target(hit: mx.Contact[Mover, Target], ctx: mx.Context):
            ctx.destroy(hit.other)
            state.count += 1
            ctx.tone(hz=300 + state.count, seconds=0.12)

        for _ in range(3):
            self.scene.emit(Reset())
            self.step()
            self.assertEqual(self.scene.drain_tones(), [])
            self.engine.step(self.scene, ("Right",))
            self.step(5)
            self.assertEqual(self.scene.drain_tones(), [(301, 0.12)])
            for _ in range(2):
                self.engine.step(self.scene, ("Right",))
            self.assertEqual(self.scene.drain_tones(), [(302, 0.12)])

    def test_invalid_tone_discards_batch(self):
        state = self.state

        @self.scene.system(frequency=1)
        def invalid(ctx: mx.Context):
            state.count += 1
            ctx.tone(hz=100, seconds=0.1)
            ctx.tone(hz=100, seconds=1 - state.count)

        with self.assertRaisesRegex(RuntimeError, "invalid tone"):
            self.step()
        self.assertEqual(self.scene.drain_tones(), [])

    def test_non_box_rejected_before_execution(self):
        self.scene.spawn(mx.Transform(), mx.Mesh(mx.sphere(1)), mx.Collider.from_mesh())
        with self.assertRaisesRegex(ValueError, "box collider"):
            self.step()

    def test_bounce_requires_velocity(self):
        self.scene.spawn(Target())

        @self.scene.reaction
        def invalid(hit: mx.Contact[Target, Mover], ctx: mx.Context):
            hit.bounce()

        with self.assertRaisesRegex(ValueError, "velocity"):
            self.step()
