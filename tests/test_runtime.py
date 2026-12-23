import json
import unittest
from pathlib import Path
from queue import Queue
from threading import Event, Thread

import manifoldx as mx
from manifoldx import _native


class GameTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "examples/keep_it_up.py"
        setup, end = path.read_text().rsplit("engine.run(scene)", 1)
        self.assertFalse(end.strip())
        names = {}
        exec(compile(setup, str(path), "exec"), names)  # noqa: S102 - pinned application source
        self.game = names
        scene = names["scene"]
        self.addCleanup(scene.close)
        self.ball = names["ball"]
        self.paddle = names["paddle"].transform.position
        self.position = self.ball.transform.position
        self.results = Queue()
        Result = names["Result"]

        @scene.on
        def observe(event: Result):
            self.results.put((event.score, event.hit))

    def step(self, *held):
        self.game["engine"].step(self.game["scene"], held)

    def test_loss_then_fresh_serve(self):
        self.step("Space")
        self.assertEqual(self.position.y, 4)
        for i in range(1, 103):
            self.step("Space")
            self.assertTrue(self.ball.rally.playing)
            self.assertAlmostEqual(
                self.position.y, 4 - 9.81 * i * (i + 1) / (2 * 120**2)
            )
        self.step("Space")
        self.assertFalse(self.ball.rally.playing)
        self.assertEqual(self.results.get(timeout=2), (0, False))
        self.step("Space")
        self.assertFalse(self.ball.rally.playing)
        self.step()
        self.step("Space")
        self.assertTrue(self.ball.rally.playing)
        self.assertEqual(tuple(self.position), (0, 4, 0))

    def test_graze_scores_once_then_miss_and_reset(self):
        self.step("Space")
        for _ in range(17):
            self.step("Right")
        for _ in range(86):
            self.step()
        self.assertAlmostEqual(self.paddle.x, 17 * 5 / 120)
        self.assertEqual(self.ball.rally.score, 1)
        self.assertEqual(self.position.y, 0.4)
        self.assertEqual(self.ball.velocity.y, 8)
        self.assertEqual(self.results.get(timeout=2), (1, True))
        for _ in range(210):
            self.step()
            self.assertEqual(self.ball.rally.score, 1)
        self.assertFalse(self.ball.rally.playing)
        self.assertEqual(self.results.get(timeout=2), (1, False))
        self.step("Space")
        self.assertEqual(self.ball.rally.score, 0)
        self.assertEqual(self.paddle.x, 0)
        self.assertEqual(tuple(self.ball.velocity), (2, 0, 0))

    def test_long_rally_and_both_walls(self):
        self.step("Space")
        walls = set()
        for _ in range(4000):
            vx = self.ball.velocity.x
            self.step("Right" if self.paddle.x < self.position.x else "Left")
            self.assertTrue(self.ball.rally.playing)
            self.assertLessEqual(abs(self.paddle.x), 4)
            self.assertLessEqual(abs(self.position.x), 4.75)
            if self.ball.velocity.x != vx:
                walls.add(self.position.x)
                self.assertEqual(self.ball.velocity.x, -vx)
        self.assertEqual(walls, {-4.75, 4.75})
        self.assertEqual(self.ball.rally.score, 20)
        for score in range(1, 21):
            self.assertEqual(self.results.get(timeout=2), (score, True))


class Counters(mx.Component):
    x: int = 0
    y: int = 0
    elapsed: float = 0
    vector: mx.Vector3 = mx.Vector3()


class Update(mx.Event):
    point: mx.Vector3
    amount: int


class Bounds(mx.Component):
    low: float = 2.0
    high: float = 1.0
    ok: bool = False


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.engine = mx.Engine("CPU")
        self.scene = self.engine.scene("test")
        self.addCleanup(self.scene.close)
        self.c = Counters()
        self.scene.spawn(self.c)

    def step(self, *held):
        self.engine.step(self.scene, held)

    def test_snapshot_overlay_dependency_and_rates(self):
        c = self.c

        @self.scene.system(frequency=6)
        def fast(ctx: mx.Context):
            c.x += 1
            c.vector.x = c.x
            c.vector.y = c.vector.x + 7

        @self.scene.system(frequency=3)
        def other(ctx: mx.Context):
            c.y = c.x
            c.x = 10
            if ctx.input.just_pressed("A"):
                c.vector.z += 1

        @self.scene.system(frequency=3, after=(other,))
        def last(ctx: mx.Context):
            c.elapsed += ctx.dt
            c.x += 2

        alias = c.vector
        self.step("A")
        self.step()
        self.assertEqual((c.x, c.y, tuple(alias)), (12, 1, (2, 9, 1)))
        self.step()
        self.step()
        self.assertEqual((c.x, c.y, tuple(alias)), (12, 13, (14, 21, 1)))
        self.assertAlmostEqual(c.elapsed, 2 / 3)
        with self.assertRaises(RuntimeError):
            self.scene.spawn(Counters())

    def test_blocked_handler_and_python_reentry(self):
        entered, release, sent, returned = Event(), Event(), Event(), Event()
        observations = Queue()
        self.addCleanup(release.set)
        scene, c = self.scene, self.c

        @scene.reaction
        def consume(event: Update, ctx: mx.Context):
            c.vector = event.point
            c.x += event.amount

        @scene.on
        def slow(event: Update):
            event.point.x = 99
            entered.set()
            release.wait(5)
            returned.set()

        @scene.on
        def respond(event: Update):
            observations.put(event.point.x)
            if event.amount == 3:
                scene.emit(Update(mx.Vector3(7, 8, 9), 4))
                sent.set()

        @scene.system(frequency=25)
        def tick(ctx: mx.Context):
            c.y += 1

        original = Update(mx.Vector3(1, 2, 3), 3)
        scene.emit(original)
        original.point.x = -1
        self.step()
        self.assertTrue(entered.wait(2))
        self.assertTrue(sent.wait(2))
        self.assertEqual((c.x, c.vector.x), (3, 1))
        self.step()
        self.assertEqual((c.x, c.y, c.vector.x), (7, 2, 7))
        self.assertEqual([observations.get(timeout=2) for _ in range(2)], [1, 7])
        scene.close()
        self.assertFalse(returned.is_set())
        release.set()
        self.assertTrue(returned.wait(2))

    def test_local_joins_and_vector_events(self):
        c = self.c

        @self.scene.system(frequency=7.5)
        def integrate(ctx: mx.Context):
            if ctx.input.held("K") or c.y > 0:
                value = -4
            else:
                value = 2
            c.x = abs(value * 3)
            v = mx.Vector3(c.x / 2, -ctx.dt, value)
            ctx.emit(Update(amount=value, point=2 * v))

        @self.scene.reaction
        def change(event: Update, ctx: mx.Context):
            c.y = event.amount
            c.vector = event.point
            if event.point.z != 4:
                c.elapsed = abs(event.point.y)

        self.step()
        self.assertEqual((c.x, c.y, c.vector.z), (6, 2, 4))
        self.assertEqual(c.elapsed, 0)
        self.step()
        self.assertEqual((c.x, c.y, c.vector.z), (12, -4, -8))
        self.assertAlmostEqual(c.elapsed, 2 / 7.5)

    def test_no_interpreter_fallback(self):
        c = self.c

        @self.scene.system(frequency=10)
        def invalid(ctx: mx.Context):
            c.x = 10
            if c.x < 0:
                print(c.x)

        with self.assertRaisesRegex(TypeError, "unsupported"):
            self.step()
        self.assertEqual(c.x, 0)

    def test_error_stops_runtime_without_blocking_next_step(self):
        @self.scene.system(frequency=10)
        def start(ctx: mx.Context):
            if ctx.input.held("A"):
                ctx.emit(Update(mx.Vector3(0, 0, 0), 1))

        @self.scene.reaction
        def repeat(event: Update, ctx: mx.Context):
            ctx.emit(Update(event.point, event.amount))

        with self.assertRaisesRegex(RuntimeError, "event chain limit"):
            self.step("A")
        errors = Queue()

        def retry():
            try:
                self.step()
            except RuntimeError as error:
                errors.put(error)

        worker = Thread(target=retry, daemon=True)
        worker.start()
        worker.join(timeout=2)
        self.assertFalse(worker.is_alive(), "step waited for a nonexistent job")
        self.assertIsInstance(errors.get_nowait(), RuntimeError)

    def test_invalid_constant_clamp_rejected_before_start(self):
        c = self.c

        @self.scene.system(frequency=1)
        def update(ctx: mx.Context):
            if ctx.input.held("A"):
                c.elapsed = mx.clamp(0, 1, -1)

        with self.assertRaisesRegex(ValueError, "lower <= upper"):
            self.step()
        self.assertIsNone(self.scene._runtime)

    def test_short_circuit_and(self):
        d = Bounds()
        self.scene.spawn(d)

        @self.scene.system(frequency=1)
        def update(ctx: mx.Context):
            if ctx.input.held("A"):
                d.low = 1
            d.ok = d.low <= d.high and mx.clamp(0, d.low, d.high) == 1

        for _ in range(2):
            self.step()
            self.assertFalse(d.ok)
        self.step("A")
        self.assertTrue(d.ok)

    def test_short_circuit_or(self):
        d = Bounds()
        self.scene.spawn(d)

        @self.scene.system(frequency=1)
        def update(ctx: mx.Context):
            if ctx.input.held("A"):
                d.low = 0
            d.ok = d.low > d.high or mx.clamp(0, d.low, d.high) == 1

        for _ in range(2):
            self.step()
            self.assertTrue(d.ok)
        self.step("A")
        self.assertFalse(d.ok)

    def test_short_circuit_required_invalid_rhs(self):
        d = Bounds()
        self.scene.spawn(d)

        @self.scene.system(frequency=1)
        def update(ctx: mx.Context):
            d.ok = ctx.input.held("A") and (
                ctx.input.held("B") or mx.clamp(0, d.low, d.high) == 1
            )

        self.step("A", "B")
        self.assertTrue(d.ok)
        with self.assertRaisesRegex(RuntimeError, "lower <= upper"):
            self.step("A")

    def test_short_circuit_still_validates_rhs(self):
        d = Bounds()
        self.scene.spawn(d)

        @self.scene.system(frequency=1)
        def update(ctx: mx.Context):
            d.ok = d.low > d.high or mx.clamp(0, 2, 1) == 1

        with self.assertRaisesRegex(ValueError, "lower <= upper"):
            self.step()

    def test_dynamic_clamp_discards_entire_invocation(self):
        c = self.c

        @self.scene.system(frequency=1)
        def update(ctx: mx.Context):
            c.x += 1
            c.elapsed = mx.clamp(0, c.x, 1)

        self.step()
        runtime = self.scene._runtime
        before = runtime.snapshot()
        self.assertEqual((c.x, c.elapsed), (1, 1))
        with self.assertRaisesRegex(RuntimeError, "lower <= upper"):
            self.step()
        self.assertEqual(runtime.snapshot(), before)

    def test_native_validation(self):
        c = self.c

        @self.scene.system(frequency=1)
        def valid(ctx: mx.Context):
            c.x += 1

        for key, value in (
            ("after", [0]),
            ("frequency", 0),
            (
                "body",
                [{"op": "store", "slot": 100, "value": {"op": "dt", "type": "float"}}],
            ),
        ):
            plan = self.scene._plan()
            plan["systems"][0][key] = value
            with self.assertRaises(ValueError):
                _native.Runtime(json.dumps(plan))
