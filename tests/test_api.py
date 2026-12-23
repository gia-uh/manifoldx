import json
import unittest
from pathlib import Path

import manifoldx as mx


class State(mx.Component):
    count: int = 0
    destination: mx.Vector3 = mx.Vector3(1, 2, 3)


class Drone(mx.Entity):
    data: State = State()
    speed: mx.Velocity = mx.Velocity(1, 2, 3)


class Changed(mx.Event):
    count: int
    ok: bool


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.engine = mx.Engine("Analysis")
        self.scene = self.engine.scene("a")

    def test_application_plan(self):
        source = Path(__file__).resolve().parents[1] / "examples/keep_it_up.py"
        setup, run = source.read_text().rsplit("engine.run(scene)", 1)
        self.assertFalse(run.strip())
        names = {}
        exec(compile(setup, str(source), "exec"), names)  # noqa: S102 - compile a fixed test program with its real source location
        scene = names["scene"]
        plan = json.loads(json.dumps(scene._plan(), allow_nan=False))
        self.assertEqual(len(plan["entities"]), 4)
        self.assertEqual(plan["camera"]["target"], [0, 2, 0])
        self.assertEqual([m["position"] for m in plan["meshes"]], [0, 3, 11, 14])
        self.assertEqual(plan["meshes"][1]["size"], [0.25])
        self.assertEqual(plan["keys"], ["Space", "Left", "Right"])
        (system,) = plan["systems"]
        self.assertEqual(system["frequency"], 120)
        self.assertEqual(system["body"][0]["then"][-1], {"op": "return"})
        self.assertEqual(system["body"][-1]["then"][-1]["event"], 0)
        (reaction,) = plan["reactions"]
        self.assertEqual(reaction["event"], 0)
        self.assertEqual(reaction["body"][-1]["event"], 1)
        self.assertEqual(scene._handlers[names["Result"]], [names["report"]])

    def test_independent_defaults_and_explicit_components(self):
        state = State(count=7)
        a = self.scene.spawn(Drone(data=state))
        b, c = Drone(), Drone()
        self.assertIs(a.data, state)
        b.data.destination.x = 9
        b.speed.y = 42
        self.assertEqual(c.data.destination.x, 1)
        self.assertEqual(c.speed.y, 2)
        self.assertIsNot(b.data, c.data)
        with self.assertRaisesRegex(TypeError, "declared component"):
            self.scene.spawn(Drone(data=mx.Transform()))

    def test_aliases_dependencies_and_local_flow(self):
        class Delta(mx.Event):
            n: int

        ctx_type = mx.Context
        alias = Changed
        velocity = mx.Velocity()
        self.scene.spawn(velocity)
        drone = self.scene.spawn(Drone())
        data = drone.data
        delta = 3

        @self.scene.system(frequency=60)
        def update(clock: ctx_type):
            if clock.input.held("A"):
                return
            else:
                scale = delta
            velocity.z = clock.dt * scale
            data.count += scale

        @self.scene.system(frequency=30, after=(update,))
        def send(clock: mx.Context):
            clock.emit(alias(ok=True, count=data.count))

        @self.scene.reaction
        def apply(change: Delta, clock: mx.Context):
            drone.data.count += change.n

        @self.scene.on
        def log(change: Changed):
            raise AssertionError("deferred handler ran at compile time")

        plan = self.scene._plan()
        a, b = plan["systems"]
        self.assertEqual(b["after"], [0])
        self.assertEqual(a["body"][1]["slot"], 2)
        self.assertEqual(a["body"][2]["slot"], 3)
        self.assertEqual(a["body"][0]["otherwise"][0]["value"]["value"], 3)
        args = b["body"][0]["args"]
        self.assertEqual([v["type"] for v in args], ["int", "bool"])
        self.assertEqual(b["body"][0]["event"], 1)
        self.assertEqual(plan["reactions"][0]["event"], 0)
        self.assertEqual(data.count, 0)

    def test_event_identity_and_queue_copy(self):
        def event_type():
            class Move(mx.Event):
                p: mx.Vector3

            return Move

        first, second = event_type(), event_type()

        @self.scene.on
        def receive(msg: first):
            pass

        msg = second(mx.Vector3(4, 5, 6))
        self.scene.emit(msg)
        msg.p.x = 100
        self.assertEqual(self.scene._pending, [(1, [4, 5, 6])])
        self.assertEqual(self.scene._events, [first, second])

    def test_reject_before_start(self):
        other = self.engine.scene("other").spawn(Drone())

        def foreign(ctx: mx.Context):
            other.speed.x = 1

        def unsupported(ctx: mx.Context):
            if False:
                print(ctx.dt)

        def unbound(ctx: mx.Context):
            if ctx.input.held("B"):
                value = 2
            ctx.emit(Changed(value, True))

        def mismatch(ctx: mx.Context):
            ctx.emit(Changed(True, False))

        def dynamic(ctx: mx.Context):
            key = ctx.dt
            if ctx.input.just_pressed(key):
                return

        def loop(ctx: mx.Context):
            while True:
                pass

        for fn in (foreign, unsupported, unbound, mismatch, dynamic, loop):
            with self.subTest(fn=fn.__name__):
                scene = self.engine.scene("invalid")
                scene.system(frequency=1)(fn)
                with self.assertRaisesRegex(
                    TypeError, rf"test_api.py:\d+: {fn.__name__}:"
                ):
                    self.engine.run(scene)

    def test_missing_source_and_invalid_registration(self):
        names = {"mx": mx}
        exec(compile("def f(ctx: mx.Context): pass", "<memory>", "exec"), names)  # noqa: S102 - compile a fixed test program with its real source location
        fn = names["f"]
        with self.assertRaises(ValueError):
            self.scene.system(frequency=0)(fn)
        with self.assertRaises(ValueError):
            self.scene.system(frequency=30, after=(fn,))(fn)
        with self.assertRaises(TypeError):
            self.scene.on(fn)
        self.scene.system(frequency=30)(fn)
        with self.assertRaisesRegex(TypeError, "<memory>:1: source unavailable"):
            self.scene._plan()
