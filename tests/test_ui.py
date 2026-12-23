import json
import unittest

import manifoldx as mx
from manifoldx import ui


class Settings(mx.Component):
    active: bool = True
    checked: bool = False
    count: int = 0
    leaks: int = 0


class Choice(mx.Event):
    selected: bool


class InterfaceTests(unittest.TestCase):
    def setUp(self):
        self.engine = mx.Engine("Controls")
        self.scene = self.engine.scene("controls")
        self.addCleanup(self.scene.close)
        self.settings = Settings()
        self.scene.spawn(self.settings)

    def step(self, *keys):
        self.engine.step(self.scene, keys)
        return json.loads(self.scene._prepare().ui_snapshot())["draws"]

    def test_registration_and_initial_snapshot(self):
        def wrong(ctx: mx.Context):
            pass

        with self.assertRaisesRegex(ValueError, "dimensions"):
            self.scene.ui(resolution=(0, 100))
        with self.assertRaisesRegex(TypeError, "UIContext"):
            self.scene.ui(resolution=(400, 300))(wrong)  # pyright: ignore[reportArgumentType]

        @self.scene.ui(resolution=(400, 300))
        def controls(ctx: mx.UIContext):
            with ui.Anchor("top-right", padding=10):
                ui.Button("Open", autofocus=True)

        with self.assertRaisesRegex(ValueError, "duplicate UI"):
            self.scene.ui(resolution=(400, 300))(controls)
        layer = json.loads(self.scene._prepare().ui_snapshot())
        self.assertEqual(layer["resolution"], [400, 300])
        (button,) = layer["draws"]
        x, y, width, _ = button["rect"]
        self.assertEqual((x + width, y), (390, 10))
        self.assertTrue(button["focused"])

    def test_identity_state_and_edge_capture(self):
        settings = self.settings

        @self.scene.ui(resolution=(600, 400))
        def controls(ctx: mx.UIContext):
            if settings.active:
                with ui.Panel(modal=True) as dialog, ui.Column(gap=8):
                    ui.Checkbox("Select", checked=mx.bind(lambda: settings.checked))
                    if (
                        ui.Button(f"Apply {settings.count}", autofocus=True)
                        or dialog.dismissed
                    ):
                        ctx.emit(Choice(settings.checked))

        @self.scene.reaction
        def apply(event: Choice, ctx: mx.Context):
            settings.count += 1
            if event.selected:
                settings.active = False
                settings.checked = False

        @self.scene.system(frequency=30)
        def detect(ctx: mx.Context):
            if ctx.input.held("Enter") or ctx.input.just_pressed("Enter"):
                settings.leaks += 1
            if ctx.input.held("Right") or ctx.input.just_pressed("Right"):
                settings.leaks += 1

        first = self.step()
        second = self.step("Enter", "Right")
        self.assertEqual(second[-1]["label"], "Apply 1")
        self.assertEqual(second[-1]["id"], first[-1]["id"])
        self.assertTrue(second[-1]["focused"])
        self.step("Enter")
        self.assertEqual(settings.count, 1)
        self.step("Tab")
        self.assertTrue(self.step("Space")[1]["checked"])
        self.assertTrue(settings.checked)
        self.step("Tab")
        self.assertEqual(self.step("Enter", "Right"), [])
        self.step("Enter", "Right")
        self.assertEqual((settings.count, settings.leaks), (2, 0))
        self.assertFalse(settings.checked)
        self.step()
        self.step("Right")
        self.assertEqual(settings.leaks, 1)

    def test_modal_clears_edges_waiting_for_a_slower_system(self):
        settings = self.settings
        settings.active = False

        @self.scene.ui(resolution=(600, 400))
        def controls(ctx: mx.UIContext):
            if settings.active:
                with ui.Panel(modal=True) as dialog:
                    ui.Checkbox("Select", checked=mx.bind(lambda: settings.checked))
                    if dialog.dismissed:
                        ctx.emit(Choice(False))
            elif ctx.input.just_pressed("Escape"):
                ctx.emit(Choice(True))

        @self.scene.reaction
        def show(event: Choice, ctx: mx.Context):
            settings.active = event.selected
            settings.checked = True

        @self.scene.system(frequency=60)
        def fast(ctx: mx.Context):
            settings.count += 1
            if ctx.input.just_pressed("Escape"):
                settings.leaks += 1

        @self.scene.system(frequency=15)
        def slow(ctx: mx.Context):
            if ctx.input.just_pressed("Right") or ctx.input.held("Right"):
                settings.leaks += 1

        self.step("Right")
        self.assertTrue(self.step("Escape")[-1]["checked"])
        self.step()
        self.assertEqual(self.step("Escape"), [])
        self.assertEqual((settings.count, settings.leaks), (4, 0))

    def test_short_circuit_and_escape(self):
        settings = self.settings

        @self.scene.ui(resolution=(600, 400))
        def controls(ctx: mx.UIContext):
            if not settings.active and ui.Button("Hidden"):
                ctx.emit(Choice(False))
            if ui.Button("Show", autofocus=True) or ctx.input.just_pressed("Escape"):
                ctx.emit(Choice(True))

        @self.scene.reaction
        def apply(event: Choice, ctx: mx.Context):
            settings.count += 1

        self.assertEqual([d["label"] for d in self.step()], ["Show"])
        self.step("Escape")
        self.step("Escape")
        self.step()
        self.step("Escape", "Enter")
        self.assertEqual(settings.count, 2)

    def test_reject_invalid_declarations_before_startup(self):
        settings = self.settings

        def bad_binding(ctx: mx.UIContext):
            ui.Checkbox("A", checked=mx.bind(lambda: settings.count))  # pyright: ignore[reportArgumentType,reportReturnType]

        def computed(ctx: mx.UIContext):
            ui.Checkbox("A", checked=mx.bind(lambda: not settings.active))

        def bad_event(ctx: mx.UIContext):
            ctx.emit(Choice(1))  # pyright: ignore[reportArgumentType]

        def bad_format(ctx: mx.UIContext):
            ui.Text(f"{settings.count:03d}")

        def mutation(ctx: mx.UIContext):
            settings.checked = True

        def callback(ctx: mx.UIContext):
            print("unsupported")

        for fn, error in (
            (bad_binding, "expected bind"),
            (computed, "expected bind"),
            (bad_event, "expected bool"),
            (bad_format, "plain formatted"),
            (mutation, "use a binding"),
            (callback, "unsupported UI"),
        ):
            with self.subTest(fn=fn):
                scene = self.engine.scene("invalid")
                scene.spawn(settings)
                scene.ui(resolution=(100, 100))(fn)
                with self.assertRaisesRegex(TypeError, error):
                    self.engine.step(scene)
                self.assertIsNone(scene._runtime)
