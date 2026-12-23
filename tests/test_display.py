import json
import unittest

import manifoldx as mx
from manifoldx import _native


class DisplayPlanTests(unittest.TestCase):
    def setUp(self):
        self.engine = mx.Engine("Checks")
        self.scene = self.engine.scene("checks")
        self.addCleanup(self.scene.close)
        self.scene.spawn(mx.Transform(), mx.Mesh(mx.box(1, 2, 3)))
        self.scene.spawn(mx.Transform(), mx.Mesh(mx.sphere(0.75)))

    def test_validate_mesh_before_upload(self):
        plan = self.scene._plan()
        mesh = plan["meshes"][0]
        for name, value in (
            ("position", 1),
            ("position", 3),
            ("entity", 2),
            ("size", [1]),
            ("size", [1, 0, 3]),
            ("color", [0, 0, 2]),
        ):
            with self.subTest(name=name, value=value):
                plan["meshes"][0] = {**mesh, name: value}
                with self.assertRaises(ValueError):
                    _native.Runtime(json.dumps(plan))

    def test_degenerate_camera(self):
        self.scene.camera = mx.Camera(position=(0, 1, 2), target=(0, 1, 2))
        with self.assertRaisesRegex(ValueError, "camera direction"):
            self.engine.step(self.scene)

    def test_startup_error_closes_without_a_window(self):
        self.engine.width = 0
        with self.assertRaisesRegex(RuntimeError, "dimensions"):
            self.engine.run(self.scene)
