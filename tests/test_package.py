import tomllib
import unittest
from importlib.metadata import distribution, version
from pathlib import Path

import manifoldx as mx


class PackageTests(unittest.TestCase):
    def test_candidate(self):
        project = Path(__file__).resolve().parents[1] / "pyproject.toml"
        expected = tomllib.loads(project.read_text())["project"]["version"]
        self.assertEqual(version("manifold-gfx"), expected)

    def test_engine_wheel(self):
        wheel = distribution("manifold-gfx")
        self.assertFalse(wheel.requires)
        for name in ("py.typed", "_native.pyi", "UFL.txt"):
            self.assertTrue((Path(mx.__file__).parent / name).is_file())
        for file in wheel.files or ():
            self.assertNotIn(file.suffix, (".rs", ".svg"))
            self.assertNotIn(file.name, ("keep_it_up.py", "chime_court.py"))

    def test_clamp(self):
        self.assertEqual(mx.clamp.__module__, "manifoldx._native")
        self.assertEqual(mx.clamp(-2, -1, 1), -1)
        self.assertEqual(mx.clamp(0.25, -1, 1), 0.25)
        self.assertEqual(mx.clamp(2, -1, 1), 1)
        with self.assertRaises(ValueError):
            mx.clamp(0, 1, -1)
