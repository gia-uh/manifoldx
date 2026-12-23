"""Replay the complete chapter declarations on the installed native scheduler."""

import json
import os
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


class CourtTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "examples/chime_court.py"
        setup, _ = path.read_text().rsplit("engine.run(scene)", 1)
        names = {}
        with (
            TemporaryDirectory() as home,
            patch.dict(os.environ, HOME=home, USERPROFILE=home),
        ):
            exec(compile(setup, str(path), "exec"), names)  # noqa: S102
        self.scene = names["scene"]
        self.addCleanup(self.scene.close)
        self.engine = names["engine"]
        self.game = names["game"]
        self.position = names["ball"].transform.position
        self.velocity = names["ball"].velocity
        self.paddle = names["paddle"].transform.position
        self.names = names
        self.step()

    def step(self, *keys):
        self.engine.step(self.scene, keys)
        if self.game.phase == self.names["PLAYING"]:
            instances = self.scene._runtime.instances()
            self.assertEqual(self.game.score + len(instances) - 6, 15)

    def draws(self):
        return json.loads(self.scene._runtime.ui_snapshot())["draws"]

    def focused(self):
        return [d["label"] for d in self.draws() if d["focused"]]

    def served(self):
        self.assertEqual(self.game.phase, self.names["PLAYING"])
        self.assertEqual((self.game.score, self.game.lives), (0, 3))
        self.assertEqual(tuple(self.position), (1, 3.35, 0))
        self.assertEqual(tuple(self.velocity), (3, -3, 0))
        self.assertEqual(self.paddle.x, 0)

    def test_pause_resume_restart_menu(self):
        self.assertEqual(self.focused(), ["Play"])
        self.step("Enter")
        self.served()
        self.assertEqual(
            [d["label"] for d in self.draws()],
            ["Score 0    Best 0    Lives 3", "Pause"],
        )
        self.step("Right")
        before = tuple(self.position)
        self.step("Escape")
        self.assertEqual(self.focused(), ["Resume"])
        self.step("Escape", "Right")
        self.assertEqual(tuple(self.position), before)
        self.step()
        self.step("Escape")
        self.assertNotEqual(tuple(self.position), before)
        self.step("Escape")
        self.assertEqual(self.game.phase, self.names["PLAYING"])
        self.step()
        self.step("Escape")
        self.step("Tab")
        self.assertEqual(self.focused(), ["Restart"])
        self.step("Space")
        self.served()
        self.step("Escape")
        self.step("Tab")
        self.step()
        self.step("Tab")
        self.assertEqual(self.focused(), ["Main menu"])
        self.step("Enter")
        self.assertEqual(self.focused(), ["Play"])
        self.step("Enter")
        self.assertEqual(self.game.phase, self.names["MENU"])

    def test_margin_and_rail_in_normal_mode(self):
        self.step("Enter")
        self.served()
        for tick in range(120):
            self.step(*(("Right",) if tick < 58 else ()))
        self.assertAlmostEqual(self.paddle.x, 2.9)
        self.assertAlmostEqual(self.position.y, 0.35)
        self.assertEqual(tuple(self.velocity), (5, 6, 0))
        self.assertEqual(self.scene.drain_tones(), [(220, 0.06)])
        for _ in range(44):
            self.step()
        self.assertAlmostEqual(self.position.x, 5.8)
        self.assertEqual(tuple(self.velocity), (-5, 6, 0))

    def test_simultaneous_rail_and_catch(self):
        self.step("Enter")
        for ticks, keys in [
            (80, ("Right",)),
            (40, ()),
            (5, ("Right",)),
            (155, ()),
            (89, ("Left",)),
            (311, ()),
            (297, ("Right",)),
        ]:
            for _ in range(ticks):
                self.step(*keys)
        self.scene.drain_tones()
        self.step("Right")  # Tick 978 enters both faces.
        self.assertAlmostEqual(self.position.x, 5.8)
        self.assertAlmostEqual(self.position.y, 0.35)
        self.assertAlmostEqual(self.velocity.x, -4)
        self.assertEqual(self.velocity.y, 6)
        self.step("Right")
        self.assertLess(self.position.x, 5.8)
        self.assertEqual(self.scene.drain_tones(), [(220, 0.06)])
        for _ in range(400):
            self.step()
            self.assertLessEqual(abs(self.position.x), 5.8 + 1e-10)
            self.assertLessEqual(self.position.y, 7.8 + 1e-10)
        self.assertTrue(self.game.score > 6 or self.game.lives < 3)

    def test_margin_misses_only_in_strict_mode(self):
        self.step("Tab")
        self.step("Space")
        self.step("Tab")
        self.step("Enter")
        self.served()
        for tick in range(120):
            self.step(*(("Right",) if tick < 58 else ()))
        self.assertAlmostEqual(self.paddle.x, 2.9)
        self.assertAlmostEqual(self.position.y, 0.35)
        self.assertEqual(tuple(self.velocity), (3, -3, 0))
        self.assertEqual(self.scene.drain_tones(), [])
        for _ in range(25):
            self.step()
            if self.game.phase == self.names["SERVING"]:
                break
        self.assertEqual(self.game.lives, 2)
        self.assertLess(self.position.y, -0.2)
        self.step()
        self.assertEqual(tuple(self.position), (1, 3.35, 0))

    def test_aim_inside_paddle_in_both_modes(self):
        for strict in (False, True):
            if strict:
                self.step("Tab")
                self.step("Space")
                self.step("Tab")
            self.assertEqual(self.game.strict, strict)
            self.step("Enter")
            for held, speed in ((62, 4.5), (80, 0)):
                self.served()
                for tick in range(120):
                    self.step(*(("Right",) if tick < held else ()))
                self.assertAlmostEqual(self.paddle.x, held * 0.05)
                self.assertAlmostEqual(self.velocity.x, speed)
                self.assertEqual(self.velocity.y, 6)
                self.assertEqual(self.scene.drain_tones(), [(220, 0.06)])
                self.step("Escape")
                self.step("Tab")
                if held == 80:
                    self.step()
                    self.step("Tab")
                self.step("Space")
            self.assertEqual(self.focused(), ["Play"])

    def test_first_brick_stays_gone_after_a_miss(self):
        self.step("Enter")
        for tick in range(120):
            self.step(*(("Right",) if tick < 80 else ()))
        for _ in range(220):
            self.step("Left")
            if self.game.phase == self.names["SERVING"]:
                break
        self.assertEqual(self.game.phase, self.names["SERVING"])
        self.assertEqual(self.scene.drain_tones(), [(220, 0.06), (360, 0.12)])
        self.step()
        self.assertEqual(self.game.phase, self.names["PLAYING"])
        self.assertEqual((self.game.lives, self.game.score), (2, 1))
        self.assertEqual(tuple(self.position), (1, 3.35, 0))

    def test_no_input_loss_then_play_again(self):
        self.step("Enter")
        for lives in (2, 1, 0):
            for _ in range(150):
                self.step()
                if self.game.phase != self.names["PLAYING"]:
                    break
            self.assertEqual(self.game.lives, lives)
            if lives:
                self.assertEqual(self.game.phase, self.names["SERVING"])
                self.assertEqual(self.draws(), [])
                self.step()
                self.assertEqual(tuple(self.position), (1, 3.35, 0))
        self.assertEqual(self.game.phase, self.names["LOST"])
        self.assertEqual(self.focused(), ["Play again"])
        self.step("Space")
        self.served()

    def test_both_modes_win_and_reset(self):
        for strict in (False, True):
            if strict:
                self.step("Tab")
                self.assertEqual(self.focused(), ["Strict returns"])
                self.step("Space")
                self.assertTrue(any(d["checked"] for d in self.draws()))
                self.assertIn("Best 0", [d["label"] for d in self.draws()])
                self.step("Tab")
            self.assertEqual(self.game.strict, strict)
            self.step("Enter")
            self.served()
            # Steer from the observed ball and vary aim after each paddle note.
            rng = random.Random(449)
            aim = 0
            notes = []
            for _ in range(10000):
                goal = self.position.x
                if self.velocity.y < 0:
                    t = max(0, (self.position.y - 0.35) / -self.velocity.y)
                    goal += self.velocity.x * t
                    if goal > 5.8:
                        goal = 11.6 - goal
                    if goal < -5.8:
                        goal = -11.6 - goal
                    goal += aim
                dx = goal - self.paddle.x
                self.step(
                    *(("Right",) if dx > 0.025 else ("Left",) if dx < -0.025 else ())
                )
                for hz, seconds in self.scene.drain_tones():
                    if hz == 220:
                        self.assertEqual(seconds, 0.06)
                        aim = rng.uniform(-0.88, 0.88)
                    else:
                        notes.append((hz, seconds))
                if self.game.phase != self.names["PLAYING"]:
                    break
            self.assertEqual(self.game.phase, self.names["WON"])
            self.assertEqual(self.game.score, 15)
            self.assertEqual(len(self.scene._runtime.instances()), 6)
            self.assertEqual(notes, [(330 + 30 * i, 0.12) for i in range(1, 16)])
            self.assertEqual(self.game.normal_best, 15)
            self.assertEqual(self.game.strict_best, 15 if strict else 0)
            self.assertEqual(self.focused(), ["Play again"])
            self.step("Enter")
            self.served()
            self.step("Escape")
            self.step("Tab")
            self.step()
            self.step("Tab")
            self.step("Space")
            self.assertEqual(self.focused(), ["Play"])
