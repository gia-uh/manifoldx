"""Run the installed game twice under Xvfb with python-xlib and Pillow."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from desktop import until
from PIL import Image
from Xlib import XK, X, display, protocol
from Xlib.ext import xtest

GAME = Path(__file__).resolve().parents[1] / "examples/chime_court.py"


def exercise(d, game, replay):
    def window():
        assert game.poll() is None, "game exited before mapping"
        for w in d.screen().root.query_tree().children:
            if (
                w.get_wm_name() == "Chime Court"
                and w.get_attributes().map_state == X.IsViewable
            ):
                return w

    def frame():
        size = w.get_geometry()
        image = w.get_image(0, 0, size.width, size.height, X.ZPixmap, 0xFFFFFFFF)
        return Image.frombytes(
            "RGB", (size.width, size.height), image.data, "raw", "BGRX"
        )

    def save(name):
        image = frame()
        image.save(name + ".png")
        print(name, image.size)
        return image

    def key(name, pressed=None):
        code = d.keysym_to_keycode(XK.string_to_keysym(name))
        for down in [True, False] if pressed is None else [pressed]:
            xtest.fake_input(d, X.KeyPress if down else X.KeyRelease, code)
        d.sync()

    def move(x, y, click=False):
        xtest.fake_input(d, X.MotionNotify, x=x, y=y)
        if click:
            xtest.fake_input(d, X.ButtonPress, 1)
            xtest.fake_input(d, X.ButtonRelease, 1)
        d.sync()

    def color(x, y, rgb):
        until(lambda: frame().getpixel((x, y)) == rgb)

    w = until(window, 20)
    assert frame().size == (1080, 720)
    w.set_input_focus(X.RevertToParent, X.CurrentTime)
    move(10, 10)
    ink = (15, 25, 43)
    hover = (51, 78, 109)
    accent = (103, 232, 220)
    color(245, 300, ink)
    if replay:
        previous = Image.open("menu.png")
        current = save("reopened")
        best = (490, 387, 590, 417)
        assert current.crop(best).tobytes() != previous.crop(best).tobytes()
        key("Tab")
        key("space")
        # Check the interior, excluding the permanent outline.
        until(
            lambda: any(
                rgb == accent
                for _, rgb in frame().crop((466, 346, 481, 361)).getcolors()
            )
        )
        assert save("strict").crop(best).tobytes() == previous.crop(best).tobytes()
        move(400, 440, True)
        color(540, 170, (255, 255, 0))
        color(450, 255, ink)
        save("loss")
        key("Return")
        color(540, 170, (255, 255, 0))
        save("again")
    else:
        save("menu")
        move(400, 440)
        color(400, 440, hover)
        save("hover")
        key("Return")
        color(540, 170, (255, 255, 0))
        key("Right", True)
        until(lambda: frame().getpixel((862, 630)) == (255, 165, 0))
        key("Right", False)
        court = save("court")
        # A continuous rail below both controls and three rows of five bricks.
        assert all(court.getpixel((x, 84)) == (128, 128, 128) for x in range(135, 946))
        for x in range(268, 813, 136):
            for y in range(170, 307, 68):
                assert court.getpixel((x, y)) == (255, 255, 0)
        time.sleep(1.5)
        score = save("score")
        assert (
            sum(score.getpixel((x, 306)) == (255, 255, 0) for x in range(268, 813, 136))
            == 4
        )
        key("Escape")
        color(450, 255, ink)
        paused = frame()
        key("Right", True)
        move(1000, 40, True)
        time.sleep(0.1)
        assert save("paused").tobytes() == paused.tobytes()
        color(450, 255, ink)
        key("Right", False)
        key("Escape")
        color(970, 40, hover)
        w.configure(width=800, height=800)
        d.sync()
        move(740, 165)
        color(720, 165, hover)
        save("resized")
        move(740, 165, True)
        color(340, 325, ink)
        save("resized-pause")
    w.send_event(
        protocol.event.ClientMessage(
            window=w,
            client_type=d.intern_atom("WM_PROTOCOLS"),
            data=(32, [d.intern_atom("WM_DELETE_WINDOW"), X.CurrentTime, 0, 0, 0]),
        )
    )
    d.flush()
    assert game.wait(timeout=5) == 0


def main():
    script = Path(sys.argv[1]) if len(sys.argv) > 1 else GAME
    with (
        TemporaryDirectory() as home,
        subprocess.Popen(
            [
                "Xvfb",
                "-displayfd",
                "1",
                "-nolisten",
                "tcp",
                "-screen",
                "0",
                "1280x900x24",
            ],
            stdout=subprocess.PIPE,
        ) as server,
    ):
        try:
            number = server.stdout.readline().strip().decode()
            assert number.isdecimal()
            env = dict(os.environ, DISPLAY=f":{number}", HOME=home)
            env.pop("WAYLAND_DISPLAY", None)
            env.pop("WAYLAND_SOCKET", None)
            d = display.Display(env["DISPLAY"])
            for replay in (False, True):
                with subprocess.Popen(
                    [sys.executable, "-I", str(script)], env=env
                ) as game:
                    try:
                        exercise(d, game, replay)
                    finally:
                        if game.poll() is None:
                            game.kill()
                scores = json.loads((Path(home) / ".chime-court.json").read_text())
                print("saved", scores)
                assert scores["normal"] >= 1 and scores["strict"] == 0
        finally:
            server.terminate()


if __name__ == "__main__":
    main()
