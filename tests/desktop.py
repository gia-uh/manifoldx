"""Linux GPU check: run with the installed wheel, python-xlib, Pillow and Xvfb.

Pass the command after desktop.py to test an extracted candidate.
Use a private display even when the caller has an active desktop. The parent
may trace its own child's system worker to stop it independently of rendering.
"""

import ctypes
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from PIL import Image
from Xlib import XK, X, display, protocol
from Xlib.ext import damage, xtest

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/keep_it_up.py"


@contextmanager
def paused_worker(pid):
    tasks = Path(f"/proc/{pid}/task")
    (tid,) = [
        int(p.name)
        for p in tasks.iterdir()
        if (p / "comm").read_text().strip() == "system-worker"
    ]
    libc = ctypes.CDLL(None, use_errno=True)

    def trace(operation):
        if libc.ptrace(operation, tid, 0, 0) < 0:
            raise OSError(ctypes.get_errno(), "cannot pause child thread")

    trace(0x4206)  # PTRACE_SEIZE
    try:
        trace(0x4207)  # PTRACE_INTERRUPT
        _, status = os.waitpid(tid, 0)
        assert os.WIFSTOPPED(status)
        yield
    finally:
        trace(17)  # PTRACE_DETACH


def until(read, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if result := read():
            return result
        time.sleep(0.01)
    raise AssertionError(f"timeout waiting for {read}")


def exercise(d, game):
    def window():
        assert game.poll() is None, "game exited before mapping"
        for w in d.screen().root.query_tree().children:
            if (
                w.get_wm_name() == "Keep It Up"
                and w.get_attributes().map_state == X.IsViewable
            ):
                return w

    def frame():
        size = w.get_geometry()
        image = w.get_image(0, 0, size.width, size.height, X.ZPixmap, 0xFFFFFFFF)
        return Image.frombytes(
            "RGB", (size.width, size.height), image.data, "raw", "BGRX"
        )

    def key(name, pressed):
        code = d.keysym_to_keycode(XK.string_to_keysym(name))
        xtest.fake_input(d, X.KeyPress if pressed else X.KeyRelease, code)
        d.sync()

    def ball():
        return cyan(frame())

    def cyan(image):
        return image.getchannel("B").point(lambda x: 255 if x > 145 else 0).getbbox()

    def paddle():
        return frame().getchannel("R").point(lambda x: 255 if x > 145 else 0).getbbox()

    w = until(window, 20)
    w.set_input_focus(X.RevertToParent, X.CurrentTime)
    d.damage_query_version()
    w.damage_create(damage.DamageReportRawRectangles)
    until(ball)
    initial = frame()
    assert initial.size == (1080, 720)
    colors = {rgb: count for count, rgb in initial.getcolors(65536)}
    for color, minimum in [
        ((0, 255, 255), 100),
        ((255, 165, 0), 2000),
        ((128, 128, 128), 3000),
    ]:
        assert colors.get(color, 0) > minimum, (color, colors.get(color))
        print(color, colors[color], "pixels")
    left, top, right, bottom = cyan(initial)
    assert 490 < left < right < 590 and 130 < top < bottom < 250
    assert 38 < right - left < 50 and 38 < bottom - top < 50
    assert initial.getpixel((left, top)) != (0, 255, 255)
    assert 175 < paddle()[2] - paddle()[0] < 195
    initial.save("initial.png")

    key("space", True)
    key("space", False)
    until(lambda: ball()[0] > left + 6)
    with paused_worker(game.pid):
        time.sleep(0.1)  # drain already submitted GPU work
        frozen = frame()
        while d.pending_events():
            d.next_event()
        time.sleep(0.25)
        d.sync()
        events = [d.next_event() for _ in range(d.pending_events())]
        times = {
            e.timestamp
            for e in events
            if e.type == d.extension_event.DamageNotify and e.drawable.id == w.id
        }
        assert len(times) >= 3, times
        assert frozen.tobytes() == frame().tobytes()
        print(
            len(times),
            "distinct window updates during 250 ms with system worker stopped",
        )
    until(lambda: ball()[0] > cyan(frozen)[0] + 10)
    until(lambda: ball()[1] > 460)
    # A new press serves again. Holding it through the next loss must not serve twice.
    time.sleep(0.15)
    key("space", True)
    key("Right", True)
    until(lambda: paddle()[0] > 565)
    print("Right moved paddle to", paddle())
    key("Right", False)
    until(lambda: ball()[1] > 455)
    until(lambda: ball()[1] < 375)
    frame().save("bounce.png")
    key("Left", True)
    until(lambda: paddle()[0] < 455)
    key("Left", False)
    print("Left moved paddle to", paddle())
    # Track the projected ball to the right wall, then back toward the court.
    peak = frame()

    def track():
        nonlocal peak
        current = frame()
        bounds = cyan(current)
        if bounds[0] > cyan(peak)[0]:
            peak = current
        return bounds[1] > 460

    until(track)
    time.sleep(0.35)
    final = frame()
    wall_x = cyan(peak)[0]
    end_x, end_y, *_ = cyan(final)
    print("Ball left edge at wall and after reflection", wall_x, end_x)
    assert wall_x > 910 and end_x < wall_x - 8 and end_y > 460
    peak.save("wall.png")
    final.save("miss.png")
    key("space", False)
    w.configure(width=800, height=600)
    d.sync()
    until(lambda: frame().size == (800, 600) and 140 < paddle()[2] - paddle()[0] < 165)
    w.send_event(
        protocol.event.ClientMessage(
            window=w,
            client_type=d.intern_atom("WM_PROTOCOLS"),
            data=(32, [d.intern_atom("WM_DELETE_WINDOW"), X.CurrentTime, 0, 0, 0]),
        )
    )
    d.flush()
    out, _ = game.communicate(timeout=5)
    print(out)
    assert game.returncode == 0
    assert out.splitlines() == [
        "Space to serve. Left and right arrows to move.",
        "Game over! Final score: 0. Press Space to try again.",
        "Score: 1",
        "Game over! Final score: 1. Press Space to try again.",
    ]


def main():
    with subprocess.Popen(
        ["Xvfb", "-displayfd", "1", "-nolisten", "tcp", "-screen", "0", "1280x900x24"],
        stdout=subprocess.PIPE,
    ) as server:
        try:
            number = server.stdout.readline().strip().decode()
            assert number.isdecimal()
            env = dict(os.environ, DISPLAY=f":{number}")
            env.pop("WAYLAND_DISPLAY", None)
            env.pop("WAYLAND_SOCKET", None)
            d = display.Display(env["DISPLAY"])
            with subprocess.Popen(
                sys.argv[1:] or [sys.executable, "-I", "-u", str(EXAMPLE)],
                env=env,
                stdout=subprocess.PIPE,
                text=True,
            ) as game:
                try:
                    exercise(d, game)
                finally:
                    if game.poll() is None:
                        game.kill()
        finally:
            server.terminate()


if __name__ == "__main__":
    main()
