"""Run from outside the checkout with an installed free-threaded wheel.

Build the fixture with rustc --edition 2021 --crate-type cdylib policy.rs -o policy.so.
Run with MANIFOLDX_CORE=rust and MANIFOLDX_GPU_TIMINGS=0 on a desktop.
"""

import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import sys
import threading
import time

from PIL import Image, ImageChops
import manifoldx as mx
from manifoldx import _core_native as native
from manifoldx.resources import cube


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("mode", choices=["v7", "v8", "positive"])
    parser.add_argument("--resize", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    assert Path(mx.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    assert not sys._is_gil_enabled()

    program = ctypes.CDLL(str(args.policy.resolve()))
    capsule = ctypes.pythonapi.PyCapsule_New
    capsule.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    capsule.restype = ctypes.py_object
    if args.mode == "v8":
        policy = (capsule(program.fixture_v8, b"manifoldx.frame_policy.v8", None), [])
    else:
        policy = (capsule(program.fixture_v7, b"manifoldx.frame_policy.v7", None), [])

    engine = mx.Engine("Native screen-space fixture", width=1920, height=1080, fullscreen=False)
    engine.spawn(mx.Mesh(cube(2.2, 1.7, 1.4)), mx.Transform())
    engine.spawn(mx.Mesh(cube(0.65, 1.8, 0.85)), mx.Transform(position=(2.0, 0.0, 0.4)))
    engine.set_fixed_timestep(1 / 60)
    if args.resize:
        engine._desktop_probe = (False, False, False, (1440, 810))

    feedback = native._DesktopFeedback()
    recorded = []
    stopping = threading.Event()
    started = time.monotonic()

    def consume():
        # Leave results unclaimed while native policies and drawing continue.
        while not stopping.is_set():
            latest = feedback.latest(None)
            if latest is not None and latest[0] >= 40:
                break
            stopping.wait(0.002)
        pending_pngs = []
        while len(recorded) < 12:
            item = feedback.take_capture()
            if item is None:
                if stopping.wait(0.003):
                    break
                continue
            request, tick, sequence, image, error = item
            if error is not None:
                recorded.append({"id": request, "error": error})
                continue
            width, height, bgra, pixels = image
            mode = "BGRA" if bgra else "RGBA"
            pending_pngs.append((request, width, height, mode, pixels))
            recorded.append({
                "id": request, "tick": tick, "sequence": sequence, "size": [width, height],
                "received_ms": (time.monotonic() - started) * 1000,
            })

        for request, width, height, mode, pixels in pending_pngs:
            png = Image.frombytes("RGBA", (width, height), pixels, "raw", mode).convert("RGB")
            png.save(args.output / f"capture-{request:02}.png")

    def legacy_capture():
        while not stopping.is_set() and feedback.latest(None) is None:
            stopping.wait(0.005)
        engine._graphics.request_presented()
        while not stopping.wait(0.005):
            image = engine._graphics.take_presented()
            if image is not None:
                width, height, bgra, pixels = image
                mode = "BGRA" if bgra else "RGBA"
                Image.frombytes("RGBA", (width, height), bytes(pixels), "raw", mode).save(
                    args.output / "before.png"
                )
                return

    os.environ.setdefault("MANIFOLDX_DESKTOP_FRAMES", "900")
    os.environ.setdefault("MANIFOLDX_GPU_TIMINGS", "0")
    thread = None
    if args.mode != "positive":
        thread = threading.Thread(target=consume if args.mode == "v8" else legacy_capture)
        thread.start()
    try:
        if args.mode == "positive":
            engine.on("frame")(lambda event: None)
            engine.run()
        else:
            engine.run_native(policy, feedback=feedback)
    finally:
        stopping.set()
        if thread is not None:
            thread.join()
    (args.output / "report.json").write_text(json.dumps(engine.desktop_report, indent=2))
    (args.output / "captures.json").write_text(json.dumps(recorded, indent=2))
    if args.mode == "positive":
        assert engine.desktop_report["python_frame_entries"] > 0
    else:
        assert engine.desktop_report["python_frame_entries"] == 0
    if args.mode != "v8":
        if args.mode == "v7":
            assert (args.output / "before.png").is_file()
        return

    captures = {entry["id"]: entry for entry in recorded}
    assert sorted(captures) == list(range(1, 13)), recorded
    assert [captures[index]["sequence"] for index in (1, 2)] == [1, 2], recorded
    assert captures[3]["sequence"] > 40, recorded
    assert sorted(entry["tick"] for entry in recorded) == [
        captures[index]["tick"] for index in range(1, 13)
    ], recorded
    if args.resize:
        assert captures[1]["size"] != captures[12]["size"], recorded
    else:
        assert all(entry["size"] == [1920, 1080] for entry in recorded), recorded
    before = Image.open(args.output / "capture-01.png")
    assert before.getpixel((100, 75)) != (31, 204, 59)
    for index in range(1, 13):
        entry = captures[index]
        png = Image.open(args.output / f"capture-{index:02}.png")
        stamp = [png.getpixel((20 + bit * 12, 260)) for bit in range(10)]
        assert all(color in [(0, 0, 255), (255, 0, 255)] for color in stamp), entry
        stamped_tick = sum(1 << bit for bit, color in enumerate(stamp) if color[0] == 255)
        assert stamped_tick == entry["tick"], entry
        if entry["tick"] == 0:
            continue
        assert png.getpixel((100, 75)) == (31, 204, 59), entry
        assert png.getpixel((77, 75)) == (255, 0, 0), entry
        tick = entry["tick"]
        x = 170 + tick % 120 * 3
        assert png.getpixel((x, 135)) == (0, 255, 255), entry
        angle = tick * 0.07
        tip = (round(x + 48 * math.cos(angle)), round(135 + 48 * math.sin(angle)))
        assert png.getpixel(tip) == (0, 255, 255), entry
        other_x = 360 - tick % 120 * 2
        assert png.getpixel((other_x, 205)) == (255, 255, 0), entry
        assert png.getpixel((100, png.height - 75)) != (31, 204, 59), entry
    if not args.resize:
        scene = (600, 375, 1400, 800)
        later = Image.open(args.output / "capture-12.png")
        assert ImageChops.difference(before.crop(scene), later.crop(scene)).getbbox()



if __name__ == "__main__":
    main()
