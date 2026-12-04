"""Verify native vehicle input and Python entry counts using a real desktop surface."""

import argparse
from dataclasses import asdict
from importlib import import_module
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

import numpy as np

TITLE = "Native vehicle controller fixture"
FRAMES = 2400 if os.environ.get("MANIFOLDX_FIXTURE_GUI") else 900
GATE = Path(__file__).with_name("native-desktop.py")
EXAMPLE = GATE.parents[2] / "examples" / "native_vehicles.py"


def worker(output, positive):
    from manifoldx import Engine, Mesh, Transform, _core_native as native
    from manifoldx.resources import cube

    fixture = runpy.run_path(str(EXAMPLE))
    spec = fixture["public_spec"](mass=1030.0, max_steer=0.48)
    simulation = native._VehicleSim(asdict(spec))
    tile = native._ContactTile((0, 0), (5, 5), [6.0] * 25, [], [])
    contact = native._ContactSnapshot(
        ((-1024, -1024), 512, (5, 5)), (1024, 1e-8, 0.1, 5.5),
        {(x, z): tile for x in (-1, 0) for z in (-1, 0)},
    )
    feed = native._ContactFeed()
    assert feed.publish(1, contact)
    simulation.set_contact_snapshot(contact, 0.82)
    simulation.place(0, 6, 0, 0)
    physics = native._NativeWorld(1)
    runtime = native.NativeVehicleRuntime(physics, fixture["spawn"](physics), simulation)

    engine = Engine(TITLE, width=320, height=240)
    engine.spawn(Mesh(cube(1.0, 0.5, 0.65)), Transform())
    engine.spawn(Mesh(cube(0.3, 0.3, 0.15)), Transform())
    body, wheel = engine.world.query("Transform").read().entities
    handles = np.array([[body.slot, body.generation]], dtype="<u8")
    wheel_handle = np.array([[wheel.slot, wheel.generation]], dtype="<u8")

    if not positive:
        frame_callback = engine.on("frame")(lambda event: None)
        try:
            engine.run_native(None)
        except RuntimeError as error:
            assert "cannot dispatch Python events: frame" in str(error)
        else:
            raise AssertionError("native-only desktop accepted a Python frame event")
        engine.off("frame", frame_callback)

        from manifoldx.gui import Panel

        engine.gui.append(Panel([]))
        try:
            engine.run_native(None)
        except RuntimeError as error:
            assert "requires native pages for GUI widgets" in str(error)
        else:
            raise AssertionError("native-only desktop accepted a Python GUI tree")
        engine.gui.clear()

    def injected_callback(snapshot, commands):
        pass

    registrations = [("injected callback", None, [], [], injected_callback)] if positive else []
    options = (TITLE, 320, 240, False, None, "fifo", 120, FRAMES, False)
    run_desktop = engine._world._loop.run_desktop
    diagnostics = (False, False, False, None)
    if positive:
        try:
            run_desktop(engine._graphics, options, registrations, engine._start, None, None,
                        diagnostics, native_only=True)
        except ValueError as error:
            assert "cannot use synchronous Python hooks" in str(error)
        else:
            raise AssertionError("native-only registration accepted a Python callback")
    policy_module = os.environ.get("MANIFOLDX_FIXTURE_FRAME_POLICY")
    policy = None
    gui_feed = None
    if policy_module:
        load_policy = import_module(policy_module).frame_policy
        if os.environ.get("MANIFOLDX_FIXTURE_GUI"):
            layout = ((0, 0), (0, 0), False, (0, 0, 0, 0), 0, (200, 80), None)
            appearance = ((0.1, 0.1, 0.1, 1), (1, 0, 0, 1), (0, 0, 0, 0), 0, 0)
            paused = ((0, 1, 0, 1), *appearance[1:])
            slider = (3, None, 0.5, (0, 0), None)
            panel = (0, None, 0, (0, 0), None)
            initial = (appearance[0], (0, 0, 1, 1), *appearance[2:])
            engine._graphics.gui_page(1, [(10, None, layout, initial, slider)], None, 1)
            gui_feed = native._DesktopGuiFeed()
            rows = [(10, None, layout, appearance, slider)]
            assert gui_feed.publish(1, rows, None, 1)
            assert not gui_feed.publish(1, rows, None, 1)
            engine._graphics.gui_page(2, [(20, None, layout, appearance, slider),
                                         (21, None, layout, paused, panel)], None, 1)
            policy = load_policy(pages=(1, 2, 10, 20))
        else:
            policy = load_policy()
    cut = None
    if os.environ.get("MANIFOLDX_FIXTURE_TERRAIN"):
        assert policy is not None
        cut = native._CutSelector(1, 512, -1, -1,
                                  [0, 1, 1 << 32, (1 << 32) | 1, 0],
                                  [0, 4, 5], [0.0, 1024.0], 5.0)
        engine.host_terrain_selector(cut, native_rules=(2.0, 1.2, 0.5))
        assert cut.hosted_selection() is None
    feedback = native._DesktopFeedback()
    assert feedback.latest(None) is None
    bindings = dict(
        vehicle=(runtime, handles, (["a"], ["d"], ["w"], ["s"], ["Space"]), (1, 1, 1), 4),
        vehicle_contact=(feed, 8, 0.82),
        vehicle_parts=[(wheel_handle, (0, 0, 0), (0, (1, 0, 0.7)), (1, 1, 1))],
        feedback=feedback,
        gui_feed=gui_feed,
    )
    if positive:
        report = run_desktop(engine._graphics, options, registrations, engine._start, None, None,
                             diagnostics, frame_policy=policy, cut_feed=engine._hosted_cut_feed, **bindings)
    else:
        os.environ["MANIFOLDX_DESKTOP_FRAMES"] = str(FRAMES)
        os.environ["MANIFOLDX_GPU_TIMINGS"] = "0"
        engine.set_fixed_timestep(1 / 120)
        engine.run_native(policy, **bindings)
        report = engine.desktop_report
    if gui_feed is not None:
        assert gui_feed.publish(1, rows, None, 1)
    cut_nodes = None
    if cut is not None:
        selected, _ = cut.hosted_selection()
        cut_nodes = np.frombuffer(selected, dtype=np.uint32).reshape(-1, 3).tolist()
    state = runtime.snapshot()
    sample = feedback.latest(None)
    assert feedback.latest(sample[0]) is None
    body, wheel = engine.world.query("Transform").read().numpy().tolist()
    output.write_text(json.dumps({"desktop": report, "state": state, "transform": body[:3],
                                  "wheel": wheel, "observation": sample, "cut": cut_nodes}, default=str))
    runtime.close()
    engine.close()


def wait_for_page(process, keyboard, channel):
    start = time.monotonic()
    while process.poll() is None and time.monotonic() - start < 5:
        pixel = keyboard.pixel(130, 120)
        if pixel[channel] > 170 and all(value < 70 for i, value in enumerate(pixel) if i != channel):
            return
        time.sleep(0.01)
    raise AssertionError(f"GUI page color channel {channel} did not present")


def exercise(output, positive):
    gate = runpy.run_path(str(GATE))
    env = os.environ | {"MANIFOLDX_CORE": "rust", "MANIFOLDX_FRAME_PROBE": "1"}
    flags = ["--positive"] if positive else []
    with subprocess.Popen([sys.executable, __file__, str(output), "--worker", *flags], env=env) as process:
        try:
            window = gate["window_id"](process, TITLE)
            keyboard = gate["_Keyboard"](window)
            try:
                keyboard.key_w(True)
                if os.environ.get("MANIFOLDX_FIXTURE_GUI"):
                    wait_for_page(process, keyboard, 0)
                    keyboard.click(160, 120)
                    wait_for_page(process, keyboard, 1)
                    keyboard.click(165, 125)
                    wait_for_page(process, keyboard, 0)
            finally:
                keyboard.close()
            assert process.wait(timeout=30) == 0
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    data = json.loads(output.read_text())
    report, state = data["desktop"], data["state"]
    assert report["presented"] == FRAMES, report["presented"]
    assert state["position"][0] > 0.25, state["position"]
    assert sum(state["load"]) > 0, state["load"]
    np.testing.assert_allclose(state["ground_y"], 6.0, atol=1e-6)
    np.testing.assert_allclose(data["transform"], state["position"], rtol=1e-6)
    assert abs(data["wheel"][5]) > 1e-4, data["wheel"]
    assert abs(state["wheel_turn"][0]) > 0.1, state["wheel_turn"]
    tick, _, _, size, observed, relocation = data["observation"]
    assert relocation is None
    assert tick == FRAMES - 1 and size == [320, 240]
    assert observed[0] == state["position"] and observed[3:5] == [state["gear"], state["rpm"]]
    probe = report["frame_probe"]
    attach = probe["sites"].index("PythonAttach")
    assert [seq for seq, _ in probe["frames"]] == list(range(1, FRAMES + 1))
    assert all(counts[attach][0] == int(positive) for _, counts in probe["frames"])
    if os.environ.get("MANIFOLDX_FIXTURE_TERRAIN"):
        cut = probe["sites"].index("NativeCut")
        assert all(counts[cut][0] == 1 for _, counts in probe["frames"])
        assert data["cut"] == [[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1]]
    if os.environ.get("MANIFOLDX_FIXTURE_GUI"):
        from itertools import groupby

        solids = (sample["gui_quads"][0] for sample in report["samples"])
        sequence = [count for count, _ in groupby(solids)]
        clicks = probe["sites"].index("NativeGuiClick")
        assert sum(counts[clicks][0] for _, counts in probe["frames"]) == 2, sequence
        assert sequence == [2, 3, 2], sequence
    print(f"{FRAMES} presents, {int(positive)} Python attachments per frame")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--positive", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    (worker if args.worker else exercise)(args.output.resolve(), args.positive)
