#!/usr/bin/env python3
"""Probe that the installed wheel presents a real desktop frame (E8 / GW-7).

This is a clean installed-wheel contract, not an offscreen substitute.
`manifoldx run` opens the native window on the host desktop, `manifoldx look`
copies the next frame actually presented, the package's own PNG reader decodes
it, and `manifoldx emit quit` closes the window through the public event.

The scene is a red plane on a blue background; a `phase` event turns the
background green. The border must change from blue to green while the plane
centre stays red. That rejects a stale frame, a clear-only frame and a frame
that never presented. Pixel checks use fractions of the captured surface and
the surface size reported by the run, so no DPI or resolution is assumed.

Exit codes classify the outcome for the operator:
  0  a window presented the expected frames and quit
  1  wrong test: the host answered, but one of the contracts failed
  2  unsupported host: no window, adapter or surface copy was available
  3  setup: the wheel, interpreter or clean environment could not be prepared

The outer run prepares a disposable venv and re-runs this file under it with
--probe. Logs, both PNGs, the desktop report and provenance are copied to
WHEEL_DESKTOP_EVIDENCE (default: wheel-evidence/desktop-<platform>) whatever
the outcome. Usage: native-desktop-wheel.py <python> <dist-dir>.
"""

import argparse
import hashlib
import json
import os
import platform
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

LOGICAL = (320, 200)
STARTUP_TIMEOUT = 60.0
LOOK_TIMEOUT = 30.0
CLI_TIMEOUT = 20.0
QUIT_TIMEOUT = 30.0
PROBE_TIMEOUT = 180.0

URL_LINE = re.compile(r"dev page and API at (http://[^\s]+)")
# A host that cannot open a window or find an adapter is not a failing test;
# saying so separately keeps a runner fixable instead of looking like a probe bug.
UNSUPPORTED_MARKERS = (
    "no suitable gpu adapter",
    "no compatible adapter",
    "no adapters found",
    "hardware adapter required",
    "requestadaptererror",
    "failed to create window",
    "failed to create a window",
    "failed to initialize any backend",
    "failed to initialize a backend",
    "eventlooperror",
    "event loop",
    "surface is not supported",
    "unsupported surface",
    "no surface",
    "cannot create a surface",
    "failed to open connection to x server",
    "failed to connect to wayland",
    "no wayland display",
)

APP = '''\
"""A controlled, nonuniform scene for the installed-wheel desktop probe."""

import manifoldx as mx
from manifoldx._core import _selection
from manifoldx.components import Material, Mesh, Transform
from manifoldx.resources import BasicMaterial, plane

core, _ = _selection()
assert core == "rust", f"the probe requires MANIFOLDX_CORE=rust, got {{core!r}}"

print(f"core: {{core}}", flush=True)
engine = mx.Engine("manifoldx wheel desktop probe", width={width}, height={height}, max_entities=4)
engine.background_color = (0.02, 0.02, 0.25)
engine.camera.set_pose((0, 0, 4), (0, 0, 0))
engine.spawn(Mesh(plane(2, 2)), Material(BasicMaterial("#d02010")), Transform())


@engine.on("startup")
def ready(_):
    engine.log("probe ready: red plane on blue")


@engine.on("phase")
def phase(_):
    engine.background_color = (0.02, 0.45, 0.05)
    engine.log("probe phase: background green")


@engine.on("quit")
def quit_app(_):
    engine.log("probe quit")
    engine.quit()


engine.run()
'''


class Failure(Exception):
    def __init__(self, code, reason, detail=""):
        super().__init__(reason)
        self.code = code
        self.reason = reason
        self.detail = detail


def kill_tree(process):
    """Stop a process and whatever it started, by PID, never by pattern."""
    if process.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                capture_output=True,
                timeout=15,
            )
        else:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
    except OSError, subprocess.SubprocessError:
        pass
    try:
        process.kill()
    except OSError:
        pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def stop_child(process):
    """Stop the app this probe started; its group is the probe's, so not the group."""
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


def child_environment(report):
    env = dict(os.environ)
    for name in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(name, None)
    env["MANIFOLDX_CORE"] = "rust"
    env["MANIFOLDX_DESKTOP_REPORT"] = str(report)
    return env


class LineStream:
    """Read a child's merged output once, keeping a log and waking a waiter."""

    def __init__(self, pipe, path):
        self.path = path
        self.lines = queue.Queue()
        self.thread = threading.Thread(target=self._read, args=(pipe,), daemon=True)
        self.thread.start()

    def _read(self, pipe):
        with open(self.path, "w", encoding="utf-8", errors="replace") as log:
            for line in pipe:
                log.write(line)
                log.flush()
                self.lines.put(line)
        self.lines.put(None)


def wait_for_url(stream, deadline):
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise Failure(1, "the app did not announce its dev server in time")
        try:
            line = stream.lines.get(timeout=remaining)
        except queue.Empty:
            raise Failure(1, "the app did not announce its dev server in time") from None
        if line is None:
            raise Failure(1, "the app exited before announcing its dev server")
        match = URL_LINE.search(line)
        if match:
            return match.group(1)


def unsupported_marker(log_path):
    """The host's own line for the first unsupported marker, or None."""
    try:
        raw = Path(log_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    text = raw.lower()
    for marker in UNSUPPORTED_MARKERS:
        if marker in text:
            for line in raw.splitlines():
                if marker in line.lower():
                    return line.strip()
            return marker
    return None


def cli(command, cwd, env, timeout):
    try:
        done = subprocess.run(
            command,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as error:
        output = (error.stdout or "") + (error.stderr or "")
        raise Failure(1, f"{' '.join(command[1:])} exceeded {timeout:g} s", output) from None
    output = (done.stdout or "") + (done.stderr or "")
    return done.returncode, output


def look(console, cwd, env, destination):
    code, output = cli([str(console), "look"], cwd, env, LOOK_TIMEOUT)
    if code != 0:
        lowered = output.lower()
        if "501" in lowered and ("surface" in lowered or "unavailable" in lowered):
            raise Failure(2, "the host surface cannot copy presented frames", output)
        raise Failure(1, f"manifoldx look exited {code}", output)
    produced = Path(cwd) / ".manifoldx" / "look.png"
    if not produced.is_file():
        raise Failure(1, "manifoldx look reported success without .manifoldx/look.png", output)
    shutil.copy2(produced, destination)
    return output


def patch(image, fx, fy, half=0.02):
    height, width = image.shape[:2]
    x, y = round(width * fx), round(height * fy)
    dx, dy = max(1, round(width * half)), max(1, round(height * half))
    return image[
        max(0, y - dy) : min(height, y + dy + 1),
        max(0, x - dx) : min(width, x + dx + 1),
    ].reshape(-1, 3)


def median_color(image, fx, fy):
    import numpy as np

    return np.median(patch(image, fx, fy), axis=0)


def distance(a, b):
    import numpy as np

    return float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))


def is_red(color):
    r, g, b = color
    return r >= 100 and r >= 2 * g and r >= 2 * b


def is_blue(color):
    r, g, b = color
    return b >= 80 and b >= 1.5 * r and b >= 1.5 * g


def is_green(color):
    r, g, b = color
    return g >= 100 and g >= 1.5 * r and g >= 1.5 * b


BORDER = (
    (0.08, 0.08),
    (0.92, 0.08),
    (0.08, 0.92),
    (0.92, 0.92),
    (0.5, 0.08),
    (0.5, 0.92),
    (0.08, 0.5),
    (0.92, 0.5),
)


def read_frame(path):
    from manifoldx.image import read_png

    image = read_png(path)
    height, width = image.shape[:2]
    if width < 64 or height < 64:
        raise Failure(1, f"the presented frame is too small: {width}x{height}")
    aspect = width / height
    expected = LOGICAL[0] / LOGICAL[1]
    if abs(aspect - expected) > 0.02:
        raise Failure(
            1, f"the presented frame aspect is {aspect:.3f}, expected about {expected:.3f}"
        )
    return image


def describe_frame(image, label):
    centre = median_color(image, 0.5, 0.5)
    corners = [median_color(image, fx, fy) for fx, fy in BORDER]
    height, width = image.shape[:2]
    return {
        "label": label,
        "width": width,
        "height": height,
        "centre": [round(float(v), 1) for v in centre],
        "border": [[round(float(v), 1) for v in color] for color in corners],
    }


def check_frames(before, after):
    before_centre, after_centre = median_color(before, 0.5, 0.5), median_color(after, 0.5, 0.5)
    before_border = [median_color(before, fx, fy) for fx, fy in BORDER]
    after_border = [median_color(after, fx, fy) for fx, fy in BORDER]

    if not is_red(before_centre) or not is_red(after_centre):
        raise Failure(1, "the plane centre is not red in both presented frames")
    if distance(before_centre, before_border[0]) < 60:
        raise Failure(1, "the first frame is uniform: plane and background do not differ")
    for index, color in enumerate(before_border):
        if not is_blue(color):
            raise Failure(1, f"background sample {index} is not blue in the first frame: {color}")
    for index, color in enumerate(after_border):
        if not is_green(color):
            raise Failure(
                1, f"background sample {index} is not green after the phase event: {color}"
            )
    moved = min(distance(a, b) for a, b in zip(before_border, after_border))
    if moved < 60:
        raise Failure(1, f"the background did not change between presents (closest {moved:.1f})")
    return {
        "before": describe_frame(before, "blue"),
        "after": describe_frame(after, "green"),
        "border_distance": round(moved, 1),
        "centre_distance": round(distance(before_centre, after_centre), 1),
    }


def write_status(probe_dir, status):
    (probe_dir / "status.json").write_text(json.dumps(status, indent=2) + "\n")


def probe(probe_dir, console, wheel):
    """Run the window contract under the disposable venv's interpreter."""
    import manifoldx

    probe_dir = Path(probe_dir).resolve()
    prefix = Path(sys.prefix).resolve()
    package = Path(manifoldx.__file__).resolve()
    report_path = probe_dir / "desktop-report.json"
    run_log = probe_dir / "run.log"
    app = probe_dir / "probe_app.py"
    started = time.monotonic()
    status = {
        "status": "wrong-test",
        "exit_code": 1,
        "reason": "the probe did not finish",
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "isolated": bool(sys.flags.isolated),
        "package": str(package),
        "prefix": sys.prefix,
        "wheel": str(wheel),
        "console": str(console),
        "desktop": {
            name: os.environ.get(name)
            for name in ("DISPLAY", "WAYLAND_DISPLAY", "WAYLAND_SOCKET", "SESSIONNAME")
        },
        "steps": [],
    }
    process = None
    try:
        if prefix == Path(sys.base_prefix).resolve() or not package.is_relative_to(prefix):
            raise Failure(1, f"the probe did not import the wheel from its venv: {package}")
        app.write_text(APP.format(width=LOGICAL[0], height=LOGICAL[1]))
        env = child_environment(report_path)
        command = [str(console), "run", "--port", "0", app.name]
        process = subprocess.Popen(
            command,
            cwd=probe_dir,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        stream = LineStream(process.stdout, run_log)
        step = time.monotonic()
        url = wait_for_url(stream, step + STARTUP_TIMEOUT)
        status["url"] = url
        status["steps"].append({"name": "start", "seconds": round(time.monotonic() - step, 2)})

        step = time.monotonic()
        code, output = cli([str(console), "events"], probe_dir, env, CLI_TIMEOUT)
        if code != 0:
            raise Failure(1, f"manifoldx events exited {code}", output)
        for event in ("phase", "quit"):
            if not re.search(rf"(?m)^\s*{event}\s*$", output):
                raise Failure(1, f"the installed app does not list the {event!r} event", output)
        status["steps"].append({"name": "events", "seconds": round(time.monotonic() - step, 2)})

        step = time.monotonic()
        before_path = probe_dir / "look-before.png"
        look(console, probe_dir, env, before_path)
        before = read_frame(before_path)
        status["steps"].append(
            {"name": "look-before", "seconds": round(time.monotonic() - step, 2)}
        )

        step = time.monotonic()
        code, output = cli([str(console), "emit", "phase", "null"], probe_dir, env, CLI_TIMEOUT)
        if code != 0 or "phase" not in output:
            raise Failure(1, f"manifoldx emit phase exited {code}", output)
        status["steps"].append({"name": "emit-phase", "seconds": round(time.monotonic() - step, 2)})

        step = time.monotonic()
        after_path = probe_dir / "look-after.png"
        look(console, probe_dir, env, after_path)
        after = read_frame(after_path)
        status["steps"].append({"name": "look-after", "seconds": round(time.monotonic() - step, 2)})

        status["frames"] = check_frames(before, after)

        step = time.monotonic()
        code, output = cli([str(console), "emit", "quit", "null"], probe_dir, env, CLI_TIMEOUT)
        if code != 0 or "quit" not in output:
            raise Failure(1, f"manifoldx emit quit exited {code}", output)
        try:
            status["app_exit"] = process.wait(timeout=QUIT_TIMEOUT)
        except subprocess.TimeoutExpired:
            raise Failure(
                1, f"the window did not close within {QUIT_TIMEOUT:g} s of quit"
            ) from None
        status["steps"].append({"name": "quit", "seconds": round(time.monotonic() - step, 2)})
        if status["app_exit"] != 0:
            raise Failure(1, f"the app exited {status['app_exit']} after the quit event")

        app_log_path = probe_dir / ".manifoldx" / "log.txt"
        if not app_log_path.is_file():
            raise Failure(1, "the app wrote no engine log under .manifoldx")
        app_log = app_log_path.read_text(encoding="utf-8", errors="replace")
        for needle in ("probe ready", "probe phase: background green", "probe quit"):
            if needle not in app_log:
                raise Failure(1, f"the app log is missing {needle!r}")

        if not report_path.is_file():
            raise Failure(1, "the native run wrote no desktop report")
        report = json.loads(report_path.read_text())
        for name in ("presented", "scheduler_frames"):
            if not isinstance(report.get(name), int) or report[name] <= 0:
                raise Failure(1, f"the desktop report has no {name}: {report.get(name)!r}")
        if report.get("bridge_calls") != 0:
            raise Failure(
                1, f"the frame crossed the Python graphics bridge: {report['bridge_calls']}"
            )
        adapter = report.get("adapter")
        if isinstance(adapter, str):
            try:
                adapter = json.loads(adapter)
            except json.JSONDecodeError:
                pass
        if not adapter:
            raise Failure(2, "the native run reported no GPU adapter")
        surface = report.get("initial_px")
        captured = [before.shape[1], before.shape[0]]
        if list(surface or []) != captured:
            raise Failure(
                1, f"the looked surface {captured} is not the window the app reported {surface}"
            )
        status["desktop_report"] = {
            "presented": report["presented"],
            "scheduler_frames": report["scheduler_frames"],
            "bridge_calls": report["bridge_calls"],
            "initial_px": surface,
            "scale": report.get("scale"),
            "present_mode": report.get("present_mode"),
            "format": report.get("format"),
            "adapter": adapter,
        }
        status["status"] = "passed"
        status["exit_code"] = 0
        status["reason"] = "the window presented a changing, nonuniform frame and quit"
        status["seconds"] = round(time.monotonic() - started, 2)
    except Failure as error:
        status["status"] = "unsupported-host" if error.code == 2 else "wrong-test"
        status["exit_code"] = error.code
        status["reason"] = error.reason
        if error.detail:
            status["detail"] = error.detail[-4000:]
        marker = unsupported_marker(run_log)
        if marker and error.code == 1:
            status["status"] = "unsupported-host"
            status["exit_code"] = 2
            status["reason"] = f"the host has no usable desktop: {marker}"
    except BaseException:
        status["status"] = "wrong-test"
        status["exit_code"] = 1
        status["reason"] = "the probe raised an unexpected exception"
        status["detail"] = traceback.format_exc()
    finally:
        if process is not None:
            stop_child(process)
            if "app_exit" not in status:
                status["app_exit"] = process.poll()
        if stream is not None:
            stream.thread.join(timeout=2)
        status["seconds"] = round(time.monotonic() - started, 2)
        write_status(probe_dir, status)
    return status["exit_code"]


def resolve_python(argument):
    """Find the interpreter the argument names, keeping a free-threaded request apart.

    `uv python find 3.14` may answer a 3.14t build when both are installed, so
    the interpreter running this file is tried first and the resolved tags must
    match the requested variant.
    """
    path = Path(argument)
    if path.is_file():
        return str(path.resolve())
    found = shutil.which(argument)
    if found:
        return str(Path(found).resolve())
    wanted_free_threaded = argument.strip().lower().endswith("t")
    candidates = [sys.executable]
    done = subprocess.run(
        ["uv", "python", "find", argument], capture_output=True, text=True, timeout=60
    )
    if done.returncode == 0 and done.stdout.strip():
        candidates.append(done.stdout.strip())
    for candidate in candidates:
        try:
            _, abi = interpreter_tags(candidate)
        except Failure:
            continue
        if abi.endswith("t") == wanted_free_threaded:
            return candidate
    raise Failure(3, f"cannot find a {argument!r} interpreter for this wheel")


def interpreter_tags(python):
    code = (
        "import sys, sysconfig; "
        "p = f'cp{sys.version_info.major}{sys.version_info.minor}'; "
        "sys.stdout.write(p + ' ' + p + ('t' if sysconfig.get_config_var('Py_GIL_DISABLED') else ''))"
    )
    done = subprocess.run([python, "-I", "-c", code], capture_output=True, text=True, timeout=60)
    if done.returncode != 0:
        raise Failure(3, f"cannot read the interpreter tags: {done.stderr.strip()}")
    return done.stdout.split()


def select_wheel(dist, pyver, abi):
    candidates = []
    for path in sorted(Path(dist).resolve().glob("manifold_gfx-*.whl")):
        _, py_tags, abi_tags, _ = path.stem.rsplit("-", 3)
        if pyver in py_tags.split(".") and abi in abi_tags.split("."):
            candidates.append(path)
    if len(candidates) != 1:
        raise Failure(3, f"expected one wheel for {pyver}/{abi} in {dist}, found {len(candidates)}")
    return candidates[0]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def venv_python(venv):
    for relative in ("Scripts/python.exe", "bin/python"):
        path = Path(venv) / relative
        if path.is_file():
            return path
    raise Failure(3, f"the disposable venv has no interpreter: {venv}")


def venv_console(venv):
    for relative in ("Scripts/manifoldx.exe", "Scripts/manifoldx", "bin/manifoldx"):
        path = Path(venv) / relative
        if path.is_file():
            return path
    raise Failure(3, f"the disposable venv has no manifoldx console script: {venv}")


def environment_text(python, pyver, abi):
    lines = [
        f"platform: {platform.platform()}",
        f"machine: {platform.machine()}",
        f"python: {python}",
        f"tags: {pyver}/{abi}",
        f"display: DISPLAY={os.environ.get('DISPLAY')!r} "
        f"WAYLAND_DISPLAY={os.environ.get('WAYLAND_DISPLAY')!r} "
        f"SESSIONNAME={os.environ.get('SESSIONNAME')!r}",
        f"process: {os.getpid()}",
    ]
    return "\n".join(lines) + "\n"


def copy_evidence(probe_dir, evidence):
    evidence.mkdir(parents=True, exist_ok=True)
    names = (
        "probe_app.py",
        "setup.venv.log",
        "setup.install.log",
        "run.log",
        "look-before.png",
        "look-after.png",
        "desktop-report.json",
        "status.json",
        "probe.log",
        "environment.txt",
        "wheel.txt",
    )
    copied = []
    for name in names:
        source = Path(probe_dir) / name
        if source.is_file():
            shutil.copy2(source, evidence / name)
            copied.append(name)
    for name, target in (("log.txt", "app-log.txt"), ("server.json", "server.json")):
        source = Path(probe_dir) / ".manifoldx" / name
        if source.is_file():
            shutil.copy2(source, evidence / target)
            copied.append(target)
    return copied


def outer(python_argument, dist):
    started = time.monotonic()
    scratch = Path(tempfile.mkdtemp(prefix="manifoldx-desktop-wheel."))
    probe_dir = scratch / "probe"
    venv = scratch / "venv"
    probe_dir.mkdir()
    evidence = Path(
        os.environ.get(
            "WHEEL_DESKTOP_EVIDENCE",
            str(Path("wheel-evidence") / f"desktop-{platform.system().lower()}"),
        )
    ).resolve()
    evidence.mkdir(parents=True, exist_ok=True)
    setup_log = evidence / "setup.log"
    status = {"status": "setup", "exit_code": 3, "reason": "setup did not finish"}
    try:
        python = resolve_python(python_argument)
        pyver, abi = interpreter_tags(python)
        wheel = select_wheel(dist, pyver, abi)
        digest = sha256(wheel)
        (probe_dir / "environment.txt").write_text(environment_text(python, pyver, abi))
        (probe_dir / "wheel.txt").write_text(
            f"path: {wheel}\nsha256: {digest}\ntags: {pyver}/{abi}\ninterpreter: {python}\n"
        )
        print(f"wheel: {wheel}")
        print(f"sha256: {digest}")
        print(f"interpreter: {python} ({pyver}/{abi})")

        done = subprocess.run(
            ["uv", "venv", "--python", python, str(venv)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        (probe_dir / "setup.venv.log").write_text(done.stdout + done.stderr)
        if done.returncode != 0:
            raise Failure(3, "uv venv failed", done.stdout + done.stderr)
        venvpy = venv_python(venv)
        done = subprocess.run(
            ["uv", "pip", "install", "--python", str(venvpy), str(wheel)],
            capture_output=True,
            text=True,
            timeout=300,
        )
        (probe_dir / "setup.install.log").write_text(done.stdout + done.stderr)
        if done.returncode != 0:
            raise Failure(3, "uv pip install failed", done.stdout + done.stderr)
        console = venv_console(venv)

        command = [
            str(venvpy),
            "-I",
            str(Path(__file__).resolve()),
            "--probe",
            str(probe_dir),
            "--console",
            str(console),
            "--wheel",
            str(wheel),
        ]
        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=os.name != "nt",
            creationflags=creationflags,
        )
        try:
            output, _ = process.communicate(timeout=PROBE_TIMEOUT)
        except subprocess.TimeoutExpired:
            kill_tree(process)
            output, _ = process.communicate()
            (probe_dir / "probe.log").write_text(output)
            raise Failure(1, f"the probe exceeded {PROBE_TIMEOUT:g} s") from None
        (probe_dir / "probe.log").write_text(output)
        sys.stdout.write(output)
        if (probe_dir / "status.json").is_file():
            status = json.loads((probe_dir / "status.json").read_text())
            if status.get("exit_code") != process.returncode:
                raise Failure(
                    1,
                    f"the probe exited {process.returncode} but reported {status.get('exit_code')}",
                )
        else:
            raise Failure(1, f"the probe exited {process.returncode} without a status")
    except Failure as error:
        status = {
            "status": "setup" if error.code == 3 else "wrong-test",
            "exit_code": error.code,
            "reason": error.reason,
        }
        setup_log.write_text(error.detail or "")
    except subprocess.TimeoutExpired as error:
        status = {
            "status": "setup",
            "exit_code": 3,
            "reason": f"a setup command exceeded its bound: {error.cmd}",
        }
    except BaseException:
        status = {
            "status": "setup",
            "exit_code": 3,
            "reason": "the outer probe raised an unexpected exception",
        }
        setup_log.write_text(traceback.format_exc())
    finally:
        status["seconds"] = round(time.monotonic() - started, 2)
        (probe_dir / "status.json").write_text(json.dumps(status, indent=2) + "\n")
        try:
            copied = copy_evidence(probe_dir, evidence)
        except OSError as error:
            copied = []
            status["status"] = "wrong-test"
            status["exit_code"] = 1
            status["reason"] = f"could not retain evidence: {error}"
            print(f"FAIL: could not retain evidence: {error}", file=sys.stderr)
        shutil.rmtree(scratch, ignore_errors=True)

    print(f"evidence: {evidence} ({len(copied)} files)")
    print(
        f"{status['status']}: {status.get('reason', '')} "
        f"[exit {status.get('exit_code', 1)}, {status.get('seconds', 0):g} s]"
    )
    return int(status.get("exit_code", 1))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("python", nargs="?", help="the CPython version or path the wheel targets")
    parser.add_argument("dist", nargs="?", help="the directory holding the exact wheel")
    parser.add_argument("--probe", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--console", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--wheel", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.probe:
        return probe(args.probe, args.console, args.wheel)
    if not args.python or not args.dist:
        parser.error("give the python version or path and the wheel directory")
    return outer(args.python, args.dist)


if __name__ == "__main__":
    sys.exit(main())
