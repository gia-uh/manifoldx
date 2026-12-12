"""Shared harness for the native quadtree cut differential and its benchmark.

The cut is the set of nodes a camera draws, decided by two rules with
hysteresis (see `manifoldx_core::streaming::cut`). Here we build synthetic
configurable heightfields, turn them into the per-level existence keys and
per-level errors both selectors consume, and provide a reproducible
drive-map-drive camera sample. Two selectors are compared:

- `PythonCut` wraps the existing `QuadStreamer._select` on the bare object,
  with a stub engine so no wgpu device is needed. It is the oracle.
- `RustCut` wraps `manifoldx._core_native._CutSelector`, the native operation.

Nothing here builds, uploads, draws or measures a player's frame. This is
offline selection work only.
"""

from __future__ import annotations

import math
import os
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from manifoldx.streaming import QuadStreamer

#: Quads across a node, as the Contravia terrain payload uses.
N = 16


@dataclass(frozen=True)
class Frame:
    """One camera of the sample."""

    x: float
    z: float
    height: float
    fov: float
    far: float
    viewport: float
    tau: float
    merge: float


class KeyTree:
    """A quadtree given as its existing node keys per level, plus one error per level."""

    def __init__(self, levels: int, cell: float, origin: tuple[int, int],
                 exists: list[set[tuple[int, int]]], error: list[float]):
        self.levels = int(levels)
        self.cell = float(cell)
        self.origin = (int(origin[0]), int(origin[1]))
        self.sets = [set(level) for level in exists]
        self.errors = [float(value) for value in error]
        self.route: list[tuple[float, float]] | None = None
        self._counts: list[dict[tuple[int, int], int]] | None = None
        if len(self.sets) != self.levels + 1 or len(self.errors) != self.levels + 1:
            raise ValueError("a tree needs levels + 1 existence sets and errors")

    def terminal_counts(self) -> list[dict[tuple[int, int], int]]:
        """Count terminal nodes under each existing node, including coarse leaves."""
        if self._counts is None:
            counts: list[dict[tuple[int, int], int]] = [{} for _ in self.sets]
            for level, nodes in enumerate(self.sets):
                parents = {(a >> 1, b >> 1) for a, b in self.sets[level - 1]} if level else set()
                for a, b in nodes:
                    if (a, b) in parents:
                        continue
                    for up in range(level, self.levels + 1):
                        node = (a >> (up - level), b >> (up - level))
                        counts[up][node] = counts[up].get(node, 0) + 1
            self._counts = counts
        return self._counts

    @property
    def side(self) -> float:
        return self.cell * (1 << self.levels)

    def exists(self, level: int, a: int, b: int) -> bool:
        return (a, b) in self.sets[level]

    def error(self, level: int) -> float:
        return self.errors[level]

    def node_box(self, level: int, a: int, b: int) -> tuple[float, float, float]:
        span = 1 << level
        x0 = (self.origin[0] + a * span) * self.cell
        z0 = (self.origin[1] + b * span) * self.cell
        return x0, z0, span * self.cell

    def flat_keys(self) -> tuple[np.ndarray, list[int]]:
        """All keys as one `uint64` array and the offsets of each level in it."""
        offsets = [0]
        pieces = []
        for level in range(self.levels + 1):
            pairs = sorted(self.sets[level])
            keys = np.array([(a << 32) | b for a, b in pairs], dtype=np.uint64)
            pieces.append(keys)
            offsets.append(offsets[-1] + len(keys))
        return (np.concatenate(pieces) if pieces else np.zeros(0, np.uint64), offsets)

    def level_at(self, x: float, z: float, cell: float = 200.0) -> tuple[int, int]:
        """The level-0 cell under a world point."""
        span = 1 << self.levels
        i = int(math.floor(x / cell)) - self.origin[0]
        j = int(math.floor(z / cell)) - self.origin[1]
        return max(0, min(span - 1, i)), max(0, min(span - 1, j))


def synthetic_heightfield(levels: int = 8, cell: float = 200.0, samples: int = 2,
                          seed: int = 0, amplitude: float = 350.0,
                          offset: float = 120.0, sea: float = 0.0,
                          origin: tuple[int, int] = (0, 0)) -> tuple[np.ndarray, float]:
    """A deterministic island heightfield over the tree, at `samples` per level-0 cell.

    The heights are arbitrary `float64`: `offset` and `amplitude` set the range,
    nothing clamps a sample. The shape is a radial island under a sum of seeded
    octaves, so a camera can drive on land and the map can zoom out.
    """
    nodes = 1 << levels
    count = nodes * samples + 1
    u, v = np.meshgrid(np.linspace(0.0, 1.0, count), np.linspace(0.0, 1.0, count))
    rng = np.random.default_rng(seed)
    noise = np.zeros_like(u)
    weight, total = 1.0, 0.0
    for _ in range(5):
        fu, fv = rng.uniform(1.0, 3.0), rng.uniform(1.0, 3.0)
        pu, pv = rng.uniform(0.0, 2 * np.pi, 2)
        noise += weight * np.sin(2 * np.pi * fu * u + pu) * np.cos(2 * np.pi * fv * v + pv)
        total += weight
        weight *= 0.55
    noise /= max(total, 1e-9)
    radius = np.hypot(u - 0.5, v - 0.5) * 2.0
    land = np.clip(1.25 - 1.15 * radius, 0.0, 1.0)
    heights = offset + amplitude * (land * (0.55 + 0.45 * noise) - (1.0 - land) * 1.2)
    spacing = cell / samples
    return heights, spacing


def heightfield_tree(heights: np.ndarray, spacing: float, levels: int, cell: float,
                     sea: float, origin: tuple[int, int] = (0, 0)) -> KeyTree:
    """The existence keys and level errors of a heightfield.

    A node exists when any sample in its square is above `sea`; the error per
    level is the Contravia formula, so a parent's error is at least its child's
    and the cut has a fixed point.
    """
    samples = int(round(cell / spacing))
    land = heights[:-1, :-1] > sea
    exists: list[set[tuple[int, int]]] = []
    for level in range(levels + 1):
        side = 1 << (levels - level)
        block = (1 << level) * samples
        grid = land.reshape(side, block, side, block)
        above = grid.any(axis=(1, 3))
        a, b = np.nonzero(above)
        exists.append({(int(i), int(j)) for i, j in zip(a, b)})
    error = []
    for level in range(levels + 1):
        sample = cell * (1 << level) / N
        lost = 0.5 * max(0.0, sample - spacing)
        error.append(max(1.0, sample / 8.0, lost))
    return KeyTree(levels, cell, origin, exists, error)


def synthetic_terrain(**kwargs) -> KeyTree:
    """A synthetic island tree from the same knobs as `synthetic_heightfield`."""
    levels = kwargs.get("levels", 8)
    cell = kwargs.get("cell", 200.0)
    samples = kwargs.get("samples", 2)
    origin = kwargs.get("origin", (0, 0))
    heights, spacing = synthetic_heightfield(levels=levels, cell=cell, samples=samples,
                                             seed=kwargs.get("seed", 0),
                                             amplitude=kwargs.get("amplitude", 350.0),
                                             offset=kwargs.get("offset", 120.0),
                                             sea=kwargs.get("sea", 0.0), origin=origin)
    return heightfield_tree(heights, spacing, levels, cell, kwargs.get("sea", 0.0), origin)


def sparse_route_tree(levels: int = 13, cell: float = 200.0, seed: int = 0,
                      steps: int = 900, origin: tuple[int, int] = (-100, -100)) -> KeyTree:
    """A deep, sparse tree: the ancestors of a wandering path of level-0 cells.

    This is the shape a coastline or a road corridor gives a real pack: most of
    the tree is absent, but the supported depth is the full one.
    """
    span = 1 << levels
    rng = np.random.default_rng(seed)
    i, j = span // 2, span // 2
    heading = rng.uniform(0.0, 2 * np.pi)
    cells = set()
    route = []
    for _ in range(steps):
        if (i, j) not in cells:
            cells.add((i, j))
            route.append(((i + 0.5 + origin[0]) * cell, (j + 0.5 + origin[1]) * cell))
        heading += rng.normal(0.0, 0.15)
        i = max(0, min(span - 1, i + int(round(math.cos(heading)))))
        j = max(0, min(span - 1, j + int(round(math.sin(heading)))))
    exists: list[set[tuple[int, int]]] = []
    for level in range(levels + 1):
        exists.append({(i >> level, j >> level) for i, j in cells})
    sample = cell * (1 << levels) / N
    error = [max(1.0, cell * (1 << level) / N / 8.0,
                 0.5 * max(0.0, cell * (1 << level) / N - sample))
             for level in range(levels + 1)]
    tree = KeyTree(levels, cell, origin, exists, error)
    tree.route = route
    return tree


def drive_map_drive(tree: KeyTree, drive: int = 80, climb: int = 40, hold: int = 12,
                    tau: float = 1.5, merge: float = 1.5, viewport: float = 600.0,
                    fov: float = 60.0) -> list[Frame]:
    """The reproducible sample: drive, lift to the map, come back down, drive back.

    The route follows the tree's own route when it has one (a sparse corridor),
    otherwise a line across the land's bounding box with a slow lateral weave,
    so the camera is not on a straight line. The map opens over the car at
    `1.6 * side` metres, where the whole tree is a few nodes; the descent lands
    at the far end of the drive and the car drives back over its own path. Every
    number is fixed, so the sample is the same on every machine.
    """
    far_drive = 15_000.0
    far_map = 4.0 * tree.side
    map_height = 1.6 * tree.side

    if tree.route:
        source = tree.route
    else:
        centre = _land_centre(tree)
        source = []
        for k in range(drive):
            t = k / max(1, drive - 1)
            x = centre[0] + (t - 0.5) * 0.5 * tree.side
            z = centre[1] + 0.06 * tree.side * math.sin(2 * math.pi * t)
            source.append((x, z))
    if len(source) > drive:
        source = [source[round(k * (len(source) - 1) / max(1, drive - 1))] for k in range(drive)]
    far_x, far_z = source[-1]

    def at(t: float) -> tuple[float, float]:
        index = min(len(source) - 1, max(0, int(round(t * (len(source) - 1)))))
        return source[index]

    frames: list[Frame] = []
    for k in range(drive):
        x, z = at(k / max(1, drive - 1))
        frames.append(Frame(x, z, 2.0, fov, far_drive, viewport, tau, merge))
    for k in range(1, climb + 1):
        t = _smooth(k / climb)
        frames.append(Frame(far_x, far_z, 2.0 + (map_height - 2.0) * t, fov,
                            far_drive + (far_map - far_drive) * t, viewport, tau, merge))
    for _ in range(hold):
        frames.append(Frame(far_x, far_z, map_height, fov, far_map, viewport, tau, merge))
    for k in range(1, climb + 1):
        t = _smooth(k / climb)
        frames.append(Frame(far_x, far_z, map_height - (map_height - 2.0) * t, fov,
                            far_map + (far_drive - far_map) * t, viewport, tau, merge))
    for k in range(drive):
        x, z = at(1.0 - k / max(1, drive - 1))
        frames.append(Frame(x, z, 2.0, fov, far_drive, viewport, tau, merge))
    return frames


def _smooth(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _land_centre(tree: KeyTree) -> tuple[float, float]:
    """The mean world position of the existing level-0 cells, or the tree centre."""
    cells = tree.sets[0]
    if not cells:
        return tree.side / 2.0, tree.side / 2.0
    a = np.fromiter((c[0] for c in cells), dtype=np.float64, count=len(cells))
    b = np.fromiter((c[1] for c in cells), dtype=np.float64, count=len(cells))
    return (float(a.mean()) + 0.5 + tree.origin[0]) * tree.cell, \
        (float(b.mean()) + 0.5 + tree.origin[1]) * tree.cell


class _Camera:
    fov = 60.0
    far = 1_000_000.0


class _Engine:
    h = 600.0

    def __init__(self):
        self.camera = _Camera()


class PythonCut:
    """The existing Python selector on a bare `QuadStreamer`, as the oracle."""

    def __init__(self, tree: KeyTree, move: float, refine_ms: float | None = None):
        self.tree = tree
        streamer = object.__new__(QuadStreamer)
        streamer.engine = _Engine()
        streamer.levels = tree.levels
        streamer.cell = tree.cell
        streamer.origin = tree.origin
        streamer.exists = tree.exists
        streamer.error = tree.error
        streamer.tau = 1.5
        streamer.merge = 1.5
        streamer.refine_ms = refine_ms  # None is the unbudgeted fixed point
        streamer.move = float(move)
        streamer._pass_at = None
        streamer._sel = None
        streamer._sel_at = None
        streamer._shown_for = None
        streamer._shown_landed = -1
        streamer._to_upload = []
        streamer._waiting = False
        streamer._selected = set()
        streamer._kids = {}
        streamer._cut = None
        streamer._queue = []
        streamer._pass_quiet = True
        streamer._pass_started = False
        streamer._quiet = False
        streamer._still = None
        streamer._order = None
        streamer._order_boxes = None
        streamer._cut_changed = False
        self.streamer = streamer

    def select(self, frame: Frame) -> set[tuple[int, int, int]]:
        self.select_raw(frame)
        return set(self.streamer._cut)

    def select_raw(self, frame: Frame) -> None:
        """Select without materializing the cut as a set, for timing."""
        streamer = self.streamer
        streamer.engine.camera.fov = frame.fov
        streamer.engine.camera.far = frame.far
        streamer.engine.h = frame.viewport
        streamer.tau = frame.tau
        streamer.merge = frame.merge
        streamer._select(frame.x, frame.z, frame.height)


def native_module():
    """The built extension, or a local spike build of the same binding, or None.

    In a built wheel this is `manifoldx._core_native._CutSelector`. For a
    checkout without the wheel (the renderer is expensive to build), set
    `MANIFOLDX_CUT_SO` to a cdylib that compiles
    `crates/manifoldx-python/src/cut.rs` without the renderer; the binding
    source is identical, only the module name differs.
    """
    try:
        from manifoldx import _core_native
    except ImportError:
        _core_native = None
    if _core_native is not None and hasattr(_core_native, "_CutSelector"):
        return _core_native
    configured = os.environ.get("MANIFOLDX_CUT_SO")
    if not configured:
        return None
    path = Path(configured)
    if not path.exists():
        return None
    import importlib.util

    spec = importlib.util.spec_from_file_location("_cut_spike", path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module if hasattr(module, "_CutSelector") else None


class RustCut:
    """The native selector, the candidate being compared."""

    def __init__(self, tree: KeyTree, move: float, budget_ms: float | None = None):
        module = native_module()
        if module is None:
            raise RuntimeError("manifoldx._core_native has no _CutSelector; build the wheel first")
        keys, offsets = tree.flat_keys()
        self.tree = tree
        self.budget_ms = budget_ms
        self.native = module._CutSelector(
            tree.levels, tree.cell, tree.origin[0], tree.origin[1], keys, offsets,
            tree.errors, float(move),
        )

    def select(self, frame: Frame) -> set[tuple[int, int, int]]:
        packed = self.native.select(frame.x, frame.z, frame.height, frame.fov, frame.far,
                                    frame.viewport, frame.tau, frame.merge,
                                    budget_ms=self.budget_ms)
        return {(int(level), int(a), int(b))
                for level, a, b in np.frombuffer(packed, np.uint32).reshape(-1, 3)}

    def select_raw(self, frame: Frame) -> None:
        """Select without materializing the nodes in Python, for timing."""
        self.native.select(frame.x, frame.z, frame.height, frame.fov, frame.far,
                           frame.viewport, frame.tau, frame.merge,
                           budget_ms=self.budget_ms)

    @property
    def last_checked(self) -> int:
        return int(self.native.last_checked)

    @property
    def pass_started(self) -> bool:
        return bool(self.native.pass_started)

    @property
    def budget_exhausted(self) -> bool:
        return bool(self.native.budget_exhausted)


def covers(cut: set[tuple[int, int, int]], tree: KeyTree) -> bool:
    """Check that the cut covers every terminal node once, without overlap."""
    counts = tree.terminal_counts()
    total = counts[-1].get((0, 0), 0)
    area = 0
    for level, a, b in cut:
        if not (0 <= level <= tree.levels):
            return False
        bound = 1 << (tree.levels - level)
        if not (0 <= a < bound and 0 <= b < bound):
            return False
        under = counts[level].get((a, b), 0)
        if under == 0 or not tree.exists(level, a, b):
            return False
        area += under
        for up in range(level + 1, tree.levels + 1):
            if (up, a >> (up - level), b >> (up - level)) in cut:
                return False
    return area == total


def compare(tree: KeyTree, frames: list[Frame], move: float | None = None) -> dict:
    """Run both selectors over the sample and report every disagreement."""
    move = tree.cell / 8.0 if move is None else move
    python = PythonCut(tree, move)
    rust = RustCut(tree, move)
    mismatches = []
    tiled = 0
    sizes = []
    for index, frame in enumerate(frames):
        expected = python.select(frame)
        got = rust.select(frame)
        sizes.append(len(got))
        if expected != got:
            missing = sorted(expected - got)[:6]
            extra = sorted(got - expected)[:6]
            mismatches.append({"frame": index, "expected": len(expected), "got": len(got),
                               "missing": missing, "extra": extra})
        tiled += int(covers(got, tree))
    return {
        "frames": len(frames),
        "mismatches": mismatches,
        "tiled_frames": tiled,
        "cuts": {"min": min(sizes) if sizes else 0, "max": max(sizes) if sizes else 0,
                 "mean": round(sum(sizes) / len(sizes), 2) if sizes else 0.0},
        "equal": not mismatches and tiled == len(frames),
    }


def time_pair(frames: list[Frame], python_make, rust_make, rounds: int = 5) -> dict:
    """Alternate the Python and native selectors over rounds and time every call.

    Both sides run the same cameras with `select_raw`, which does the selection
    and no test-side set or array conversion. The native selector also reports
    the nanoseconds its own refinement loop took, so the boundary's share is
    visible.
    """
    python_wall: list[int] = []
    rust_wall: list[int] = []
    rust_internal: list[int] = []
    for round_index in range(rounds):
        sides = [("python", python_make), ("rust", rust_make)]
        if round_index % 2:
            sides.reverse()
        for name, make in sides:
            selector = make()
            for frame in frames:
                started = time.perf_counter_ns()
                selector.select_raw(frame)
                elapsed = time.perf_counter_ns() - started
                if name == "python":
                    python_wall.append(elapsed)
                else:
                    rust_wall.append(elapsed)
                    rust_internal.append(int(selector.native.last_nanos))
    return {"python_wall": python_wall, "rust_wall": rust_wall,
            "rust_internal": rust_internal}


def stats(values: list[int]) -> dict:
    """p50, p95, p99 and max in milliseconds."""
    if not values:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0, "mean": 0.0}
    ordered = sorted(values)
    pick = lambda q: ordered[min(len(ordered) - 1, int(q * len(ordered)))]  # noqa: E731
    to_ms = 1e6
    return {
        "p50": round(ordered[len(ordered) // 2] / to_ms, 4),
        "p95": round(pick(0.95) / to_ms, 4),
        "p99": round(pick(0.99) / to_ms, 4),
        "max": round(ordered[-1] / to_ms, 4),
        "mean": round(sum(ordered) / len(ordered) / to_ms, 4),
    }


def machine() -> dict:
    """What the timing ran on, so a reader can judge the numbers."""
    load = os.getloadavg() if hasattr(os, "getloadavg") else (0.0, 0.0, 0.0)
    return {
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "free_threaded": bool(sysconfig_free_threaded()),
        "machine": platform.machine(),
        "cpus": os.cpu_count(),
        "load_1m": round(float(load[0]), 2),
        "platform": platform.platform(),
    }


def sysconfig_free_threaded() -> bool:
    try:
        import sysconfig

        return bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
    except Exception:
        return False
