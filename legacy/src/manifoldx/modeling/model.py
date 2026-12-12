"""Authoring values built from triangle meshes.

``Model`` is the public entry point for scene geometry: every builder and
operation returns another immutable model, and ``mesh()`` materialises one
independent triangle mesh for the renderer. The operations here are the ones
the sculpture-garden contract exercises; each one is a general shape operation,
not a fixture for that example.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from manifoldx.modeling.mesh import Mesh
from manifoldx.modeling.primitives import sweep_profile


_EPS = 1e-9


def _signed_volume(mesh: Mesh) -> float:
    p = np.asarray(mesh.positions, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.intp)
    return float(np.einsum("ij,ij->i", p[f[:, 0]], np.cross(p[f[:, 1]], p[f[:, 2]])).sum() / 6.0)


def _weld(mesh: Mesh, tolerance: float = 1e-6) -> Mesh:
    """Merge vertices whose coordinates agree within ``tolerance`` and drop degenerate faces."""
    if not len(mesh.positions):
        return mesh
    keys = np.round(np.asarray(mesh.positions, dtype=np.float64) / tolerance).astype(np.int64)
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    positions = np.zeros((len(unique), 3), dtype=np.float64)
    counts = np.zeros(len(unique), dtype=np.int64)
    np.add.at(positions, inverse, np.asarray(mesh.positions, dtype=np.float64))
    np.add.at(counts, inverse, 1)
    positions /= counts[:, None]
    faces = inverse[np.asarray(mesh.faces, dtype=np.intp)]
    keep = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])
    return Mesh(positions=positions.astype(np.float32), faces=faces[keep].astype(np.uint32))


def _closed_positive(mesh: Mesh) -> Mesh:
    """Orient and weld a generated closed surface, rejecting empty output."""
    mesh = _weld(mesh).recompute_normals()
    if _signed_volume(mesh) < 0:
        mesh = Mesh(positions=mesh.positions, faces=mesh.faces[:, ::-1]).recompute_normals()
    if not len(mesh.faces):
        raise ValueError("the generated surface is empty")
    return mesh


def _concat(meshes: list[Mesh]) -> Mesh:
    """Concatenate meshes that all share the same optional attributes."""
    meshes = [m for m in meshes if len(m.faces)]
    if not meshes:
        return Mesh(positions=np.zeros((0, 3), np.float32), faces=np.zeros((0, 3), np.uint32))
    positions, faces, offset = [], [], 0
    for mesh in meshes:
        positions.append(np.asarray(mesh.positions, np.float32))
        faces.append(np.asarray(mesh.faces, np.uint32) + offset)
        offset += len(mesh.positions)
    return Mesh(positions=np.vstack(positions), faces=np.vstack(faces)).recompute_normals()


def _basis(direction: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A right-handed frame whose second axis follows ``direction``."""
    direction = np.asarray(direction, dtype=np.float64)
    direction /= np.linalg.norm(direction)
    helper = np.array([1.0, 0.0, 0.0]) if abs(direction[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    right = np.cross(helper, direction)
    right /= np.linalg.norm(right)
    forward = np.cross(right, direction)
    return right, direction, forward


def _capsule(a, b, radius: float, segments: int = 10, rings: int = 6) -> Mesh:
    """A closed capsule from ``a`` to ``b`` (round ends, straight sides)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    length = float(np.linalg.norm(b - a))
    if length <= _EPS:
        raise ValueError("a capsule needs two distinct endpoints")
    radius = float(radius)
    if radius <= 0:
        raise ValueError("a capsule radius must be positive")
    segments, rings = int(segments), int(rings)
    if segments < 3 or rings < 2:
        raise ValueError("capsule segments must be at least 3 and rings at least 2")

    # Rings along +y: the two poles, the curved caps and the two cylinder ends.
    levels: list[tuple[float, float]] = [(-length / 2 - radius, 0.0)]
    for angle in np.linspace(-np.pi / 2, 0.0, rings + 1)[1:-1]:
        levels.append((-length / 2 + radius * np.sin(angle), radius * np.cos(angle)))
    levels.append((-length / 2, radius))
    levels.append((length / 2, radius))
    for angle in np.linspace(0.0, np.pi / 2, rings + 1)[1:-1]:
        levels.append((length / 2 + radius * np.sin(angle), radius * np.cos(angle)))
    levels.append((length / 2 + radius, 0.0))

    positions: list[np.ndarray] = []
    ring_index: list[int | None] = []
    for y, r in levels:
        if r <= _EPS:
            ring_index.append(len(positions))
            positions.append(np.array([0.0, y, 0.0]))
        else:
            ring_index.append(len(positions))
            angle = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
            positions.extend(np.column_stack([r * np.cos(angle), np.full(segments, y), r * np.sin(angle)]))

    faces: list[list[int]] = []
    for i in range(len(levels) - 1):
        y0, r0 = levels[i]
        y1, r1 = levels[i + 1]
        start0, start1 = ring_index[i], ring_index[i + 1]
        if r0 <= _EPS:
            for s in range(segments):
                t = (s + 1) % segments
                faces.append([start0, start1 + t, start1 + s])
        elif r1 <= _EPS:
            for s in range(segments):
                t = (s + 1) % segments
                faces.append([start0 + s, start0 + t, start1])
        else:
            for s in range(segments):
                t = (s + 1) % segments
                faces.append([start0 + s, start0 + t, start1 + t])
                faces.append([start0 + s, start1 + t, start1 + s])

    local = Mesh(positions=np.asarray(positions, np.float32),
                 faces=np.asarray(faces, np.uint32))
    right, up, forward = _basis(b - a)
    local_positions = np.asarray(local.positions, dtype=np.float64)
    world = (local_positions[:, :1] * right + local_positions[:, 1:2] * up
             + local_positions[:, 2:3] * forward) + (a + b) / 2
    return _closed_positive(Mesh(positions=world.astype(np.float32), faces=local.faces))


def _grid_box(width: float, height: float, depth: float, resolution: float) -> Mesh:
    """A closed box whose faces are grids with edges no longer than ``resolution``."""
    size = np.array([width, height, depth], dtype=float)
    if np.any(size <= 0):
        raise ValueError("box dimensions must be positive")
    half = size / 2
    resolution = float(resolution)
    if resolution <= 0:
        raise ValueError("box resolution must be positive")

    vertices: list[np.ndarray] = []
    faces: list[list[int]] = []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        nu = max(1, int(np.ceil(size[u] / resolution)))
        nv = max(1, int(np.ceil(size[v] / resolution)))
        su = np.linspace(-half[u], half[u], nu + 1)
        sv = np.linspace(-half[v], half[v], nv + 1)
        for sign in (-1.0, 1.0):
            base = len(vertices)
            for i in range(nu + 1):
                for j in range(nv + 1):
                    point = np.zeros(3)
                    point[axis] = sign * half[axis]
                    point[u] = su[i]
                    point[v] = sv[j]
                    vertices.append(point)
            for i in range(nu):
                for j in range(nv):
                    a = base + i * (nv + 1) + j
                    b = a + (nv + 1)
                    c = b + 1
                    d = a + 1
                    if sign > 0:
                        faces.extend([[a, b, c], [a, c, d]])
                    else:
                        faces.extend([[a, c, b], [a, d, c]])
    return _closed_positive(Mesh(positions=np.asarray(vertices, np.float32),
                                 faces=np.asarray(faces, np.uint32)))


def _rounded_box(size, radius: float, resolution: float) -> Mesh:
    """A closed box with all edges and corners rounded by ``radius``."""
    size = np.asarray(size, dtype=float)
    radius = float(radius)
    if np.any(size <= 0):
        raise ValueError("box dimensions must be positive")
    if not 0 < radius < size.min() / 2:
        raise ValueError("bevel radius must be positive and smaller than half the smallest side")
    half = size / 2
    inner = half - radius
    resolution = float(resolution)
    if resolution <= 0:
        raise ValueError("bevel resolution must be positive")

    vertices: list[np.ndarray] = []
    faces: list[list[int]] = []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        nu = max(1, int(np.ceil(size[u] / resolution)))
        nv = max(1, int(np.ceil(size[v] / resolution)))
        su = np.linspace(-half[u], half[u], nu + 1)
        sv = np.linspace(-half[v], half[v], nv + 1)
        for sign in (-1.0, 1.0):
            base = len(vertices)
            for i in range(nu + 1):
                for j in range(nv + 1):
                    point = np.zeros(3)
                    point[axis] = sign * half[axis]
                    point[u] = su[i]
                    point[v] = sv[j]
                    clamped = np.clip(point, -inner, inner)
                    offset = point - clamped
                    distance = np.linalg.norm(offset)
                    point = clamped + radius * offset / distance
                    vertices.append(point)
            for i in range(nu):
                for j in range(nv):
                    a = base + i * (nv + 1) + j
                    b = a + (nv + 1)
                    c = b + 1
                    d = a + 1
                    if sign > 0:
                        faces.extend([[a, b, c], [a, c, d]])
                    else:
                        faces.extend([[a, c, b], [a, d, c]])
    return _closed_positive(Mesh(positions=np.asarray(vertices, np.float32),
                                 faces=np.asarray(faces, np.uint32)))


def _axis_point(radius: float, height: float, axis: str) -> np.ndarray:
    """A profile point in the plane the revolve axis belongs to."""
    if axis == "y":
        return np.array([radius, height, 0.0])
    if axis == "x":
        return np.array([height, radius, 0.0])
    if axis == "z":
        return np.array([radius, 0.0, height])
    raise ValueError("axis must be 'x', 'y' or 'z'")


def _revolve_ring(radius: float, height: float, axis: str, segments: int) -> np.ndarray:
    angle = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    if axis == "y":
        return np.column_stack([radius * np.cos(angle), np.full(segments, height),
                                radius * np.sin(angle)])
    if axis == "x":
        return np.column_stack([np.full(segments, height), radius * np.cos(angle),
                                radius * np.sin(angle)])
    if axis == "z":
        return np.column_stack([radius * np.cos(angle), radius * np.sin(angle),
                                np.full(segments, height)])
    raise ValueError("axis must be 'x', 'y' or 'z'")


@dataclass(frozen=True)
class Profile:
    """A simple polyline of ``(radius, height)`` pairs, revolved or swept into a model."""

    points: tuple[tuple[float, float], ...]

    def __post_init__(self):
        points = tuple((float(r), float(h)) for r, h in self.points)
        if len(points) < 2:
            raise ValueError("a profile needs at least two points")
        if not np.isfinite(np.asarray(points)).all():
            raise ValueError("a profile needs finite points")
        object.__setattr__(self, "points", points)

    def revolve(self, axis: str = "y", segments: int = 64, max_step: float = 0.05) -> "Model":
        """Revolve the profile around ``axis``.

        Points with radius zero become single axis vertices, so a closed profile
        naturally produces a hollow vessel with a lip, wall and floor.
        """
        if axis not in ("x", "y", "z"):
            raise ValueError("axis must be 'x', 'y' or 'z'")
        segments = int(segments)
        if segments < 3:
            raise ValueError("revolve segments must be at least 3")
        if max_step <= 0:
            raise ValueError("revolve max_step must be positive")

        points = list(self.points)
        if any(radius < 0 for radius, _ in points):
            raise ValueError("revolved profile radii cannot be negative")
        if np.allclose(points[0], points[-1]):
            points.pop()

        # Densify every edge, including the implicit closing edge of the silhouette.
        # The closing axis of an open silhouette contributes no surface.
        dense: list[tuple[float, float]] = []
        count = len(points)
        for i in range(count):
            first = np.asarray(points[i], dtype=float)
            second = np.asarray(points[(i + 1) % count], dtype=float)
            if first[0] <= 1e-7 and second[0] <= 1e-7:
                dense.append(tuple(first))
                continue
            span = float(np.linalg.norm(second - first))
            steps = max(1, int(np.ceil(span / max_step)))
            for step in range(steps):
                dense.append(tuple(first + (second - first) * (step / steps)))
        if np.allclose(dense[0], dense[-1]):
            dense.pop()
        dense = [point for i, point in enumerate(dense) if i == 0 or point != dense[i - 1]]

        vertices: list[np.ndarray] = []
        rings: list[int | None] = []
        for radius, height in dense:
            if radius <= 1e-7:
                rings.append(len(vertices))
                vertices.append(_axis_point(0.0, height, axis))
            else:
                rings.append(len(vertices))
                vertices.extend(_revolve_ring(radius, height, axis, segments))

        faces: list[list[int]] = []
        count = len(dense)
        for i in range(count):
            j = (i + 1) % count
            r0, _ = dense[i]
            r1, _ = dense[j]
            start0, start1 = rings[i], rings[j]
            on_axis0, on_axis1 = r0 <= 1e-7, r1 <= 1e-7
            if on_axis0 and on_axis1:
                continue
            if on_axis0:
                for s in range(segments):
                    t = (s + 1) % segments
                    faces.append([start0, start1 + t, start1 + s])
            elif on_axis1:
                for s in range(segments):
                    t = (s + 1) % segments
                    faces.append([start0 + s, start0 + t, start1])
            else:
                for s in range(segments):
                    t = (s + 1) % segments
                    faces.append([start0 + s, start0 + t, start1 + t])
                    faces.append([start0 + s, start1 + t, start1 + s])

        mesh = _closed_positive(Mesh(positions=np.asarray(vertices, np.float32),
                                     faces=np.asarray(faces, np.uint32)))
        return Model(mesh)

    def sweep(self, path: "Path", *, scale=(1.0, 1.0), axis=None, caps: bool = True) -> "Model":
        """Sweep this profile along ``path`` with the existing transport sweep."""
        if not isinstance(path, Path):
            raise TypeError("sweep expects a Path")
        mesh = sweep_profile(path.points, np.asarray(self.points, dtype=float),
                             scale=scale, axis=axis, caps=caps)
        return Model(mesh)


@dataclass(frozen=True)
class Path:
    """An open three-dimensional polyline used to sweep a profile."""

    points: np.ndarray

    def __post_init__(self):
        points = np.asarray(self.points, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
            raise ValueError("a path needs at least two three-dimensional points")
        if not np.isfinite(points).all():
            raise ValueError("a path needs finite points")
        object.__setattr__(self, "points", np.ascontiguousarray(points))

    @staticmethod
    def arch(span: float = 1.0, rise: float = 0.5, jamb: float = 1.0,
             segments: int = 32, spacing: float = 0.05) -> "Path":
        """A round arch: two vertical jambs joined by an elliptical head.

        The path starts at the foot of the left jamb, climbs ``jamb`` metres,
        crosses a half-ellipse of ``span`` by ``rise`` metres and descends the
        right jamb. Points are spaced no farther than ``spacing`` metres.
        """
        span, rise, jamb = float(span), float(rise), float(jamb)
        if span <= 0 or rise < 0 or jamb <= 0:
            raise ValueError("arch span and jamb must be positive, rise non-negative")
        segments = max(2, int(segments))
        spacing = float(spacing)
        if spacing <= 0:
            raise ValueError("arch spacing must be positive")

        points: list[np.ndarray] = []
        left = np.array([-span / 2, 0.0, 0.0])
        right = np.array([span / 2, 0.0, 0.0])

        steps = max(1, int(np.ceil(jamb / spacing)))
        for step in range(steps + 1):
            points.append(left + np.array([0.0, jamb * step / steps, 0.0]))
        arc_length = np.pi * max(span / 2, rise)
        arc_segments = max(segments, int(np.ceil(arc_length / spacing)))
        arc_segments += arc_segments % 2  # keep a station exactly at the apex
        for step in range(1, arc_segments + 1):
            angle = np.pi * step / arc_segments
            points.append(np.array([-span / 2 * np.cos(angle),
                                    jamb + rise * np.sin(angle), 0.0]))
        for step in range(steps - 1, -1, -1):
            points.append(right + np.array([0.0, jamb * step / steps, 0.0]))
        return Path(np.asarray(points, dtype=np.float32))


@dataclass(frozen=True)
class Model:
    """An immutable piece of scene geometry.

    ``mesh()`` returns an independent triangle mesh and ``to_geometry()`` the
    dictionary the ECS geometry registry stores. A procedural texture may colour
    the vertices or add texture coordinates as the geometry is materialised.
    """

    _mesh: Mesh
    _box: tuple[float, float, float] | None = None

    def __post_init__(self):
        if not isinstance(self._mesh, Mesh):
            raise TypeError("Model wraps a modeling.Mesh")

    def mesh(self) -> Mesh:
        """Materialise this model as an independent triangle mesh."""
        return self._mesh

    def to_geometry(self, texture=None) -> dict:
        """Bake the mesh to the renderer's geometry dictionary.

        A ``Texture`` passed here samples its colour at the local vertex
        positions or adds texture coordinates in the same physical units.
        """
        mesh = self._mesh
        if texture is not None:
            mesh = texture.apply(mesh)
        return mesh.to_geometry()

    def translate(self, offset) -> "Model":
        return Model(self._mesh.translate(offset), self._box)

    def scale(self, factor) -> "Model":
        factor = np.asarray(factor, dtype=np.float32)
        if factor.ndim == 0:
            factor = np.repeat(factor, 3)
        if factor.shape != (3,) or np.any(factor <= 0):
            raise ValueError("scale must be a positive scalar or three positive factors")
        positions = np.asarray(self._mesh.positions, np.float32) * factor
        box = None if self._box is None else tuple(float(v * s) for v, s in zip(self._box, factor))
        return Model(self._mesh.with_positions(positions), box)

    @classmethod
    def box(cls, width: float = 1.0, height: float = 1.0, depth: float = 1.0,
            resolution: float = 0.25) -> "Model":
        """A closed box, its faces subdivided for physical-scale colouring."""
        mesh = _grid_box(width, height, depth, resolution)
        return cls(mesh, (float(width), float(height), float(depth)))

    @classmethod
    def ellipsoid(cls, radii=(1.0, 1.0, 1.0), center=(0.0, 0.0, 0.0),
                  subdivisions: int = 2) -> "Model":
        """A closed ellipsoid from an icosphere scaled along each axis."""
        radii = np.asarray(radii, dtype=float)
        if radii.shape != (3,) or np.any(radii <= 0):
            raise ValueError("radii must be three positive numbers")
        mesh = Mesh.icosphere(subdivisions=int(subdivisions))
        positions = np.asarray(mesh.positions, dtype=np.float64) * radii + np.asarray(center, dtype=float)
        return cls(Mesh(positions=positions.astype(np.float32), faces=mesh.faces))

    @classmethod
    def profile(cls, points) -> Profile:
        """A simple ``(radius, height)`` profile, from the bottom up."""
        return Profile(tuple(tuple(point) for point in points))

    @classmethod
    def rectangle(cls, width: float = 1.0, depth: float = 1.0) -> Profile:
        """A rectangular section for sweeping along a path."""
        half_w, half_d = float(width) / 2, float(depth) / 2
        if half_w <= 0 or half_d <= 0:
            raise ValueError("rectangle width and depth must be positive")
        return Profile(((-half_w, -half_d), (half_w, -half_d),
                        (half_w, half_d), (-half_w, half_d)))

    def bevel(self, radius: float, resolution: float | None = None) -> "Model":
        """Round every edge and corner of this box by ``radius`` metres."""
        if self._box is None:
            raise TypeError("bevel currently needs a box model")
        if resolution is None:
            resolution = max(0.01, float(radius) / 3.0)
        mesh = _rounded_box(self._box, radius, resolution)
        center = (np.asarray(self._mesh.positions, float).min(0)
                  + np.asarray(self._mesh.positions, float).max(0)) / 2
        mesh = mesh.translate(center)
        return Model(mesh)

    @classmethod
    def lsystem(cls, axiom: str, rules: dict[str, str], iterations: int,
                step: float, angle: float, stem_radius: float,
                leaf: "Model", *, segment_ring: int = 8, segment_length: int = 6) -> "Model":
        """Grow a deterministic branching plant with a three-dimensional turtle.

        ``F`` advances a stem, ``L`` places the supplied leaf model, ``+`` and
        ``-`` turn in the branching plane, ``/`` rolls around the stem, and
        brackets push and restore the turtle state. ``angle`` is in degrees.
        """
        if not isinstance(axiom, str) or not axiom:
            raise ValueError("the axiom must be a non-empty string")
        if not isinstance(rules, dict) or any(not isinstance(k, str) or len(k) != 1
                                              or not isinstance(v, str) for k, v in rules.items()):
            raise ValueError("rules must map one-character symbols to strings")
        iterations = int(iterations)
        if iterations < 0:
            raise ValueError("iterations cannot be negative")
        step, stem_radius = float(step), float(stem_radius)
        if step <= 0 or stem_radius <= 0:
            raise ValueError("step and stem_radius must be positive")
        if not np.isfinite(angle):
            raise ValueError("angle must be finite")
        if not isinstance(leaf, Model):
            raise TypeError("leaf must be a Model")

        text = axiom
        for _ in range(iterations):
            text = "".join(rules.get(symbol, symbol) for symbol in text)
            if len(text) > 200_000:
                raise ValueError("the L-system expanded past 200000 symbols")

        angle = np.deg2rad(float(angle))
        position = np.zeros(3)
        heading = np.array([0.0, 1.0, 0.0])
        right = np.array([1.0, 0.0, 0.0])
        forward = np.cross(right, heading)
        stack: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        stems: list[Mesh] = []
        leaves: list[Mesh] = []
        leaf_turn = 1.0

        def rotate(vector, axis, radians):
            axis = axis / np.linalg.norm(axis)
            cosine, sine = np.cos(radians), np.sin(radians)
            return (vector * cosine + np.cross(axis, vector) * sine
                    + axis * (axis @ vector) * (1 - cosine))

        for symbol in text:
            if symbol == "F":
                target = position + heading * step
                stems.append(_capsule(position, target, stem_radius,
                                      segments=segment_ring, rings=segment_length))
                position = target
            elif symbol == "L":
                tilt = np.deg2rad(38.0) * leaf_turn
                direction = heading * np.cos(tilt) + right * np.sin(tilt)
                direction /= np.linalg.norm(direction)
                x_axis, y_axis, z_axis = _basis(direction)
                local = np.asarray(leaf.mesh().positions, dtype=np.float64)
                placed = (local[:, :1] * x_axis + local[:, 1:2] * y_axis
                          + local[:, 2:3] * z_axis) + position + direction * 0.03
                leaves.append(Mesh(positions=placed.astype(np.float32),
                                   faces=leaf.mesh().faces))
                leaf_turn = -leaf_turn
            elif symbol == "+":
                heading = rotate(heading, forward, angle)
                right = rotate(right, forward, angle)
            elif symbol == "-":
                heading = rotate(heading, forward, -angle)
                right = rotate(right, forward, -angle)
            elif symbol == "/":
                right = rotate(right, heading, angle)
                forward = rotate(forward, heading, angle)
            elif symbol == "[":
                stack.append((position.copy(), heading.copy(), right.copy(), forward.copy()))
            elif symbol == "]":
                if not stack:
                    raise ValueError("unbalanced ']' in the L-system")
                position, heading, right, forward = stack.pop()
            else:
                continue

        if stack:
            raise ValueError("unbalanced '[' in the L-system")
        if not stems:
            raise ValueError("the L-system produced no stems")
        return cls(_concat(stems + leaves))


__all__ = ["Model", "Path", "Profile"]
