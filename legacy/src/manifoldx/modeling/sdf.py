"""Composable signed distance fields and their extraction to meshes.

An ``SDF`` is a value with finite bounds: call it with an ``(N, 3)`` array to
get one signed distance per point (negative inside), combine it with unions or
reflections, and call ``surface(cell_size)`` to mesh its zero level with the
existing surface-nets extractor.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from manifoldx.modeling.mesh import Mesh
from manifoldx.modeling.model import Model
from manifoldx.modeling.skeleton import surface_nets


_EPS = 1e-12


class SDF(ABC):
    """A finite signed distance field over three-dimensional space."""

    @abstractmethod
    def evaluate(self, points: np.ndarray) -> np.ndarray:
        """Signed distance at each ``(N, 3)`` point, negative inside."""

    @abstractmethod
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """A conservative axis-aligned bounding box around the zero level."""

    def __call__(self, points) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("an SDF samples an (N, 3) array of points")
        return self.evaluate(points)

    def union(self, other: "SDF") -> "SDF":
        if not isinstance(other, SDF):
            raise TypeError("union expects another SDF")
        return _Union(self, other)

    def reflected(self, axis: str = "x") -> "SDF":
        """Mirror this field across the plane through the origin normal to ``axis``."""
        if axis not in ("x", "y", "z"):
            raise ValueError("axis must be 'x', 'y' or 'z'")
        return _Reflected(self, axis)

    @staticmethod
    def sphere(center=(0.0, 0.0, 0.0), radius: float = 1.0) -> "SDF":
        return _Sphere(np.asarray(center, dtype=float), float(radius))

    @staticmethod
    def ellipsoid(center=(0.0, 0.0, 0.0), radii=(1.0, 1.0, 1.0)) -> "SDF":
        return _Ellipsoid(np.asarray(center, dtype=float), np.asarray(radii, dtype=float))

    @staticmethod
    def capsule(a, b, radius: float) -> "SDF":
        return _Capsule(np.asarray(a, dtype=float), np.asarray(b, dtype=float), float(radius))

    @staticmethod
    def smooth_union(*parts: "SDF", radius: float) -> "SDF":
        """A polynomial smooth minimum of every field in ``parts``."""
        if len(parts) < 2:
            raise ValueError("smooth_union needs at least two fields")
        if not all(isinstance(part, SDF) for part in parts):
            raise TypeError("smooth_union expects SDF values")
        return _SmoothUnion(tuple(parts), radius)

    def surface(self, cell_size: float = 0.02) -> Model:
        """Mesh the zero level with the existing surface-nets extractor."""
        cell_size = float(cell_size)
        if not np.isfinite(cell_size) or cell_size <= 0:
            raise ValueError("cell_size must be finite and positive")
        low, high = self.bounds()
        if not np.isfinite(low).all() or not np.isfinite(high).all():
            raise ValueError("an SDF must have finite bounds")
        if np.any(high <= low):
            raise ValueError("an SDF must have a non-empty bounding box")

        padding = 4.0 * cell_size
        for _ in range(4):
            origin = low - padding
            counts = np.maximum(2, np.ceil((high - low + 2 * padding) / cell_size).astype(int) + 1)
            axes = [origin[i] + cell_size * np.arange(counts[i]) for i in range(3)]
            grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
            field = np.asarray(self.evaluate(grid.reshape(-1, 3)), dtype=np.float64).reshape(counts)
            boundary = min(field[0].min(), field[-1].min(), field[:, 0].min(),
                           field[:, -1].min(), field[:, :, 0].min(), field[:, :, -1].min())
            if boundary > 0:
                mesh = surface_nets(field, origin, cell_size)
                if not len(mesh.faces):
                    raise ValueError("the SDF produced no surface at this cell size")
                return Model(mesh)
            padding *= 2.0
        raise ValueError("the SDF surface reaches its bounds; widen the field or lower cell_size")


class _Sphere(SDF):
    def __init__(self, center, radius):
        if radius <= 0 or not np.isfinite(radius):
            raise ValueError("sphere radius must be finite and positive")
        self.center, self.radius = center, radius

    def evaluate(self, points):
        return np.linalg.norm(points - self.center, axis=1) - self.radius

    def bounds(self):
        return self.center - self.radius, self.center + self.radius


class _Ellipsoid(SDF):
    def __init__(self, center, radii):
        if radii.shape != (3,) or np.any(radii <= 0) or not np.isfinite(radii).all():
            raise ValueError("ellipsoid radii must be three finite positive numbers")
        self.center, self.radii = center, radii

    def evaluate(self, points):
        scaled = (points - self.center) / self.radii
        k0 = np.linalg.norm(scaled, axis=1)
        k1 = np.linalg.norm(scaled / self.radii, axis=1)
        centre = k0 <= _EPS
        distance = np.empty_like(k0)
        distance[centre] = -float(self.radii.min())
        distance[~centre] = k0[~centre] * (k0[~centre] - 1.0) / np.maximum(k1[~centre], _EPS)
        return distance

    def bounds(self):
        return self.center - self.radii, self.center + self.radii


class _Capsule(SDF):
    def __init__(self, a, b, radius):
        if a.shape != (3,) or b.shape != (3,):
            raise ValueError("capsule endpoints must be three-dimensional")
        if np.linalg.norm(b - a) <= _EPS:
            raise ValueError("a capsule needs two distinct endpoints")
        if radius <= 0 or not np.isfinite(radius):
            raise ValueError("capsule radius must be finite and positive")
        self.a, self.b, self.radius = a, b, radius

    def evaluate(self, points):
        segment = self.b - self.a
        length2 = float(segment @ segment)
        t = np.clip(((points - self.a) @ segment) / length2, 0.0, 1.0)
        closest = self.a + t[:, None] * segment
        return np.linalg.norm(points - closest, axis=1) - self.radius

    def bounds(self):
        return (np.minimum(self.a, self.b) - self.radius,
                np.maximum(self.a, self.b) + self.radius)


class _Union(SDF):
    def __init__(self, first, second):
        self.first, self.second = first, second

    def evaluate(self, points):
        return np.minimum(self.first.evaluate(points), self.second.evaluate(points))

    def bounds(self):
        low0, high0 = self.first.bounds()
        low1, high1 = self.second.bounds()
        return np.minimum(low0, low1), np.maximum(high0, high1)


class _SmoothUnion(SDF):
    def __init__(self, parts, radius):
        radius = float(radius)
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("smooth_union radius must be finite and positive")
        self.parts, self.radius = tuple(parts), radius

    def evaluate(self, points):
        distance = self.parts[0].evaluate(points)
        for part in self.parts[1:]:
            other = part.evaluate(points)
            h = np.clip(0.5 + 0.5 * (other - distance) / self.radius, 0.0, 1.0)
            distance = other * (1.0 - h) + distance * h - self.radius * h * (1.0 - h)
        return distance

    def bounds(self):
        lows, highs = zip(*(part.bounds() for part in self.parts))
        return (np.minimum.reduce(lows) - self.radius,
                np.maximum.reduce(highs) + self.radius)


class _Reflected(SDF):
    def __init__(self, source, axis):
        self.source, self.index = source, "xyz".index(axis)

    def evaluate(self, points):
        mirrored = np.array(points, dtype=np.float64, copy=True)
        mirrored[:, self.index] *= -1.0
        return self.source.evaluate(mirrored)

    def bounds(self):
        low, high = self.source.bounds()
        index = self.index
        mirrored_low, mirrored_high = low.copy(), high.copy()
        mirrored_low[index], mirrored_high[index] = -high[index], -low[index]
        return np.minimum(low, mirrored_low), np.maximum(high, mirrored_high)


__all__ = ["SDF"]
