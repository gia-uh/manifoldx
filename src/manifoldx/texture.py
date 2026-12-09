"""Seeded procedural surface textures for materials.

``Texture.marble`` colours vertices from their local three-dimensional position,
so every mesh sees the same physical veins and there is no UV seam.
``Texture.grass`` builds a tileable image in metres with several octaves of
spatial variation. Both are ordinary values that ``PBR`` accepts as its colour.
"""

from __future__ import annotations

import numpy as np

from manifoldx.modeling.fields import fbm, perlin
from manifoldx.modeling.mesh import Mesh


def _hex_rgb(value: str) -> np.ndarray:
    digits = value.removeprefix("#")
    if len(digits) == 3:
        digits = "".join(ch * 2 for ch in digits)
    if len(digits) != 6:
        raise ValueError(f"expected a hexadecimal RGB colour, got {value!r}")
    return np.array([int(digits[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


def _smoothstep(edge0: float, edge1: float, value: np.ndarray) -> np.ndarray:
    t = np.clip((value - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _periodic_noise(seed: int, cells: int, size: int) -> np.ndarray:
    """One octave of value noise that wraps exactly at ``size`` pixels."""
    rng = np.random.default_rng(seed)
    lattice = rng.random((cells, cells), dtype=np.float32)
    coordinate = np.arange(size, dtype=np.float64) * cells / size
    low = np.floor(coordinate).astype(np.int64)
    fraction = coordinate - low
    smooth = fraction * fraction * (3.0 - 2.0 * fraction)
    y0, x0 = np.meshgrid(low % cells, low % cells, indexing="ij")
    y1, x1 = (y0 + 1) % cells, (x0 + 1) % cells
    fy, fx = np.meshgrid(smooth, smooth, indexing="ij")
    top = lattice[y0, x0] * (1 - fx) + lattice[y0, x1] * fx
    bottom = lattice[y1, x0] * (1 - fx) + lattice[y1, x1] * fx
    return (top * (1 - fy) + bottom * fy).astype(np.float32)


def _periodic_fbm(seed: int, size: int, cells=(4, 8, 16, 32, 64, 128),
                  gain: float = 0.5) -> np.ndarray:
    total = np.zeros((size, size), dtype=np.float32)
    weight = 1.0
    norm = 0.0
    for octave, count in enumerate(cells):
        total += weight * _periodic_noise(seed + octave * 7919, count, size)
        norm += weight
        weight *= gain
    return total / norm


class ProceduralTexture:
    """A seeded texture accepted by ``PBR(color=...)``.

    ``mode == "vertex"`` bakes colours at local vertex positions; ``mode ==
    "image"`` attaches a tileable albedo image and adds per-face UVs in metres.
    """

    def __init__(self, kind: str, seed: int, tile: float, size: int = 512,
                 stone: str = "#ffffff", vein: str = "#000000"):
        if kind not in ("marble", "grass"):
            raise ValueError(f"unknown procedural texture {kind!r}")
        if not np.isfinite(tile) or tile <= 0:
            raise ValueError("texture tile size must be finite and positive")
        self.kind = kind
        self.seed = int(seed)
        self.tile = float(tile)
        self.size = int(size)
        self.stone = _hex_rgb(stone)
        self.vein = _hex_rgb(vein)
        self._image = None
        if kind == "marble":
            self._broad = fbm(self.seed, freq=0.9, octaves=5)
            self._warp = fbm(self.seed + 17, freq=0.37, octaves=3)
            self._detail = perlin(self.seed + 41, freq=3.2)

    @property
    def mode(self) -> str:
        return "vertex" if self.kind == "marble" else "image"

    def apply(self, mesh: Mesh) -> Mesh:
        """Return the mesh with this texture baked as colours or coordinates."""
        if self.mode == "vertex":
            return mesh.with_colors(self.sample(mesh.positions))
        return self._with_face_uvs(mesh)

    def sample(self, points) -> np.ndarray:
        """Marble colour at local points in metres, as sRGB in [0, 1]."""
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("marble samples an (N, 3) array of local positions")
        if self.kind != "marble":
            raise TypeError("only the marble texture samples per vertex")
        direction = np.array([1.0, 0.43, 0.78], dtype=np.float64)
        direction /= np.linalg.norm(direction)
        turbulence = self._broad(points) * 2.6 + self._warp(points) * 1.9
        phase = 2.35 * (points @ direction) + turbulence * 3.4
        veins = np.exp(-(np.sin(phase * 2.15) / 0.24) ** 2)
        veins += 0.45 * np.exp(-(np.sin(phase * 2.15 + 2.4) / 0.31) ** 2)
        veins = np.clip(veins, 0.0, 0.9)
        cloud = 0.5 + 0.5 * self._detail(points)
        grain = 0.04 * (cloud - 0.5)
        color = (self.stone[None, :] * (1.0 - veins[:, None])
                 + self.vein[None, :] * veins[:, None])
        color *= 1.0 + grain[:, None]
        return np.clip(color, 0.0, 1.0).astype(np.float32)

    def image(self) -> np.ndarray:
        """The grass albedo as an (size, size, 3) uint8 sRGB image."""
        if self.kind != "grass":
            raise TypeError("only the grass texture builds an image")
        if self._image is None:
            self._image = self._grass_image()
        return self._image

    def _grass_image(self) -> np.ndarray:
        size = self.size
        broad = _periodic_fbm(self.seed, size, cells=(3, 6, 12, 24), gain=0.55)
        medium = _periodic_fbm(self.seed + 101, size, cells=(8, 16, 32, 64), gain=0.5)
        fine = _periodic_fbm(self.seed + 211, size, cells=(32, 64, 128, 256), gain=0.45)
        blade = _periodic_noise(self.seed + 307, 256, size)
        column = np.arange(size, dtype=np.float32)[None, :]
        row = np.arange(size, dtype=np.float32)[:, None]
        streak = 0.5 + 0.5 * np.sin(column * (2.0 * np.pi * 40.0 / size)
                                    + row * (2.0 * np.pi * 3.0 / size)
                                    + fine * 9.0)

        dark = _hex_rgb("#31461f")
        middle = _hex_rgb("#5b7a34")
        light = _hex_rgb("#8f9f54")
        dry = _hex_rgb("#a99a5e")

        patch = _smoothstep(0.25, 0.75, broad)[..., None]
        color = dark[None, None, :] * (1 - patch) + middle[None, None, :] * patch
        highlight = _smoothstep(0.42, 0.78, medium)[..., None]
        color = color * (1 - highlight * 0.55) + light[None, None, :] * (highlight * 0.55)
        dryness = (_smoothstep(0.58, 0.82, broad) * _smoothstep(0.4, 0.7, medium))[..., None]
        color = color * (1 - dryness * 0.7) + dry[None, None, :] * (dryness * 0.7)

        blades = (_smoothstep(0.48, 0.62, blade)
                  * _smoothstep(0.3, 0.75, streak))[..., None]
        color = color * (1 - blades * 0.85) + light[None, None, :] * (blades * 0.85)
        grain = np.random.default_rng(self.seed + 401).normal(0.0, 0.035, (size, size, 1))
        color = np.clip(color + grain, 0.0, 1.0)
        return (color * 255.0 + 0.5).astype(np.uint8)

    def _with_face_uvs(self, mesh: Mesh) -> Mesh:
        positions = np.asarray(mesh.positions, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.uint32)
        if not len(faces):
            return mesh
        corners = positions[faces]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        axis = np.argmax(np.abs(normals), axis=1)
        u_axis = np.array([1, 2, 0])[axis]
        v_axis = np.array([2, 0, 1])[axis]
        rows = np.arange(len(faces))
        uvs = np.empty((len(faces), 3, 2), dtype=np.float32)
        uvs[:, :, 0] = corners[rows, :, u_axis] / self.tile
        uvs[:, :, 1] = corners[rows, :, v_axis] / self.tile
        colors = None
        if mesh.colors is not None:
            colors = np.asarray(mesh.colors, dtype=np.float32)[faces].reshape(-1, 3)
        return Mesh(
            positions=corners.reshape(-1, 3).astype(np.float32),
            faces=np.arange(len(faces) * 3, dtype=np.uint32).reshape(-1, 3),
            uvs=uvs.reshape(-1, 2),
            colors=colors,
        )


class Texture:
    """Factories for the seeded procedural textures ``PBR`` understands."""

    @staticmethod
    def marble(stone: str = "#eee5d6", vein: str = "#687477", seed: int = 3,
               tile: float = 1.0) -> ProceduralTexture:
        return ProceduralTexture("marble", seed, tile, stone=stone, vein=vein)

    @staticmethod
    def grass(seed: int = 7, tile: float = 1.0, size: int = 512) -> ProceduralTexture:
        return ProceduralTexture("grass", seed, tile, size=size)


__all__ = ["Texture", "ProceduralTexture"]
