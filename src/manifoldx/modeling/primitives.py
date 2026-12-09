"""Procedural primitive generators returning modeling.Mesh values."""

from __future__ import annotations

import numpy as np

from manifoldx.modeling._poly import _triangulate
from manifoldx.modeling.mesh import Mesh


def icosphere(subdivisions: int = 2, radius: float = 1.0) -> Mesh:
    """Geodesic sphere from a subdivided icosahedron (uniform-ish triangles)."""
    t = (1.0 + 5.0**0.5) / 2.0
    verts = np.array(
        [
            [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
            [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
            [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
            [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
            [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
        ],
        dtype=np.int64,
    )

    for _ in range(subdivisions):
        verts, faces = _subdivide_midpoint(verts, faces)

    verts = verts / np.linalg.norm(verts, axis=1, keepdims=True) * radius
    return Mesh(
        positions=verts.astype(np.float32),
        faces=faces.astype(np.uint32),
    )


def _subdivide_midpoint(verts: np.ndarray, faces: np.ndarray):
    """Split each triangle into 4 via edge midpoints, sharing midpoints across edges."""
    verts = list(map(tuple, verts))
    cache: dict[tuple[int, int], int] = {}

    def midpoint(a: int, b: int) -> int:
        key = (a, b) if a < b else (b, a)
        if key in cache:
            return cache[key]
        va, vb = np.asarray(verts[a]), np.asarray(verts[b])
        verts.append(tuple((va + vb) / 2.0))
        cache[key] = len(verts) - 1
        return cache[key]

    new_faces = []
    for a, b, c in faces:
        ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
        new_faces += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]

    return np.array(verts, dtype=np.float64), np.array(new_faces, dtype=np.int64)


def box(width: float = 1.0, height: float = 1.0, depth: float = 1.0, *, size: float | None = None) -> Mesh:
    if size is not None:
        width = height = depth = size
    hx, hy, hz = width / 2, height / 2, depth / 2
    corners = np.array(
        [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
         [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]],
        dtype=np.float32,
    )
    quads = [
        (0, 1, 2, 3), (5, 4, 7, 6), (4, 0, 3, 7),
        (1, 5, 6, 2), (3, 2, 6, 7), (4, 5, 1, 0),
    ]
    faces = []
    for a, b, c, d in quads:
        faces += [[a, c, b], [a, d, c]]   # CCW from outside (outward normals)
    return Mesh(positions=corners, faces=np.array(faces, dtype=np.uint32))


def sphere(*, radius: float = 1.0) -> Mesh:
    """Create an icosphere of the given radius."""
    return icosphere(radius=radius)


def pyramid(*, base: float = 1.0, height: float = 1.0) -> Mesh:
    """Create a square pyramid centered on its bounding box."""
    half = base / 2
    bottom = -height / 2
    return Mesh(
        positions=np.array(
            [(-half, bottom, -half), (half, bottom, -half), (half, bottom, half),
             (-half, bottom, half), (0, height / 2, 0)],
            dtype=np.float32,
        ),
        faces=np.array([(0, 1, 2), (0, 2, 3), (0, 4, 1), (1, 4, 2), (2, 4, 3), (3, 4, 0)],
                       dtype=np.uint32),
    )


def box_between(a, b) -> Mesh:
    """An axis-aligned box spanning two opposite corners, given as ``(x, y, z)`` points."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    low, high = np.minimum(a, b), np.maximum(a, b)
    size = high - low
    return box(float(size[0]), float(size[1]), float(size[2])).translate((low + high) / 2)


def plane(width: float = 1.0, depth: float = 1.0, segments: int = 1) -> Mesh:
    n = segments + 1
    xs = np.linspace(-width / 2, width / 2, n)
    zs = np.linspace(-depth / 2, depth / 2, n)
    gx, gz = np.meshgrid(xs, zs)
    positions = np.stack([gx.ravel(), np.zeros(n * n), gz.ravel()], axis=1).astype(np.float32)
    faces = []
    for i in range(segments):
        for j in range(segments):
            a = i * n + j
            b = a + 1
            c = a + n
            d = c + 1
            faces += [[a, c, b], [b, c, d]]
    return Mesh(positions=positions, faces=np.array(faces, dtype=np.uint32))


def cylinder(radius: float = 1.0, height: float = 2.0, segments: int = 32) -> Mesh:
    ang = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    ring = np.stack([np.cos(ang) * radius, np.sin(ang) * radius], axis=1)
    top = np.column_stack([ring[:, 0], np.full(segments, height / 2), ring[:, 1]])
    bot = np.column_stack([ring[:, 0], np.full(segments, -height / 2), ring[:, 1]])
    center_top = [0, height / 2, 0]
    center_bot = [0, -height / 2, 0]
    positions = np.vstack([top, bot, center_top, center_bot]).astype(np.float32)
    ct, cb = 2 * segments, 2 * segments + 1
    faces = []
    for i in range(segments):
        n = (i + 1) % segments
        faces += [[i, n, segments + i], [n, segments + n, segments + i]]  # side
        faces += [[ct, n, i]]                                             # top cap
        faces += [[cb, segments + i, segments + n]]                       # bottom cap
    return Mesh(positions=positions, faces=np.array(faces, dtype=np.uint32))


def torus(major: float = 1.0, minor: float = 0.35,
          major_segments: int = 32, minor_segments: int = 16) -> Mesh:
    u = np.linspace(0, 2 * np.pi, major_segments, endpoint=False)
    v = np.linspace(0, 2 * np.pi, minor_segments, endpoint=False)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    x = (major + minor * np.cos(vv)) * np.cos(uu)
    y = minor * np.sin(vv)
    z = (major + minor * np.cos(vv)) * np.sin(uu)
    positions = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1).astype(np.float32)
    faces = []
    for i in range(major_segments):
        for j in range(minor_segments):
            a = i * minor_segments + j
            b = ((i + 1) % major_segments) * minor_segments + j
            c = i * minor_segments + (j + 1) % minor_segments
            d = ((i + 1) % major_segments) * minor_segments + (j + 1) % minor_segments
            faces += [[a, c, b], [b, c, d]]   # CCW from outside (outward normals)
    return Mesh(positions=positions, faces=np.array(faces, dtype=np.uint32))


def sweep_profile(path, profile, *, scale=(1.0, 1.0), axis=None, caps=True) -> Mesh:
    """Transport a simple polygon along an open path without rolling at inflections.

    Coordinates of each profile point are in the local (u, v) plane. Supply its vertices
    once, in either winding. The first u axis is the projection of `axis` perpendicular
    to the first path segment, or a well-conditioned world axis if omitted. The v axis
    is tangent × u. Scale is a positive scalar, a pair, or one (u, v) pair per station.
    Rings follow the supplied path stations. Caps triangulate the same ring vertices.
    """
    p = np.asarray(path, dtype=float)
    q = np.asarray(profile, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 or not np.isfinite(p).all():
        raise ValueError("path needs at least two finite 3-D points")
    if q.ndim != 2 or q.shape[1] != 2 or len(q) < 3 or not np.isfinite(q).all():
        raise ValueError("profile needs at least three finite 2-D points")
    if len(np.unique(q, axis=0)) != len(q):
        raise ValueError("supply each profile vertex once")
    extent = np.ptp(q, axis=0).max()
    unit = (q - q[0]) / extent
    nxt = np.roll(unit, -1, axis=0)
    area = np.sum(unit[:, 0] * nxt[:, 1] - nxt[:, 0] * unit[:, 1])
    if abs(area) < 1e-12:
        raise ValueError("profile needs nonzero signed area")
    scales = np.asarray(scale, dtype=float)
    if scales.shape not in ((), (2,), (len(p), 2)) or not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("scale must be positive: scalar, (2,), or (len(path), 2)")
    scales = np.broadcast_to(scales, (len(p), 2))

    edges = np.diff(p, axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    if np.any(lengths == 0) or np.array_equal(p[0], p[-1]):
        raise ValueError("use an open path without consecutive duplicate points")
    edges /= lengths[:, None]
    tangents = np.vstack((edges[0], edges[:-1] + edges[1:], edges[-1]))
    lengths = np.linalg.norm(tangents, axis=1)
    if np.any(lengths < 1e-8):
        raise ValueError("a path cannot reverse direction at a station")
    tangents /= lengths[:, None]
    seed = np.eye(3)[np.argmin(np.abs(tangents[0]))] if axis is None else np.asarray(axis, dtype=float)
    if seed.shape != (3,) or not np.isfinite(seed).all():
        raise ValueError("axis must be a finite 3-D direction")
    u = seed - tangents[0] * (seed @ tangents[0])
    if np.linalg.norm(u) <= 1e-10 * max(np.linalg.norm(seed), np.finfo(float).tiny):
        raise ValueError("axis must have a component perpendicular to the first segment")
    u /= np.linalg.norm(u)
    rings = []
    for i, t in enumerate(tangents):
        if i:
            # Smallest rotation between adjacent unit tangents, in Rodrigues form.
            prev = tangents[i - 1]
            cross = np.cross(prev, t)
            sine = np.linalg.norm(cross)
            cosine = np.clip(prev @ t, -1.0, 1.0)
            if sine > 1e-14:
                rotation_axis = cross / sine
                u = (cosine * u + sine * np.cross(rotation_axis, u)
                     + (1.0 - cosine) * rotation_axis * (rotation_axis @ u))
            elif cosine < 0:
                raise ValueError("the path does not define a rotation plane at a reversal")
            u -= t * (u @ t)
            u /= np.linalg.norm(u)
        v = np.cross(t, u)
        rings.append(p[i] + np.outer(scales[i, 0] * q[:, 0], u) + np.outer(scales[i, 1] * q[:, 1], v))

    count = len(q)
    cols = np.arange(count)
    a = count * np.arange(len(p) - 1)[:, None] + cols
    b = count * np.arange(len(p) - 1)[:, None] + (cols + 1) % count
    sides = np.stack((a, b, b + count, a, b + count, a + count), axis=-1).reshape(-1, 3)
    faces = [sides if area > 0 else sides[:, ::-1]]
    if caps:
        cap = np.asarray(_triangulate(unit), dtype=int)
        faces.extend((cap[:, ::-1], cap + count * (len(p) - 1)))
    return Mesh(np.vstack(rings).astype(np.float32), np.vstack(faces).astype(np.uint32)).recompute_normals()
