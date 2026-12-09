"""A parametric car: named measurements in, an articulated low-poly car out.

The body is a loft of cross-sections along the car. Each section is a fixed template (floor, rocker, shoulder,
belt, glass, roof) scaled by smooth side-profile and plan curves; the curves come from measurements a spec sheet
or a photo gives: length, width, height, wheelbase, overhangs, nose and tail heights, where the hood meets the
windscreen, where the roof ends. Wheel arches are cut by raising the skin above each wheel, so the loft needs no
booleans.

The section can rise into a wing at each front corner (`fender_crown`, peaking at the nose) and a fin along each
rear flank (`fin_height`, growing toward the tail), so the hood and the deck sit between raised edges without
opening the loft. The windscreen glass may wrap round the A-pillar, and thin chrome or black strips run along both
flanks.

Regions are tags on the loft's faces, in its own coordinates (position along the car, band around the section),
so they follow any shape: glass, pillars, doors, hood and hatch. Small parts that sit on the skin (lamps, grille,
plate, handles, side trim) are decals: flat outlines projected onto the body along a view direction, so a lamp
style is just an outline. Lamps, the grille, wheels, door mirrors, the dashboard, the steering wheel, the door cards and the
console take a shape: a dict of outlines traced from a flat drawing of the real part, or a plain style built from
boxes and ellipses. `examples/models/car_shapes.py` traces one of each and says how each kind is drawn.

Doors, hood and hatch are separate parts with a hinge; wheels spin and the front ones steer. `Car.pose` gives
each part's transform for an opening, a wheel turn and a steering angle. A car is a `Vehicle` (see `vehicle.py`), the
shape every builder returns: `Vehicle.merged` poses every part and merges the outside pieces into one mesh with
per-vertex colours, for drawing a crowd as one entity each.

Paint areas (`livery`) are polygons in the side view, projected onto both flanks; a roof lamp (`lightbar`) is a bar of
two colours or a single dome over the roof's peak.

Axes: metres, Y up, the car's front at +X, its right side at +Z, its centre on the ground at the origin.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from manifoldx import _deferred

from manifoldx.modeling._poly import _triangulate
from manifoldx.modeling.assets.vehicle import PALETTE, ParamsRanges, Part, Vehicle, _rotate, choice, rng
from manifoldx.modeling.mesh import Mesh


@dataclass
class CarParams(ParamsRanges):
    """Every measurement of the car. Heights are from the ground; `_u` values are fractions of the length from
    the front (0) to the rear (1)."""

    # Package: the spec sheet.
    length: float = rng(4.25, 2.5, 5.8, step=0.01, unit='m')
    width: float = rng(1.78, 1.4, 2.2, step=0.01, unit='m')
    height: float = rng(1.48, 1.0, 2.2, step=0.01, unit='m')
    wheelbase: float = rng(2.62, 1.5, 3.5, step=0.01, unit='m')
    front_overhang: float = rng(0.86, 0.2, 1.8, step=0.01, unit='m')
    track: float = rng(1.53, 1.1, 2.0, step=0.01, unit='m')
    wheel_radius: float = rng(0.315, 0.2, 0.55, step=0.005, unit='m')
    tyre_width: float = rng(0.205, 0.1, 0.4, step=0.005, unit='m')
    rim_ratio: float = rng(0.70, 0.35, 0.95, step=0.01, unit='')  # rim radius over wheel radius
    arch_gap: float = rng(0.045, 0.0, 0.2, step=0.005, unit='m')  # between the tyre and the arch
    # Side profile.
    nose_top: float = rng(0.70, 0.3, 1.1, step=0.01, unit='m')  # top of the nose at the very front
    hood_front: float = rng(0.87, 0.4, 1.4, step=0.01, unit='m')  # the hood just behind the nose
    nose_blunt: float = rng(0.4, 0.0, 1.0, step=0.01, unit='')  # how much of the rise from nose to hood the face makes in its first 4 cm: 0 is a wedge
    cowl_u: float = rng(0.29, 0.05, 0.45, step=0.01, unit='')  # where the hood meets the windscreen
    cowl_height: float = rng(1.13, 0.6, 1.7, step=0.01, unit='m')
    windscreen_u: float = rng(0.46, 0.3, 0.55, step=0.01, unit='')  # where the windscreen meets the roof
    roof_peak_u: float = rng(0.56, 0.47, 0.77, step=0.01, unit='')  # where the roof is highest
    roof_end_u: float = rng(0.78, 0.57, 0.91, step=0.01, unit='')  # where the roof meets the rear glass
    roof_end_drop: float = rng(0.08, 0.0, 0.5, step=0.01, unit='m')
    hatch_u: float = rng(0.92, 0.6, 0.99, step=0.01, unit='')  # where the rear glass ends
    hatch_height: float = rng(1.10, 0.5, 1.7, step=0.01, unit='m')
    tail_top: float = rng(0.86, 0.4, 1.5, step=0.01, unit='m')  # top of the tail at the rear end
    belt_front: float = rng(0.97, 0.25, 1.45, step=0.01, unit='m')  # belt (bottom of the side glass) at the cowl
    belt_rear: float = rng(1.05, 0.25, 1.45, step=0.01, unit='m')  # and at the end of the roof
    sill: float = rng(0.20, 0.05, 0.95, step=0.01, unit='m')  # underside between the wheels
    bumper_bottom_front: float = rng(0.36, 0.1, 0.8, step=0.01, unit='m')
    bumper_bottom_rear: float = rng(0.35, 0.1, 0.8, step=0.01, unit='m')
    # A bumper of its own: a bar across each end, standing out of the body and wrapping a little round its corners.
    bumper: str = choice("skin", 'skin', 'chrome_bar', 'blade', 'rubber')  # "skin" (part of the body), "chrome_bar", "blade" or "rubber"
    bumper_height: float = rng(0.42, 0.15, 0.8, step=0.01, unit='m')  # centre of the bar, from the ground
    bumper_proud: float = rng(0.05, 0.0, 0.2, step=0.005, unit='m')  # how far the bar stands out of the body (m)
    overriders: bool = False  # two vertical guards on each bumper
    hood_crown: float = rng(0.13, 0.0, 0.4, step=0.01, unit='m')  # how far the hood's edge sits below its crown
    # Plan and section.
    nose_half: float = rng(0.76, 0.4, 1.1, step=0.01, unit='')  # half-width at the front end, over the half-width
    tail_half: float = rng(0.80, 0.4, 1.1, step=0.01, unit='')
    round_front: float = rng(0.18, 0.0, 0.6, step=0.01, unit='m')  # how far the front corners are pulled back (m)
    round_rear: float = rng(0.19, 0.0, 0.6, step=0.01, unit='m')
    round_power: float = rng(2.1, 1.0, 4.0, step=0.1, unit='')
    nose_bulge: float = rng(0.02, -0.1, 0.2, step=0.005, unit='m')  # how far the middle of the nose stands proud of its edge (m)
    tail_bulge: float = rng(0.03, -0.1, 0.2, step=0.005, unit='m')
    tumblehome: float = rng(0.31, 0.0, 0.8, step=0.01, unit='')  # how much narrower the roof is than the body
    shoulder: float = rng(0.95, 0.5, 1.1, step=0.01, unit='')  # belt half-width over the half-width
    # Wings and fins: the outer part of the section rises above the hood and the deck, so the middle sits sunk.
    fender_crown: float = rng(0.0, 0.0, 0.4, step=0.01, unit='m')  # how far each front wing rises above the hood's edge at the nose (m)
    fender_crown_u: float = rng(0.25, 0.0, 0.8, step=0.01, unit='')  # where the crown has faded out toward the cowl
    fin_height: float = rng(0.0, 0.0, 0.4, step=0.01, unit='m')  # how far each rear wing rises above the deck at the tail (m)
    fin_start_u: float = rng(0.7, 0.3, 0.95, step=0.01, unit='')  # where the fin starts growing toward the tail
    fin_width: float = rng(0.22, 0.0, 0.5, step=0.01, unit='')  # the outer fraction of the half-width the fin takes
    windscreen_wrap: float = rng(0.0, 0.0, 1.0, step=0.01, unit='')  # 0-1: how far the glass bends round onto the sides at the A-pillar
    side_trim: tuple = ()  # (height, u_start, u_end, "chrome" or "black") strips along both flanks
    # Paint areas on both flanks, each a material name or an sRGB hex colour, and a polygon in the side view:
    # (u along the car, 0 at the front to 1 at the rear, height in metres).
    livery: tuple = ()
    # A roof lamp over the peak: None, "bar" (two halves, one colour each) or "dome" (a single small lamp).
    lightbar: str | None = choice(None, None, 'bar', 'dome')
    lightbar_colours: tuple = ("#1f4fff", "#e01b1b")
    # Greenhouse.
    a_pillar_foot: float = rng(0.40, 0.0, 1.0, step=0.01, unit='')  # how far up the windscreen the side glass starts, 0 at the cowl to 1 at the roof
    b_pillar_u: float = rng(0.565, 0.3, 0.9, step=0.01, unit='')
    b_pillar_width: float = rng(0.10, 0.02, 0.3, step=0.005, unit='m')
    c_pillar_u: float = rng(0.69, 0.4, 0.95, step=0.01, unit='')  # end of the rear door glass; behind it the quarter is black
    black_pillars: bool = True
    roof: str = choice("paint", 'paint', 'black')  # or "black"
    roof_paint: bool = False  # the roof skin takes the "roof" material, for a two-tone car
    roof_pillars: bool = True  # the pillars take it too
    # Parts.
    # A lamp is a shape (a dict, see the module's docstring) or one of the plain outlines. A shape
    # is placed by its anchor, sized in its own plane and turned `yaw` degrees from straight ahead toward its side
    # of the car, so a lamp on a corner is drawn as it is seen straight on.
    headlamp: str | dict = choice("almond", 'almond', 'round', 'bar', 'round_pod', 'rect')  # a shape, or "almond", "round", "bar", "round_pod" or "rect"
    headlamp_center: tuple | None = (0.56, 0.78)  # (lateral, height); None derives it from the profile
    headlamp_size: tuple = (0.30, 0.14)
    headlamp_yaw: float = rng(20.0, 0.0, 60.0, step=1.0, unit='deg')
    drl_bar: bool = False
    drl_height: float = rng(0.78, 0.3, 1.4, step=0.01, unit='m')
    drl_half_length: float = rng(0.505, 0.1, 1.0, step=0.01, unit='m')  # to the inner edge of the headlamps, whose own strip carries it on
    grille: tuple | None = (0.60, 0.27, 0.43)  # half-width, bottom, top; None derives it from the profile
    grille_style: str | dict = choice("bar", 'bar', 'mesh')  # a shape, or "bar" or "mesh"
    grille_span: str = choice("between_lamps", 'between_lamps', 'full_width')  # or "full_width": the grille unit spans the nose round the lamps
    taillamp: str | dict = choice("pill", 'pill', 'fin', 'block')  # a shape, or "pill", "fin" or "block"
    taillamp_center: tuple | None = (0.66, 0.97)  # None derives it from the profile
    taillamp_size: tuple = (0.26, 0.16)
    taillamp_yaw: float = rng(25.0, 0.0, 60.0, step=1.0, unit='deg')
    spoiler: bool = False
    mirrors: bool = True
    mirror: str | dict = choice("box", 'box')  # a shape, or "box"
    mirror_size: tuple = (0.20, 0.165)  # across and up, stalk included, as seen from ahead of the car
    mirror_yaw: float = rng(22.0, 0.0, 60.0, step=1.0, unit='deg')  # degrees its outer end is swept back
    wheel: str | dict = choice("spokes", 'spokes', 'hubcap')  # a shape, or "spokes" or "hubcap"
    spokes: int = rng(5, 0, 32, step=1, unit='')  # of the plain wheel
    whitewall: float = rng(0.0, 0.0, 0.2, step=0.005, unit='m')  # width (m) of a white band on the tyre's side; 0 for none
    dash: str | dict = choice("box", 'box')  # a shape, or "box"
    steering: str | dict = choice("ring", 'ring')  # a shape, or "ring"
    door_card: dict | None = None  # a shape, or None for bare doors
    console: dict | None = None  # a shape, or None for no console
    cladding: bool = False  # black lower body
    handles: bool = True  # a chrome bar on each door; leave it out when a texture paints the handles
    door_strip: bool = False  # a black strip with a chrome line low on the doors
    fog_rings: bool = False  # a lit ring at each end of the grille
    # A pickup: behind the cab the body is an open bed. Its sides rise to rails a little above the belt; give the
    # profile its rail height from `hatch_u` on (`hatch_height`, `tail_top`). The rear end is the tailgate.
    bed_u: float | None = rng(None, 0.3, 0.9, step=0.01, unit='')  # where the bed starts, behind the cab; None for a closed body
    bed_floor: float = rng(0.9, 0.4, 1.4, step=0.01, unit='m')  # height of the bed's floor, above the rear wheel arches
    # Resolution and shading.
    sections: int = rng(28, 4, 80, step=1, unit='')
    detail: float = rng(1.0, 0.25, 2.0, step=0.05, unit='x')  # scales the sections along the body and the segments round wheels and lamps; 1 is today
    crease: float = rng(40.0, 0.0, 180.0, step=1.0, unit='deg')  # degrees: an edge that turns more than this is shaded sharp

    def _validate_extra(self) -> None:
        if self.wheelbase + self.front_overhang >= self.length:
            raise ValueError(
                f"CarParams.wheelbase + front_overhang ({self.wheelbase + self.front_overhang:.2f}) "
                f"must be below length ({self.length:.2f})"
            )
        if self.wheelbase <= 2 * self.wheel_radius:
            raise ValueError(
                f"CarParams.wheelbase ({self.wheelbase}) overlaps two wheel_radius ({self.wheel_radius}) wheels"
            )
        if not (self.sill < self.belt_front and self.sill < self.belt_rear):
            raise ValueError(
                f"CarParams.sill: {self.sill} is not below belt_front {self.belt_front} and belt_rear {self.belt_rear}"
            )
        if not (self.belt_front < self.height and self.belt_rear < self.height):
            raise ValueError(
                f"CarParams.belt_front: {self.belt_front} and belt_rear {self.belt_rear} are not below height {self.height}"
            )
        if not (self.belt_front > self.bumper_bottom_front and self.belt_rear > self.bumper_bottom_rear):
            raise ValueError(
                f"CarParams.belt_front ({self.belt_front}) and belt_rear ({self.belt_rear}) must be above "
                f"bumper_bottom_front ({self.bumper_bottom_front}) and bumper_bottom_rear ({self.bumper_bottom_rear})"
            )
        order = (self.cowl_u, self.windscreen_u, self.roof_peak_u, self.roof_end_u, self.hatch_u)
        if not all(a < b for a, b in zip(order, order[1:])):
            raise ValueError(
                f"CarParams.cowl_u: {self.cowl_u}, windscreen_u {self.windscreen_u}, roof_peak_u "
                f"{self.roof_peak_u}, roof_end_u {self.roof_end_u} and hatch_u {self.hatch_u} are not in increasing order"
            )
        if self.bed_u is not None and self.hatch_u >= self.bed_u:
            raise ValueError(
                f"CarParams.hatch_u ({self.hatch_u}) must be below bed_u ({self.bed_u}) for a pickup"
            )
        self._validate_lamps()

    def _validate_lamps(self) -> None:
        """An explicit lamp centre must land on the face it is drawn on; None derives a centre that does."""
        half = self.width / 2
        faces = (
            ("headlamp_center", self.headlamp_center, "front", self.nose_half, max(self.nose_top, self.hood_front),
             self.bumper_bottom_front),
            ("taillamp_center", self.taillamp_center, "rear", self.tail_half, max(self.hatch_height, self.tail_top),
             self.bumper_bottom_rear),
        )
        for name, centre, face, half_ratio, top, bottom in faces:
            if centre is None:
                continue
            lateral, height = centre
            if height >= top:
                other = "hatch_height" if face == "rear" else "hood_front"
            elif height <= bottom:
                other = f"bumper_bottom_{face}"
            elif lateral <= 0 or lateral > 0.98 * half * half_ratio:
                other = "tail_half" if face == "rear" else "nose_half"
            else:
                continue
            raise ValueError(
                f"CarParams.{name} ({lateral}, {height}) misses the {face} face that {other} leaves; "
                f"set {name} to None to derive it from the profile"
            )


@dataclass
class Car(Vehicle):
    """A built car: its measurements and its rigid parts. Vehicle is its shared shape, so a client treating every
    vehicle alike (posing it, merging it for a crowd) can take a Car without knowing the car's own options."""

    params: CarParams

    def part(self, name: str) -> Part:
        return next(p for p in self.parts if p.name == name)

    @property
    def palette(self) -> dict:
        """The shared palette, plus a material for each hex livery and the two beacon colours."""
        extra = {}
        for k, (mat, _) in enumerate(self.params.livery):
            if _is_colour(mat):
                extra[f"livery{k}"] = (mat, 0.35, 0.0)
        if self.params.lightbar:
            first, second = self.params.lightbar_colours
            extra["beacon_a"] = (first, 0.25, 0.0)
            extra["beacon_b"] = (second, 0.25, 0.0)
        return {**PALETTE, **extra}

    @property
    def landmarks(self) -> dict:
        """Named three-dimensional points on the car, for registering a drawing by keypoints.

        The names are ``wheel_front_left``, ``wheel_front_right``, ``wheel_rear_left``,
        ``wheel_rear_right`` (the wheel centres), ``nose`` and ``tail`` (the middle of each
        end), ``windscreen_foot`` and ``windscreen_top``, ``rear_window_top`` and
        ``rear_window_foot`` (the middle of each edge of the glass), ``roof`` (the highest
        point) and ``mirror_left`` and ``mirror_right`` (where each door mirror meets the
        door; absent when the car has no mirrors). All are in car coordinates: metres, Y up,
        the front at +X, the right side at +Z.
        """
        return _landmarks(self.params, self.parts)

    def pose(self, doors=0.0, hood=0.0, hatch=0.0, wheel_turn=0.0, steer=0.0, travel=None) -> dict:
        """Each part's (position, quaternion xyzw) so that car-space vertices land in their posed place.

        doors, hood, hatch: 0 shut to 1 fully open (doors may be a dict by part name). wheel_turn: radians the
        wheels have rolled. steer: radians the front wheels turn, positive to the left. travel: metres each wheel
        rises from its rest height, in the order the wheels appear in parts.
        """
        out = {}
        lift = iter(travel if travel is not None else ())
        for p in self.parts:
            if p.kind == "door":
                q = _axis_angle(p.axis, np.radians(p.open_angle) * (doors.get(p.name, 0.0) if isinstance(doors, dict) else doors))
            elif p.kind in ("hood", "hatch"):
                q = _axis_angle(p.axis, np.radians(p.open_angle) * (hood if p.kind == "hood" else hatch))
            elif p.kind == "wheel":
                q = _axis_angle(np.array([0.0, 0.0, 1.0]), -wheel_turn)
                if p.steer:
                    q = _quat_mul(_axis_angle(np.array([0.0, 1.0, 0.0]), steer), q)
            else:
                q = np.array([0.0, 0.0, 0.0, 1.0])
            offset = p.pivot - _rotate(q, p.pivot)
            if p.kind == "wheel" and travel is not None:
                offset = offset + np.array([0.0, float(next(lift, 0.0)), 0.0])
            out[p.name] = (offset, q)
        return out


# --- markers on the car --------------------------------------------------------------------------------------


def _landmarks(p: CarParams, parts) -> dict:
    """The car's named landmarks, in car coordinates (see :attr:`Car.landmarks`).

    Wheels, glass edges and mirrors come from the measurements, so they move with the car; the nose, the
    tail and the roof are read off the built mesh, so a pickup's tailgate or a different profile still
    lands on the surface.
    """
    axles = (p.length / 2 - p.front_overhang, p.length / 2 - p.front_overhang - p.wheelbase)
    out = {}
    for x, end in zip(axles, ("front", "rear")):
        for side, sign in (("left", -1.0), ("right", 1.0)):
            out[f"wheel_{end}_{side}"] = np.array([x, p.wheel_radius, sign * p.track / 2])
    out.update(_landmarks_on_the_centreline(p))

    vertices = [np.asarray(mesh.positions, float) for part in parts for mesh in part.pieces.values()]
    if not vertices:
        return out
    v = np.concatenate(vertices, axis=0)
    middle = v[np.abs(v[:, 2]) <= 0.08]  # the centre plane, where the nose, the tail and the roof are
    if len(middle):
        # The middle of a rounded end: the mean of the vertices on its frontmost (or rearmost) line.
        front, back = middle[:, 0].max(), middle[:, 0].min()
        out["nose"] = middle[middle[:, 0] >= front - 0.02].mean(axis=0)
        out["tail"] = middle[middle[:, 0] <= back + 0.02].mean(axis=0)
    out["roof"] = v[v[:, 1].argmax()]
    return out


def _landmarks_on_the_centreline(p: CarParams) -> dict:
    """Where the windscreen and the rear window meet the roof and the body, on the centre plane."""
    def at(u):
        top = _profiles(p, np.array([u]))[0][0]
        x = (p.length / 2 - u * p.length) * (1 - (p.nose_bulge + p.tail_bulge) / p.length)
        x += (p.tail_bulge - p.nose_bulge) / 2  # the loft's own shift, so the point sits on the skin
        return np.array([x, float(top), 0.0])

    out = {
        "windscreen_foot": at(p.cowl_u),
        "windscreen_top": at(p.windscreen_u),
        "rear_window_top": at(p.roof_end_u),
        "rear_window_foot": at(p.hatch_u),
    }
    if p.mirrors:  # the foot of each mirror, where its stalk meets the door
        u = min(p.cowl_u + 0.05, 1.0)
        top, bottom, halfw, belt, roof = (float(q[0]) for q in _profiles(p, np.array([u])))
        section = _section(top, bottom, halfw, belt, roof)
        z = float(np.interp(p.belt_front + 0.01, [y for _, y in section], [s for s, _ in section]))
        for side, sign in (("left", -1.0), ("right", 1.0)):
            out[f"mirror_{side}"] = np.array([at(u)[0], p.belt_front + 0.01, sign * (z - 0.01)])
    return out


# --- curves and small geometry helpers ---------------------------------------------------------------------


def _pchip(xk, yk, x):
    """Monotone cubic through (xk, yk): smooth, and it never overshoots between control points."""
    xk, yk, x = np.asarray(xk, float), np.asarray(yk, float), np.asarray(x, float)
    h, d = np.diff(xk), np.diff(yk) / np.diff(xk)
    m = np.zeros(len(xk))
    m[0], m[-1] = d[0], d[-1]
    for k in range(1, len(xk) - 1):
        if d[k - 1] * d[k] > 0:
            w1, w2 = 2 * h[k] + h[k - 1], h[k] + 2 * h[k - 1]
            m[k] = (w1 + w2) / (w1 / d[k - 1] + w2 / d[k])
    i = np.clip(np.searchsorted(xk, x, side="right") - 1, 0, len(xk) - 2)
    t = (x - xk[i]) / h[i]
    h00, h10, h01, h11 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, -2 * t**3 + 3 * t**2, t**3 - t**2
    return h00 * yk[i] + h10 * h[i] * m[i] + h01 * yk[i + 1] + h11 * h[i] * m[i + 1]


def _axis_angle(axis, angle) -> np.ndarray:
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return np.concatenate([axis * np.sin(angle / 2), [np.cos(angle / 2)]])


def _quat_mul(a, b) -> np.ndarray:
    (ax, ay, az, aw), (bx, by, bz, bw) = a, b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def _mesh(verts, tris) -> Mesh:
    return Mesh(positions=np.asarray(verts, np.float32), faces=np.asarray(tris, np.uint32)).recompute_normals()


def _is_colour(value) -> bool:
    """Whether a livery entry names an sRGB hex colour rather than a material of the palette."""
    return isinstance(value, str) and value.startswith("#")


def _box(center, size, yaw=0.0, pitch=0.0):
    """Vertices and triangles of a box; yaw turns it about Y, pitch about Z."""
    sx, sy, sz = np.asarray(size, float) / 2
    v = np.array([[x, y, z] for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)])
    cy, syw, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    v = v @ np.array([[cp, sp, 0], [-sp, cp, 0], [0, 0, 1]]) @ np.array([[cy, 0, -syw], [0, 1, 0], [syw, 0, cy]])
    q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return v + center, [t for a, b, c, d in q for t in ((a, b, c), (a, c, d))]


def _revolve(profile, segments, side):
    """A closed (radius, offset) profile turned about the Z axis; offset grows toward the outside (side = +-1)."""
    a = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    n = len(profile)
    v = np.array([[r * np.cos(t), r * np.sin(t), side * o] for t in a for r, o in profile])
    tris = []
    for s in range(segments):
        for k in range(n):
            i0, i1 = s * n + k, s * n + (k + 1) % n
            j0, j1 = ((s + 1) % segments) * n + k, ((s + 1) % segments) * n + (k + 1) % n
            tris += [(i0, j0, j1), (i0, j1, i1)] if side > 0 else [(i0, j1, j0), (i0, i1, j1)]
    return v, tris


# --- the body ------------------------------------------------------------------------------------------------

# Half a section, from the bottom centre round the side to the roof centre: 12 points, so 11 bands of faces.
# Bands: 0 floor, 1 tuck, 2 rocker, 3 lower side, 4 upper side, 5 shoulder, 6 lower glass, 7 upper glass,
# 8 roof edge, 9 roof, 10 roof centre.
HALF = 12
RING = 2 * HALF - 2


def _section(top, bottom, half, belt, roof, crown=0.0, fin=0.0, fin_width=0.22):
    """Half a section, with the outer part raised into a front wing (`crown`) or a rear fin (`fin`). The crown
    lifts the upper side below the belt, so the hood stays at its middle height; the fin lifts a thin ridge along
    the outer edge above the deck, full height at its crest and falling fast inboard."""
    body, upper = belt - bottom, top - belt
    pts = [(0, bottom), (0.62 * half, bottom), (0.86 * half, bottom + 0.035 * body),
           (0.96 * half, bottom + 0.16 * body), (half, bottom + 0.48 * body), (0.985 * half, belt - 0.14 * body),
           (0.95 * half, belt - 0.01 * body), (0.55 * 0.95 * half + 0.45 * roof, belt + 0.45 * upper),
           (roof, top - 0.20 * upper), (0.80 * roof, top - 0.06 * upper), (0.42 * roof, top - 0.012 * upper),
           (0, top)]
    if not crown and not fin:
        return pts
    s = np.abs(np.array([z for z, _ in pts], float))
    y = np.array([h for _, h in pts], float)
    r = np.clip(s / max(half, 1e-9), 0.0, 1.0)
    lift = np.zeros(len(pts))
    if crown:
        # The wing is the outer shoulder: it rises to the hood's top line plus the crown, and the raise falls
        # away inboard so a step is left between the ridge and the hood, whose centre keeps its own line.
        w = np.clip((r - 0.72) / 0.20, 0.0, 1.0)
        w = w * w * (3.0 - 2.0 * w)
        below = y <= belt
        lift += crown * w * below
        crest = top + crown
        shoulder = np.clip((y - (belt - 0.145 * body)) / (0.005 * body), 0.0, 1.0)
        lift += np.maximum(crest - (y + lift), 0.0) * shoulder * below
    if fin:
        # A thin ridge along the outer edge: its crest, at the shoulder, takes the full height and the slope inboard is steep.
        width = max(fin_width, 1e-3)
        w = np.clip((r - (1.0 - width)) / width, 0.0, 1.0)
        w = w * w * (3.0 - 2.0 * w)
        above = y >= belt - 0.02 * body
        if above.any() and w[above].max() > 0:
            w = w / w[above].max()
        lift += fin * w * above
    return [(z, h + d) for (z, _), h, d in zip(pts, y, lift)]



def _stations(p: CarParams, axles):
    """Section positions as fractions of the length: denser at the ends, plus a fan over each wheel arch and one
    at every edge between regions, so pillars and panel gaps fall on a section."""
    sections = max(8, int(round(p.sections * p.detail)))
    u = 0.5 - 0.5 * np.cos(np.pi * np.linspace(0, 1, sections))
    bw = p.b_pillar_width / 2 / p.length
    u = np.concatenate([u, [p.cowl_u - 0.01, p.cowl_u + 0.01, p.windscreen_u, p.b_pillar_u - bw, p.b_pillar_u,
                            p.b_pillar_u + bw, p.c_pillar_u, p.roof_end_u - 0.01, p.hatch_u]])
    R = p.wheel_radius + p.arch_gap
    for xa in axles:
        ua = (p.length / 2 - xa) / p.length
        u = np.concatenate([u, ua + R * np.sin(np.linspace(-np.pi / 2, np.pi / 2, 9)) / p.length,
                            [ua - (R + 0.02) / p.length, ua + (R + 0.02) / p.length]])
    u = np.sort(u)
    edges = np.isin(u, [p.cowl_u - 0.01, p.cowl_u + 0.01, p.windscreen_u, p.b_pillar_u - bw, p.b_pillar_u,
                        p.b_pillar_u + bw, p.c_pillar_u, p.roof_end_u - 0.01, p.hatch_u])
    keep = np.ones(len(u), bool)
    for k in range(1, len(u)):  # drop a section too close to the one kept before it, unless it is a region edge
        last = np.nonzero(keep[:k])[0][-1]
        if u[k] - u[last] < 0.004:
            keep[k if not edges[k] or edges[last] else last] = False
    keep[[0, -1]] = True
    return u[keep]


def _profiles(p: CarParams, u):
    half = p.width / 2
    top = _pchip([0, 0.01, 0.04, p.cowl_u, p.windscreen_u, p.roof_peak_u, p.roof_end_u, p.hatch_u, 1],
                 [p.nose_top, p.nose_top + p.nose_blunt * (p.hood_front - p.nose_top), p.hood_front, p.cowl_height, p.height - 0.015, p.height,
                  p.height - p.roof_end_drop, p.hatch_height, p.tail_top], u)
    fo, ro = p.front_overhang / p.length, 1 - (p.front_overhang + p.wheelbase) / p.length
    bottom = _pchip([0, 0.4 * fo, 1 - 0.6 * ro, 1], [p.bumper_bottom_front, p.sill, p.sill, p.bumper_bottom_rear], u)
    halfw = _pchip([0, 0.05, 0.15, 0.85, 0.95, 1], [p.nose_half * half, 0.97 * half, half, half, 0.97 * half,
                                                    p.tail_half * half], u)
    g = np.clip((u - (p.cowl_u - 0.03)) / 0.04, 0, 1)  # 0 over the hood, 1 under the glass
    belt_g = np.interp(u, [p.cowl_u, p.roof_end_u], [p.belt_front, p.belt_rear])
    belt = np.minimum((1 - g) * (top - p.hood_crown) + g * belt_g, top - 0.05)
    roof = (1 - g) * 0.80 * halfw + g * (1 - p.tumblehome) * halfw
    return top, bottom, halfw, belt, roof


def _rounded(x, s, halfw, p: CarParams, zone=0.5):
    """Pull points near each end toward the middle, the more the further they are from the centre line."""
    r = np.clip(np.abs(s) / np.maximum(halfw, 1e-6), 0, 1) ** p.round_power
    out = x.copy()
    for end, amount, sign in ((p.length / 2, p.round_front, -1), (-p.length / 2, p.round_rear, 1)):
        d = (x - end) * sign
        m = (d >= 0) & (d < zone)
        out[m] = end + sign * (amount * r[m] + d[m] * (1 - amount * r[m] / zone))
    return out


def _body_grid(p: CarParams, axles):
    u = _stations(p, axles)
    top, bottom, halfw, belt, roof = _profiles(p, u)
    S = len(u)
    crown = np.zeros(S)
    if p.fender_crown:
        t = np.clip(u / max(p.fender_crown_u, 1e-6), 0.0, 1.0)
        crown = p.fender_crown * (1.0 - t * t * (3.0 - 2.0 * t))
    fin = np.zeros(S)
    if p.fin_height:
        t = np.clip((u - p.fin_start_u) / max(1.0 - p.fin_start_u, 1e-6), 0.0, 1.0)
        fin = p.fin_height * (t * t * (3.0 - 2.0 * t))
    P = np.zeros((S, RING, 3))
    for i in range(S):
        h = _section(top[i], bottom[i], halfw[i], belt[i], roof[i], crown[i], fin[i], p.fin_width)
        full = h + [(-s, y) for s, y in reversed(h[1:-1])]
        P[i, :, 2] = [s for s, _ in full]
        P[i, :, 1] = [y for _, y in full]
        P[i, :, 0] = p.length / 2 - u[i] * p.length
    P[..., 0] = _rounded(P[..., 0], P[..., 2], halfw[:, None], p)
    # Leave room for the domes that close the ends, so the car keeps its length.
    P[..., 0] = P[..., 0] * (1 - (p.nose_bulge + p.tail_bulge) / p.length) + (p.tail_bulge - p.nose_bulge) / 2
    # Wheel arches: raise every point that falls inside the arch circle onto it.
    R = p.wheel_radius + p.arch_gap
    raised = np.zeros(P.shape[:2], bool)
    for xa in axles:
        dx = P[..., 0] - xa
        inside = np.abs(dx) < R
        arch = p.wheel_radius + np.sqrt(np.clip(R**2 - dx**2, 0, None))
        m = inside & (P[..., 1] < arch)
        P[..., 1] = np.where(m, arch, P[..., 1])
        raised |= m
    return u, P, raised, halfw


def _hj(k):
    """Ring index to its place in the half section, 0 at the bottom centre to HALF - 1 at the roof centre."""
    k %= RING
    return k if k < HALF else RING - k


def _band(j):
    """The band (0-10) of the face that starts at ring index j and goes to j + 1."""
    return min(_hj(j), _hj(j + 1))


def _body_faces(p: CarParams, u, P, raised):
    """Triangles of the loft, each with a material and a part."""
    S = len(u)
    verts = P.reshape(-1, 3)
    def vid(i, j):
        return i * RING + j % RING
    tris, mats, parts, bands = [], [], [], []
    for i in range(S - 1):
        um = (u[i] + u[i + 1]) / 2
        for j in range(RING):
            b = _band(j)
            if p.bed_u is not None and um >= p.bed_u and b >= 7:
                continue  # the bed is open: only its sides and the rails on them
            side = "r" if P[i, j % RING, 2] + P[i, (j + 1) % RING, 2] > 0 else "l"
            # A material per triangle, from its centroid, so a slanted edge like the A-pillar steps half as coarsely.
            h0, h1 = _hj(j), _hj(j + 1)
            # The quad's diagonal is mirrored on the other half of the ring, so both sides of the car match.
            far = j >= HALF - 1
            va, vb = ((2 * h0 + h1) / 3, (h0 + 2 * h1) / 3) if far else ((h0 + 2 * h1) / 3, (2 * h0 + h1) / 3)
            pair = [_region(p, um, b, (2 * u[i] + u[i + 1]) / 3, va), _region(p, um, b, (u[i] + 2 * u[i + 1]) / 3, vb)]
            part = "body"
            if raised[i, j] and raised[i, (j + 1) % RING] and raised[i + 1, j] and raised[i + 1, (j + 1) % RING]:
                pair = ["liner", "liner"]
            if b in range(2, 8):
                if p.cowl_u + 0.01 <= um < p.b_pillar_u:
                    part = f"door_f{side}"
                elif p.b_pillar_u <= um < p.c_pillar_u:
                    part = f"door_r{side}"
            if 0.035 <= um < p.cowl_u - 0.005 and b >= 6:
                part = "hood"
            if um >= p.roof_end_u - 0.01 and b >= 8 and p.bed_u is None:  # a pickup's cab keeps its rear window
                part = "hatch"
            a, c, d, e = vid(i, j), vid(i, j + 1), vid(i + 1, j + 1), vid(i + 1, j)
            tris += [(a, c, e), (c, d, e)] if far else [(a, c, d), (a, d, e)]
            mats += pair
            parts += [part, part]
            bands += [b, b]
    # Close each end: copies of the end ring shrinking toward its middle, then a fan. Seen from above the end
    # keeps the rounding of the corners (a cone would come to a point), and the bulge pushes its middle out a
    # little, flat in the centre. The nose and tail are bumper paint.
    verts = list(verts)
    U, J = list(np.repeat(u, RING)), list(np.tile(np.arange(RING), S))
    for i, sign, bulge in ((0, 1, p.nose_bulge), (S - 1, -1, p.tail_bulge)):
        ring = P[i]
        c = np.array([ring[:, 0].max() if sign > 0 else ring[:, 0].min(), (ring[:, 1].min() + ring[:, 1].max()) / 2, 0.0])
        outer = [vid(i, j) for j in range(RING)]
        wide = np.abs(ring[:, 2]).max()
        pull = np.abs(c[0] - ring[np.abs(ring[:, 2]).argmax(), 0])  # how far the corners sit behind the middle
        for k in (0.8, 0.6, 0.4, 0.2, 0.0):
            inner = []
            for j in range(RING if k else 1):
                q = c + k * (ring[j] - c)
                q[0] = c[0] - sign * pull * (abs(q[2]) / wide) ** p.round_power + sign * bulge * (1 - k**4)
                verts.append(q)
                U.append(float(i > 0))
                J.append(j)
                inner.append(len(verts) - 1)
            for j in range(RING):
                o0, o1, n0, n1 = outer[j], outer[(j + 1) % RING], inner[j % len(inner)], inner[(j + 1) % len(inner)]
                quad = [(n0, n1, o1), (n0, o1, o0)] if sign > 0 else [(o0, o1, n1), (o0, n1, n0)]
                for t in quad if k else quad[1:] if sign > 0 else quad[:1]:
                    tris.append(t)
                    mats.append("paint")
                    tailgate = p.bed_u is not None and sign < 0 and min(verts[v][1] for v in t) > p.bed_floor - 0.06
                    parts.append("hatch" if tailgate else "body")
                    bands.append(-1)
            outer = inner
    verts = np.array(verts)
    tris = np.array(tris)
    # Outward normals: the enclosed volume must be positive.
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0:
        tris = tris[:, ::-1]
    return verts, tris, np.array(mats), np.array(parts), np.array(bands), (np.array(U), np.array(J))


def _region(p: CarParams, u, b, ut, v):
    """The material of a triangle whose quad sits at length fraction u in band b; ut and v are the triangle's own
    centroid along the car and around the section (in bands), for the one edge that runs slanted."""
    if b <= 1:
        return "underbody"
    if b == 2 and p.cladding:
        return "trim"
    if u < p.cowl_u - 0.01:
        # A wrapping screen runs a little ahead of the cowl, onto the upper side at the A-pillar's foot.
        if p.windscreen_wrap > 0 and b in (5, 6, 7) and u >= p.cowl_u - 0.01 - 0.06 * p.windscreen_wrap:
            return "glass"
        return "paint"
    if b <= 4:
        return "paint"
    if b == 5 and not (p.windscreen_wrap and u < p.windscreen_u):
        return "paint"
    if p.roof == "black":
        roof = "black"
        pillar = "black" if p.black_pillars else "paint"
    elif p.roof_paint:
        roof = "roof"
        pillar = "roof" if p.roof_pillars else "paint"
    else:
        roof = "paint"
        pillar = "black" if p.black_pillars else "paint"
    if u < p.windscreen_u:
        # Beside the windscreen the side glass sits under the A-pillar, a line that climbs from the belt to the roof.
        t = (ut - p.cowl_u) / (p.windscreen_u - p.cowl_u)
        if b == 5 and p.windscreen_wrap > 0 and t < 0.5 * p.windscreen_wrap:
            return "glass"  # the screen bends onto the upper side at its lower corner
        # At the roof the side glass starts at the roof itself; the limit keeps the line from dividing by zero.
        edge = 6 + 2 * (t - p.a_pillar_foot) / max(1 - p.a_pillar_foot, 1e-9) - 0.25
        # A wrapping screen bends the line down at its foot, onto the upper side near the lower corners.
        edge -= 1.5 * p.windscreen_wrap * max(0.0, 1.0 - t) ** 2
        return "glass" if b >= 8 or v < edge else pillar
    if u < p.roof_end_u:
        if b >= 8:
            return roof
        if u >= p.c_pillar_u or abs(u - p.b_pillar_u) < p.b_pillar_width / 2 / p.length:
            return pillar
        return "glass"
    if u < p.hatch_u:
        return "glass" if b >= 8 else pillar
    return "paint"


# --- decals --------------------------------------------------------------------------------------------------


def _raycast(origins, direction, verts, tris, batch=128):
    """Distance to the nearest triangle along direction for each origin (inf where it misses), and its index."""
    if len(origins) > batch:
        parts = [_raycast(origins[i:i + batch], direction, verts, tris, batch) for i in range(0, len(origins), batch)]
        return np.concatenate([t for t, _ in parts]), np.concatenate([k for _, k in parts])
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    e1, e2 = b - a, c - a
    pv = np.cross(direction, e2)
    det = np.einsum("ij,ij->i", e1, pv)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
    tv = origins[:, None, :] - a[None]
    uu = np.einsum("pij,ij->pi", tv, pv) * inv
    qv = np.cross(tv, e1[None])
    vv = (qv @ direction) * inv
    t = np.einsum("pij,ij->pi", qv, e2) * inv
    hit = ok & (uu >= 0) & (vv >= 0) & (uu + vv <= 1) & (t > 0)
    t = np.where(hit, t, np.inf)
    k = t.argmin(1)
    return t[np.arange(len(origins)), k], k


def _split(outline, metres=1.0, step=0.04, least=4):
    """Triangulate a flat outline, then split each triangle k x k times so its edges are about `step` long
    (`metres` is the size of one unit of the outline). Returns the points and the triangles."""
    flat = np.asarray(outline, float)
    pts2, tri = [], []
    for t3 in _triangulate(flat):
        a2, b2, c2 = flat[list(t3)]
        longest = max(np.linalg.norm((q - r) * metres) for q, r in ((a2, b2), (b2, c2), (c2, a2)))
        k = int(np.clip(longest / step, least, 40))
        ids = {}
        for i in range(k + 1):
            for j in range(k + 1 - i):
                ids[i, j] = len(pts2)
                pts2.append(a2 + (b2 - a2) * i / k + (c2 - a2) * j / k)
        for i in range(k):
            for j in range(k - i):
                tri.append((ids[i, j], ids[i + 1, j], ids[i, j + 1]))
                if i + j < k - 1:
                    tri.append((ids[i + 1, j], ids[i + 1, j + 1], ids[i, j + 1]))
    return np.array(pts2), np.array(tri)


def _span(poly, at):
    """Where the line through `at` on its first axis crosses an outline: the lowest and the highest crossing on
    the second axis, or None when it misses."""
    lo, hi = poly, np.roll(poly, -1, axis=0)
    cross = (lo[:, 0] - at) * (hi[:, 0] - at) < 0
    if not cross.any():
        return None
    y = lo[cross, 1] + (at - lo[cross, 0]) / (hi[cross, 0] - lo[cross, 0]) * (hi[cross, 1] - lo[cross, 1])
    return y.min(), y.max()


def _prism(outline, lo, hi):
    """A flat outline (u, v) made solid between two offsets along w: the face at `hi`, its back at `lo` and the
    wall between them, each with corners of its own so the edges stay sharp. Returns (u, v, w) and triangles."""
    q = np.asarray(outline, float)
    if np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]) < 0:
        q = q[::-1]
    n = len(q)
    top, back = np.column_stack([q, np.full(n, hi)]), np.column_stack([q, np.full(n, lo)])
    face = _triangulate(q)
    wall = [t for i in range(n) for j in [(i + 1) % n] for t in ((2 * n + i, 3 * n + i, 3 * n + j), (2 * n + i, 3 * n + j, 2 * n + j))]
    return np.concatenate([top, back, top, back]), face + [(n + c, n + b, n + a) for a, b, c in face] + wall


def _drape(outline, metres, origin, across, up, toward, verts, tris, lift, step=0.03):
    """Lay a flat outline on a mesh: split it small, put each point at origin + u * across + v * up and drop it
    along `toward` onto the mesh, `lift` short of it. A point past the mesh's edge misses it and takes its
    triangles with it. Returns the points' own (u, v), the points and the triangles, or None."""
    flat, tri = _split(outline, metres, step=step, least=1)
    o = origin + np.outer(flat[:, 0], across) + np.outer(flat[:, 1], up)
    t, _ = _raycast(o, toward, verts, tris)
    ok = np.isfinite(t)
    tri = (np.cumsum(ok) - 1)[tri[ok[tri].all(1)]]
    if not len(tri):
        return None
    flat, pts = flat[ok], o[ok] + (t[ok] - lift)[:, None] * toward
    if np.dot(np.cross(pts[tri[0, 1]] - pts[tri[0, 0]], pts[tri[0, 2]] - pts[tri[0, 0]]), toward) > 0:
        tri = tri[:, ::-1]
    return flat, pts, tri


def _slabs(outline, width):
    """Cut an outline into pieces no wider than `width` along its first axis. A long thin shape then triangulates
    into compact triangles instead of slivers as long as itself, which split into thousands."""
    poly = np.asarray(outline, float)
    lo, hi = poly[:, 0].min(), poly[:, 0].max()
    n = max(1, int(np.ceil((hi - lo) / width)))

    def clip(pts, bound, sign):  # keep what lies on the side where sign * (x - bound) <= 0
        out = []
        for a, b in zip(pts, np.roll(pts, -1, axis=0)):
            da, db = sign * (a[0] - bound), sign * (b[0] - bound)
            if da <= 0:
                out.append(a)
            if da * db < 0:
                out.append(a + (b - a) * da / (da - db))
        return np.array(out).reshape(-1, 2)

    pieces = [clip(clip(poly, lo + (hi - lo) * i / n, -1), lo + (hi - lo) * (i + 1) / n, 1) for i in range(n)]
    return [q for q in pieces if len(q) >= 3]


def _lamp_centers(p: CarParams):
    """The headlamp's and taillamp's (lateral, height), derived from the profile when they are None."""
    half = p.width / 2
    if p.headlamp_center is not None:
        head = tuple(p.headlamp_center)
    elif p.headlamp == "round_pod":
        # The pod sits on the front of each wing's tip. Take the nose section and keep the whole chrome ring
        # inside the face that looks forward, just under the wing's crest and within the nose's width: a ring
        # that runs past that face would miss the skin and the decal would be dropped.
        top, bottom, halfw, belt, roof = _profiles(p, np.array([0.0]))
        nose = _section(top[0], bottom[0], halfw[0], belt[0], roof[0], p.fender_crown, 0.0, p.fin_width)
        z = np.abs(np.array([q[0] for q in nose], float))
        h = np.array([q[1] for q in nose], float)
        ring = 1.18 * p.headlamp_size[1] / 2  # the chrome ring, the widest layer of the pod
        cy = max(0.0, 0.985 * halfw[0] - ring)  # its outer edge at the shoulder that carries the wing
        span = np.arange(5, HALF)  # the shoulder and the face's top, not the underside
        span = span[(z[span] >= cy - ring) & (z[span] <= cy + ring)]
        ceiling = h[span].min() if len(span) else top[0]
        head = (cy, ceiling - ring - 0.01)
    else:
        head = (0.63 * half, p.hood_front - 0.07)
    if p.taillamp_center is not None:
        tail = tuple(p.taillamp_center)
    elif p.taillamp == "fin":
        # Tall and narrow, in the middle of the fin: its top reaches the ridge, which is half the fin's height there.
        h = 0.85 * p.taillamp_size[1]  # half the height the fin style draws
        crest = min(p.belt_rear, p.tail_top - 0.05) + 0.5 * p.fin_height
        tail = (0.89 * p.tail_half * half, crest - h - 0.01)
    else:
        tail = (0.74 * half, p.tail_top - 0.09)
    return tuple(head), tuple(tail)



def _grille_box(p: CarParams):
    """The grille's (half-width, bottom, top); derived from the nose when it is None, wider for a full-width unit."""
    if p.grille is not None:
        gw, g0, g1 = p.grille
    else:
        gw, g0, g1 = 0.675 * p.width / 2, 0.38 * p.nose_top, 0.62 * p.nose_top
    if p.grille_span == "full_width":
        gw = 0.94 * p.width / 2
    return gw, g0, g1


def _grille_rect(p: CarParams, verts, tris, front_cap):
    """The grille's (half-width, bottom, top), fitted to the nose when its size is derived.

    A full-width unit is as wide as the body, which is wider than the rounded nose of a
    narrow car: its corners then miss the front face and the whole grille is dropped (or
    ``_decals`` raises "grille misses the front face"). Fit the layout to the faces that
    look forward, so every point of the rectangle lands on one, whatever ``nose_half`` is.
    """
    gw, g0, g1 = _grille_box(p)
    if p.grille is not None:
        return gw, g0, g1  # the caller sized it: use it as given
    # The bar style lays a trapezoid 6% wider at its top edge.
    reach = 1.06 if not isinstance(p.grille_style, dict) and p.grille_style != "mesh" else 1.0
    gw = _fit_front_width(p, verts, tris, front_cap, gw * reach, g0, g1) / reach
    return gw, g0, g1


def _fit_front_width(p: CarParams, verts, tris, front_cap, half, g0, g1):
    """The widest half-width up to `half` whose rectangle of heights g0..g1 lies on the
    nose's end cap (front_cap, one flag per triangle), found by bisection with the same
    raycast `_decals` uses. A rounded flank also has a forward-tilted normal further back,
    so the cap membership, not the normal, says the point is on the face that looks ahead."""
    zs = np.linspace(-1.0, 1.0, 5)
    ys = np.linspace(g0, g1, 7)

    def fits(width):
        zz, yy = np.meshgrid(zs * width, ys)
        origins = np.column_stack([np.full(zz.size, p.length / 2 + 1), yy.ravel(), zz.ravel()])
        t, k = _raycast(origins, np.array([-1.0, 0.0, 0.0]), verts, tris)
        if not np.isfinite(t).all() or not front_cap[k].all():
            return False
        a, b, c = verts[tris[k, 0]], verts[tris[k, 1]], verts[tris[k, 2]]
        n = np.cross(b - a, c - a)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        return bool((n[:, 0] > 0.5).all())

    if not fits(0.0):
        return 0.0
    lo, hi = 0.0, half
    if fits(hi):
        return hi
    for _ in range(16):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if fits(mid) else (lo, mid)
    return lo


def _decals(p: CarParams, verts, tris, parts, corner_uv, bands):
    """Flat outlines projected onto the skin: (material, view, outline) -> (material, part, vertices, triangles)."""
    W, L = p.width, p.length
    # The faces of the nose's end cap: the only surface a grille or an end decal may land on.
    front_cap = (np.asarray(bands) < 0) & (verts[tris].mean(1)[:, 0] > 0)
    out = []

    def add(mat, view, outline, lift=0.006, close=None, frame=None, least=4, what="decal", step=0.04, partial=False):
        # The outline is split into small triangles, so the decal bends with the skin it lands on instead of
        # cutting through it. A frame (anchor on the skin, view direction, the
        # outline's own right axis, half-size, the outline's anchor, island) places an outline drawn in units of
        # its half-size as seen along that direction, and maps it whole into the island. With `partial`, the parts
        # of the outline that miss the skin are dropped instead of dropping the whole decal: a paint area that runs
        # the length of the car passes under the wheel arches and over the ends.
        outline, tri = _split(outline, np.array(frame[3:5]) if frame else 1.0, step=step,
                              least=1 if frame else least)
        if frame:
            anchor, d, right, a, bh, au, av, island = frame
            o = anchor + np.outer((outline[:, 0] - au) * a, right) - 1.5 * d
            o[:, 1] += (outline[:, 1] - av) * bh
        elif view in ("front", "rear"):
            sign = 1 if view == "front" else -1
            d = np.array([-sign, 0.0, 0.0])
            o = np.column_stack([np.full(len(outline), sign * (L / 2 + 1)), outline[:, 1], outline[:, 0]])
        else:  # "left" or "right": outline is (x, height)
            sign = 1 if view == "right" else -1
            d = np.array([0.0, 0.0, -sign])
            o = np.column_stack([outline[:, 0], outline[:, 1], np.full(len(outline), sign * (W / 2 + 1))])
        t, k = _raycast(o, d, verts, tris)
        if view in ("front", "rear"):
            # A decal meant for an end must land on a face that looks that way. Sideways hits are a mistake:
            # when not one point reaches the end's face, say which part missed instead of smearing it on a flank.
            sign = 1 if view == "front" else -1
            finite = np.isfinite(t)
            if finite.any():
                a, b, c = verts[tris[k, 0]], verts[tris[k, 1]], verts[tris[k, 2]]
                n = np.cross(b - a, c - a)
                n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
                on_face = finite & (sign * n[:, 0] > 0.5)
            else:
                on_face = finite
            if not on_face.any():
                raise ValueError(f"{what} misses the {view} face")
        if not np.isfinite(t).all():
            if not partial:
                return
            tri = tri[np.isfinite(t[tri]).all(axis=1)]
            if not len(tri):
                return
            used = np.unique(tri)
            index = np.full(len(o), -1, dtype=np.intp)
            index[used] = np.arange(len(used))
            o, t, k, outline = o[used], t[used], k[used], outline[used]
            tri = index[tri]
        pts = o + (t - lift)[:, None] * d
        owner = parts[k]
        names, counts = np.unique(owner, return_counts=True)
        # Texture coordinates: those of the skin under each point, by its barycentric weights.
        a, b, c = verts[tris[k, 0]], verts[tris[k, 1]], verts[tris[k, 2]]
        hit = o + t[:, None] * d
        v0, v1, v2 = b - a, c - a, hit - a
        d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
        d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
        den = np.where(np.abs(d00 * d11 - d01**2) > 1e-18, d00 * d11 - d01**2, 1.0)
        wb, wc = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
        uv = (1 - wb - wc)[:, None] * corner_uv[k, 0] + wb[:, None] * corner_uv[k, 1] + wc[:, None] * corner_uv[k, 2]
        if np.dot(np.cross(pts[tri[0, 1]] - pts[tri[0, 0]], pts[tri[0, 2]] - pts[tri[0, 0]]), d) > 0:
            tri = tri[:, ::-1]  # face the viewer, not the skin
        if frame:
            uv = _island(island, ((outline[:, 0] + 1) / 2 + 0.06) / 1.12, ((1 - outline[:, 1]) / 2 + 0.06) / 1.12)
        elif view in ("front", "rear"):  # the same projection the skin under it uses in its view's island
            Wv, Hv = p.width + VIEW_MARGIN[1], p.height + VIEW_MARGIN[2]
            uv = _island(view, (Wv / 2 - sign * pts[:, 2]) / Wv, (Hv - pts[:, 1]) / Hv)
        if close:  # a lamp's own island: its box (lateral 0-1, height 0-1), mirrored for the lamp on the other side
            name, (y0, z0, y1, z1), side = close
            uv = _island(name, (side * pts[:, 2] - y0) / (y1 - y0), (z1 - pts[:, 1]) / (z1 - z0))
        out.append((mat, str(names[counts.argmax()]), pts, tri, uv))

    def both(mat, view, outline, lift=0.006, close=None, what="decal"):
        add(mat, view, outline, lift, close and (*close, 1), what=what)
        add(mat, view, [(-a, b) for a, b in reversed(outline)], lift, close and (*close, -1), what=what)

    def lens(mat, view, outline, rim=0.72, core=0.34, about=None, island=None, what="decal"):
        """A lamp as a lit rim round a dark lens with a chrome core on top. The lens is the outline shrunk toward
        `about` (its middle by default): off-centre, the rim is wide on the far side and thin on the near one.
        The core is the outline shrunk again, or an outline of its own. With an island, the lamp is drawn there
        in close-up instead of in its view."""
        c = np.mean(outline, axis=0) if about is None else np.asarray(about, float)
        lo, hi = np.min(outline, axis=0), np.max(outline, axis=0)
        pad = 0.06 * (hi - lo)
        close = island and (island, (*(lo - pad), *(hi + pad)))
        both(mat, view, outline, close=close, what=what)
        both("black", view, [tuple(c + rim * (np.array(q) - c)) for q in outline], 0.009, close, what)
        if core:
            both("chrome", view, core if isinstance(core, list) else [tuple(c + core * (np.array(q) - c)) for q in outline],
                 0.012, close, what)

    def unit(shape, end, centre, size, yaw, island, lit, what="lamp"):
        """A lamp from a shape, on both sides of the car: at the front (end 1) or the rear (-1), its anchor where a
        look straight along the car meets the skin at `centre`, facing `yaw` degrees toward its side."""
        ang = np.radians(yaw)
        ahead = np.array([-end, 0.0, 0.0])
        for side in (1, -1):
            start = np.array([[end * (L / 2 + 1), centre[1], side * centre[0]]])
            t0, _ = _raycast(start, ahead, verts, tris)
            if not np.isfinite(t0[0]):
                raise ValueError(f"{what} misses the {'front' if end > 0 else 'rear'} face")
            d = np.array([-end * np.cos(ang), 0.0, -side * np.sin(ang)])
            right = np.array([-end * np.sin(ang), 0.0, side * np.cos(ang)])
            frame = (start[0] + t0[0] * ahead, d, right, size[0] / 2, size[1] / 2, *shape["anchor"], island)
            for k, (m, outline) in enumerate(shape["layers"]):
                add(lit if m == "lit" else m, "unit", outline, 0.006 + 0.002 * k, frame=frame, what=what)

    def pill(cx, cy, a, b):
        n = max(4, int(round(20 * p.detail)))
        return [(cx + a * np.sign(np.cos(v)) * abs(np.cos(v)) ** 0.5, cy + b * np.sign(np.sin(v)) * abs(np.sin(v)) ** 0.5)
                for v in np.linspace(0, 2 * np.pi, n, endpoint=False)]

    head = p.headlamp if isinstance(p.headlamp, dict) else None
    head_center, tail_center = _lamp_centers(p)
    if head:
        unit(head, 1, head_center, p.headlamp_size, p.headlamp_yaw, "headlamp", "lamp", what="headlamp")
    else:
        cy, cz = head_center
        a, bh = p.headlamp_size[0] / 2, p.headlamp_size[1] / 2
        if p.headlamp == "round_pod":
            # A round lamp with a chrome ring standing slightly proud of the skin, the lens set inside it.
            n = max(4, int(round(16 * p.detail)))
            s = np.linspace(0, 2 * np.pi, n, endpoint=False)
            for lift, mat, scale in ((0.009, "chrome", 1.18), (0.012, "black", 1.03), (0.015, "lamp", 0.86)):
                both(mat, "front", [(cy + scale * bh * np.cos(v), cz + scale * bh * np.sin(v)) for v in s],
                     lift, what="headlamp")
        else:
            if p.headlamp == "round":
                n = max(4, int(round(16 * p.detail)))
                eye = [(cy + bh * np.cos(s), cz + bh * np.sin(s)) for s in np.linspace(0, 2 * np.pi, n, endpoint=False)]
            elif p.headlamp == "rect":
                eye = [(cy - a, cz - bh), (cy + a, cz - bh), (cy + a, cz + bh), (cy - a, cz + bh)]
            elif p.headlamp == "bar":
                eye = [(cy - a, cz - bh / 3), (cy + a, cz - bh / 3), (cy + a, cz + bh / 3), (cy - a, cz + bh / 3)]
            else:  # almond: an ellipse drawn to a point on its inner side, toward the middle of the car
                n = max(4, int(round(20 * p.detail)))
                s = np.linspace(0, 2 * np.pi, n, endpoint=False)
                eye = [(cy + a * np.cos(v), cz + bh * np.sin(v) * (1 - 0.75 * max(0.0, -np.cos(v)))) for v in s]
            lens("lamp", "front", eye, island="headlamp", what="headlamp")
    if p.drl_bar:
        h, w = p.drl_height, p.drl_half_length
        add("lamp", "front", [(-w, h - 0.009), (w, h - 0.009), (w, h + 0.009), (-w, h + 0.009)], 0.010, what="drl")
    gw, g0, g1 = _grille_rect(p, verts, tris, front_cap)
    grille = p.grille_style if isinstance(p.grille_style, dict) else None
    if grille:
        # The shape is as tall as the grille. Its ends keep their proportions and its middle takes up the length.
        scale, ends = (g1 - g0) / 2 * grille["aspect"], grille["ends"]
        for k, (m, outline) in enumerate(grille["layers"]):
            if m == "lit" and not p.fog_rings:
                continue
            u, v = np.asarray(outline, float).T
            across = np.where(abs(u) < ends, u * (gw - (1 - ends) * scale) / ends, np.sign(u) * (gw - (1 - abs(u)) * scale))
            for slab in _slabs(np.column_stack([across, (g0 + g1) / 2 + v * (g1 - g0) / 2]), 0.12):
                add({"lit": "lamp", "chrome": "chrome"}.get(m, "trim"), "front", slab, 0.006 + 0.003 * k, least=1,
                    what="grille")
    elif p.grille_style == "mesh":
        # A chrome frame round a dark recess, crossed by an egg-crate of thin chrome bars: about four across
        # and ten down, both counts following detail.
        t = max(0.02, 0.14 * (g1 - g0))
        add("chrome", "front", [(-gw, g0), (gw, g0), (gw, g0 + t), (-gw, g0 + t)], 0.009, what="grille")
        add("chrome", "front", [(-gw, g1 - t), (gw, g1 - t), (gw, g1), (-gw, g1)], 0.009, what="grille")
        add("chrome", "front", [(-gw, g0 + t), (-gw + t, g0 + t), (-gw + t, g1 - t), (-gw, g1 - t)], 0.009, what="grille")
        add("chrome", "front", [(gw - t, g0 + t), (gw, g0 + t), (gw, g1 - t), (gw - t, g1 - t)], 0.009, what="grille")
        add("trim", "front", [(-gw + t, g0 + t), (gw - t, g0 + t), (gw - t, g1 - t), (-gw + t, g1 - t)],
            0.002, what="grille")
        across, down, bar = max(2, int(round(4 * p.detail))), max(3, int(round(10 * p.detail))), 0.004
        for k in range(1, down):
            z = -gw + t + (2 * gw - 2 * t) * k / down
            add("chrome", "front", [(z - bar, g0 + t), (z + bar, g0 + t), (z + bar, g1 - t), (z - bar, g1 - t)],
                0.005, least=1, what="grille", step=0.12)
        for k in range(1, across):
            y = g0 + t + (g1 - g0 - 2 * t) * k / across
            add("chrome", "front", [(-gw + t, y - bar), (gw - t, y - bar), (gw - t, y + bar), (-gw + t, y + bar)],
                0.005, least=1, what="grille", step=0.12)
    else:
        add("trim", "front", [(-gw, g0), (gw, g0), (gw * 1.06, g1), (-gw * 1.06, g1)], 0.003, what="grille")
        if p.fog_rings:
            lens("lamp", "front", pill(0.74 * gw, (g0 + g1) / 2, 0.20 * gw, 0.36 * (g1 - g0)), rim=0.78, core=0.0,
                 what="fog lamp")
    add("plate", "front", [(-0.26, 0.47), (0.26, 0.47), (0.26, 0.59), (-0.26, 0.59)], what="number plate")
    tail = p.taillamp if isinstance(p.taillamp, dict) else None
    if tail:
        unit(tail, -1, tail_center, p.taillamp_size, p.taillamp_yaw, "taillamp", "tail", what="taillamp")
    elif p.taillamp == "fin":
        # Tall and narrow, standing at the rear corner.
        w, h = 0.5 * p.taillamp_size[0] / 2, 1.7 * p.taillamp_size[1] / 2
        cy, cz = tail_center
        lens("tail", "rear", [(cy - w, cz - h), (cy + w, cz - h), (cy + w, cz + h), (cy - w, cz + h)],
             island="taillamp", what="taillamp")
    elif p.taillamp == "block":
        cy, cz = tail_center
        a, bh = p.taillamp_size[0] / 2, p.taillamp_size[1] / 2
        lens("tail", "rear", [(cy - a, cz - bh), (cy + a, cz - bh), (cy + a, cz + bh), (cy - a, cz + bh)],
             island="taillamp", what="taillamp")
    else:
        lens("tail", "rear", pill(*tail_center, p.taillamp_size[0] / 2, p.taillamp_size[1] / 2), island="taillamp",
             what="taillamp")
    add("plate", "rear", [(-0.26, 0.52), (0.26, 0.52), (0.26, 0.64), (-0.26, 0.64)], what="number plate")
    for view in ("left", "right"):
        for u0, u1, s0, s1 in ((p.cowl_u, p.b_pillar_u, 0.05, 0.0), (p.b_pillar_u, p.c_pillar_u, 0.0, 0.025)):
            x = L / 2 - (u0 + 0.62 * (u1 - u0)) * L
            if p.handles:
                add("chrome", view, [(x - 0.08, 0.93), (x + 0.08, 0.93), (x + 0.08, 0.955), (x - 0.08, 0.955)])
            if p.door_strip:
                x0, x1 = L / 2 - (u1 + s1) * L, L / 2 - (u0 + s0) * L
                add("trim", view, [(x0, 0.40), (x1, 0.40), (x1, 0.47), (x0, 0.47)])
                add("chrome", view, [(x0, 0.47), (x1, 0.47), (x1, 0.485), (x0, 0.485)])
    for view in ("left", "right"):
        for height, u0, u1, style in p.side_trim:
            # A thin spear along the flank: u grows toward the rear, so it starts at the higher x.
            x0, x1 = L / 2 - u1 * L, L / 2 - u0 * L
            mat = style if style in ("chrome", "black") else "chrome"
            add(mat, view, [(x0, height - 0.0125), (x1, height - 0.0125), (x1, height + 0.0125), (x0, height + 0.0125)])
    for view in ("left", "right"):
        for k, (mat, outline) in enumerate(p.livery):
            # A paint area on both flanks: (u from the front, height) is a side-view polygon, drawn as the skin under
            # it is seen from that side, lifted just over the paint.
            name = f"livery{k}" if _is_colour(mat) else str(mat)
            add(name, view, [(L / 2 - u * L, y) for u, y in outline], 0.008, partial=True, step=0.18, what="livery")
    return out


def _bumper_parts(p: CarParams, verts):
    """A bumper at each end as (material, vertices, triangles): a bar standing `bumper_proud` out of the body and
    turning a little round its corners, with two vertical overriders when asked for."""
    if p.bumper == "skin":
        return []
    mat = "trim" if p.bumper == "rubber" else "chrome"
    height = {"chrome_bar": 0.13, "blade": 0.07, "rubber": 0.15}.get(p.bumper, 0.12)
    half = p.width / 2
    bar = 0.88 * half
    depth = 0.06 + 0.6 * p.bumper_proud
    zs = np.array([-1.08, -1.0, 0.0, 1.0, 1.08]) * bar
    pull = np.array([0.10, 0.03, 0.0, 0.03, 0.10])  # how far each station wraps back toward the body
    y0, y1 = p.bumper_height - height / 2, p.bumper_height + height / 2
    out = []
    for sign in (1, -1):
        x_end = verts[:, 0].max() if sign > 0 else verts[:, 0].min()
        x_face = x_end + sign * p.bumper_proud
        front, back = x_face - sign * pull, x_face - sign * pull - sign * depth
        v = []
        for i in range(len(zs)):
            v += [(front[i], y0, zs[i]), (front[i], y1, zs[i]), (back[i], y1, zs[i]), (back[i], y0, zs[i])]
        v = np.array(v)
        faces = []

        def quad(a, b, c, d, want):
            q = np.array([a, b, c, d])
            if np.dot(np.cross(v[q[1]] - v[q[0]], v[q[2]] - v[q[0]]), want) < 0:
                q = q[::-1]
            faces.extend(((q[0], q[1], q[2]), (q[0], q[2], q[3])))

        for i in range(len(zs) - 1):
            a0, a1 = i * 4, (i + 1) * 4
            quad(a0, a1, a1 + 1, a0 + 1, np.array([sign, 0.0, 0.0]))  # front
            quad(a0 + 1, a1 + 1, a1 + 2, a0 + 2, np.array([0.0, 1.0, 0.0]))  # top
            quad(a0 + 2, a1 + 2, a1 + 3, a0 + 3, np.array([-sign, 0.0, 0.0]))  # back
            quad(a0 + 3, a1 + 3, a1, a0, np.array([0.0, -1.0, 0.0]))  # bottom
        quad(0, 1, 2, 3, np.array([0.0, 0.0, -1.0]))
        e = (len(zs) - 1) * 4
        quad(e, e + 1, e + 2, e + 3, np.array([0.0, 0.0, 1.0]))
        out.append((mat, v, np.array(faces)))
        if p.overriders:
            for z in (-0.52 * bar, 0.52 * bar):
                centre = np.array([x_face - sign * depth / 2, p.bumper_height + 0.02, z])
                out.append((mat, *_box(centre, (depth, height + 0.20, 0.055))))
    return out


# --- wheels and small parts ----------------------------------------------------------------------------------


def _wheel(p: CarParams, x, side):
    """Tyre, rim and spokes of one wheel at its hub, as {material: (verts, tris)} in car coordinates. A shape
    gives the wheel its face: the pieces of the face stand on the dish of the rim as solid metal, and the
    shape's layers lie on them."""
    r, w, rr = p.wheel_radius, p.tyre_width, p.wheel_radius * p.rim_ratio
    hub = np.array([x, r, side * (p.track / 2)])
    segments = max(8, int(round(32 * p.detail)))
    tyre = _revolve([(rr, -w / 2), (r - 0.035, -w / 2), (r, -w / 2 + 0.035), (r, w / 2 - 0.035),
                     (r - 0.035, w / 2), (rr, w / 2)], segments, side)
    rim = _revolve([(0.0, w / 2 - 0.05), (rr, w / 2 - 0.05), (rr, -w / 2 + 0.03), (0.0, -w / 2 + 0.03)], segments, side)
    out = {"tyre": [tyre], "rim": [rim]}
    if p.wheel == "hubcap":
        # A domed chrome disc over the rim, its middle a little proud of its edge.
        cap = [(0.0, w / 2 + 0.006), (0.45 * rr, w / 2 - 0.002), (0.80 * rr, w / 2 - 0.012),
               (0.97 * rr, w / 2 - 0.030), (0.97 * rr, w / 2 - 0.060), (0.0, w / 2 - 0.060)]
        out["chrome"] = [_revolve(cap, segments, side)]
    if p.whitewall > 0:
        r0 = rr * 1.04
        r1 = min(r0 + p.whitewall, r - 0.04)
        if r1 > r0:
            band = [(r0, w / 2 + 0.001), (r1, w / 2 + 0.001), (r1, w / 2 - 0.002), (r0, w / 2 - 0.002)]
            out["whitewall"] = [_revolve(band, segments, side)]
    shape = p.wheel if isinstance(p.wheel, dict) else None
    if shape:
        names = {"dark": "alloy", "metal": "spoke"}
        top, dish = w / 2 - 0.012, w / 2 - 0.05

        def flat(outline, offset):  # an outline as seen from outside the car, at an offset along the axle
            q = np.asarray(outline, float) * rr
            if np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]) < 0:
                q = q[::-1]
            return q, np.column_stack([side * q[:, 0], q[:, 1], np.full(len(q), side * offset)])

        for mat, outline in shape["face"]:
            q, v = flat(outline, top)
            n = len(q)
            wall = np.concatenate([v, flat(q / rr, dish)[1]])  # its own corners, so the face keeps a sharp edge
            sides = [t for i in range(n) for j in [(i + 1) % n] for t in ((i, n + i, n + j), (i, n + j, j))]
            out.setdefault(names.get(mat, mat), []).extend([(v, _triangulate(q)), (wall, sides)])
        for k, (mat, outline) in enumerate(shape["layers"]):
            q, v = flat(outline, top + 0.002 * (k + 1))
            out.setdefault(names.get(mat, mat), []).append((v, _triangulate(q)))
    elif p.wheel != "hubcap":
        for k in range(p.spokes):
            ang = 2 * np.pi * k / p.spokes
            c = np.array([np.cos(ang) * rr / 2, np.sin(ang) * rr / 2, side * (w / 2 - 0.035)])
            v, t = _box(c, (rr, 0.05, 0.03))
            rot = np.array([[np.cos(ang), np.sin(ang), 0], [-np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
            out.setdefault("spoke", []).append(((v - c) @ rot + c, t))
    return {m: [(np.asarray(v) + hub, t) for v, t in pieces] for m, pieces in out.items()}, hub


def _mirror(shape, size, side, yaw=0.0):
    """A door mirror from a shape, as (material, verts, tris, normals, (u, v)) pieces about the foot of its
    stalk, on the car's right (side 1) or left (-1). The mirror is a row of sections from the door outward: each
    is as tall as the front view at that point and as deep as the plan, round ahead and above, flat behind where
    the glass is and squarer below. The cap is the part of each section above the lower edge of the front view's painted region. The
    strip and the glass are laid on the result from ahead and from behind. Last, the whole mirror turns `yaw`
    degrees about its foot, its outer end toward the rear."""
    a, bh = size[0] / 2, size[1] / 2
    layers = {m: np.asarray(o, float) for m, o in reversed(shape["layers"][1:])}
    body, cap, plan = np.asarray(shape["layers"][0][1], float), layers["paint"], np.asarray(shape["plan"], float)
    au, av = shape["anchor"]

    def bend(c, n):  # a superellipse's coordinate: n = 2 is a circle, a large n a box
        return np.sign(c) * np.abs(c) ** (2 / n)

    deep = plan[:, 1].max()
    foot = 0.7 * deep  # how far ahead of the glass the stalk stands
    rings, points = [], 14
    for u in -0.985 * np.cos(np.linspace(0.0, np.pi, 16)):
        v0, v1 = _span(body, u)
        over = _span(cap, u)
        d0, d1 = _span(plan, u) or (foot - 0.25 * deep, foot + 0.25 * deep)
        cd, rd, cv, rv = (d0 + d1) / 2, (d1 - d0) / 2, (v0 + v1) / 2, max((v1 - v0) / 2, 1e-6)
        t = np.clip(((over[0] if over else v1) - cv) / rv, -1, 1)  # where the cap ends, on the section's height
        ahead = np.arcsin(np.sign(t) * abs(t) ** (1.3 if t > 0 else 2.5))
        ang = np.concatenate([np.linspace(ahead, np.pi - ahead, points // 2),
                              np.linspace(np.pi - ahead, 2 * np.pi + ahead, points // 2 + 2)[1:-1]])
        d = cd + rd * np.where(np.cos(ang) > 0, bend(np.cos(ang), 2.4), bend(np.cos(ang), 5.0))
        v = cv + rv * np.where(np.sin(ang) > 0, bend(np.sin(ang), 2.6), bend(np.sin(ang), 5.0))
        rings.append(np.column_stack([(d - foot) * a, (v - av) * bh, np.full(points, (u - au) * a), np.full(points, u), v]))
    grid = np.array(rings)  # (stations, points, 5): position, then the front view's (u, v)
    n = len(grid)
    verts = np.concatenate([grid.reshape(-1, 5), grid[[0, -1]].mean(1)])
    tris, mats = [], []
    for i in range(n - 1):
        for j in range(points):
            p0, p1, q0, q1 = i * points + j, i * points + (j + 1) % points, (i + 1) * points + j, (i + 1) * points + (j + 1) % points
            tris += [(p0, q0, q1), (p0, q1, p1)]
            mats += ["paint" if j < points // 2 - 1 else "black"] * 2
    for end, ring in ((n * points, 0), (n * points + 1, (n - 1) * points)):
        for j in range(points):
            tris.append((end, ring + (j + 1) % points, ring + j) if ring == 0 else (end, ring + j, ring + (j + 1) % points))
            mats.append("black")
    tris, mats = np.array(tris), np.array(mats)
    xyz = verts[:, :3] * np.array([1.0, 1.0, side])
    if side > 0:  # as built the faces look inward; mirrored to the left side they look outward
        tris = tris[:, ::-1]
    normals = _mesh(xyz, tris).normals
    area = np.linalg.norm(np.cross(xyz[tris[:, 1]] - xyz[tris[:, 0]], xyz[tris[:, 2]] - xyz[tris[:, 0]]), axis=1)
    out = [(m, xyz, tris[(mats == m) & (area > 1e-9)], normals, verts[:, 3:]) for m in ("paint", "black")]

    def lay(mat, outline, toward, lift):  # an outline of the front view, dropped on the mirror along x
        d = np.array([float(toward), 0.0, 0.0])
        laid = _drape(outline, np.array([a, bh]), np.array([-toward * 1.0, -av * bh, -side * au * a]),
                      np.array([0.0, 0.0, side * a]), np.array([0.0, bh, 0.0]), d, xyz, tris, lift)
        if laid:
            flat, pts, tri = laid
            out.append((mat, pts, tri, np.tile(-d, (len(pts), 1)), flat))

    if "lit" in layers:
        lay("lit", layers["lit"], -1, 0.002)
    glass = np.asarray(shape["glass"], float)
    lay("frame", glass.mean(0) + 1.1 * (glass - glass.mean(0)), 1, 0.002)
    lay("glass", glass, 1, 0.004)
    c, sn = np.cos(np.radians(yaw)), side * np.sin(np.radians(yaw))
    turn = np.array([[c, 0.0, sn], [0.0, 1.0, 0.0], [-sn, 0.0, c]])  # applied to rows: x gives way as z grows outward
    return [(m, v @ turn, t, nrm @ turn, flat) for m, v, t, nrm, flat in out]


# --- texture atlas ------------------------------------------------------------------------------------------

# Islands of the atlas as (s0, t0, s1, t1), with t growing down the image as in glTF. Each face of the skin goes
# to the view that sees it best and is drawn there as that view shows it: the left side (front at the left), the
# right side (front at the right), the top (front at the left, the car's right side up), the front and the rear.
# So every island is a picture of the car a person, a paint program or an image model reads at a glance, and a
# photo taken from that side lines up with it. The right-hand column of the atlas is free for the cabin's views.
ATLAS = {
    "left": (0.01, 0.01, 0.71, 0.29), "right": (0.01, 0.30, 0.71, 0.58), "top": (0.01, 0.59, 0.51, 0.845),
    "front": (0.72, 0.01, 0.99, 0.22), "rear": (0.72, 0.23, 0.99, 0.44), "wheel": (0.72, 0.45, 0.89, 0.62),
    # A lamp is small on the car and the first thing an eye goes to: each kind gets a close-up of its own, shared by
    # the two sides (the left lamp as seen from outside the car, its outer edge at the right).
    "headlamp": (0.72, 0.63, 0.855, 0.708), "taillamp": (0.86, 0.63, 0.99, 0.705),
    "small": (0.72, 0.87, 0.85, 0.99), "interior": (0.86, 0.87, 0.99, 0.99), "bottom": (0.01, 0.96, 0.35, 0.99),
    # The cabin: the dashboard as the driver sees it, the seats and the bench as seen from the front, the carpet
    # from above.
    "dash": (0.52, 0.59, 0.71, 0.71), "seats": (0.52, 0.72, 0.71, 0.855), "bench": (0.52, 0.865, 0.71, 0.97),
    "carpet": (0.22, 0.86, 0.50, 0.95),
    # A door's inner panel as seen from the cabin (the right door's; the left one is its mirror image), shared by
    # the four doors, and the console between the seats from above, the car's front up.
    "door": (0.72, 0.715, 0.99, 0.86), "console": (0.90, 0.45, 0.99, 0.62),
}
VIEW_MARGIN = (0.1, 0.3, 0.1)  # what a view shows beyond the car's length, width and height (m)


def _island(name, s, t):
    s0, t0, s1, t1 = ATLAS[name]
    return np.column_stack([s0 + np.clip(s, 0, 1) * (s1 - s0), t0 + np.clip(t, 0, 1) * (t1 - t0)])


def _planar_uv(v, island, cell=(0, 1)):
    """Project a part side-on (x, y) into its island, fitted to its own bounds; cell (i, n) keeps it to the i-th
    of n columns, so parts that share an island do not overlap."""
    lo, hi = v[:, :2].min(0), v[:, :2].max(0)
    span = np.maximum(hi - lo, 1e-6).max()
    return _island(island, (cell[0] + 0.96 * (v[:, 0] - lo[0]) / span) / cell[1], (hi[1] - v[:, 1]) / span)


def _corner_normals(verts, tris, crease):
    """A normal per triangle corner: the area-weighted mean of the faces round its vertex that turn less than
    `crease` degrees from the corner's own face. Soft bends shade smooth and sharp ones keep an edge."""
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    area = np.cross(b - a, c - a)
    unit = area / (np.linalg.norm(area, axis=1, keepdims=True) + 1e-12)
    out = np.zeros((len(tris), 3, 3))
    order = np.argsort(tris.ravel(), kind="stable")
    cuts = np.flatnonzero(np.concatenate([[True], np.diff(tris.ravel()[order]) > 0, [True]]))
    for s0, s1 in zip(cuts[:-1], cuts[1:]):
        face, corner = order[s0:s1] // 3, order[s0:s1] % 3
        near = unit[face] @ unit[face].T > np.cos(np.radians(crease))
        out[face, corner] = near @ area[face]
    return out / (np.linalg.norm(out, axis=2, keepdims=True) + 1e-12)


def _body_uvs(p: CarParams, u, verts, tris, bands, loft_of):
    """Per-corner texture coordinates of the skin, outside and inside. Outside, a face is drawn in the view that
    sees it best; inside, it takes the loft's own coordinates (along the car, round the section)."""
    S = len(u)
    pts = verts[tris]
    x, y, z = pts[..., 0].ravel(), pts[..., 1].ravel(), pts[..., 2].ravel()
    n = np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0])
    k = int((bands >= 0).sum())  # the loft's triangles come two to a quad: both go where the quad's normal says
    n[:k] = np.repeat(n[0:k:2] + n[1:k:2], 2, axis=0)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    Lv, Wv, Hv = p.length + VIEW_MARGIN[0], p.width + VIEW_MARGIN[1], p.height + VIEW_MARGIN[2]
    def view(name, s, t):
        return _island(name, s, t).reshape(-1, 3, 2)
    views = {
        "left": view("left", (Lv / 2 - x) / Lv, (Hv - y) / Hv), "right": view("right", (Lv / 2 + x) / Lv, (Hv - y) / Hv),
        "top": view("top", (Lv / 2 - x) / Lv, (Wv / 2 - z) / Wv), "bottom": view("bottom", (Lv / 2 - x) / Lv, (Wv / 2 + z) / Wv),
        "front": view("front", (Wv / 2 - z) / Wv, (Hv - y) / Hv), "rear": view("rear", (Wv / 2 + z) / Wv, (Hv - y) / Hv),
    }
    # Bands say most of it: the floor looks down, the roof bands look up, the flank looks sideways. The two bands
    # between belt and roof are glass beside the cabin, but the shoulder of the hood ahead of it and of the tail
    # behind it, which look up.
    caps = bands < 0
    uc = 0.5 - pts[..., 0].mean(1) / p.length
    up = (bands >= 8) | ((bands >= 6) & ((uc < p.cowl_u - 0.01) | (uc >= p.hatch_u)))
    side = np.where(n[:, 2] < 0, "left", "right")
    where = np.where(bands <= 1, "bottom", np.where(up, "top", side))
    where = np.where((n[:, 0] > 0.55) | (caps & (pts[..., 0].mean(1) > 0)), "front", where)
    where = np.where((n[:, 0] < -0.55) | (caps & (pts[..., 0].mean(1) < 0)), "rear", where)
    out = np.zeros((len(tris), 3, 2))
    for name, uv in views.items():
        out[where == name] = uv[where == name]
    grid = verts[: S * RING].reshape(S, RING, 3)
    seg = np.linalg.norm(np.diff(np.concatenate([grid, grid[:, :1]], 1), axis=1), axis=2).mean(0)
    V = np.concatenate([[0], np.cumsum(seg)]) / seg.sum()  # around the ring, by mean arc length; RING + 1 values
    U, J = loft_of  # each vertex's place along the car and round the section
    loft = np.stack([U[tris], V[J[tris]]], -1)
    wrap = loft[..., 1].max(1) - loft[..., 1].min(1) > 0.5  # the quad that closes the ring: 0 means 1 there
    loft[wrap] = np.where(loft[wrap][..., 1:2] < 0.25, loft[wrap] + [0, 1], loft[wrap])
    inner = _island("interior", loft[..., 0].ravel(), loft[..., 1].ravel()).reshape(-1, 3, 2)
    return out, inner


# --- the car -------------------------------------------------------------------------------------------------


def _bed(p: CarParams, u, P, piece):
    """The open bed's tub in liner: a floor, the inner walls under the rails, a front wall against the cab and the
    tailgate's inner face. The rails' inner edge is ring point 7 of each section, on either side."""
    i0 = int(np.argmax(u >= p.bed_u))
    rail_r, rail_l, f = P[i0:, 7], P[i0:, RING - 7], p.bed_floor
    def strip(top, bottom, facing):
        """Triangles between two matching polylines, turned to face `facing`."""
        n = len(top)
        v = np.concatenate([top, bottom])
        k = np.arange(n - 1)
        t = np.concatenate([np.stack([k, k + 1, k + n], 1), np.stack([k + 1, k + n + 1, k + n], 1)])
        return v, _facing(v, t, facing)
    def down(q):  # straight down to the floor
        return q * [1, 0, 1] + [0, f, 0]
    piece("body", "liner", *strip(rail_r, down(rail_r), [0, 0, -1]))
    piece("body", "liner", *strip(rail_l, down(rail_l), [0, 0, 1]))
    piece("body", "liner", *strip(down(rail_r), down(rail_l), [0, 1, 0]))
    # Against the cab: the section's upper part over the rails, down to the floor.
    ring = P[i0]
    wall = [ring[j] for j in range(7, RING - 6)] + [down(ring[RING - 7]), down(ring[7])]
    v = np.array(wall)
    piece("body", "liner", v, _facing(v, np.array(_triangulate(v[:, [2, 1]])), [-1, 0, 0]))
    # The tailgate's inner face, a little inside the rear end.
    right, left = P[-1, 7] + [0.02, 0, 0], P[-1, RING - 7] + [0.02, 0, 0]
    v = np.array([right, left, down(left), down(right)])
    piece("hatch", "liner", v, _facing(v, np.array([(0, 1, 2), (0, 2, 3)]), [1, 0, 0]))


def _facing(v, t, facing):
    """Flip the triangles whose normal points away from `facing`."""
    t = np.asarray(t)
    n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    t[n @ np.asarray(facing, float) < 0] = t[n @ np.asarray(facing, float) < 0][:, ::-1]
    return t


def build_car(p: CarParams | None = None) -> Car:
    p = p or CarParams()
    p.validate()
    x_front_axle = p.length / 2 - p.front_overhang
    axles = (x_front_axle, x_front_axle - p.wheelbase)
    u, P, raised, halfw = _body_grid(p, axles)
    verts, tris, mats, owners, bands, loft_of = _body_faces(p, u, P, raised)

    parts: dict[str, Part] = {}

    def piece(part_name, mat, v, t, uv=None, n=None, island="small", cell=(0, 1)):
        """Add triangles to a part's mesh of one material. Without uv, the piece is projected flat into its
        atlas island; without normals, it is smooth-shaded on its own."""
        part = parts[part_name]
        v, t = np.asarray(v, float), np.asarray(t)
        n = _mesh(v, t).normals if n is None else n
        uv = _planar_uv(v, island, cell) if uv is None else uv
        if mat in part.pieces:
            old = part.pieces[mat]
            t = np.concatenate([old.faces, t + len(old.positions)])
            v, n, uv = (np.concatenate([a, b]) for a, b in ((old.positions, v), (old.normals, n), (old.uvs, uv)))
        part.pieces[mat] = Mesh(positions=v.astype(np.float32), faces=t.astype(np.uint32),
                                normals=np.asarray(n, np.float32), uvs=np.asarray(uv, np.float32))

    L = p.length
    def xu(uu):
        return L / 2 - uu * L
    def sections_at(uu):
        return P[np.argmin(np.abs(u - uu))]
    parts["body"] = Part("body", "body")
    for side, s in (("l", -1), ("r", 1)):
        for door, u0 in (("f", p.cowl_u + 0.01), ("r", p.b_pillar_u)):
            ring = sections_at(u0)
            parts[f"door_{door}{side}"] = Part(f"door_{door}{side}", "door",
                                              pivot=np.array([xu(u0), p.belt_front, s * ring[:, 2].max()]),
                                              open_angle=s * 65.0)
    parts["hood"] = Part("hood", "hood", pivot=np.array([xu(p.cowl_u), p.cowl_height - 0.03, 0.0]),
                         axis=np.array([0.0, 0.0, 1.0]), open_angle=50.0)
    parts["hatch"] = Part("hatch", "hatch", pivot=np.array([xu(p.roof_end_u - 0.01), p.height - p.roof_end_drop, 0.0]),
                          axis=np.array([0.0, 0.0, 1.0]), open_angle=-75.0)
    if p.bed_u is not None:  # the tailgate: hinged at the bed's floor, it folds down behind the car
        parts["hatch"] = Part("hatch", "hatch", pivot=np.array([P[-1, :, 0].min(), p.bed_floor - 0.06, 0.0]),
                              axis=np.array([0.0, 0.0, 1.0]), open_angle=90.0)

    # Body faces, split by part and material, one vertex per triangle corner so each face can take its own
    # place in the texture atlas; normals stay smooth across soft bends, taken from the welded skin.
    corner_uv, inner_uv = _body_uvs(p, u, verts, tris, bands, loft_of)
    smooth = _corner_normals(verts, tris, p.crease)
    for name in parts:
        for mat in np.unique(mats[owners == name]):
            sel = (owners == name) & (mats == mat)
            t = tris[sel]
            k = np.arange(3 * len(t)).reshape(-1, 3)
            piece(name, str(mat), verts[t].reshape(-1, 3), k, corner_uv[sel].reshape(-1, 2), smooth[sel].reshape(-1, 3))
            # The inside: the same triangles reversed, so every panel shows from both sides and an open door
            # shows its inner card. Glass stays glass; the rest is interior trim, in its own atlas island.
            # A raised wing, though, leaves a step and a notched nose whose reverse is seen from outside: there
            # the reverse keeps the panel's own paint rather than showing interior trim.
            outside = np.zeros(len(t), bool)
            if p.fender_crown:
                xmid = verts[t].mean(1)[:, 0]
                outside = ((bands[sel] == -1) & (xmid > 0)) | \
                          ((bands[sel] == 6) & (xmid > L / 2 - p.cowl_u * L))
            if outside.any():
                # A subset gets its own vertex numbering: its vertices are the ones gathered
                # here, not positions in `t`'s full triangle list.
                ko = np.arange(3 * int(outside.sum())).reshape(-1, 3)
                piece(name, str(mat), verts[t[outside]].reshape(-1, 3), ko[:, ::-1],
                      inner_uv[sel][outside].reshape(-1, 2), -smooth[sel][outside].reshape(-1, 3))
            inside = ~outside
            if inside.any():
                ki = np.arange(3 * int(inside.sum())).reshape(-1, 3)
                piece(name, "glass" if mat == "glass" else "interior", verts[t[inside]].reshape(-1, 3),
                      ki[:, ::-1], inner_uv[sel][inside].reshape(-1, 2), -smooth[sel][inside].reshape(-1, 3))
    for mat, owner, v, t, uv in _decals(p, verts, tris, owners, corner_uv, bands):
        piece(owner, mat, v, t, uv)
    for mat, bv, bt in _bumper_parts(p, verts):
        piece("body", mat, bv, bt, cell=(2, 5))
    if p.bed_u is not None:
        _bed(p, u, P, piece)

    card = p.door_card if isinstance(p.door_card, dict) else None
    if card:
        # The card is fitted to each door, between the floor and the window sill, and dropped on the inside of the
        # skin from the middle of the cabin. Front and rear doors, left and right, share one picture.
        names = {"dark": "interior", "leather": "seat", "armrest": "dash"}
        y0, y1 = p.sill + 0.10, p.belt_front - 0.02
        for door, u0, u1 in (("f", p.cowl_u + 0.03, p.b_pillar_u - 0.02), ("r", p.b_pillar_u + 0.03, p.c_pillar_u - 0.01)):
            a, bh = (u1 - u0) * L / 2, (y1 - y0) / 2
            for side, s in (("l", -1), ("r", 1)):
                out = np.array([0.0, 0.0, float(s)])
                mid = verts[tris].mean(1)  # only the skin by this door is in a ray's way
                near = tris[(s * mid[:, 2] > 0.3) & (abs(mid[:, 0] - xu((u0 + u1) / 2)) < a + 0.3) & (mid[:, 1] > y0 - 0.3) & (mid[:, 1] < y1 + 0.3)]
                laid = [(m, _drape(slab, np.array([a, bh]), np.array([xu((u0 + u1) / 2), (y0 + y1) / 2, 0.0]), np.array([-a, 0.0, 0.0]),
                                   np.array([0.0, bh, 0.0]), out, verts, near, 0.004 + 0.004 * k, step=0.12))
                        for k, (m, outline) in enumerate(card["layers"]) for slab in _slabs(outline, 0.2 / a)]
                for m, (flat, pts, tri) in ((m, d) for m, d in laid if d):
                    piece(f"door_{door}{side}", names.get(m, m), pts, tri,
                          _island("door", 0.03 + 0.47 * (flat[:, 0] + 1), 0.03 + 0.47 * (1 - flat[:, 1])), np.tile(-out, (len(pts), 1)))

    if p.mirrors:
        uu = p.cowl_u + 0.05
        ring = sections_at(uu)[:HALF]
        shape = p.mirror if isinstance(p.mirror, dict) else None
        for side, s in (("l", -1), ("r", 1)):
            if shape:
                zr = np.interp(p.belt_front + 0.01, ring[:, 1], ring[:, 2])  # the skin at the stalk's foot
                at = np.array([xu(uu), p.belt_front + 0.01, s * (zr - 0.01)])
                # In the island the shell takes three columns of five, as the front view shows it; frame, glass
                # and strip share the fourth, one above the other.
                names = {"frame": ("black", 0), "glass": ("chrome", 1), "lit": ("black", 2)}  # the strip, unlit
                for mat, v, t, n, flat in _mirror(shape, p.mirror_size, s, p.mirror_yaw):
                    su, tv = 0.02 + 0.48 * (flat[:, 0] + 1), (1 - flat[:, 1]) / 2
                    if mat in names:
                        mat, row = names[mat]
                        uv = _island("small", (3 + su) / 5, (row + tv) / 3)
                    else:
                        uv = _island("small", 3 * su / 5, tv)
                    piece(f"door_f{side}", mat, v + at, t, uv, n)
            else:
                zr = s * np.interp(p.belt_front + 0.05, ring[:, 1], ring[:, 2])  # the skin at the mirror's foot
                v1, t1 = _box([xu(uu), p.belt_front + 0.10, zr + s * 0.13], (0.10, 0.12, 0.17))
                v2, t2 = _box([xu(uu) + 0.01, p.belt_front + 0.06, zr + s * 0.03], (0.05, 0.03, 0.10))
                piece(f"door_f{side}", "paint", v1, t1, cell=(0, 5))
                piece(f"door_f{side}", "black", v2, t2, cell=(1, 5))
    if p.spoiler:
        ring = sections_at(p.roof_end_u)
        v, t = _box([xu(p.roof_end_u) - 0.07, p.height - p.roof_end_drop - 0.03, 0.0],
                    (0.16, 0.03, 2 * 0.62 * ring[:, 2].max() * (1 - p.tumblehome)), pitch=np.radians(-12))
        piece("hatch", "paint", v, t, cell=(4, 5))

    if p.lightbar:
        # A roof lamp over the highest point of the roof: a bar across it, one colour each side of the middle, or a
        # single low dome. Both colours are lit like the lamps.
        x = xu(p.roof_peak_u)
        roof = (1 - p.tumblehome) * p.width / 2
        if p.lightbar == "dome":
            ball = Mesh.icosphere(2, 0.09)
            v = np.asarray(ball.positions, float) * np.array([1.0, 0.65, 1.0]) + np.array([x, p.height + 0.005, 0.0])
            piece("body", "beacon_a", v, np.asarray(ball.faces))
        else:  # a bar: two boxes meeting on the centreline, across the roof
            half = 0.75 * roof
            for sign, mat in ((-1.0, "beacon_a"), (1.0, "beacon_b")):
                v, t = _box([x, p.height - 0.01, sign * half / 2], (0.16, 0.07, half))
                piece("body", mat, v, t, cell=(2, 5))

    _cabin(p, parts, piece, xu)

    for xa, front in ((axles[0], True), (axles[1], False)):
        for side, s in (("l", -1), ("r", 1)):
            name = f"wheel_{'f' if front else 'r'}{side}"
            meshes, hub = _wheel(p, xa, s)
            parts[name] = Part(name, "wheel", pivot=hub, axis=np.array([0.0, 0.0, 1.0]), steer=front)
            # A wheel is drawn in its island as seen from outside the car, so both sides wear the same picture.
            # The dish of the rim lies behind the face: it goes to a spot on the tyre's tread, which is plain and
            # dark, or the face's picture would show again on what one sees through the windows.
            for mat, pieces in meshes.items():
                for v, t in pieces:
                    a, b = s * (v[:, 0] - hub[0]) / (2.2 * p.wheel_radius), (hub[1] - v[:, 1]) / (2.2 * p.wheel_radius)
                    piece(name, mat, v, t, _island("wheel", *((0.946 + 0.012 * a, 0.5 + 0.012 * b) if mat == "rim" else (a + 0.5, b + 0.5))))
    return Car(p, [pt for pt in parts.values() if pt.pieces])


def _dash(shape, width, deck, rear, front, crease):
    """A dashboard from a shape, as (material, verts, tris, normals, shown) pieces in car coordinates: `width` across,
    its rear edge at the height `deck`, its rear face at `rear` and nothing ahead of `front`. The section is
    swept across the car, and at each point across it is cut to the height the front view has there, up to the
    deck, which gives the footwells. The front view's layers are laid on the result from the cabin; a screen
    stands off it, and may rise above the deck. A piece is `shown` when it faces the cabin, so the front view
    is its picture; the deck's top, the ends and the back of a screen are not."""
    a = width / 2
    bh = a / shape["aspect"]
    top = deck + (1 - shape["deck"]) * bh  # where the front view's upper edge would be
    body = np.asarray(shape["layers"][0][1], float)
    sec = np.asarray(shape["section"], float)
    x = np.minimum(rear + (sec[:, 0].max() - sec[:, 0]) * bh, front)
    n, stations = len(sec), np.linspace(-0.999, 0.999, 25)
    rings = []
    for u in stations:
        v0, v1 = _span(body, u)
        rings.append(np.column_stack([x, top - (1 - np.clip(sec[:, 1], v0, min(v1, shape["deck"]))) * bh, np.full(n, u * a)]))
    verts = np.concatenate(rings)
    tris = []
    for i in range(len(stations) - 1):
        for j in range(n):
            p0, p1, q0, q1 = i * n + j, i * n + (j + 1) % n, (i + 1) * n + j, (i + 1) * n + (j + 1) % n
            tris += [(p0, q0, q1), (p0, q1, p1)]
    cap = _triangulate(sec)
    tris += [(c, b, a_) for a_, b, c in cap] + [((len(stations) - 1) * n + a_, (len(stations) - 1) * n + b, (len(stations) - 1) * n + c) for a_, b, c in cap]
    tris = np.array(tris)
    centre = verts.mean(0)
    out_of = np.einsum("ij,ij->i", np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]]),
                       verts[tris].mean(1) - centre).sum()
    if out_of < 0:
        tris = tris[:, ::-1]
    area = np.linalg.norm(np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]]), axis=1)
    tris = tris[area > 1e-10]
    flat_n = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    faces_cabin = flat_n[:, 0] < -0.5 * np.linalg.norm(flat_n, axis=1)
    smooth = _corner_normals(verts, tris, crease)
    out = [("dash", verts[tris[sel]].reshape(-1, 3), np.arange(3 * sel.sum()).reshape(-1, 3), smooth[sel].reshape(-1, 3), shown)
           for sel, shown in ((faces_cabin, True), (~faces_cabin, False))]
    names = {"dark": "dash", "leather": "seat", "chrome": "chrome"}
    origin, across, up, ahead = np.array([rear - 1.0, top - bh, 0.0]), np.array([0.0, 0.0, a]), np.array([0.0, bh, 0.0]), np.array([1.0, 0.0, 0.0])
    for i, (m, outline) in enumerate(shape["layers"][1:]):
        if m == "screen":  # a slab of its own, 3 cm off the dashboard's rear face; its face looks into the cabin
            v, f = _prism(np.asarray(outline, float) * [a, bh], 0.0, 0.012)  # (z, y, thickness)
            pts, f, front = np.column_stack([rear - 0.03 - v[:, 2], origin[1] + v[:, 1], v[:, 0]]), np.array(f), len(outline) - 2
            out += [("black", pts, f[:front], None, True), ("black", pts, f[front:], None, False)]
            continue
        laid = _drape(outline, np.array([a, bh]), origin, across, up, ahead, verts, tris, 0.003 + 0.002 * i, step=0.08)
        if laid:
            out.append((names[m], laid[1], laid[2], np.tile(-ahead, (len(laid[1]), 1)), True))
    return out


def _steering(shape, radius, thick=0.03):
    """A steering wheel from a shape, as (material, verts, tris, shown) pieces about its hub, in its own frame: x
    to the driver's right, y up, z toward the driver. The face's pieces are solid; the layers lie on its near
    side. A piece is `shown` when it faces the driver, so the shape's own view is its picture."""
    names = {"rim": "dash", "pad": "seat", "mark": "plate"}
    out = []
    for m, outline in shape["face"]:
        v, t = _prism(np.asarray(outline, float) * radius, -thick / 2, thick / 2)
        t, front = np.array(t), len(outline) - 2
        out += [(names.get(m, m), v, t[:front], True), (names.get(m, m), v, t[front:], False)]
    for k, (m, outline) in enumerate(shape["layers"]):
        q = np.asarray(outline, float) * radius
        if np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]) < 0:
            q = q[::-1]
        out.append((names.get(m, m), np.column_stack([q, np.full(len(q), thick / 2 + 0.002 * (k + 1))]), np.array(_triangulate(q)), True))
    return out


def _cabin(p: CarParams, parts, piece, xu):
    """Carpet, dashboard, steering wheel, two front seats and a rear bench, placed from the cowl, the B-pillar,
    the belt and the sill, so they move with the car's measurements."""
    parts["cabin"] = Part("cabin", "body")
    xc, xb = xu(p.cowl_u), xu(p.b_pillar_u)
    inner = p.width - 0.30
    floor = p.sill + 0.08
    seat_z = 0.22 * p.width

    wide = inner + 0.1

    def seen(v, island, facing, y0, y1):
        """Texture coordinates of a cabin part as seen along the car: facing +1 looks forward, -1 looks back."""
        return _island(island, (wide / 2 + facing * v[:, 2]) / wide, (y1 - v[:, 1]) / (y1 - y0))

    def box(mat, center, size, pitch=0.0, island="seats", facing=-1, y=(floor, floor + 1.15)):
        v, t = _box(center, size, pitch=pitch)
        piece("cabin", mat, v, t, seen(v, island, facing, *y))

    dash_y = (floor, p.belt_front + 0.30)

    def plain(v):
        """Texture coordinates for what the dashboard's view does not show (a top, a back, a side): a small spot
        in a free corner of the island, where nothing is drawn and the material's own colour stays."""
        return _island("dash", 0.93 + 0.02 * (wide / 2 + v[:, 2]) / wide, 0.93 + 0.02 * (v[:, 1] - floor))

    v, t = _box([(xc + xu(p.roof_end_u)) / 2, floor - 0.02, 0.0], (xc - xu(p.roof_end_u) - 0.2, 0.04, inner))
    piece("cabin", "carpet", v, t, _island("carpet", (xc - v[:, 0]) / (xc - xu(p.roof_end_u)), (wide / 2 - v[:, 2]) / wide))
    dash = p.dash if isinstance(p.dash, dict) else None
    if dash:
        for mat, v, t, n, shown in _dash(dash, inner, p.belt_front + 0.03, xc - 0.46, xc - 0.02, p.crease):
            piece("cabin", mat, v, t, seen(v, "dash", 1, *dash_y) if shown else plain(v), n)
    else:
        box("dash", [xc - 0.25, p.belt_front - 0.13, 0.0], (0.42, 0.34, inner), island="dash", facing=1, y=dash_y)
    for z in (-seat_z, seat_z):
        box("seat", [xb + 0.30, floor + 0.24, z], (0.50, 0.12, 0.50))
        box("seat", [xb + 0.02, floor + 0.58, z], (0.12, 0.62, 0.50), pitch=0.25)
        box("seat", [xb - 0.08, floor + 0.98, z], (0.10, 0.18, 0.28), pitch=0.25)
    box("seat", [xb - 0.55, floor + 0.24, 0.0], (0.48, 0.12, inner - 0.08), island="bench", y=(floor, floor + 0.9))
    box("seat", [xb - 0.84, floor + 0.55, 0.0], (0.12, 0.58, inner - 0.08), pitch=0.25, island="bench", y=(floor, floor + 0.9))
    tray = p.console if isinstance(p.console, dict) else None
    if tray:
        # The console stands between the front seats: its outline made solid, on a foot, with its layers on top.
        # From above it is its picture; its sides and its foot are plain.
        names = {"dark": "dash", "leather": "seat"}
        half = 0.12
        long = half / tray["aspect"]  # half its length
        cx, top = xb + 0.26, floor + 0.40

        def above(q):
            return _island("console", 0.03 + 0.47 * (q[:, 0] / half + 1), 0.03 + 0.47 * (1 - q[:, 1] / long))

        def aside(v):
            return _island("console", 0.02 + 0.02 * (v[:, 2] / half + 1), 0.01 + 0.01 * (v[:, 0] - cx) / long + 0.01)

        for k, (m, outline) in enumerate(tray["layers"]):
            q = np.asarray(outline, float) * [half, long]
            if k == 0:
                v, f = _prism(q, -0.09, 0.0)  # (z, x, y) about the middle of its top
                pts, f, n = np.column_stack([cx + v[:, 1], top + v[:, 2], v[:, 0]]), np.array(f), len(q) - 2
                piece("cabin", names.get(m, m), pts, f[:n], above(v[:, :2]))
                piece("cabin", names.get(m, m), pts, f[n:], aside(pts))
                continue
            if np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]) < 0:
                q = q[::-1]
            pts = np.column_stack([cx + q[:, 1], np.full(len(q), top + 0.002 * k), q[:, 0]])
            piece("cabin", names.get(m, m), pts, np.array(_triangulate(q)), above(q))
        v, t = _box([cx, (floor + top - 0.09) / 2, 0.0], (1.3 * long, top - 0.09 - floor, 0.14))
        piece("cabin", "dash", v, t, aside(v))

    # Steering wheel: on the driver's side (left), facing the seat with its top leaning away, on a column that
    # runs down and ahead from its hub.
    lean = np.radians(25)
    to_x = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])  # the wheel's axis (Z) turned to point along -X
    tilt = np.array([[np.cos(lean), -np.sin(lean), 0], [np.sin(lean), np.cos(lean), 0], [0, 0, 1]])
    hub = np.array([xc - 0.62, p.belt_front - 0.05, -seat_z])
    wheel = p.steering if isinstance(p.steering, dict) else None
    if wheel:
        # The wheel stands in front of the dashboard, so it is not drawn into that view: it has a picture of its
        # own, straight on, in the free part of the island under the dashboard.
        for mat, v, t, shown in _steering(wheel, 0.19):
            uv = _island("dash", 0.25 + 0.101 * v[:, 0] / 0.19, 0.83 - 0.16 * v[:, 1] / 0.19) if shown else plain(v + hub)
            piece("cabin", mat, v @ to_x.T @ tilt + hub, t, uv)
    else:
        v, t = _revolve([(0.17 + 0.02 * np.cos(a), 0.02 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)],
                        24, 1)
        v = v @ to_x.T @ tilt + hub
        piece("cabin", "dash", v, t, seen(v, "dash", 1, *dash_y))
    box("dash", hub + 0.11 * np.array([np.cos(lean), -np.sin(lean), 0.0]), (0.24, 0.05, 0.05), pitch=-lean, island="dash",
        facing=1, y=dash_y)


# The materials a car uses are the shared vehicle palette (see vehicle.py), re-exported here for the car's own code
# and for callers that import PALETTE from this module.


# --- in an engine --------------------------------------------------------------------------------------------


def car_drawables(engine, car: Vehicle, palette=None, lights=True, texture=None):
    """Yield each closed model part, its geometry and its graphics material."""
    from manifoldx.resources import BasicMaterial, StandardMaterial
    from manifoldx.textures import load_texture

    pal = {**car.palette, **(palette or {})}
    lit = ("lamp", "tail", "beacon_a", "beacon_b")
    albedo = load_texture(engine, texture) if texture else None
    for part in car.parts:
        for mat, mesh in part.pieces.items():
            colour, rough, metal = pal[mat]
            if lights and mat in lit:
                material = BasicMaterial(color=colour)
            elif mat == "glass":
                material = StandardMaterial(color=colour, roughness=rough, metallic=metal, opacity=0.55)
            else:
                material = StandardMaterial(color=colour, roughness=rough, metallic=metal, albedo_map=albedo)
            yield part, mesh.to_geometry(), material


def spawn_car(engine, car: Vehicle, at=(0.0, 0.0, 0.0), yaw=0.0, palette=None, lights=True, texture=None) -> dict:
    """Spawn every piece of the car; returns {part name: [entity handles]}. With lights, lamps and beacons draw unlit.

    texture: the path of an albedo image laid out as ATLAS; it replaces the palette's colours on everything but
    the glass and the lit lamps. The car's own palette adds a colour for each hex livery it wears.
    """
    from manifoldx.components import Material, Mesh, Transform

    handles = {part.name: [] for part in car.parts}
    for part, geometry, material in car_drawables(engine, car, palette, lights, texture):
        handles[part.name].append(engine.spawn(Mesh(geometry), Material(material), Transform()))
    place_car(handles, car, at, yaw)
    return handles


def place_car(handles: dict, car: Vehicle, at=(0.0, 0.0, 0.0), yaw=0.0, pitch=0.0, roll=0.0, rotation=None,
              **pose) -> None:
    """Move a spawned car to `at`, turned by `yaw` radians about Y, posed as in Car.pose.

    `pitch` then tilts it about its own Z axis (positive raises the nose, the +x end) and `roll` about its own
    X axis (positive lowers the +z side), so a car can sit on a slope. `rotation`, a quaternion xyzw such as
    manifoldx.vehicles gives, replaces all three.
    """
    qy = np.asarray(rotation, float) if rotation is not None else _quat_mul(_axis_angle(np.array([0.0, 1.0, 0.0]), yaw),
                   _quat_mul(_axis_angle(np.array([0.0, 0.0, 1.0]), pitch),
                             _axis_angle(np.array([1.0, 0.0, 0.0]), roll)))
    from manifoldx.engine import EntityHandle

    poses = car.pose(**pose)
    names = list(poses)
    offsets = np.array([poses[n][0] for n in names], float)
    turns = np.array([poses[n][1] for n in names], float)
    world_pos = np.asarray(at, float) + _rotate(qy, offsets)
    world_rot = _quat_mul_many(qy, turns)
    pieces = [(k, h) for k, n in enumerate(names) for h in handles[n]]
    if pieces and all(isinstance(h, EntityHandle) for _, h in pieces):
        part = np.array([k for k, _ in pieces])
        _write_transforms(pieces[0][1]._engine, np.array([h.index for _, h in pieces]), world_pos[part], world_rot[part])
        return
    for k, h in pieces:  # stand-ins for entity handles, such as a test's
        h.transform.pos = tuple(world_pos[k])
        h.transform.rot = tuple(world_rot[k])


def _quat_mul_many(a, b) -> np.ndarray:
    """_quat_mul of one quaternion a by each row of b, (N, 4)."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b.T
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], axis=1)


@_deferred.deferred_in_pipeline
def _write_transforms(engine, rows, pos, rot) -> None:
    """Every row's position (world, float64) and rotation in the Transform store at once, as a handle writes one."""
    ox, oz = engine._origin
    t = engine.store._components["Transform"]
    t[rows, 0:3] = (pos - np.array([ox, 0.0, oz])).astype(np.float32)
    t[rows, 3:7] = rot.astype(np.float32)
