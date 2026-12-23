"""Scene data and the signatures available inside compiled functions."""

from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass, field
from math import isfinite
from typing import Protocol, dataclass_transform, get_type_hints


@dataclass_transform(eq_default=False)
class _Record:
    def __init_subclass__(cls):
        super().__init_subclass__()
        # A declaration is a prototype. Each constructor owns its entire tree.
        for name in cls.__annotations__:
            if name in vars(cls):
                value = vars(cls)[name]
                setattr(cls, name, field(default_factory=lambda v=value: deepcopy(v)))
        cls._generated_init = "__init__" not in vars(cls) and not hasattr(
            cls, "__post_init__"
        )
        dataclass(cls, eq=False)
        cls._types = get_type_hints(cls)


class Component(_Record):
    pass


class Entity(_Record):
    pass


class Event(_Record):
    pass


@dataclass
class Vector3:
    x: float = 0
    y: float = 0
    z: float = 0

    def __add__(self, other: Vector3) -> Vector3:
        return Vector3(self.x + other.x, self.y + other.y, self.z + other.z)

    def __mul__(self, scale: float) -> Vector3:
        return Vector3(self.x * scale, self.y * scale, self.z * scale)

    __rmul__ = __mul__

    def __iter__(self):
        return iter((self.x, self.y, self.z))


class Velocity(Vector3, Component):
    pass


type _Point = Vector3 | tuple[float, float, float]


class Transform(Component):
    position: Vector3

    def __init__(self, position: _Point = (0, 0, 0)):
        self.position = Vector3(*position)


@dataclass(frozen=True)
class _Shape:
    kind: str
    size: tuple[float, ...]

    def __post_init__(self):
        if not all(isfinite(x) and x > 0 for x in self.size):
            raise ValueError("shape dimensions must be finite and positive")


def box(width: float, height: float, depth: float) -> _Shape:
    return _Shape("box", (width, height, depth))


def sphere(radius: float) -> _Shape:
    return _Shape("sphere", (radius,))


_COLORS: dict[str, tuple[float, float, float]] = {
    "black": (0, 0, 0),
    "white": (1, 1, 1),
    "gray": (0.5, 0.5, 0.5),
    "red": (1, 0, 0),
    "green": (0, 1, 0),
    "blue": (0, 0, 1),
    "orange": (1, 165 / 255, 0),
    "cyan": (0, 1, 1),
    "yellow": (1, 1, 0),
    "magenta": (1, 0, 1),
}


class Mesh(Component):
    shape: _Shape
    color: tuple[float, float, float]

    def __init__(
        self, shape: _Shape, color: str | tuple[float, float, float] = "white"
    ):
        self.shape = shape
        if isinstance(color, str):
            if color not in _COLORS:
                raise ValueError(f"unknown color {color!r}")
            color = _COLORS[color]
        if len(color) != 3 or not all(0 <= c <= 1 for c in color):
            raise ValueError("expected three color channels in [0, 1]")
        self.color = color


class Collider(Component):
    """An axis-aligned box centered on the owning transform."""

    shape: _Shape | None

    def __init__(self, shape: _Shape):
        self.shape = shape

    @classmethod
    def from_mesh(cls) -> Collider:
        instance = cls.__new__(cls)
        instance.shape = None
        return instance


class Contact[A: Entity, B: Entity](Protocol):
    """An entering contact with a normal pointing from B toward A."""

    @property
    def other(self) -> B: ...
    @property
    def normal(self) -> Vector3: ...
    def bounce(self) -> None: ...


@dataclass(frozen=True)
class Camera:
    position: _Point
    target: _Point


class Input(Protocol):
    def held(self, key: str) -> bool: ...
    def just_pressed(self, key: str) -> bool: ...
    def axis(self, negative: str, positive: str) -> float: ...


class Context(Protocol):
    @property
    def dt(self) -> float: ...
    @property
    def input(self) -> Input: ...
    def emit(self, event: Event) -> None: ...
    def query[T: Entity](self, cls: type[T]) -> Iterable[T]: ...
    def destroy(self, entity: Entity) -> None: ...
    def spawn(self, entity: Entity, *, position: Vector3) -> None: ...
    def tone(self, *, hz: float, seconds: float) -> None: ...


class UIContext(Protocol):
    @property
    def input(self) -> Input: ...
    def emit(self, event: Event) -> None: ...
