"""Immediate-mode declarations compiled by Scene.ui."""

from collections.abc import Callable
from typing import Literal, Self


class Binding[T]:
    """A writable component field identified by a selector."""


def bind[T](selector: Callable[[], T]) -> Binding[T]:
    raise RuntimeError("bindings require a UI declaration")


class _Group:
    def __enter__(self) -> Self:
        raise RuntimeError("widgets require a UI declaration")

    def __exit__(self, *args: object) -> None: ...


class Anchor(_Group):
    def __init__(
        self,
        position: Literal["center", "top-left", "top-right"],
        /,
        *,
        padding: int = 0,
    ): ...


class Column(_Group):
    def __init__(self, *, gap: int = 0): ...


class Panel(_Group):
    def __init__(self, *, modal: bool = False): ...

    @property
    def dismissed(self) -> bool:
        raise RuntimeError("widgets require a UI declaration")


def Text(label: str, /) -> None:
    raise RuntimeError("widgets require a UI declaration")


def Button(label: str, /, *, autofocus: bool = False) -> bool:
    raise RuntimeError("widgets require a UI declaration")


def Checkbox(label: str, /, *, checked: Binding[bool]) -> None:
    raise RuntimeError("widgets require a UI declaration")
