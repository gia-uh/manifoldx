"""Resolve declarations to a scene-local layout before native startup."""

import inspect
import json
from collections.abc import Callable
from dataclasses import fields
from math import isfinite
from typing import get_type_hints, overload

from . import _native
from ._model import (
    Camera,
    Component,
    Context,
    Entity,
    Event,
    Mesh,
    Transform,
    Vector3,
    Velocity,
)


def kind(t):
    if t is Vector3:
        return "vec3"
    if t in (int, float, bool):
        return t.__name__
    raise TypeError(f"unsupported field type {t}")


def encode(t, value):
    if t == "vec3" and isinstance(value, Vector3):
        return [encode("float", x) for x in value]
    if t == "float" and type(value) in (float, int) and isfinite(value):
        return float(value)
    if t == "int" and type(value) is int and -(2**63) <= value < 2**63:
        return value
    if t == "bool" and type(value) is bool:
        return value
    raise TypeError(f"invalid {t} value {value!r}")


def schema(cls):
    return [{"name": f.name, "type": kind(cls._types[f.name])} for f in fields(cls)]


def payload(event):
    values = []
    for field in schema(type(event)):
        value = encode(field["type"], getattr(event, field["name"]))
        values.extend(value if isinstance(value, list) else [value])
    return values


def signature(fn, count):
    if not inspect.isfunction(fn) or hasattr(fn, "__wrapped__"):
        raise TypeError("expected a plain Python function")
    params = list(inspect.signature(fn).parameters.values())
    location = f"{fn.__code__.co_filename}:{fn.__code__.co_firstlineno}"
    if len(params) != count or any(
        p.kind not in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in params
    ):
        raise TypeError(f"{location}: expected {count} positional parameters")
    try:
        hints = get_type_hints(fn)
    except NameError as exc:
        raise TypeError(f"{location}: unresolved annotation: {exc}") from exc
    return [hints.get(p.name) for p in params], location


class Scene:
    def __init__(self, name: str):
        self.name = name
        self.camera: Camera | None = None
        self._entities = []
        self._systems = []
        self._reactions = []
        self._events = []
        self._handlers = {}
        self._pending = []
        self._runtime: _native.Runtime | None = None

    @overload
    def spawn[T: Entity](self, first: T, /) -> T: ...
    @overload
    def spawn(self, first: Component, /, *others: Component) -> Entity: ...

    def spawn(self, first: Entity | Component, /, *others: Component) -> Entity:
        if isinstance(first, Entity) and not others:
            entity = first
            components = {}
            for f in fields(entity):
                obj = getattr(entity, f.name)
                if (
                    not isinstance(obj, Component)
                    or type(obj) is not entity._types[f.name]
                ):
                    raise TypeError(f"expected declared component for {f.name}")
                components[f.name] = obj
        else:
            entity = Entity()
            components = {}
            for obj in (first, *others):
                if not isinstance(obj, Component):
                    raise TypeError("expected an entity or a sequence of components")
                name = type(obj).__name__.lower()
                if name in components:
                    raise ValueError(f"duplicate anonymous component {name}")
                components[name] = obj
                setattr(entity, name, obj)
        self._entities.append((entity, components))
        return entity

    def system(self, *, frequency: float, after: tuple[Callable, ...] = ()):
        def register[F: Callable](fn: F) -> F:
            hints, loc = signature(fn, 1)
            if hints != [Context]:
                raise TypeError(f"{loc}: expected a Context parameter")
            if (
                type(frequency) not in (float, int)
                or not isfinite(frequency)
                or frequency <= 0
            ):
                raise ValueError(f"{loc}: expected positive finite frequency")
            known = [s[0] for s in self._systems]
            if (
                fn in known
                or len(set(after)) != len(after)
                or any(dep not in known for dep in after)
            ):
                raise ValueError(f"{loc}: duplicate system or invalid dependencies")
            self._systems.append((fn, frequency, [known.index(dep) for dep in after]))
            return fn

        return register

    def _event_id(self, cls):
        if cls not in self._events:
            schema(cls)
            self._events.append(cls)
        return self._events.index(cls)

    def _listener(self, fn, count):
        hints, loc = signature(fn, count)
        cls = hints[0]
        if not isinstance(cls, type) or not issubclass(cls, Event) or cls is Event:
            raise TypeError(f"{loc}: expected an Event subclass annotation")
        if count == 2 and hints[1] is not Context:
            raise TypeError(f"{loc}: expected a Context parameter")
        self._event_id(cls)
        return cls

    def reaction[F: Callable](self, fn: F) -> F:
        self._reactions.append((self._listener(fn, 2), fn))
        return fn

    def on[F: Callable](self, fn: F) -> F:
        self._handlers.setdefault(self._listener(fn, 1), []).append(fn)
        return fn

    def emit(self, event: Event) -> None:
        if not isinstance(event, Event):
            raise TypeError("expected an Event")
        values = payload(event)
        if self._runtime is None:
            self._pending.append((self._event_id(type(event)), values))
        else:
            self._runtime.emit(self._events.index(type(event)), values)

    def _plan(self) -> dict:
        from ._compiler import Compiler

        self._mirrors = []
        layout = Layout(self._mirrors)
        entities = [layout.entity(i, e, c) for i, (e, c) in enumerate(self._entities)]
        keys = []

        def body(fn, event_type=None):
            return Compiler(fn, layout.refs, keys, self._event_id, event_type).compile()

        systems = [
            {"frequency": freq, "after": deps, "body": body(fn)}
            for fn, freq, deps in self._systems
        ]
        reactions = [
            {"event": self._event_id(cls), "body": body(fn, cls)}
            for cls, fn in self._reactions
        ]
        camera = self.camera
        return {
            "version": 1,
            "entities": entities,
            "keys": keys,
            "systems": systems,
            "reactions": reactions,
            "events": [{"fields": schema(cls)} for cls in self._events],
            "camera": {"position": list(camera.position), "target": list(camera.target)}
            if camera
            else None,
            "meshes": layout.meshes,
        }


class Layout:
    def __init__(self, mirrors):
        self.mirrors = mirrors
        self.refs = {}
        self.meshes = []
        self.slot = 0

    def register(self, obj, paths):
        if id(obj) in self.refs:
            raise ValueError("an object cannot occupy multiple scene locations")
        self.refs[id(obj)] = paths

    def entity(self, index, entity, components):
        paths = {}
        self.register(entity, paths)
        mesh = position = None
        records = []
        for name, obj in components.items():
            if getattr(entity, name) is not obj:
                raise ValueError(f"replaced component {name} after spawn")
            if isinstance(obj, Mesh):
                if mesh is not None:
                    raise ValueError("multiple meshes on one entity")
                mesh = obj
                continue
            if isinstance(obj, Transform):
                if position is not None:
                    raise ValueError("multiple transforms on one entity")
                position = self.slot
            vector = isinstance(obj, Velocity)
            specs: list[dict] = (
                [{"name": "value", "type": "vec3"}] if vector else schema(type(obj))
            )
            members = {}
            self.register(obj, members)
            for spec in specs:
                field, t = spec["name"], spec["type"]
                value = obj if vector else getattr(obj, field)
                spec["value"] = encode(t, value)
                path = () if vector else (field,)
                paths[(name,) + path] = members[path] = (self.slot, t)
                if t == "vec3" and not vector:
                    self.register(value, {(): (self.slot, t)})
                self.mirrors.append((obj, None if vector else field, t))
                self.slot += 3 if t == "vec3" else 1
            records.append({"name": name, "fields": specs})
        if mesh is not None:
            if position is None:
                raise ValueError("mesh requires a transform")
            self.meshes.append(
                {
                    "entity": index,
                    "position": position,
                    "shape": mesh.shape.kind,
                    "size": list(mesh.shape.size),
                    "color": list(mesh.color),
                }
            )
        return {"components": records}


class Engine:
    def __init__(self, title: str, *, width: int = 800, height: int = 600):
        self.title, self.width, self.height = title, width, height

    def scene(self, name: str) -> Scene:
        return Scene(name)

    def run(self, scene: Scene) -> None:
        plan = json.dumps(scene._plan(), allow_nan=False)
        runtime = _native.Runtime(plan)
        scene._runtime = runtime
        for event, values in scene._pending:
            runtime.emit(event, values)
        scene._pending.clear()
        runtime.run(self.title, self.width, self.height)
