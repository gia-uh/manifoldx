"""Resolve declarations to a scene-local layout before native startup."""

import inspect
import json
import threading
import traceback
import weakref
from collections.abc import Callable
from dataclasses import fields
from functools import wraps
from math import isfinite
from queue import SimpleQueue
from typing import Concatenate, get_args, get_origin, get_type_hints, overload

from . import _native
from ._model import (
    Camera,
    Collider,
    Component,
    Contact,
    Context,
    Entity,
    Event,
    Mesh,
    Transform,
    UIContext,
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


def _declaration[**P, T](
    fn: Callable[Concatenate[Scene, P], T],
) -> Callable[Concatenate[Scene, P], T]:
    @wraps(fn)
    def declare(scene: Scene, /, *args: P.args, **kwargs: P.kwargs) -> T:
        with scene._lock:
            if scene._runtime is not None:
                raise RuntimeError("scene declarations are frozen")
            return fn(scene, *args, **kwargs)

    return declare


def _consume(queue):
    while (item := queue.get()) is not None:
        handler, cls, values = item
        try:
            lanes = iter(values)
            args = [
                Vector3(next(lanes), next(lanes), next(lanes))
                if field["type"] == "vec3"
                else next(lanes)
                for field in schema(cls)
            ]
            handler(cls(*args))
        except Exception:  # noqa: BLE001 - keep dispatching after a user callback fails
            traceback.print_exc()
        finally:
            del handler, cls, values, item


def _dispatch(reference, runtime, stop):
    # A slow listener only holds up its own FIFO. Do not retain an idle scene
    # through its callbacks, or join arbitrary user code at shutdown.
    queues = {}
    try:
        while True:
            stopping = stop.wait(0.002)
            scene = reference()
            if scene is None:
                break
            for event, values in runtime.drain():
                cls = scene._events[event]
                for index, handler in enumerate(scene._handlers.get(cls, ())):
                    key = (event, index)
                    if key not in queues:
                        queue = queues[key] = SimpleQueue()
                        threading.Thread(
                            target=_consume, args=(queue,), daemon=True
                        ).start()
                    queues[key].put((handler, cls, values))
                    del handler
            del scene
            if stopping:
                break
    finally:
        for queue in queues.values():
            queue.put(None)


def components_of(entity):
    components = {}
    for f in fields(entity):
        obj = getattr(entity, f.name)
        if not isinstance(obj, Component) or type(obj) is not entity._types[f.name]:
            raise TypeError(f"expected declared component for {f.name}")
        components[f.name] = obj
    return components


class Scene:
    def __init__(self, name: str):
        self.name = name
        self.camera: Camera | None = None
        self._entities = []
        self._ui = None
        self._systems = []
        self._reactions = []
        self._events = []
        self._handlers = {}
        self._pending = []
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._runtime: _native.Runtime | None = None

    @overload
    def spawn[T: Entity](self, first: T, /) -> T: ...
    @overload
    def spawn(self, first: Component, /, *others: Component) -> Entity: ...

    @_declaration
    def spawn(self, first: Entity | Component, /, *others: Component) -> Entity:
        if isinstance(first, Entity) and not others:
            entity = first
            components = components_of(entity)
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

    def ui(self, *, resolution: tuple[int, int]):
        if len(resolution) != 2 or any(
            type(n) is not int or n <= 0 for n in resolution
        ):
            raise ValueError("expected positive integer UI dimensions")

        def register[F: Callable[[UIContext], None]](fn: F) -> F:
            return self._register_ui(fn, resolution)

        return register

    @_declaration
    def _register_ui[F: Callable](self, fn: F, resolution: tuple[int, int]) -> F:
        hints, loc = signature(fn, 1)
        if hints != [UIContext]:
            raise TypeError(f"{loc}: expected a UIContext parameter")
        if self._ui is not None:
            raise ValueError(f"{loc}: duplicate UI declaration")
        self._ui = (fn, resolution)
        return fn

    def system(self, *, frequency: float, after: tuple[Callable, ...] = ()):
        def register[F: Callable](fn: F) -> F:
            return self._register(fn, frequency, after)

        return register

    @_declaration
    def _register[F: Callable](
        self, fn: F, frequency: float, after: tuple[Callable, ...]
    ) -> F:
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

    def _event_id(self, cls):
        if cls not in self._events:
            schema(cls)
            self._events.append(cls)
        return self._events.index(cls)

    def _listener(self, fn, count):
        hints, loc = signature(fn, count)
        cls = hints[0]
        if count == 2:
            if hints[1] is not Context:
                raise TypeError(f"{loc}: expected a Context parameter")
            if get_origin(cls) is Contact:
                for t in get_args(cls):
                    if (
                        not isinstance(t, type)
                        or not issubclass(t, Entity)
                        or t is Entity
                    ):
                        raise TypeError(f"{loc}: expected two Entity subclasses")
                return cls
        if not isinstance(cls, type) or not issubclass(cls, Event) or cls is Event:
            raise TypeError(f"{loc}: expected an Event subclass annotation")
        self._event_id(cls)
        return cls

    @_declaration
    def reaction[F: Callable](self, fn: F) -> F:
        self._reactions.append((self._listener(fn, 2), fn))
        return fn

    @_declaration
    def on[F: Callable](self, fn: F) -> F:
        self._handlers.setdefault(self._listener(fn, 1), []).append(fn)
        return fn

    def emit(self, event: Event) -> None:
        if not isinstance(event, Event):
            raise TypeError("expected an Event")
        values = payload(event)
        with self._lock:
            if self._runtime is None:
                self._pending.append((self._event_id(type(event)), values))
            else:
                self._runtime.emit(self._events.index(type(event)), values)

    def _prepare(self) -> _native.Runtime:
        with self._lock:
            if self._runtime is None:
                runtime = _native.Runtime(json.dumps(self._plan(), allow_nan=False))
                for event, values in self._pending:
                    runtime.emit(event, values)
                self._pending.clear()
                self._runtime = runtime
                self._stop = threading.Event()
                threading.Thread(
                    target=_dispatch,
                    args=(weakref.ref(self), runtime, self._stop),
                    daemon=True,
                ).start()
            return self._runtime

    def _observe(self, runtime: _native.Runtime) -> None:
        lanes = iter(runtime.snapshot())
        for obj, name, kind in self._mirrors:
            if kind == "vec3":
                vector = getattr(obj, name) if name else obj
                vector.x, vector.y, vector.z = next(lanes), next(lanes), next(lanes)
            else:
                setattr(obj, name, next(lanes))

    def drain_tones(self) -> list[tuple[float, float]]:
        """Consume pending (Hz, seconds) pairs in commit order during stepping."""
        with self._lock:
            return self._runtime.drain_tones() if self._runtime else []

    def close(self) -> None:
        with self._lock:
            self._stop.set()
            self._runtime = None

    @_declaration
    def _plan(self) -> dict:
        from ._compiler import Compiler

        self._mirrors = []
        layout = Layout(self._mirrors)
        entities = [layout.entity(i, e, c) for i, (e, c) in enumerate(self._entities)]
        keys = []

        def body(fn, event_type=None):
            return Compiler(fn, layout, keys, self._event_id, event_type).compile()

        systems = [
            {"frequency": freq, "after": deps, "body": body(fn)}
            for fn, freq, deps in self._systems
        ]
        reactions = []
        for cls, fn in self._reactions:
            if get_origin(cls) is Contact:
                selector = {"contact": [layout.type_id(t) for t in get_args(cls)]}
            else:
                selector = {"event": self._event_id(cls)}
            reactions.append({**selector, "body": body(fn, cls)})
        interface = None
        if self._ui:
            from ._ui_compiler import UICompiler

            fn, resolution = self._ui
            compiler = UICompiler(fn, layout, keys, self._event_id, None)
            interface = {"resolution": resolution, "body": compiler.compile()}
        camera = self.camera
        return {
            "version": 1,
            "ui": interface,
            "entities": entities,
            "templates": list(layout.templates.values()),
            "type_count": len(layout.types),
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
        self.types = {}
        self.templates = {}

    def type_id(self, cls):
        if not isinstance(cls, type) or not issubclass(cls, Entity) or cls is Entity:
            raise TypeError("expected an Entity subclass")
        return self.types.setdefault(cls, len(self.types))

    def template(self, cls):
        kind = self.type_id(cls)
        if kind not in self.templates:
            if not cls._generated_init:
                raise TypeError("runtime spawn requires a generated constructor")
            instance = cls()
            local = Layout([])
            local.types = self.types
            record = local.entity(0, instance, components_of(instance))
            if record["position"] is None:
                raise TypeError("position requires a Transform")
            self.templates[kind] = {
                "entity": record,
                "mesh": local.meshes[0] if local.meshes else None,
            }
        return kind

    def register(self, obj, paths):
        if id(obj) in self.refs:
            raise ValueError("an object cannot occupy multiple scene locations")
        self.refs[id(obj)] = paths

    def entity(self, index, entity, components):
        paths = {}
        self.register(entity, paths)
        mesh = position = velocity = collider = None
        records = []
        for name, obj in components.items():
            if getattr(entity, name) is not obj:
                raise ValueError(f"replaced component {name} after spawn")
            if isinstance(obj, Collider):
                if collider is not None:
                    raise ValueError("multiple colliders on one entity")
                collider = obj
                continue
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
            if vector:
                if velocity is not None:
                    raise ValueError("multiple velocities on one entity")
                velocity = self.slot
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
        size = None
        if collider is not None:
            if position is None:
                raise ValueError("collider requires a transform")
            shape = collider.shape
            if shape is None:
                if mesh is None:
                    raise ValueError("Collider.from_mesh requires a mesh")
                shape = mesh.shape
            if shape.kind != "box":
                raise ValueError("expected a box collider")
            size = shape.size
        return {
            "collider": size,
            "components": records,
            "kind": self.type_id(type(entity)) if type(entity) is not Entity else None,
            "position": position,
            "velocity": velocity,
        }


class Engine:
    def __init__(self, title: str, *, width: int = 800, height: int = 600):
        self.title, self.width, self.height = title, width, height

    def scene(self, name: str) -> Scene:
        return Scene(name)

    def step(self, scene: Scene, held: tuple[str, ...] = ()) -> None:
        """Advance to the next system deadline and observe committed state."""
        runtime = scene._prepare()
        runtime.step(list(held))
        scene._observe(runtime)

    def run(self, scene: Scene) -> None:
        runtime = scene._prepare()
        try:
            runtime.run(self.title, self.width, self.height)
        finally:
            scene._observe(runtime)
            scene.close()
