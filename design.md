# ManifoldX Design Document

The following document fixes the contract for the public ManifoldX API. Everything in this document is canonical and approved by the maintainer. Everything not documented explicitly here is free design space for the agents.

## Basics

ManifoldX is a Rust/Python interactive visualization and simulation engine. Its primary purpose is to create game 3D applications for various purposes including entertainment, data visualization, simulation, computer graphics research, etc.

ManifoldX is based on a data-driven paradigm rooted in ECS.

The core of ManifoldX is a Rust crate that owns the rendering loop, physics simulation, and everything that runs on a frame by frame basis. The user supplies behavior by configuring a scene from a Python script, and optionally supplying behavior in the form of code that can be executed in two ways:

- Code that runs asyncronously to the rendering/physics loop, e.g., to launch events, generate assets, simulate agents, etc.
- Code that runs synchronously via hooks into the Rust core to modify entities and states in real time. This should be minimized and is always opt-in.

## Default material and lighting

A mesh without an explicit material uses a simple physically based (PBR) material. A supplied `color` sets its base color. When the scene contains no lights, a directional light shines along the active camera’s viewing direction and follows its orientation. When the scene contains a light, the camera light is disabled. Removing the last scene light restores it.

## Hello World

The startup handler runs once in Python. Each entity system is compiled to IR at registration and runs in Rust. From the end of startup through the last frame, this example requires zero synchronous entries into Python. `clock.time` is elapsed simulation time in seconds and `clock.dt` is the duration of the simulation step in seconds.

```python {run export=examples/hello_world_scene.py}
import math
import manifoldx as mx

engine = mx.Engine("Hello World", width=1080, height=720, fullscreen=False)
scene = engine.scene("hello-world")
scene.camera = mx.Camera(position=(0, 3, 10), target=(0, 1, 0))

@scene.on("startup")
def create_entities(ev):
    ball = scene.spawn(mx.modeling.sphere(radius=0.7), color="blue", position=(-2.5, 1, 0))
    box = scene.spawn(mx.modeling.box(size=1.3), color="red", position=(0, 1, 0))
    pyramid = scene.spawn(mx.modeling.pyramid(base=1.5, height=1.8), color="green",
                          position=(2.5, 1, 0))

    @ball.system
    def bounce(e, clock):
        e.position.y = 1.0 + 0.6 * math.sin(3.0 * clock.time)

    @box.system
    def spin(e, clock):
        e.rotate_y(1.5 * clock.dt)

    @pyramid.system
    def pulse(e, clock):
        e.scale.x = 1.0 + 0.3 * math.sin(2.0 * clock.time)

engine.run(scene)
```

## N-body with a component selector

A planet has a transform, motion, gravity and a mesh. A probe has a transform, motion and a mesh. The renderer draws entities with meshes. The simulation selects components independently of rendering. A bare entity carries only its identity.

`scene.select(Motion)` selects every live `Motion`, including components created after the selector. Iteration yields a component with access to its owning entity. A selector may restrict its members with a compiled predicate, for example `scene.select(Gravity).where(lambda gravity: gravity.mass >= 2.0)`. Membership stays stable during one system step. If a selected component's owner lacks a field the system accesses, report the incompatible access at its source location when admitting it to the system.

```python {run export=examples/nbody_select.py}
import math
import random

import manifoldx as mx
from manifoldx.components import Component
from manifoldx.types import Float, Vector3


class Motion(Component):
    velocity: Vector3


class Gravity(Component):
    mass: Float


class Planet(mx.Entity):
    transform: mx.Transform
    motion: Motion
    gravity: Gravity
    mesh: mx.Mesh


class Probe(mx.Entity):
    transform: mx.Transform
    motion: Motion
    mesh: mx.Mesh


engine = mx.Engine("N-body", width=1080, height=720)
scene = engine.scene("n-body")
scene.camera = mx.Camera(position=(0, 0, 85), target=(0, 0, 0))


@scene.on("startup")
def populate(ev):
    rng = random.Random(7)

    planet_shape = mx.modeling.sphere(radius=0.55)
    probe_shape = mx.modeling.pyramid(base=0.16, height=0.24)
    blue = mx.PBR(color="blue")
    green = mx.PBR(color="green")

    def orbit(radius):
        angle = rng.uniform(0, math.tau)
        x, y = math.cos(angle), math.sin(angle)
        position = (radius * x, radius * y, rng.uniform(-1, 1))
        velocity = (-y, x, 0)
        return mx.Transform(position=position), Motion(velocity=velocity)

    for _ in range(32):
        transform, motion = orbit(rng.uniform(3, 16))
        scene.spawn(Planet(
            transform=transform,
            motion=motion,
            gravity=Gravity(mass=rng.uniform(0.5, 3)),
            mesh=mx.Mesh(geometry=planet_shape, material=blue),
        ))

    for _ in range(2048):
        transform, motion = orbit(rng.uniform(5, 26))
        scene.spawn(Probe(
            transform=transform,
            motion=motion,
            mesh=mx.Mesh(geometry=probe_shape, material=green),
        ))


moving = scene.select(Motion)
sources = scene.select(Gravity)


@moving.system
def simulate(motions, clock):
    for motion in motions:
        position = motion.entity.transform.position

        for source in sources:
            r = source.entity.transform.position - position
            d2 = r.x * r.x + r.y * r.y + r.z * r.z + 0.05**2
            motion.velocity += r * (source.mass * clock.dt / (d2 * math.sqrt(d2)))

    for motion in motions:
        motion.entity.transform.position += motion.velocity * clock.dt


engine.run(scene)
```
