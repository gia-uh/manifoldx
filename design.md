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

## Rigid bodies

A fixed floor supports a dry-stacked wall. A dynamic body declared with `.asleep()` keeps its starting pose until an awake dynamic body touches it. Fixed supports and other sleeping bodies do not trigger it. Wake propagates through touching dynamic bodies in the same step. A heavy ball knocks bricks loose while lighter balls bounce and spinning cylinders land behind the wall. Each visible prop declares its mesh and physical shape independently. Python builds the initial scene once. Rust owns every physics step, including contacts and sleeping, and publishes positions and rotations for rendering.

```python {run export=examples/rigid_bodies.py}
import manifoldx as mx
from manifoldx.modeling import Mesh as Geometry


class Prop(mx.Entity):
    transform: mx.Transform
    mesh: mx.Mesh
    body: mx.RigidBody
    collider: mx.Collider


engine = mx.Engine("Brick wall", width=1080, height=720)
scene = engine.scene("brick-wall")
scene.camera = mx.Camera(position=(11, 8, 15), target=(0, 1.8, -1))
scene.physics.gravity = (0, -9.81, 0)
scene.physics.fixed_dt = 1 / 120


@scene.on("startup")
def build(ev):
    def spawn(position, geometry, color, body, collider):
        return scene.spawn(Prop(transform=mx.Transform(position=position),
                                mesh=mx.Mesh(geometry=geometry, material=mx.PBR(color=color)),
                                body=body, collider=collider))

    floor = (36, 0.5, 32)
    spawn((0, -0.25, 0), Geometry.box(*floor), "#aaaaaa",
          mx.RigidBody.fixed(), mx.Collider.box(*floor, friction=0.8))

    size = (0.8, 0.36, 0.5)
    brick = Geometry.box(*size)
    for row in range(8):
        for col in range(16):
            x = (col - 7.5 + 0.5 * (row % 2)) * size[0]
            spawn((x, (row + 0.5) * size[1], 0), brick, "#ba674b",
                  mx.RigidBody.dynamic(mass=2).asleep(), mx.Collider.box(*size, friction=0.7))

    ball = Geometry.icosphere(radius=0.26)
    drum = Geometry.cylinder(radius=0.24, height=0.56)
    for i in range(64):
        pos = ((i % 8 - 3.5) * 0.85, 3.5 + 0.3 * (i % 3), -2 - (i // 8) * 0.85)
        if i % 2 == 0:
            spawn(pos, ball, "#409aca", mx.RigidBody.dynamic(mass=0.4),
                  mx.Collider.sphere(radius=0.26, restitution=0.85))
        else:
            spawn(pos, drum, "#e0b44e", mx.RigidBody.dynamic(mass=3, angular_velocity=(4, 0, 1)),
                  mx.Collider.cylinder(radius=0.24, height=0.56, friction=0.6))

    spawn((0.3, 2.2, 5), Geometry.icosphere(radius=0.5), "#535a67",
          mx.RigidBody.dynamic(mass=40, velocity=(0, 0, -10)),
          mx.Collider.sphere(radius=0.5))


engine.run(scene)
```

## Sculpture garden

Build each model once and reuse it when placing the pieces. The statue blends signed distance fields. The pedestal has beveled edges, the column and pot use profiles of revolution, the arches share a swept section, and the plant grows by rewriting an L-system. The lawn and stone use seeded procedural materials. Each piece declares its own transform and mesh.

```python {run export=examples/sculpture_garden.py}
import manifoldx as mx
from manifoldx.modeling import Model, Path, SDF

engine = mx.Engine("Sculpture garden", width=1080, height=720)
scene = engine.scene("garden")
scene.camera = mx.Camera(position=(4, 3, 7), target=(0, 1.4, 0))

marble = mx.PBR(color=mx.Texture.marble(stone="#eee5d6", vein="#687477", seed=3), roughness=0.32)
grass = mx.PBR(color=mx.Texture.grass(seed=7), roughness=0.95)
clay = mx.PBR(color="#ad6246", roughness=0.85)
leaf = mx.PBR(color="#528345", roughness=0.7)

# Model one side of the figure and reflect it across the body's centre.
arm = SDF.capsule((0.23, 1.25, 0), (0.39, 0.79, 0.08), radius=0.08)
leg = SDF.capsule((0.13, 0.80, 0), (0.18, 0.11, 0), radius=0.11)
side = arm.union(leg)
figure = SDF.smooth_union(
    SDF.ellipsoid(center=(0, 1.03, 0), radii=(0.26, 0.41, 0.17)),
    SDF.sphere(center=(0, 1.54, 0), radius=0.18),
    side, side.reflected(axis="x"), radius=0.08,
).surface(cell_size=0.015)

# Profiles are (radius, height) pairs in metres, from the bottom up.
column = Model.profile([(0, 0), (.32, 0), (.32, .14), (.20, .22),
                        (.16, 2.45), (.28, 2.52), (.28, 2.65), (0, 2.65)]).revolve(axis="y")
pot = Model.profile([(.13, 0), (.25, .48), (.21, .48),
                     (.10, .06), (0, .06), (0, 0)]).revolve(axis="y")
arch = Model.rectangle(width=.18, depth=.30).sweep(Path.arch(span=1.6, rise=.8, jamb=1.7))

# F grows a stem, L places a leaf, and brackets grow a branch then return.
plant = Model.lsystem(axiom="FL", rules={"F": "F[+FL]/F[-FL]"},
                      iterations=3, step=.09, angle=28, stem_radius=.012,
                      leaf=Model.ellipsoid(radii=(.04, .075, .012)))


class Piece(mx.Entity):
    transform: mx.Transform
    mesh: mx.Mesh


@scene.on("startup")
def build(ev):
    lawn = Model.box(width=8, height=.1, depth=6)
    pedestal = Model.box(width=1.4, height=.6, depth=1).bevel(.06)
    pieces = [
        (lawn, grass, (0, -.05, 0)),
        (pedestal, marble, (0, .30, 0)),
        (figure, marble, (0, .60, 0)),
        (column, marble, (0, 0, -1.05)),
        (pot, clay, (1.45, 0, .45)),
        (plant, leaf, (1.45, .06, .45)),
    ]
    pieces.extend((arch, marble, (x, 0, -2.1)) for x in (-1.78, 0, 1.78))
    for model, material, position in pieces:
        scene.spawn(Piece(
            transform=mx.Transform(position=position),
            mesh=mx.Mesh(geometry=model, material=material),
        ))


engine.run(scene)
```
