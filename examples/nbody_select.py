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
