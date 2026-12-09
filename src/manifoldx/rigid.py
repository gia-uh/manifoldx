"""Rigid-body scene components and startup configuration."""

from dataclasses import dataclass
from math import isfinite

from manifoldx.components import Component
from manifoldx.types import Float, Vector3


class RigidBody(Component):
    """Mass in kg and initial world-space velocities in m/s and radians/s."""

    mass: Float
    velocity: Vector3
    angular_velocity: Vector3
    initially_asleep: Float

    def asleep(self):
        """Start dormant until an awake dynamic body makes contact."""
        return type(self)(**(self._field_values | {"initially_asleep": 1}))

    @classmethod
    def fixed(cls):
        return cls(mass=0)

    @classmethod
    def dynamic(cls, mass, velocity=(0, 0, 0), angular_velocity=(0, 0, 0)):
        if not isfinite(mass) or mass <= 0:
            raise ValueError("dynamic mass must be positive and finite")
        return cls(mass=mass, velocity=velocity, angular_velocity=angular_velocity)


class Collider(Component):
    """A centred shape in metres. Box dimensions and cylinder height are full lengths."""

    shape: Float
    dimensions: Vector3
    friction: Float
    restitution: Float

    @classmethod
    def box(cls, width, height, depth, *, friction=0.5, restitution=0):
        return cls(shape=0, dimensions=(width, height, depth), friction=friction, restitution=restitution)

    @classmethod
    def sphere(cls, radius, *, friction=0.5, restitution=0):
        return cls(shape=1, dimensions=(radius, 0, 0), friction=friction, restitution=restitution)

    @classmethod
    def cylinder(cls, radius, height, *, friction=0.5, restitution=0):
        return cls(shape=2, dimensions=(radius, height, 0), friction=friction, restitution=restitution)


@dataclass
class _PhysicsSettings:
    gravity: tuple = (0, -9.81, 0)
    fixed_dt: float = 1 / 120

    def _register(self, world):
        if RigidBody not in world._schemas and Collider not in world._schemas:
            return
        from manifoldx._core_native import _RigidProgram

        if RigidBody not in world._schemas or Collider not in world._schemas:
            raise ValueError("rigid-body scenes require both RigidBody and Collider")
        transform = world._column("Transform")
        body = world._column(RigidBody)
        collider = world._column(Collider)
        program = _RigidProgram(transform, body, collider, self.gravity, self.fixed_dt)
        world._systems.append(("rigid bodies", None, [transform, body, collider], [transform], program))
