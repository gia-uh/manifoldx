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
