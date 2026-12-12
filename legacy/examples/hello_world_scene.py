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
