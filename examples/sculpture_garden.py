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
