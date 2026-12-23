import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import manifoldx as mx
from manifoldx import ui

WALL, RADIUS = 6.0, 0.2
CONTACT = 0.15 + RADIUS
ROWS, COLS = 3, 5
MENU, SERVING, PLAYING, PAUSED, WON, LOST = range(6)

class Ball(mx.Entity):
    transform: mx.Transform = mx.Transform((1, 3.35, 0))
    mesh: mx.Mesh = mx.Mesh(mx.sphere(RADIUS), color="cyan")
    velocity: mx.Velocity = mx.Velocity()
    collider: mx.Collider = mx.Collider(mx.box(0.4, 0.4, 0.4))

class Rail(mx.Entity):
    transform: mx.Transform
    mesh: mx.Mesh
    collider: mx.Collider = mx.Collider.from_mesh()

class Paddle(mx.Entity):
    transform: mx.Transform = mx.Transform()
    mesh: mx.Mesh = mx.Mesh(mx.box(2, 0.3, 1), color="orange")
    collider: mx.Collider = mx.Collider.from_mesh()

class Brick(mx.Entity):
    transform: mx.Transform = mx.Transform()
    mesh: mx.Mesh = mx.Mesh(mx.box(1.5, 0.5, 1), color="yellow")
    collider: mx.Collider = mx.Collider.from_mesh()


class Match(mx.Component):
    phase: int = MENU
    strict: bool = False
    lives: int = 3
    score: int = 0
    normal_best: int = 0
    strict_best: int = 0

engine = mx.Engine("Chime Court", width=1080, height=720)
scene = engine.scene("court")
scene.camera = mx.Camera(position=(0, 4, 12), target=(0, 4, 0))
ball = scene.spawn(Ball())
paddle = scene.spawn(Paddle())
game = Match()
scene.spawn(game)

for x in (-WALL - 0.05, WALL + 0.05):
    side = mx.Mesh(mx.box(0.1, 8, 1), color="gray")
    scene.spawn(Rail(mx.Transform((x, 4, 0)), side))
top = mx.Mesh(mx.box(12, 0.1, 1), color="gray")
scene.spawn(Rail(mx.Transform((0, 8.05, 0)), top))


class NewGame(mx.Event):
    pass

@scene.reaction
def begin(event: NewGame, ctx: mx.Context):
    for brick in ctx.query(Brick):
        ctx.destroy(brick)
    for row in range(ROWS):
        for col in range(COLS):
            pos = mx.Vector3(2 * (col - 2), 4.8 + row, 0)
            ctx.spawn(Brick(), position=pos)
    game.score = 0
    game.lives = 3
    game.phase = SERVING


@scene.system(frequency=120)
def play(ctx: mx.Context):
    if game.phase == SERVING:
        paddle.transform.position.x = 0
        ball.transform.position = mx.Vector3(1, 3.35, 0)
        ball.velocity.x = 3
        ball.velocity.y = -3
        game.phase = PLAYING
        return
    if game.phase != PLAYING:
        return

    dx = ctx.input.axis("Left", "Right")
    x = paddle.transform.position.x + dx * 6 * ctx.dt
    paddle.transform.position.x = mx.clamp(x, 1 - WALL, WALL - 1)
    ball.transform.position += ball.velocity * ctx.dt

    if ball.transform.position.y < -RADIUS:
        game.lives -= 1
        game.phase = SERVING if game.lives > 0 else LOST

@scene.reaction
def rebound(hit: mx.Contact[Ball, Rail], ctx: mx.Context):
    hit.bounce()


@scene.reaction
def strike(hit: mx.Contact[Ball, Brick], ctx: mx.Context):
    hit.bounce()
    ctx.destroy(hit.other)
    game.score += 1
    ctx.tone(hz=330 + 30 * game.score, seconds=0.12)

    if game.strict:
        game.strict_best = max(game.strict_best, game.score)
    else:
        game.normal_best = max(game.normal_best, game.score)
    if game.score == ROWS * COLS:
        game.phase = WON


@scene.reaction
def catch(hit: mx.Contact[Ball, Paddle], ctx: mx.Context):
    if hit.normal.y <= 0 or ball.velocity.y >= 0:
        return
    offset = ball.transform.position.x - paddle.transform.position.x
    if game.strict and abs(offset) > 1:
        return
    ball.transform.position.y = CONTACT
    ball.velocity.x = 5 * mx.clamp(offset, -1, 1)
    ball.velocity.y = 6
    ctx.tone(hz=220, seconds=0.06)


class Pause(mx.Event):
    paused: bool

class MainMenu(mx.Event):
    pass

@scene.reaction
def pause(event: Pause, ctx: mx.Context):
    if game.phase == PLAYING and event.paused:
        game.phase = PAUSED
    elif game.phase == PAUSED and not event.paused:
        game.phase = PLAYING

@scene.reaction
def leave(event: MainMenu, ctx: mx.Context):
    game.phase = MENU


@scene.ui(resolution=(1080, 720))
def interface(ctx: mx.UIContext):
    best = game.strict_best if game.strict else game.normal_best
    if game.phase == PLAYING:
        with ui.Anchor("top-left", padding=20):
            ui.Text(f"Score {game.score}    Best {best}    Lives {game.lives}")
        with ui.Anchor("top-right", padding=20):
            if ui.Button("Pause") or ctx.input.just_pressed("Escape"):
                ctx.emit(Pause(paused=True))
        return
    if game.phase == SERVING:
        return

    with ui.Anchor("center"), ui.Panel(modal=True) as panel, ui.Column(gap=12):
        if game.phase == MENU:
            ui.Text("Chime Court")
            ui.Text("Move with the arrow keys. Clear all the chimes.")
            ui.Checkbox("Strict returns", checked=mx.bind(lambda: game.strict))
            ui.Text(f"Best {best}")
            if ui.Button("Play", autofocus=True):
                ctx.emit(NewGame())
        elif game.phase == PAUSED:
            ui.Text("Paused")
            if ui.Button("Resume", autofocus=True) or panel.dismissed:
                ctx.emit(Pause(paused=False))
            if ui.Button("Restart"):
                ctx.emit(NewGame())
        else:
            ui.Text("Court cleared!" if game.phase == WON else "Game over")
            ui.Text(f"Score {game.score}    Best {best}")
            if ui.Button("Play again", autofocus=True):
                ctx.emit(NewGame())

        if game.phase != MENU and ui.Button("Main menu"):
            ctx.emit(MainMenu())


path = Path.home() / ".chime-court.json"
if path.exists():
    records = json.loads(path.read_text())
    game.normal_best = records["normal"]
    game.strict_best = records["strict"]

engine.run(scene)

with NamedTemporaryFile("w", dir=path.parent, delete=False) as temp:
    json.dump({"normal": game.normal_best, "strict": game.strict_best}, temp)
Path(temp.name).replace(path)
