import manifoldx as mx

# 1. Give the paddle and ball their data.
WALL = 5.0
RADIUS = 0.25
HALF_WIDTH = 1.0
CONTACT = 0.15 + RADIUS  # Paddle top plus ball radius.

class Paddle(mx.Entity):
    transform: mx.Transform = mx.Transform()
    mesh: mx.Mesh = mx.Mesh(mx.box(2 * HALF_WIDTH, 0.3, 1), color="orange")

class Rally(mx.Component):
    playing: bool = False
    score: int = 0

class Ball(mx.Entity):
    transform: mx.Transform = mx.Transform(position=(0, 4, 0))
    mesh: mx.Mesh = mx.Mesh(mx.sphere(RADIUS), color="cyan")
    velocity: mx.Velocity = mx.Velocity(2, 0, 0)
    rally: Rally = Rally()


# 2. Set up the court.
engine = mx.Engine("Keep It Up", width=1080, height=720)
scene = engine.scene("game")
scene.camera = mx.Camera(position=(0, 3, 10), target=(0, 2, 0))
paddle = scene.spawn(Paddle())
ball = scene.spawn(Ball())

for side in (-1, 1):
    scene.spawn(
        mx.Transform(position=(side * (WALL + 0.05), 2, 0)),
        mx.Mesh(mx.box(0.1, 5, 1), color="gray"),
    )


# 3. Read input and move the ball 120 times per second.
class Landing(mx.Event):
    hit: bool

# Rust runs play. Each system sees its own writes immediately.
@scene.system(frequency=120)
def play(ctx: mx.Context):
    if not ball.rally.playing:
        if ctx.input.just_pressed("Space"):
            ball.rally.playing = True
            ball.rally.score = 0
            paddle.transform.position.x = 0
            ball.transform.position = mx.Vector3(0, 4, 0)
            ball.velocity.x = 2
            ball.velocity.y = 0
        return

    dx = ctx.input.axis("Left", "Right")
    reach = WALL - HALF_WIDTH
    x = paddle.transform.position.x + dx * 5 * ctx.dt
    paddle.transform.position.x = mx.clamp(x, -reach, reach)

    ball.velocity.y -= 9.81 * ctx.dt
    ball.transform.position += ball.velocity * ctx.dt
    limit = WALL - RADIUS
    x = ball.transform.position.x
    if abs(x) > limit:
        ball.transform.position.x = mx.clamp(x, -limit, limit)
        ball.velocity.x = -ball.velocity.x

    if ball.transform.position.y <= CONTACT and ball.velocity.y < 0:
        offset = ball.transform.position.x - paddle.transform.position.x
        # Count a graze if the ball overlaps the paddle horizontally.
        ctx.emit(Landing(hit=abs(offset) <= HALF_WIDTH + RADIUS))


# 4. Handle each landing and report the score.
class Result(mx.Event):
    score: int
    hit: bool

# Rust applies the changes from play before running resolve in the same step.
@scene.reaction
def resolve(event: Landing, ctx: mx.Context):
    ball.rally.playing = event.hit
    if event.hit:
        ball.transform.position.y = CONTACT
        ball.velocity.y = 8
        ball.rally.score += 1
    ctx.emit(Result(score=ball.rally.score, hit=event.hit))

# Python gets a copy of the result later. The simulation keeps running.
@scene.on
def report(event: Result):
    if event.hit:
        print(f"Score: {event.score}")
    else:
        print(f"Game over! Final score: {event.score}. Press Space to try again.")

print("Space to serve. Left and right arrows to move.")
engine.run(scene)
