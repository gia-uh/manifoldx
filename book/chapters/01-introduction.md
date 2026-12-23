# Hello, World! Keep It Up {#keep-it-up}

Press **Space** and take your hands off the keyboard. A cyan ball falls to the right of an orange paddle. Less than a second later the game is over. Now serve again, tap the right arrow and let go. How little can you move and still save the ball?

You have one way to intervene, moving the paddle, and one goal, keeping the ball in play. Each return earns a point.

![The first return. The ball is already climbing and the paddle is still where it caught the ball.](keep-it-up.png)

For this first game, use the ManifoldX 1.0.0rc1 archive on Linux x86-64 with glibc 2.39 or later, X11 and a Vulkan driver. Open a terminal in the extracted folder containing `wheels/` and `keep_it_up.py`. With `uv` installed, run the following commands. The first command may download Python 3.14.

```bash
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python --no-index \
    --find-links wheels "manifold-gfx==1.0.0rc1"
.venv/bin/python -I keep_it_up.py
```

Keep the terminal visible for the score. Use the left and right arrows to move, press Space after a miss to play again, and close the window to quit. If you type along, put all six Python listings in one file, in order.

## Give the ball a memory

Freeze the game just after a return. A photograph tells you where the ball is. Can you tell whether it is rising or falling? Can you tell whether you have scored one point or ten? To resume the game we need to remember more than we can see.

```python {name=players}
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
```

An **entity** is one thing in our world. A **component** holds a piece of its state. Systems change that state. These three ideas give the *entity component system* (ECS) its name. In ManifoldX an entity starts empty. Both `Paddle` and `Ball` give their instances a `Transform` for position and a `Mesh` for shape and color. The paddle needs no stored velocity because the player chooses its motion afresh on every step.

The ball carries a velocity and a component of our own, `Rally`. Its two fields answer “Are we playing?” and “How many returns have we made?” We keep them on the ball because there is exactly one ball in this game. If two balls shared a score, where would you put it?

The type annotations serve two readers. Your editor can tell you what follows `ball.rally.` and the engine can reserve space for a Boolean and an integer before play begins.

## Build the court

Imagine standing behind the camera. Positive x points right, positive y points up, and the camera looks back toward the court from positive z. All the action takes place at z = 0. The scene is three-dimensional, but one horizontal distance will decide each point.

```python {name=court}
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
```

`Engine` manages the window and runs the simulation. A **scene** groups the objects and rules of one world. Calling `spawn` adds an instance to that world. We keep references to the paddle and ball because we will move them. The walls can stay where we put them.

Look at the right wall. Its center is at x = 5.05 and its thickness is 0.1, so its inner face is at x = 5. The ball has radius 0.25. Its center must turn around at 4.75. The paddle is wider, so its center can only reach 4. These limits come from the shapes we chose. Drawing a wall alone would let the ball fly straight through it.

## Play one step at a time

A **system** is a rule that runs on a schedule. Our only system, `play`, runs 120 times per simulated second. The engine supplies a context with the keyboard state and the length of this step, `ctx.dt`. At our chosen frequency that is 1/120 of a second.

```python {name=serve}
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
```

Notice where the `return` sits. While the game is idle, each step either waits or sets up a serve. Even the step that accepts Space ends here. The ball starts falling on the following step. Holding Space through a miss cannot start another game because `just_pressed` needs a fresh press.

The next lines continue inside `play`. While the rally is live, holding an arrow moves the paddle. The axis gives −1 for left, 1 for right and 0 when neither is held. Multiplying by `ctx.dt` converts five units per second into the distance to move now.

```python {name=move}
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
```

First we update the vertical velocity, then we use that new velocity to move the ball. A system can read its own changes immediately. At a wall we keep the center inside the court with `clamp` and reverse the horizontal velocity.

The paddle is 0.3 units thick and centered at y = 0. Its top is at 0.15, so the bottom of the ball reaches it when the center falls to 0.40. We check only on the way down. At that height we give the player the benefit of a graze. If the two shapes overlap horizontally, the return counts. This forgiving rule uses the sum of the half-width and the radius, 1.25, instead of computing the exact contact with a corner.

**How short can that first tap be?** The first landing comes on motion step 103, about 0.86 seconds after the serve. By then the ball has traveled 2 × 103 / 120 ≈ 1.717 units to the right. To save it, the paddle must move at least 1.717 − 1.25 ≈ 0.467 units. Each step to the right buys 5 / 120 units. Eleven steps fall just short. Twelve are enough.

Here is one actual return, with Right held for the first 17 motion steps. The paddle stops at x = 0.708. Watch what happens to the vertical velocity between the last two rows.

| Step | Ball x | Ball y | Vertical velocity | Score |
| --- | --- | --- | --- | --- |
| 17 | 0.283 | 3.896 | −1.390 | 0 |
| 102 | 1.700 | 0.421 | −8.339 | 0 |
| 103 | 1.717 | 0.400 | +8.000 | 1 |

## Turn a landing into a point

Where did the upward velocity of 8 come from? There is no instruction in `play` that launches the ball. Look at its last line.

An **event** records something that happened. Every time the ball reaches paddle height, `play` sends a `Landing` with a single answer, hit or miss. The annotation on the first argument of `resolve` tells ManifoldX which event should wake it up.

```python {name=resolve}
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
```

A **reaction** runs in the same simulation step as the event that triggered it. The engine applies the movement from `play` first. On a hit, `resolve` puts the ball exactly at contact height, launches it upward and adds a point. On a miss, `playing` becomes false and the next step waits for Space. Either way, the outgoing `Result` carries the score as it stands after that decision.

```python {name=report}
# Python gets a copy of the result later. The simulation keeps running.
@scene.on
def report(event: Result):
    if event.hit:
        print(f"Score: {event.score}")
    else:
        print(f"Game over! Final score: {event.score}. Press Space to try again.")

print("Space to serve. Left and right arrows to move.")
engine.run(scene)
```

**Who runs the loop?** Look at the last line, `engine.run(scene)`. Until then Python has been building the scene and registering functions. At startup ManifoldX checks the instructions in `play` and `resolve`. A compiler called Cranelift translates them into machine code for your CPU. This is called just-in-time compilation because it happens when you start the game. These functions use a supported subset of Python. The Rust engine schedules them without calling the Python interpreter on each step.

Follow the first point. The engine runs `play`, applies its changes, runs `resolve` for the landing and makes the completed state available to the renderer. The renderer draws the latest complete state whenever it can present another frame. A screen refreshing 60 times a second can show a game that advances 120 times a second.

Meanwhile, `report` runs in ordinary Python. It receives a copy of the result through a queue. The ball can already be in the air by the time the terminal prints `Score: 1`. A slow terminal cannot hold the ball down.

You can now read the three decorators as a description of the loop.

| Function | What starts it? | Where does it run? |
| --- | --- | --- |
| `play` | Each 1/120 second of simulation | Native code on the CPU |
| `resolve` | A `Landing` in this step | Native code on the CPU |
| `report` | A queued `Result` | Python interpreter |

**Try changing one rule.** In a copy of the file, change the hit test from `abs(offset) <= HALF_WIDTH + RADIUS` to `abs(offset) <= HALF_WIDTH`. Leave the graphics alone. Predict how many steps to the right the first save now requires, then play. The court looks identical. Which rule feels fairer when the edge of the ball brushes the paddle?

**Check your prediction.** With the stricter rule, the paddle has to cover about 0.717 units. It takes 18 steps. The very same 17-step tap that earned a point in our table now loses the game. Six extra steps amount to just 50 milliseconds of movement.

```python {export=keep_it_up.py echo=false}
<<players>>


<<court>>


<<serve>>

<<move>>


<<resolve>>

<<report>>
```
