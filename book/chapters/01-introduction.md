# Hello, World! Keep It Up {#keep-it-up}

A computer game is a simulation of a world in which the player can intervene. The world may be a city inhabited by thousands of people or a court occupied by a ball and a paddle. In either case, the computer has to remember the state of the world, determine how it changes over time, and produce an image of it.

In *Keep It Up*, the world consists of a ball, a paddle, and two walls. The player moves the paddle left and right to keep the ball in the air. Each return earns a point. A miss ends the rally.

![A return in Keep It Up. The cyan ball is rising to the right of the orange paddle.](keep-it-up.png)

The picture shows the ball just after a return. We will follow that point through the entire program, from the keystroke that moved the paddle to the line that printed the score.

The six Python listings in this chapter form a single program, `keep_it_up.py`. The ManifoldX 1.0.0rc1 archive includes the program and the Python package for Linux x86-64 with glibc 2.39 or later. The game has been tested with X11 and Vulkan. With `uv` installed, these commands run in the extracted directory. They create a Python 3.14 environment, install the package, and start the game. The first command may download Python.

```bash
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python --no-index \
    --find-links wheels "manifold-gfx==1.0.0rc1"
.venv/bin/python -I keep_it_up.py
```

Once this candidate is published on PyPI, you can instead install it in a fresh Python 3.14 environment on Linux x86-64 with glibc 2.28 or later.

```bash
python -m pip install --only-binary=:all: "manifold-gfx==1.0.0rc1"
```

The package provides the engine. Download `examples/keep_it_up.py` separately from the matching source tag and run `python -I keep_it_up.py` in its directory.

Space serves the ball. The arrow keys move the paddle for as long as they are held down. After a miss, another press of Space starts a new rally. The score appears in the terminal.

## Representing a virtual world

A photograph of a ball in flight records its position but tells us little about its velocity. Two balls at the same position, traveling in opposite directions, may be several meters apart a second later. To predict where either ball will be, a simulator must retain information that the photograph leaves out.

The **state** of a simulation consists of the information needed to determine its future behavior given the rules of the simulation and the inputs it will receive. In our game, position and velocity suffice to describe the flight of the ball. To resume an interrupted game we must also know the position of the paddle, whether a rally is in progress, and the score.

ManifoldX organizes this information by entity and component. An **entity** is an individual object in the simulated world. A **component** groups related properties of that object. The following declarations specify the components of a paddle and a ball.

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

An entity in ManifoldX starts with no components. The declarations give both objects a `Transform`, which locates the object in space, and a `Mesh`, which describes its geometry and color. The ball also has a velocity. The paddle needs no memory of its previous motion because the keys held down at any given instant determine its speed and direction.

ManifoldX supplies `Transform`, `Mesh`, and `Velocity`. The definition of `Rally` belongs to the game. The engine needs to know only that `playing` is a Boolean and `score` is an integer. The same type annotations that supply this information to the engine allow a Python editor to complete an expression such as `ball.rally.score`.

There is only one ball, so it is convenient to keep the score on the ball. In a game with several balls in play at once, a separate entity could hold the score shared by all of them. Such an entity would have no need for a position or a shape.

## Scenes, geometry, and cameras

A **scene** contains the objects that inhabit a world and the rules that govern them. A camera specifies a view of that world. The distinction allows a spectator in the stands and a player on the court to see the same game from different positions.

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

The calls to `spawn` create four entities. We keep references to the paddle and the ball because the program will move them. The two walls remain in place throughout the game. Each wall needs only a position and a mesh, which we can supply directly to `spawn`.

The camera looks from (0, 3, 10) toward (0, 2, 0), a point slightly below it. From this vantage point, increasing x moves an object to the right and increasing y moves it up. The ball and the paddle have volume, but their centers remain in the plane z = 0. This observation reduces the problem of catching a ball in a three-dimensional scene to comparing two horizontal positions at the right instant.

The walls illustrate a second distinction, between geometry and behavior. The right wall is a box of thickness 0.1 centered at x = 5.05. Its inner face lies at x = 5. A ball of radius 0.25 reaches that face when its center is at 4.75. The mesh supplies enough information to draw the wall. A rule for reversing the velocity of the ball will give the wall its familiar property of being solid.

## Simulating motion

The simulator calculates the position of the ball at successive instants. The interval between them is the **time step**, 1/120 of a second in this game.

A **system** is a procedure that updates the world. The combination of entities, components, and systems gives this design its name, the *entity component system* (ECS). Our periodic system, `play`, receives the time step in `ctx.dt` and the keyboard state in `ctx.input`.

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

A serve depends on the instant Space goes down. Holding it through a miss cannot start another rally. The `return` ends the serve step with the ball still at its initial height.

The paddle responds to the duration of a keystroke. In the rest of `play`, the axis gives −1 for Left, 1 for Right, and 0 for neither. At five units per second the paddle moves 5/120 of a unit per step. The function `clamp` keeps it inside the court.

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

Gravity changes the vertical velocity by −9.81 times the length of the step. The next line uses the updated velocity to calculate the displacement. This order of calculation is known as *semi-implicit Euler integration*. It relies on a property of ManifoldX systems that we will use again when keeping score. A system sees its own changes as soon as it makes them.

The ball reverses its horizontal velocity at a wall. Its vertical motion brings it back to the paddle. The top of the paddle is at y = 0.15, so the bottom of the ball reaches that height when its center descends to 0.40. At the first step that reaches or crosses this height, the game counts even a glancing blow as a return. The horizontal distance between centers may be as large as the half-width of the paddle plus the radius of the ball, or 1.25 units. This is a deliberately generous approximation to contact at a corner.

The first descent lasts 103 steps, about 0.86 seconds. By then the ball has traveled 2 × 103 / 120 ≈ 1.717 units to the right. The paddle must therefore travel at least 1.717 − 1.25 ≈ 0.467 units. Eleven steps of motion fall just short. Twelve suffice.

The following measurements come from a game in which the right arrow was held for the first 17 steps of motion. The paddle came to rest at x = 0.708. Between the last two rows the ball reverses direction and the player earns a point.

| Step | Ball x | Ball y | Vertical velocity | Score |
| --- | --- | --- | --- | --- |
| 17 | 0.283 | 3.896 | −1.390 | 0 |
| 102 | 1.700 | 0.421 | −8.339 | 0 |
| 103 | 1.717 | 0.400 | +8.000 | 1 |

At step 102 the ball is moving down at more than eight units per second. In the next 1/120 of a second it should fall about 0.07 units, taking its center well below 0.40. Yet the table puts it exactly at 0.40 and moving up. The table records the state at the end of each step. Two calculations took place in the last one.

## Events and interaction

The last line of `play` announces that the ball has reached the height of the paddle and records whether the two overlap. A statement about something that has happened in the simulated world is called an **event**. In this case the event is a `Landing`, and a single bit of information distinguishes a hit from a miss.

The first calculation, in `play`, puts the center at about 0.35 and detects the overlap. The second determines the consequences of the landing. In a different game a successful catch might bring the ball to rest. In ours it sends the ball back into the air. A **reaction** associates a rule with an event. The annotation `event: Landing` identifies the event that activates `resolve`.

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

The engine applies the changes made by `play` before it runs `resolve` in the same step. A hit places the ball at contact height, gives it an upward velocity of eight units per second, and adds a point. A miss leaves `playing` false. In either case the reaction emits a `Result` containing the score after the decision. A third function reports that result to the player.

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

**The division of labor.** A simulation and a report about it have different demands on time. The direction of the ball on the next step depends on the outcome of the collision. It is of no consequence to the flight of the ball whether the terminal has finished printing the score.

ManifoldX exploits this difference. Python builds the scene and registers the three functions. When `engine.run(scene)` starts the game, ManifoldX analyzes the bodies of `play` and `resolve`. These functions use a subset of Python that the engine can translate into a sequence of typed operations. A compiler called Cranelift turns those operations into machine instructions for the CPU. This is *just-in-time compilation*. The programmer writes the rules in Python, and the engine, written in Rust, schedules and executes the compiled rules.

The renderer works independently. It takes the latest complete state of the world and uses the graphics processor to draw the view from the camera. A display refreshing 60 times a second can show a simulation that advances 120 times a second. If a calculation takes longer than usual, the renderer can draw the previous state again.

The function `report` runs in the Python interpreter. It receives a copy of each result through a queue. By the time the terminal prints `Score: 1`, the ball may already be well on its way back up.

| Function | What activates it | Where it runs |
| --- | --- | --- |
| `play` | Each 1/120 second of simulation | Native code on the CPU |
| `resolve` | A `Landing` in the current step | Native code on the CPU |
| `report` | A queued `Result` | Python interpreter |

**A small experiment.** A stricter version of *Keep It Up* requires the center of the ball to be over the paddle. The only change to the program is the replacement of `abs(offset) <= HALF_WIDTH + RADIUS` by `abs(offset) <= HALF_WIDTH`.

The paddle must now cover about 0.717 units on the first descent. At five units per second, the shortest successful move takes 18 steps. The extra six steps amount to 50 milliseconds of movement. The court looks exactly as it did before, and the very same 17-step move recorded in the table now loses the game.

The entire program occupies 98 lines of Python. Behind those lines are a compiler, a scheduler, and a graphics processor. Much of this book is devoted to understanding how they work together and what kinds of worlds we can build with them.

```python {export=keep_it_up.py echo=false}
<<players>>


<<court>>


<<serve>>

<<move>>


<<resolve>>

<<report>>
```
