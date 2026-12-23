# Building an Interactive World {#chime-court}

An architect can show a client a film of a walk through a building long before anyone lays the foundations. As long as the client is content to follow the route the architect chose, a sequence of images will do. Halfway up the stairs, the client pauses the film to see whether the front door is visible from the landing. The camera, unfortunately, never turns around.

To produce that view, the computer needs a description of the building from which it can construct an image for any position of the observer. If the client can also open a door, the computer must remember which doors are open. If a door swings shut under its own weight, the computer has work to do even while the observer stands still.

These three capabilities underlie a great variety of interactive applications. We **model** a world by choosing what to represent about it. We **simulate** its evolution by specifying how it changes with time and how a person can intervene. We **render** a view of it from the position of an observer. The person sees the result of an action and uses that information to decide what to do next.

ManifoldX is a library for building such applications in Python. A program describes the objects that inhabit a world and supplies the rules that govern them. The engine takes care of running those rules, collecting input and producing successive views of the world. Much of the art of programming an interactive application lies in deciding which properties of the world deserve a place in the program at all.

## A first game in ManifoldX

Our first world is small enough to fit in a single view. In *Chime Court*, the player moves a paddle along the bottom of a court to keep a ball in play. Each time the ball strikes one of the fifteen yellow bricks, the brick disappears and sounds a note. The object of the game is to clear the court before losing three balls.

![A round of Chime Court. The three images of the ball trace a single shot from the serve to the paddle and on to the first brick.](court.svg)

The left and right arrow keys move the paddle. The ball leaves the paddle almost vertically after a return near the middle and at a sharper angle after a return near either end. A player who has learned to get under the ball can begin to aim for a particular brick. On the opening shot, a few hundredths of a second separate a well-aimed return from a miss.

Suppose we interrupt the game just before the ball reaches the paddle. The player has already released the key. If we resume the game tomorrow, the ball should land exactly where it would have landed today.

## The state of a simulation

A photograph would tell us where to put the ball. It would leave us guessing which way to send it. A ball on its way up can pass through exactly the same point on its way down.

We could save the entire history of the game, beginning with the serve and recording the times at which the player pressed and released each key. If the simulation were perfectly reproducible, replaying that history would take us back to the instant we wanted. A simpler solution is to keep just enough information about the present to dispense with the past.

The **state** of a simulation is the information that, together with the rules and future inputs, determines its subsequent behavior. In our game, the position and velocity of the ball suffice to continue its flight until the next collision. To determine what it will collide with, we also need the position of the paddle and the set of bricks still on the court. To decide whether a miss ends the game, we need the number of lives left.

The choice of state depends on the rules. Our paddle stops as soon as the player releases the key, so its position suffices to resume play. A paddle that slid to a stop on ice would need a velocity of its own. A change in the behavior we want to reproduce has changed the data we must store.

### Entities and components

We can organize the state by identifying the individual objects whose history matters to us. Each of these objects is an **entity**. Two bricks cut to the same dimensions and painted the same color are distinct entities because either can disappear while the other remains.

A **component** groups properties that serve a common purpose. A transform locates an object in space. A mesh describes the surface we draw. A collider describes the shape we use to detect contact. In ManifoldX an entity acquires each of these capabilities through a field in its Python declaration.

```python {name=pieces}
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
```

The type annotations serve two readers. A Python editor can infer the type of `ball.velocity.x` from the declarations. The engine can determine which data to allocate for every ball we create. Since each instance gets its own components, moving one brick leaves the positions of all the others alone.

The distinction between the mesh and the collider gives us a useful freedom. The player sees a sphere, but the game judges a close return using a box just wide enough to enclose it. Near a corner the box includes a little space outside the sphere, making a glancing return easier. For the other objects the boxes we draw already have the shapes we want for contact, so `from_mesh()` suffices.

Composition also lets us express similarities among objects without inventing a family tree for them. A rail and a brick share a representation of shape and position. They differ in what happens when the ball hits them. We can describe those two facts independently.

### The scene and its camera

A **scene** brings the entities of a world together in a common coordinate system. In our court the x axis runs to the right, the y axis points up and the z axis points toward the spectator. We place the center of the paddle at the origin and use half its width as our unit of length. This choice makes its two ends particularly easy to locate. When the center is at x, the ends are at x − 1 and x + 1.

One further entity represents the match itself. Its score must survive the loss of a ball, and its records must survive the end of a match. Giving these quantities their own component lets us reset the position of the ball, start a new round and preserve a record independently.

```python {name=court}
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
```

A call to `scene.spawn` places an entity in the scene. We keep the values returned for the ball and paddle because the rules refer to those two individuals throughout the game. For the match we already hold a reference to the component we want to consult, so we can supply it directly to `spawn`. The resulting entity has neither a transform nor a mesh. The match belongs to the scene even though it occupies no space on the court.

The camera at (0, 4, 12) looks toward the middle of the court at (0, 4, 0). Moving it closer would make the paddle occupy more pixels and the ball traverse more pixels per second. It would have no effect on the time the player has to reach the ball. We will exploit this independence throughout the book. A simulation written in world coordinates can support several views of the same events.

## Creating and removing entities

The geometry of the court stays fixed. The collection of bricks changes throughout play, and we need to address its members in two quite different ways. When the ball hits a brick, we need the identity of that particular brick. When the player starts over, we need every brick that remains, however many there are and wherever the player has left them.

A **query** selects entities by a property they share. Here the property is simply that each is an instance of `Brick`. We could keep a Python list of the objects we created, but then every operation that removed a brick from the scene would have to keep the list up to date. With a query, the scene keeps track of which bricks remain.

We run the query whenever the player asks for a new game. We represent that request by an **event**, a value whose type identifies what happened and whose fields carry any accompanying information. Every new game begins with the same arrangement of bricks, so the event can be as simple as an instance of an empty class.

```python {name=rack}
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
```

The decorator `@scene.reaction` registers a function to run when the scene receives an event of the type declared by its first parameter. A click on Play and a request to restart a suspended game both produce a `NewGame`. The same function handles the two cases, even though the court is empty on one occasion and may be nearly full on the other.

The second argument, `ctx`, is the **execution context**. It gives the function a consistent view of the scene and a way to request changes. The query visits the bricks that existed when the reaction began. The calls to `destroy` and `spawn` record changes that the engine applies together when the reaction finishes. We can therefore remove the very objects we are visiting without changing the meaning of the iteration.

Two loops suffice to describe the arrangement. The five column centers are two units apart, with the middle column at x = 0. Each successive row is one unit higher than its predecessor. The position argument initializes the transform that we declared on each brick. The resulting objects have independent lives even though a single expression describes all fifteen positions.

There is a useful check on this design. Every new game begins with fifteen bricks and a score of zero. If each hit removes one brick and awards one point, the sum of the score and the number of remaining bricks must stay equal to fifteen. This **invariant** holds for every possible sequence of shots. It can uncover an error even in a game for which we have no idea where the ball ought to go next.

## Simulating motion in discrete time

An event such as `NewGame` occurs at an instant of the player's choosing. The motion of the ball poses a different problem. It continues between events, including the long intervals in which the player supplies no input.

We approximate continuous motion by computing the state at a succession of instants separated by an interval Δt, the **time step**. If the velocity of an object remains constant during that interval, its displacement is the product of its velocity and Δt. This gives us a particularly simple rule for advancing the simulation.

**New position = old position + velocity × Δt.**

The units matter. A velocity of six world units per second gives a displacement of 0.05 units in a step of 1/120 second. If we double the frequency, each displacement becomes half as large. Over an uninterrupted second of flight the ball covers the same distance.

A function that advances some aspect of the world is a **system**. In ManifoldX we can give a system a frequency and leave the scheduling of its calls to the engine. A system can operate on one entity, on a few named entities or on all the entities selected by a query. This organization of data and behavior is known as an *entity component system* (ECS).

```python {name=motion}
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
```

The system implements two models of motion in three lines of arithmetic. The horizontal velocity of the paddle follows directly from the keys the player currently holds. The input axis supplies −1 for Left, 1 for Right and 0 when the two directions balance. The velocity of the ball, in contrast, is part of its state. A collision can change it, and the ball retains that change long after the collision is over.

The inside faces of the rails lie at x = −6 and x = 6. Since the paddle extends one unit to either side of its center, its center can range from −5 to 5. The call to `mx.clamp` enforces this constraint even when the player holds down a key indefinitely.

The court has no lower rail. Once the top of the ball has fallen below the line y = 0, the player has lost a life. The system can decide at once whether to serve another ball or end the round. The surviving bricks stay where they are.

```python {name=walls}
    if ball.transform.position.y < -RADIUS:
        game.lives -= 1
        game.phase = SERVING if game.lives > 0 else LOST

@scene.reaction
def rebound(hit: mx.Contact[Ball, Rail], ctx: mx.Context):
    hit.bounce()
```

## Collisions and the rules of the game

A ball can meet a rail, a brick or the paddle at exactly the same angle and speed. At the rail it changes direction. At a brick it also earns a point. At the paddle the player gets a chance to aim. The engine can tell us which two shapes touched and where. The rules of the game supply the rest.

The annotation `mx.Contact[Ball, Rail]` selects encounters between the ball and a rail. The contact supplies a **normal**, a unit vector perpendicular to the surface. For an ordinary bounce, the component of velocity along the normal changes sign and the component parallel to the surface remains unchanged. A ball approaching the right rail with velocity (5, 6, 0) leaves with velocity (−5, 6, 0).

The call to `hit.bounce()` handles the placement of the ball at the surface as well as the change of velocity. The same operation will serve for a brick. The difference is that we want the brick to disappear, to award a point and to play a sound.

```python {name=chime}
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
```

The contact carries the identity of the brick in `hit.other`. The query in `begin` can replace the whole collection, while `strike` can remove a single member without knowing which row or column it came from.

The order of the statements in `strike` has an audible consequence. The first hit raises the score from zero to one, so the first tone has a frequency of 330 + 30 × 1 = 360 Hz. Each successive hit adds another 30 Hz. A player can hear roughly how far the game has progressed even with eyes fixed on the paddle.

The reaction can use the new score as soon as it has assigned it. Other systems see the change when the engine commits the reaction's work. Both properties are useful here. The first lets us reason about the statements in a function in their ordinary Python order. The second keeps another system from observing the disappearance of a brick while the score still has its previous value.

### Giving the player control over a collision

An ordinary bounce off a horizontal paddle would reverse the vertical motion of the ball and leave the horizontal motion unchanged. Once the player had learned to catch the ball, moving the paddle a little farther would have no effect on the direction of the next shot. The arrangement of the remaining bricks would matter very little to the decision of where to stand.

A small departure from the physics of an ordinary bounce gives the player a means of aiming. We let the distance from the middle of the paddle determine the horizontal velocity of the returning ball. The sign of that distance determines the direction.

```python {name=return}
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
```

A contact on the upper face of the paddle has an upward normal. We take it into account only while the ball is descending. This qualification matters when a player moves the paddle sideways just as the ball passes it. A brush against the end of the paddle after the ball has gone by cannot rescue a late return.

The paddle sends the ball upward at six units per second regardless of where it lands. Half a unit to the left of center gives the ball a horizontal velocity of −2.5. At the center it goes straight up. Farther to the right it leaves at a progressively greater angle, until the horizontal velocity reaches five units per second.

These rules make the paddle an active part of the game. It can supply energy to a slow ball and take energy from a fast one. The choice of a fixed upward speed also gives the player a predictable interval in which to prepare for a return from a given height.

### The effect of a change in the rules

A close shot allows us to separate two decisions that are easy to conflate when writing a game. The shapes determine whether the ball touches the paddle. The rules determine whether the player deserves credit for the catch.

The paddle is 0.30 units thick and the ball has radius 0.20. The center of a descending ball reaches the height of contact when y = 0.15 + 0.20 = 0.35. The serve begins at (1, 3.35) with velocity (3, −3). The ball takes exactly one second to descend the required three units, during which it travels three units to the right. We can therefore predict where the player must meet it. At the end of the first second its center will be at x = 4.

A player who holds Right for 58 of the 120 steps moves the paddle through 58 × 0.05 = 2.90 units. The right edge of the paddle reaches x = 3.90, while the left edge of the ball's collider reaches x = 3.80. Part of the ball is over the paddle, although its center is still beyond the edge.

![The vertical line through the ball marks x = 4 in both drawings. Four more steps of movement carry the edge of the paddle from one side of that line to the other.](margin.svg)

In the ordinary game, either of the returns in the figure succeeds. The option *Strict returns* requires the center of the ball to lie over the paddle. Under that rule the first player loses a life. The second player, who held the key for an additional thirtieth of a second, makes the catch.

| Time holding Right | Paddle center | Offset at impact | Ordinary | Strict |
| --- | ---: | ---: | --- | --- |
| 58 steps | 2.90 | 1.10 | Return | Miss |
| 62 steps | 3.10 | 0.90 | Return | Return |
| 80 steps | 4.00 | 0.00 | Return | Return |

Reducing the width of the paddle would also make the game harder, but it would change the target that the player sees. Changing the acceptance rule alone gives us a controlled experiment. We can play back exactly the same input in both versions and identify the first instant at which the two simulations diverge.

There is a further distinction between a change in difficulty and a change in strategy. A narrower margin for error rewards precision. The rule that links position to direction gives the player a reason to choose one successful return over another. A player trying to reach the last brick on the left might deliberately catch the ball near the left end of the paddle, taking a risk that a player intent on survival would avoid.

## Organizing the game as a state machine

A numerical description of motion accounts for much of what happens on the court. It cannot tell us whether pressing a key should move the paddle, select a control or start a new round. The meaning of an input depends on what the player is doing at the time.

We could keep a separate Boolean for each possibility. A program with flags for playing, pausing and winning would then have to explain what to do if all three were true. In this game the alternatives are mutually exclusive. The field `game.phase` can hold just one of six values, and we can specify which events allow it to change from one value to another. This part of the application is a **finite state machine**.

| Present phase | Condition or event | Next phase |
| --- | --- | --- |
| Menu | Play | Serving |
| Serving | Positions and velocity initialized | Playing |
| Playing | Pause requested | Paused |
| Paused | Resume requested | Playing |
| Playing | Ball lost with lives remaining | Serving |
| Playing | Last life lost | Lost |
| Playing | Last brick removed | Won |
| Paused, won or lost | Restart or play again | Serving |
| Paused, won or lost | Return to menu | Menu |

The table reveals a difference between two transitions that lead to the same phase. Losing the first ball and starting a new game both lead to `SERVING`. Only a new game fills the court with bricks and resets the score. That is why the initialization of a round belongs in `begin`, while the initialization of a serve belongs in `play`.

```python {name=controls}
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
```

The pause event carries a desired state. A second request to pause an already suspended game leaves it suspended. The test on the current phase also deals with a less obvious case. If the ball clears the last brick just before a request to pause arrives, the request finds the game in `WON` and leaves the result intact.

A pause in *Chime Court* illustrates a choice available to the author of a simulation. The engine continues to schedule `play`, but the function returns before moving either object. A second system could keep a clock on the wall running or animate a spectator in the stands. Each system can decide which activities belong to the simulation we have suspended.

## The user interface

From a seat high in the stands, a spectator sees a smaller court. A score painted on the far wall would shrink along with it. A score printed in the corner of the screen stays just as legible from the back row.

The difference lies in the choice of coordinates. The wall has a position in the world. The score has a position in a **layer** laid over the image of the world. We give our layer a width of 1080 units and a height of 720. The engine can scale it to fit the window independently of the camera.

![Two uses of the same interface layer. The score displays a value computed by the simulation. The button lets the player request a change.](hud.svg)

An **immediate-mode interface** is a function that describes the controls appropriate to the current state of the application. Whenever the engine evaluates the function during play, it obtains the score from the same component that `strike` updates. There is no separate score in the interface for the programmer to keep in sync.

```python {name=hud}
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
```

The two anchors keep the score and the pause button at opposite ends of the window as the score grows from one digit to two. The button and the Escape key offer different ways to express a single intention. Both produce the same `Pause` event. A game controller could provide a third way to issue that request without any change to the simulation.

A click can last much longer than the call that draws the button. A player might press the mouse button, hold it down for a second and release it over the same control. During that second the engine may evaluate `interface` many times. To recognize a single click, the engine must remember which control received the press. It can identify a button by its place in the program and the group of controls to which it belongs. This allows a programmer to describe a button with a function call while the engine takes care of remembering the interaction.

### Menus, focus and editing

The menus have a common arrangement. A panel sits in the middle of the window, and a column inside the panel places each control below the previous one. The contents depend on the phase of the game. Python's `with` statement expresses the nesting of the controls, and an ordinary conditional expresses the choice among menus.

```python {name=panels}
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
```

When the panel opens, the control marked `autofocus=True` accepts keyboard input. Tab transfers focus to another control. Space or Enter activates the focused button. The player can thus start a round, pause it and play again without moving a hand from the keyboard.

The panel is **modal**. While it is open, a keystroke intended for a control cannot also move the paddle behind it. This restriction on input and the suspension of motion serve different purposes. A route planner in a driving simulation might take exclusive control of the keyboard while the traffic outside continues to move.

The checkbox represents a choice that has a value even when there is no checkbox on the screen. A **binding** relates the control to the Boolean field `game.strict`. It allows the control to display the value of the field and the player to edit it. The expression `lambda: game.strict` identifies the field itself. Passing `game.strict` alone would give the control only the value that happened to be there at the time.

Once play begins, the menu disappears and the rule remains in effect. The pause panel offers no way to change it. A player who wants to compare the two rules must return to the main menu and begin another round.

## Saving state between sessions

At the beginning of the chapter we considered what it would take to resume a game tomorrow. Our actual requirement is more modest. A player who opens *Chime Court* tomorrow expects a fresh court and a record of the best score achieved under each rule.

The choice of what to save follows from what the player expects to recover. Two integers are enough for the records. A saved game would also have to describe the surviving bricks, the phase of play, the remaining lives and the state of the moving objects. A replay would need the timing of the player's actions as well. These are three different uses of the same simulation, each with its own requirements for storage.

The call to `engine.run` separates the work of starting a session from the work of closing it. Before the call, Python can initialize the two records from a file in the player's home directory. When the window closes normally, the same fields contain the last values committed by the simulation.

```python {name=save}
path = Path.home() / ".chime-court.json"
if path.exists():
    records = json.loads(path.read_text())
    game.normal_best = records["normal"]
    game.strict_best = records["strict"]

engine.run(scene)

with NamedTemporaryFile("w", dir=path.parent, delete=False) as temp:
    json.dump({"normal": game.normal_best, "strict": game.strict_best}, temp)
Path(temp.name).replace(path)
```

The program writes the new records to a temporary file in the same directory and then replaces the old file. A failure halfway through writing the new file leaves the previous records available. Progress made since the start of the session is still vulnerable to a crash. A longer game might save at the end of each round, when the player has a natural reason to expect the result to be permanent.

## How the engine runs the program

Python places the paddle on the court once. Later, in `play`, we describe how to move it. During a ten-minute game the engine may evaluate that second instruction 72,000 times. The two instructions look much alike on the page. They reach the processor by different routes.

### From Python declarations to native code

When the Python interpreter encounters a class such as `Ball`, it builds a description of a type of entity. A call to `spawn` constructs an individual of that type. Likewise, when the interpreter reaches the definition of `play`, the decorator registers the function and its frequency. At that point no simulated time has elapsed.

At startup ManifoldX examines the registered functions and the objects they refer to. The declared types allow it to resolve an expression such as `ball.velocity.x` to a particular numerical field. The engine translates the supported subset of Python into typed operations, and a compiler called Cranelift generates machine instructions for the processor running the game. Generating code at the time a program runs is known as *just-in-time compilation*.

This arrangement explains why the example can use an ordinary Python library to read JSON and still require precise type information inside a system. The interpreter executes the file operations. A system or reaction has to be expressible in the language that the native compiler understands. An unsupported operation in one of those functions is an error at startup. The programmer can also register an ordinary Python function with `@scene.on` to receive a copy of an event and process it independently.

### Simulation, rendering and sound

Consider the instant at which the ball breaks a brick. The next step of the simulation needs the new velocity of the ball and a court from which that brick is absent. It can proceed before anyone has seen the result. In fact, a display refreshing sixty times per second will ordinarily have room for only half the states computed by a simulation running at 120 steps per second.

![A request from the player enters the simulation. The renderer can sample its latest complete state. The sounds of individual hits must retain their order.](flow.svg)

The engine, written in Rust, schedules the systems and applies their changes. The renderer takes the latest complete state available to it and sends drawing commands to the graphics processor. If the next state is late, the renderer can use the previous one again. An observer in Python who is still writing a report about the last shot can finish in their own time.

There is a subtle difference between painting a brick and playing its note. Once the brick is gone, every later picture of the court should show the gap. If two pictures show the same gap, the player should still hear only one note. Conversely, if two bricks break between pictures, both notes belong in the sound. We can sample the present state to draw an image. To reproduce a sequence of sounds we need a record of the events that occurred between samples.

## Choosing a model

We can now return to the architect and the visitor on the stairs. For a tour concerned with the view from the landing, a fixed model of the building and a moving camera may be quite adequate. For a study of evacuation times, the people on the stairs become part of the state. The width of a doorway, the time it takes to open a door and the ability of two people to pass on a landing may matter more than the detail of the image.

A similar choice confronts us even in a game as small as *Chime Court*. We represented the ball by a sphere for drawing and by a box for judging a return. We made the paddle respond instantly to the keyboard and allowed it to send the ball away at a speed of our choosing. Each decision followed from the kind of control we wanted the player to have.

One way to evaluate those decisions is to change a single assumption and predict the effect before playing. Suppose the paddle always returned the ball at the same **total** speed. A shot directed farther to the side would have less speed available for the climb. Aiming near the edge would then change both the destination of the ball and the time available to prepare for its return. Even with the original court and controls, an experienced player would have to learn a different rhythm.

In the rest of the book we will examine these choices in greater detail. In the next chapter we will see how a change in the rules can alter a player’s strategy. Then we will take up the problem the architect faced when the visitor turned around. Given a description of a three-dimensional world and a position from which to observe it, we need to construct the image that the observer would see.

```python {export=chime_court.py echo=false}
<<pieces>>


<<court>>


<<rack>>


<<motion>>

<<walls>>


<<chime>>


<<return>>


<<controls>>


<<hud>>

<<panels>>


<<save>>
```
