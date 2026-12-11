# Building interactive 3D worlds with ManifoldX

This is the canonical outline for the university course and its companion book.
Students produce a complete video game, interactive simulation or serious
game. Someone encountering the finished work for the first time should be
able to start it, discover how to act, make a consequential choice, and
understand the outcome. The work needs a visual direction, animated
characters with a role in the experience, and enough content for a second
situation to test what the player learned in the first.

The course assumes familiarity with algorithms and linear algebra. A coding
agent writes the implementation. Students choose representations, direct the
creation of assets, predict behavior, commission comparable variants, test
them with people and defend the version they ship. There are fourteen
meetings: an opening session, twelve technical classes and a final discussion.
Each class may use one or more standalone demos. Teams develop their own
work alongside the classes. The book gives each technical question a chapter
with room for the mathematics, algorithms, counterexamples and experiments.

## Chapter 0. What makes a toy into a game?

**Opening premise.** A toy gives you things to do. A puzzle gives you rules
and constraints that make some of those actions matter. A game sits between
them: it preserves the freedom to experiment while giving you reasons to
choose one action over another. A video game gives this relationship an
interactive visual form. Develop that idea by letting the reader discover
each part of it in the same scene.

1. **Hand the reader a ball.** Put a ball, a ramp and a movable block on a
   table. Let someone roll the ball down the slope, bank it off the block,
   or catch it. Ask which action they tried twice. The pleasure of producing
   and recognizing an effect is enough to get play started. These verbs are
   the toy.
2. **Turn a discovery into a puzzle.** Mark a target and fix the starting
   point. The player may reposition the block once before releasing the ball.
   The same objects now pose a question: where must the block go for the ball
   to reach the target? Invite the reader to predict a bank shot, watch the
   result, and revise the prediction. A goal, a rule and a constraint give
   an accidental discovery a shape the player can reason about.
3. **Find the game between them.** Give the player three releases and a
   choice of targets. The nearby target is easy to reach; the distant one
   pays enough to justify risking a miss. Watch what happens after the first
   miss. One player protects a lead, another spends a release learning a
   difficult shot. They share the same toy and constraints and have invented
   different strategies. Use this as a working lens for open-ended play,
   competition and cooperation.
4. **Move the table onto a screen.** Ask what the player must see to make
   the same decision. Map a gesture to the block, choose a viewpoint, show
   the contact and the remaining releases. Follow one attempt from intention
   through input, simulation and rendering to perception and the next
   decision. A simulation of the table can also let a student vary friction
   and compare predictions. A serious game can make the ability to predict
   a rebound part of the challenge itself.
5. **Tell a short, intertwined history.** Begin with the restored PDP-1:
   in *Spacewar!* the machine read the controls, advanced motion under
   gravity and sent points to the display while two people played. Next
   compare a sprite crossing a raster screen with a textured polygon seen
   from a moving camera. Ask what motion the player can judge in each view.
   Use the demand for real-time 3D in arcade and PC games to introduce
   graphics accelerators, then programmable shading. Return to the ball:
   which cues would a silhouette, a scrolling background, a cast shadow or
   a moving highlight give the player? Historical references:
   [PDP-1 Restoration Project](https://www.computerhistory.org/pdp-1/spacewar/)
   and [Graphics & Games timeline](https://www.computerhistory.org/timeline/graphics-games/).
6. **Let two players diagnose two changes.** First add input delay while
   keeping the target and scoring rules fixed. Then restore immediate input
   and change the release allowance. Ask the observers to distinguish a
   missed shot from a change of strategy. Introduce control mapping,
   affordances and their visible cues, feedback, latency, mental models,
   learnability and mastery precisely when each explains an observation.
   Close by asking readers to describe their own project's toy, its puzzle,
   an interesting choice, and the feedback that makes the choice legible.

## The twelve technical chapters

### 1. Game systems and interaction

**In class.** Which rule makes a player reconsider a familiar action?
Run a delivery game twice with the same routes and controls, changing only
the reward for speed. Observe when the longer route becomes worthwhile.

**In the book.** Model actions, resources, objectives, partial information,
feedback and emergent strategies. Compare two rule sets with players.
For a simulation, specify the intervention, observable outcome and inference
a user can draw from a run.

### 2. Real-time architecture and the entity-component system

**In class.** Who owns the state of a fish when it swims and feeds in the
same frame? Pause an aquarium between systems, exchange the order of motion
and feeding, and predict which fish reaches food.

**In the book.** An entity supplies identity, components hold data, and
systems act on matching entities. Trace an action through events, queries,
component writes and presentation. Compare composition with transform
hierarchies, examine array layout and scheduling, and decouple simulation
time from display time.

### 3. The GPU pipeline and rasterization

**In class.** Follow one triangle from a mesh to the screen. Magnify its
edge to inspect coverage. Switch to a receding checkerboard to expose
perspective interpolation and texture aliasing separately.

**In the book.** Trace CPU command submission, vertex and index buffers,
vertex shading, model/view/projection transforms, clipping, perspective
division, viewport mapping, rasterization, fragment shading, depth and
blending. Derive barycentric interpolation and its perspective correction.
Use controlled failures in winding, depth and filtering to diagnose images.

### 4. Surface modeling and articulated objects

**In class.** Build a teapot body by revolving a profile and its handle by
sweeping a cross section. Predict which edits change the silhouette and
which only change the shading.

**In the book.** Compare indexed meshes, adjacency, normal discontinuities
and UV seams. Construct curves and surfaces with Bézier and spline bases,
extrusion, revolution, sweeps and subdivision. Assemble editable parts
using local frames and pivots. Defend a representation under a late change
in proportions.

### 5. Solid, volumetric and procedural modeling

**In class.** Cut a tunnel through a hill. Inspect a cross section of a
height field and of a signed distance field to explain which shapes each
can represent.

**In the book.** Explore constructive solid geometry, Boolean operations,
voxels, implicit surfaces and isosurface extraction. Measure how resolution
affects error and memory. Build families of objects with parameters and
deformations, including examples that change topology.

### 6. Rendering, materials and light

**In class.** In a room with a window and a colored wall, predict what will
change when indirect light is enabled. Compare objects with identical shape
and different roughness under the same illumination.

**In the book.** Follow light paths and connect BRDFs, shadows, reflections,
transmission, texture filtering, linear color, exposure and tone mapping to
visible effects. Compare a real-time approximation with a reference image,
explain missing light paths and measure the cost of the chosen look.

### 7. Characters and animation

**In class.** Raise a step beneath a walking character. Freeze the support
pose and compare a recorded cycle with an inverse-kinematics correction.
Ask a viewer when they can first tell what the character intends to do.

**In the book.** Study rest poses, skeletal hierarchies, skinning weights,
keyframes, quaternions, forward and inverse kinematics, timing, blending
and root motion. Diagnose sliding feet and transitions where the pose
communicates a different action from the one the simulation takes.

### 8. Simulation, physics and collisions

**In class.** Run the same pendulum with two integrators and two time steps.
Predict which trace will gain or lose energy, then inspect the measurement.

**In the book.** Establish units and reference cases. Study numerical
integration, fixed steps, stability, particles, rigid bodies, constraints,
broad- and narrow-phase collision detection and contact response. Explain
the assumptions under which a result supports a claim about the real world.

### 9. Autonomous behavior and navigation

**In class.** Close a corridor in front of a courier. Inspect what the
character has perceived, its current intent and the route it chose before
and after it noticed the obstruction.

**In the book.** Combine perception and memory with navigation graphs, A*,
path following and local avoidance. Compare state machines, behavior trees
and utility-based decisions in a situation with competing goals. Trace a
decision all the way to its animation.

### 10. Procedural content generation

**In class.** Generate expedition maps with spatial partitioning and with
constraints. Inspect repeated seeds, alternative routes and the fraction
of maps a player can traverse.

**In the book.** Compare constructive algorithms, noise and fractals,
grammars, constraint solving and search against the same content brief.
Measure validity, diversity and expressive range over many samples. Explore
mixed-initiative editing and learned generation where examples are available.
Give the author control over a property that affects play.

### 11. Level design, player experience and content production

**In class.** Two short levels teach the same mechanic. Change a single
visual or audio cue and observe where a first-time player hesitates.

**In the book.** Design routes, encounters, difficulty and pacing. Combine
authored scenarios with generated variation. Use composition, animation,
interface and sound to teach an action, then test whether the player can
transfer it to a new situation. In serious games, connect that observation
to the learning objective.

### 12. Performance, quality and distribution

**In class.** Two scenes miss the same frame budget. One draws many small
objects; the other shades a costly full-screen surface. Predict which scene
will benefit from batching and which from lowering resolution, then profile.

**In the book.** Separate CPU time, GPU time and input latency. Measure frame
time distributions, memory and loading along a repeatable route. Evaluate
instancing, culling, levels of detail and regional streaming against the
measured bottleneck. Package assets and test a clean launch through the
ending on the target machine.

## The parallel project and the fourteenth meeting

By class 2, the central decision should work from start to outcome with
placeholder assets. By class 6, one playable section establishes the target
visual quality. By class 10, characters, animation, simulation and content
work together in a repeatable session. By class 12, another person can
install the release candidate and complete a measured run.

Reserve meeting 14 for playing, presenting and discussing the finished works.
The team describes its intention and hands the controls to someone new.
Observers name a choice they made, something they inferred from motion or
appearance, and a response they expected. The authors show a revealing
variant or failure and explain one decision that shaped the result. Compare
how different teams solved the same problem. For simulations, discuss units,
assumptions and validation. For serious games, ask what the player's actions
show about the stated learning objective.

## How this outline guides ManifoldX

Each chapter specifies something an author should be able to express and
observe. A rasterization demo needs a way to trace a mesh to its fragments.
An animation demo needs comparable poses and blends. A generator needs
replayable seeds and a way to inspect many outcomes. Pilot the demos through
the public API, record where diagnosis breaks down or multiple projects
repeat the same workaround, and use the smallest reproducible case to define
the acceptance test for an engine change. These demos are curriculum targets
whose implementations can mature alongside the book.
