# Game systems, interaction and GUI

A courier can take a short, unreliable route or a longer, predictable one. Change how lateness is scored and the very same map invites a different decision. You will be able to turn an intended experience into rules, resources and information, and test whether a first-time player discovers the choice you designed. The first prototype ends when the player can recognize the consequence of a decision.

- Specify the available actions, what the player knows, the cost of failure and the feedback that makes an outcome legible.
- Represent the courier as an entity with position and delivery-state components. A movement system updates position; a scoring system reads the outcome.
- Give the courier a route selector and a HUD showing the delivery deadline. Map a button or keyboard action to the same decision. Drag a slider over a selectable scene object and check that only the intended action takes effect.
- Change one rule while holding the map, camera and controls fixed. Predict the resulting strategy and test that prediction with a player.
- Apply the same reasoning to a simulation: define the intervention a user can make and the conclusion a run can support.

Related reading: [From a pointer event to a GUI update](#gui-internals).
